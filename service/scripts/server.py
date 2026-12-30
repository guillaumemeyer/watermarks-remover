#!/usr/bin/env python3
"""HTTP service exposing the watermarks-remover cleaning pipeline.

Stdlib-only. The agent skill and any web app can call it over HTTP instead of
running the CLI scripts locally.

Endpoints:
    GET  /health         -> {"ok": true, "version": ...}
    GET  /capabilities   -> which optional tools / pixel backends are present
    GET  /openapi.json   -> dynamically generated OpenAPI 3.0.3 spec
    POST /inspect        -> {"file": <base64>, "name": "x.png"} -> findings JSON
    POST /detect         -> {"file": <base64>, "name": "x.txt"} -> watermark detector reports
    POST /clean          -> {"file": <base64>, "name": "x.png", "options": {...}}
                         -> {"cleaned": <base64>, "report": {...}}
    POST /watermark      -> {"text": str, "keys": list[int], "options": {...}}
                         -> {"ok": true, "kind": "text", "watermarked_text": str, "report": {...}}
    POST /inspect/batch  -> {"files": [{"file": <base64>, "name": "x.png"}, ...]}
                         -> {"results": [{"name", "ok", "kind", "report", "suspicious"}, ...]}
    POST /detect/batch   -> {"files": [{"file": <base64>, "name": "x.txt"}, ...]}
                         -> {"results": [{"name", "ok", "kind", "detections", "report"}, ...]}
    POST /clean/batch    -> {"files": [{"file": <base64>, "name": "x.png", "options": {...}}, ...]}
                         -> {"results": [{"name", "ok", "kind", "cleaned", "report"}, ...]}
    POST /watermark/batch -> {"files": [{"text": str, "keys": list[int], ...}, ...]}
                         -> {"results": [{"name", "ok", "kind", "watermarked_text", "report"}, ...]}

Batch endpoints loop the same single-file pipeline as /inspect, /detect, /clean, and /watermark; a
per-file failure (unknown format, oversized name, bad option) shows up as
that entry's "ok": false with an "error" string and never aborts the rest of
the batch. Capped at WATERMARKS_MAX_BATCH_FILES entries per request (default
50) — the existing MAX_BODY_BYTES envelope cap still bounds total payload
size the same as a single-file request.

Hardening mirrors the CLIs: input size caps, binary-as-text guard, atomic
writes, loopback-only bind by default, optional bearer API key. Run it as an
unprivileged user (the Docker image does). Intended for a trusted network;
expose through a reverse proxy if reachable from untrusted clients.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
from datetime import datetime
from functools import cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))

from av_meta import clean_av, inspect_av
from clean_audio import audio_purify, is_audio_format, is_audio_name, media_has_video
from clean_video import video_purify
from common import (
    MAX_INPUT_BYTES,
    eprint,
    looks_binary,
    subprocess_creationflags,
    subprocess_preexec_fn,
    which,
)
from container_meta import (
    CLEAN_ATTACHMENT_MODES,
    DEEP_IMAGE_MODES,
    DEFAULT_CLEAN_ATTACHMENTS,
    clean_container,
    inspect_container,
)
from format_dispatch import classify_bytes
from image_meta import clean_image, inspect_image, run_synthid_score, synthid_is_watermarked
from score_stylometry import score_text_stylometry
from text_detectors import detector_status, run_all_text_detectors, run_text_detectors
from text_unicode import clean_text, inspect_text
from text_watermark import (
    generate_watermark_text,
    parse_watermark_options,
    resolve_timeout,
)

VERSION = os.environ.get("WATERMARKS_SERVER_VERSION", "dev")

# Optional bearer token: when set, every request must send
# `Authorization: Bearer <key>`. Empty means no auth (default).
API_KEY = os.environ.get("WATERMARKS_SERVER_API_KEY", "").strip()

# Body cap for the JSON envelope. Base64 inflates by 4/3, so the decoded file
# stays well under MAX_INPUT_BYTES for the same cap.
MAX_BODY_BYTES = MAX_INPUT_BYTES + (MAX_INPUT_BYTES >> 1)

# Per-request file count cap for /inspect/batch and /clean/batch. MAX_BODY_BYTES
# already bounds total payload size; this bounds worst-case CPU/thread time from
# a request packing many tiny files into one call.
MAX_BATCH_FILES = int(os.environ.get("WATERMARKS_MAX_BATCH_FILES", "50"))

ALLOWED_CLEAN_OPTIONS = {
    "nfkc": bool,
    "aggressive_homoglyphs": bool,
    "normalize_spaces": bool,
    "layer_b": bool,
    "keep_non_ai_metadata": bool,
    "also_layer_a_text": bool,
    "remove_pixel": str,
    "remove_audio_watermark": bool,
    "strip_all_metadata": bool,
    "detect_before": bool,
    "detect_after": bool,
    "deep_images": str,
    "clean_attachments": str,
    "style": str,
    "strategy": str,
}

# Default Layer B strategy loaded from the strategy config file (overridable by
# env/CLI). None means no Layer B rewrite on text.
_DEFAULT_STRATEGY: str | None = None


@cache
def _ghostscript_usable() -> bool:
    """True when a Ghostscript binary is present and runnable.

    Cached and guarded like _tool_usable: /capabilities is polled, and probing
    spawns a process every time otherwise.
    """
    from container_meta import which_ghostscript

    gs = which_ghostscript()
    if not gs:
        return False
    try:
        r = subprocess.run(
            [gs, "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            preexec_fn=subprocess_preexec_fn,
            creationflags=subprocess_creationflags,
        )
        return r.returncode == 0
    except Exception:
        return False


def _json_ok(payload: dict[str, Any]) -> bytes:
    return json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")


# Flag that makes each tool print its version and exit 0. They disagree:
# exiftool treats `--version` as an unknown option and prints usage instead.
_VERSION_FLAG = {
    "c2patool": "--version",
    "exiftool": "-ver",
    "qpdf": "--version",
    # ffmpeg has no --version; it exits 8 and the probe read that as unusable.
    "ffmpeg": "-version",
}


@cache
def _tool_usable(cmd: str) -> bool:
    """True only when the tool is on PATH *and* can actually execute.

    `which` alone answers the wrong question. A binary built for another
    architecture sits on PATH and still dies before main() -- the published
    image pins a multi-arch base digest, so an arm64 host gets an arm64 image
    carrying the x86_64-only c2patool release. Advertising that as available
    is what lets a probe which never ran read as a clean verdict downstream.

    Cached: a container's tool set cannot change while the process lives.
    """
    path = which(cmd)
    if not path:
        return False
    try:
        r = subprocess.run(
            [path, _VERSION_FLAG.get(cmd, "--version")],
            capture_output=True,
            text=True,
            timeout=10,
            preexec_fn=subprocess_preexec_fn,
            check=False,
            creationflags=subprocess_creationflags,
        )
    except Exception:
        return False
    return r.returncode == 0


def capabilities() -> dict[str, Any]:
    return {
        "version": VERSION,
        "tools": {
            "c2patool": _tool_usable("c2patool"),
            "exiftool": _tool_usable("exiftool"),
            "qpdf": _tool_usable("qpdf"),
            "ghostscript": _ghostscript_usable(),
            "ffmpeg": _tool_usable("ffmpeg"),
        },
        "pixel_backends": {
            "ctrlregen": bool(os.environ.get("NOAI_WATERMARK_DIR")),
            "diffusion": bool(os.environ.get("MARKDIFFUSION_DIR")),
        },
        "scorers": {
            "synthid": bool(os.environ.get("REVERSE_SYNTHID_DIR")),
            "synthid_http": bool(os.environ.get("WATERMARKS_SYNTHID_SCORER_URL")),
            "stylometry": True,
        },
        "text_detectors": detector_status(),
        "text_generators": {
            "synthid_http": bool(os.environ.get("WATERMARKS_SYNTHID_TEXT_URL")),
            "markllm": bool(os.environ.get("MARKLLM_DIR")),
        },
        "harnesses": {
            "markllm": bool(os.environ.get("MARKLLM_DIR")),
        },
    }


# OpenAPI generation. The spec is built from this single declarative table
# plus live runtime values (version, auth, allowed options), so it can never
# drift from the endpoints the handler actually serves. Served at /openapi.json.


def _schema(**props: Any) -> dict[str, Any]:
    return props


# Plain-language meaning of each evidence class, keyed by class name. Shared by
# the OpenAPI schema and the runtime payload so the two never drift.
_SUSPICIOUS_CLASS_DESCRIPTIONS = {
    "provenance": (
        "Observable, deterministic provenance metadata (C2PA/Content Credentials "
        "or AI-metadata markers) embedded in the file. Strongest evidence class: "
        "directly inspectable, not inferred."
    ),
    "layer_a_unicode": (
        "Invisible/format Unicode carriers (Layer A) detected in the text body. "
        "Deterministic but edit-based: a known carrier was present, not proof of "
        "AI authorship."
    ),
    "watermark_detector": (
        "A positive result from a detector configured for a specific watermark "
        "scheme. Strong only for that scheme; it is not evidence of any other mark."
    ),
    "stylometry": (
        "Stylometric AI-density score reached the threshold. Heuristic and "
        "statistical: weaker than observable metadata and subject to false positives."
    ),
}


def _suspicious_schema() -> dict[str, Any]:
    """OpenAPI schema for the structured `suspicious` evidence object."""

    def cls(name: str, strength: str, signals: dict[str, Any]) -> dict[str, Any]:
        """Build the schema for one evidence class."""
        return _schema(
            type="object",
            properties={
                "present": _schema(type="boolean"),
                "strength": _schema(type="string", description=strength),
                "description": _schema(
                    type="string", description=_SUSPICIOUS_CLASS_DESCRIPTIONS[name]
                ),
                "signals": _schema(type="object", properties=signals),
            },
        )

    return _schema(
        type="object",
        description=(
            "Heterogeneous evidence for suspected marking, reported per evidence "
            "class so callers can weigh each signal instead of trusting one boolean. "
            "Not a single provenance judgment."
        ),
        properties={
            "verdict": _schema(type="boolean"),
            "description": _schema(type="string"),
            "classes": _schema(
                type="object",
                properties={
                    "provenance": cls(
                        "provenance",
                        "definitive",
                        {
                            "has_c2pa": _schema(type="boolean"),
                            "has_ai_metadata": _schema(type="boolean"),
                        },
                    ),
                    "layer_a_unicode": cls(
                        "layer_a_unicode",
                        "deterministic",
                        {"suspicious_total": _schema(type="integer")},
                    ),
                    "watermark_detector": cls(
                        "watermark_detector",
                        "scheme_specific",
                        {
                            "detected_any": _schema(type="boolean"),
                            "detectors": _schema(type="array", items=_schema(type="object")),
                        },
                    ),
                    "stylometry": cls(
                        "stylometry",
                        "heuristic",
                        {
                            # Non-text assets have no stylometry, so these are null.
                            "score": _schema(type="number", nullable=True),
                            "density_tier": _schema(type="string", nullable=True),
                        },
                    ),
                },
            ),
        },
    )


def _file_request(extra: dict[str, Any] | None = None) -> dict[str, Any]:
    schema: dict[str, Any] = {
        "type": "object",
        "required": ["file"],
        "properties": {
            "file": {
                "type": "string",
                "description": "Base64-encoded file bytes",
                "example": "SGVsbG8gd29ybGQ=",
            },
            "name": {
                "type": "string",
                "description": "Original filename (extension drives format routing)",
                "example": "notes.md",
            },
        },
    }
    if extra:
        schema["properties"].update(extra["properties"])
        schema["required"] = schema["required"] + extra.get("required", [])
    return schema


def _clean_request_schema() -> dict[str, Any]:
    options: dict[str, Any] = {}
    for key, kind in ALLOWED_CLEAN_OPTIONS.items():
        if kind is bool:
            options[key] = _schema(type="boolean")
        else:
            options[key] = _schema(type="string")
    return _file_request(
        {
            "properties": {
                "options": _schema(type="object", properties=options, additionalProperties=False)
            },
        }
    )


def _watermark_error_status(res: dict[str, Any]) -> HTTPStatus:
    """Map a watermark failure result to the correct HTTP status.

    Uses the stable ``error_code`` field returned by the text_watermark
    client rather than fragile substring-matching on the human-readable
    ``error`` message.
    """
    _ERROR_CODE_MAP: dict[str, HTTPStatus] = {
        "unconfigured": HTTPStatus.SERVICE_UNAVAILABLE,
        "auth": HTTPStatus.BAD_GATEWAY,
        "client_error": HTTPStatus.BAD_REQUEST,
        "unreachable": HTTPStatus.BAD_GATEWAY,
        "backend_error": HTTPStatus.BAD_GATEWAY,
        "timeout": HTTPStatus.BAD_GATEWAY,
        "ssrf": HTTPStatus.BAD_GATEWAY,
    }
    code = res.get("error_code", "")
    if code in _ERROR_CODE_MAP:
        return _ERROR_CODE_MAP[code]
    # Fallback for any result that pre-dates the error_code field.
    return HTTPStatus.BAD_REQUEST


def _watermark_request_schema() -> dict[str, Any]:
    return _schema(
        type="object",
        additionalProperties=False,
        properties={
            "text": _schema(type="string", description="Prompt or text to watermark"),
            "file": _schema(type="string", description="Base64-encoded text file"),
            "name": _schema(type="string", description="Optional filename"),
            "keys": _schema(
                type="array",
                items=_schema(type="integer"),
                description="Optional SynthID key sequence",
            ),
            "options": _schema(
                type="object",
                additionalProperties=False,
                properties={
                    "scheme": _schema(type="string", default="synthid"),
                    "seed": _schema(type="integer"),
                    "max_new_tokens": _schema(
                        type="integer",
                        default=200,
                        minimum=1,
                        maximum=8192,
                    ),
                    "min_length": _schema(
                        type="integer",
                        default=0,
                        minimum=0,
                        maximum=8192,
                    ),
                    "temperature": _schema(
                        type="number",
                        minimum=0,
                        exclusiveMinimum=True,
                    ),
                    "top_p": _schema(
                        type="number",
                        minimum=0,
                        exclusiveMinimum=True,
                        maximum=1,
                    ),
                    "model": _schema(type="string"),
                    "device": _schema(
                        type="string",
                        description="Inference device (e.g. 'cpu', 'cuda', 'cuda:0')",
                    ),
                    "config": _schema(
                        type="string",
                        description="Path to a custom watermark config file",
                    ),
                    "offline": _schema(
                        type="boolean",
                        default=False,
                        description="If true, disable network access for model loading",
                    ),
                },
            ),
        },
    )


_ERROR_SCHEMA = _schema(
    type="object",
    properties={"ok": _schema(type="boolean", enum=[False]), "error": _schema(type="string")},
)

_OPENAPI_PATHS: dict[str, dict[str, Any]] = {
    "/health": {
        "get": {
            "summary": "Liveness and version",
            "responses": {
                "200": _schema(
                    type="object",
                    properties={"ok": _schema(type="boolean"), "version": _schema(type="string")},
                )
            },
        }
    },
    "/capabilities": {
        "get": {
            "summary": "Which optional tools and heavy backends are available",
            "responses": {
                "200": _schema(
                    type="object",
                    properties={
                        "ok": _schema(type="boolean"),
                        "version": _schema(type="string"),
                        "tools": _schema(
                            type="object",
                            properties={
                                k: _schema(type="boolean")
                                for k in ("c2patool", "exiftool", "qpdf", "ghostscript", "ffmpeg")
                            },
                        ),
                        "pixel_backends": _schema(
                            type="object",
                            properties={
                                k: _schema(type="boolean") for k in ("ctrlregen", "diffusion")
                            },
                        ),
                        "scorers": _schema(
                            type="object",
                            properties={
                                "synthid": _schema(type="boolean"),
                                "synthid_http": _schema(type="boolean"),
                                "stylometry": _schema(type="boolean"),
                            },
                        ),
                        "harnesses": _schema(
                            type="object", properties={"markllm": _schema(type="boolean")}
                        ),
                        "text_detectors": _schema(
                            type="object",
                            additionalProperties=_schema(type="boolean"),
                        ),
                        "text_generators": _schema(
                            type="object",
                            properties={
                                "synthid_http": _schema(type="boolean"),
                                "markllm": _schema(type="boolean"),
                            },
                        ),
                    },
                )
            },
        }
    },
    "/openapi.json": {
        "get": {
            "summary": "This OpenAPI 3.0.3 document, generated dynamically",
            "responses": {
                "200": _schema(type="object", description="An OpenAPI 3.0.3 document"),
            },
        }
    },
    "/inspect": {
        "post": {
            "summary": "Inspect a file for AI provenance marks (text / image / container auto-routed)",
            "requestBody": _schema(
                required=True,
                content={
                    "application/json": _schema(
                        schema=_file_request(
                            {
                                "properties": {
                                    "detect": _schema(
                                        type="boolean",
                                        description=(
                                            "Also run configured text watermark detectors "
                                            "(opt-in; may call vendor APIs and send text "
                                            "to them)"
                                        ),
                                    )
                                },
                                "required": [],
                            }
                        )
                    )
                },
            ),
            "responses": {
                "200": _schema(
                    type="object",
                    properties={
                        "ok": _schema(type="boolean"),
                        "kind": _schema(type="string", enum=["text", "image", "container", "av"]),
                        "suspicious": _suspicious_schema(),
                        "report": _schema(type="object"),
                    },
                )
            },
        }
    },
    "/clean": {
        "post": {
            "summary": "Clean a file; returns the cleaned bytes and an actions/stats report",
            "requestBody": _schema(
                required=True,
                content={"application/json": _schema(schema=_clean_request_schema())},
            ),
            "responses": {
                "200": _schema(
                    type="object",
                    properties={
                        "ok": _schema(type="boolean"),
                        "kind": _schema(type="string", enum=["text", "image", "container", "av"]),
                        "cleaned": _schema(
                            type="string", description="Base64-encoded cleaned file bytes"
                        ),
                        "report": _schema(type="object"),
                    },
                )
            },
        }
    },
    "/detect": {
        "post": {
            "summary": "Run watermark detectors on a file (text: vendor/statistical; image: SynthID score)",
            "requestBody": _schema(
                required=True,
                content={"application/json": _schema(schema=_file_request())},
            ),
            "responses": {
                "200": _schema(
                    type="object",
                    properties={
                        "ok": _schema(type="boolean"),
                        "kind": _schema(type="string", enum=["text", "image", "container", "av"]),
                        "detections": _schema(type="array", items=_schema(type="object")),
                    },
                )
            },
        }
    },
    "/inspect/batch": {
        "post": {
            "summary": f"Inspect up to {MAX_BATCH_FILES} files in one request",
            "requestBody": _schema(
                required=True,
                content={
                    "application/json": _schema(
                        schema=_schema(
                            type="object",
                            required=["files"],
                            properties={"files": _schema(type="array", items=_file_request())},
                        )
                    )
                },
            ),
            "responses": {
                "200": _schema(
                    type="object",
                    properties={
                        "ok": _schema(type="boolean"),
                        "results": _schema(
                            type="array",
                            items=_schema(
                                type="object",
                                properties={
                                    "name": _schema(type="string"),
                                    "ok": _schema(type="boolean"),
                                    "kind": _schema(
                                        type="string",
                                        enum=["text", "image", "container", "av", "unknown"],
                                    ),
                                    "suspicious": _suspicious_schema(),
                                    "report": _schema(type="object"),
                                    "error": _schema(type="string"),
                                },
                            ),
                        ),
                    },
                )
            },
        }
    },
    "/detect/batch": {
        "post": {
            "summary": f"Run watermark detectors on up to {MAX_BATCH_FILES} files in one request",
            "requestBody": _schema(
                required=True,
                content={
                    "application/json": _schema(
                        schema=_schema(
                            type="object",
                            required=["files"],
                            properties={"files": _schema(type="array", items=_file_request())},
                        )
                    )
                },
            ),
            "responses": {
                "200": _schema(
                    type="object",
                    properties={
                        "ok": _schema(type="boolean"),
                        "results": _schema(
                            type="array",
                            items=_schema(
                                type="object",
                                properties={
                                    "name": _schema(type="string"),
                                    "ok": _schema(type="boolean"),
                                    "kind": _schema(
                                        type="string",
                                        enum=["text", "image", "container", "av"],
                                    ),
                                    "detections": _schema(
                                        type="array", items=_schema(type="object")
                                    ),
                                    "report": _schema(type="object"),
                                    "error": _schema(type="string"),
                                },
                            ),
                        ),
                    },
                )
            },
        }
    },
    "/clean/batch": {
        "post": {
            "summary": f"Clean up to {MAX_BATCH_FILES} files in one request",
            "requestBody": _schema(
                required=True,
                content={
                    "application/json": _schema(
                        schema=_schema(
                            type="object",
                            required=["files"],
                            properties={
                                "files": _schema(type="array", items=_clean_request_schema())
                            },
                        )
                    )
                },
            ),
            "responses": {
                "200": _schema(
                    type="object",
                    properties={
                        "ok": _schema(type="boolean"),
                        "results": _schema(
                            type="array",
                            items=_schema(
                                type="object",
                                properties={
                                    "name": _schema(type="string"),
                                    "ok": _schema(type="boolean"),
                                    "kind": _schema(
                                        type="string", enum=["text", "image", "container", "av"]
                                    ),
                                    "cleaned": _schema(type="string"),
                                    "report": _schema(type="object"),
                                    "error": _schema(type="string"),
                                },
                            ),
                        ),
                    },
                )
            },
        }
    },
    "/watermark": {
        "post": {
            "summary": "Generate watermarked text using the configured sidecar or generator",
            "requestBody": _schema(
                required=True,
                content={"application/json": _schema(schema=_watermark_request_schema())},
            ),
            "responses": {
                "200": _schema(
                    type="object",
                    properties={
                        "ok": _schema(type="boolean"),
                        "kind": _schema(type="string", enum=["text"]),
                        "watermarked_text": _schema(type="string"),
                        "report": _schema(type="object"),
                    },
                ),
                "502": {
                    "description": "Sidecar / MarkLLM backend error",
                    "content": {"application/json": {"schema": _ERROR_SCHEMA}},
                },
                "503": {
                    "description": "No text watermark generator configured",
                    "content": {"application/json": {"schema": _ERROR_SCHEMA}},
                },
            },
        }
    },
    "/watermark/batch": {
        "post": {
            "summary": f"Generate watermarked text for up to {MAX_BATCH_FILES} files in one request",
            "requestBody": _schema(
                required=True,
                content={
                    "application/json": _schema(
                        schema=_schema(
                            type="object",
                            required=["files"],
                            properties={
                                "files": _schema(
                                    type="array",
                                    items=_watermark_request_schema(),
                                )
                            },
                        )
                    )
                },
            ),
            "responses": {
                "200": _schema(
                    type="object",
                    properties={
                        "ok": _schema(type="boolean"),
                        "results": _schema(
                            type="array",
                            items=_schema(
                                type="object",
                                properties={
                                    "name": _schema(type="string"),
                                    "ok": _schema(type="boolean"),
                                    "kind": _schema(type="string", enum=["text"]),
                                    "watermarked_text": _schema(type="string"),
                                    "report": _schema(type="object"),
                                    "error": _schema(type="string"),
                                },
                            ),
                        ),
                    },
                )
            },
        }
    },
}

_COMMON_ERRORS = {
    "400": {
        "description": "Bad request",
        "content": {"application/json": {"schema": _ERROR_SCHEMA}},
    },
    "401": {
        "description": "Missing/invalid bearer token",
        "content": {"application/json": {"schema": _ERROR_SCHEMA}},
    },
    "404": {"description": "Not found", "content": {"application/json": {"schema": _ERROR_SCHEMA}}},
    "413": {
        "description": "Request body too large",
        "content": {"application/json": {"schema": _ERROR_SCHEMA}},
    },
    "500": {
        "description": "Internal error",
        "content": {"application/json": {"schema": _ERROR_SCHEMA}},
    },
}


def openapi_spec() -> dict[str, Any]:
    paths: dict[str, Any] = {}
    for path, ops in _OPENAPI_PATHS.items():
        for method, op in ops.items():
            responses = dict(_COMMON_ERRORS)
            for status, body in op["responses"].items():
                if "description" in body and "content" in body:
                    responses[status] = body
                    continue
                responses[status] = {
                    "description": "Success",
                    "content": {"application/json": {"schema": body}},
                }
            paths.setdefault(path, {})[method] = {
                "summary": op["summary"],
                "responses": responses,
                **((op.get("requestBody") and {"requestBody": op["requestBody"]}) or {}),
            }

    spec: dict[str, Any] = {
        "openapi": "3.0.3",
        "info": {
            "title": "watermarks-remover service",
            "version": VERSION,
            "description": "Strip multi-vendor AI provenance marks (Unicode, C2PA/EXIF/XMP, containers). "
            "Files are passed base64-encoded in JSON; cleaned bytes come back base64-encoded.",
        },
        "paths": paths,
    }
    if API_KEY:
        spec["components"] = {
            "securitySchemes": {
                "bearerAuth": {"type": "http", "scheme": "bearer"},
            }
        }
        spec["security"] = [{"bearerAuth": []}]
    return spec


def _safe_name(name: str) -> str:
    """Reduce a client-supplied filename to a bare basename safe for temp use.

    CodeQL (uncontrolled data in path expression): a name like '../../x'
    would otherwise let the write below escape the request temp dir. Fold
    Windows separators too, and fall back to a neutral name for '.', '..' or
    empty results.
    """
    base = Path(name.replace("\\", "/")).name
    if base in ("", ".", ".."):
        return "input"
    return base


def _tmp_path(tmpdir: Path, *parts: str) -> Path:
    """Join *parts* under *tmpdir* and refuse anything that escapes it.

    Defense-in-depth for the CodeQL "uncontrolled data in path expression"
    findings: even if a caller slips a separator through, the write can never
    land outside the request temp dir.
    """
    path = tmpdir.joinpath(*parts)
    if path.parent != tmpdir:
        raise ValueError("unsafe filename")
    return path


def _decode_input(body: dict[str, Any]) -> tuple[bytes, str]:
    raw = body.get("file")
    if not isinstance(raw, str):
        raise ValueError("missing string field 'file' (base64-encoded bytes)")
    name = body.get("name")
    if name is not None and not isinstance(name, str):
        raise ValueError("'name' must be a string")
    try:
        data = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("'file' is not valid base64") from None
    return data, _safe_name(name or "")


def _parse_clean_options(options: Any) -> dict[str, Any]:
    if options is None:
        return {}
    if not isinstance(options, dict):
        raise ValueError("'options' must be an object")
    for key, value in options.items():
        if key not in ALLOWED_CLEAN_OPTIONS:
            raise ValueError(f"unknown option: {key}")
        expected_type = ALLOWED_CLEAN_OPTIONS[key]
        if not isinstance(value, expected_type):
            type_name = "boolean" if expected_type is bool else "string"
            raise ValueError(f"option {key!r} must be a {type_name}")
    # An unrecognised deep_images value used to fall back to "auto", which turns
    # a request for lossless cleaning into one that may recompress. Reject it
    # here, where every caller -- single file and batch alike -- passes through.
    deep_images = options.get("deep_images")
    if deep_images is not None and deep_images not in DEEP_IMAGE_MODES:
        raise ValueError(f"option 'deep_images' must be one of {sorted(DEEP_IMAGE_MODES)}")
    clean_attachments = options.get("clean_attachments")
    if clean_attachments is not None and clean_attachments not in CLEAN_ATTACHMENT_MODES:
        raise ValueError(
            f"option 'clean_attachments' must be one of {sorted(CLEAN_ATTACHMENT_MODES)}"
        )
    # Layer A-only text cleaning is an explicit opt-out; pairing it with a
    # strategy would silently ignore that strategy, so reject the combination
    # instead of guessing which one the caller meant.
    if options.get("layer_b") is False and "strategy" in options:
        raise ValueError("option 'layer_b': false cannot be combined with 'strategy'")
    # A per-request strategy overrides the default; validate it up front so a bad
    # tactic/intensity is a 400 rather than a mid-clean failure.
    if "strategy" in options:
        from rewrite_text import parse_strategy

        parse_strategy(options["strategy"])
    return options


def _load_default_strategy(config_path: Path) -> str | None:
    """Read the default Layer B strategy from the config file.

    Returns None when the config file is absent (no Layer B on text). A file that
    is present but malformed (bad JSON, unknown tactic, bad intensity) is a
    startup error, since the config is explicit in-repo.
    """
    try:
        data = json.loads(config_path.read_text())
    except FileNotFoundError:
        return None
    except json.JSONDecodeError as e:
        raise SystemExit(f"invalid strategy config {config_path}: {e}") from e
    spec = data.get("default_strategy")
    if spec is None:
        return None
    from rewrite_text import parse_strategy

    parse_strategy(spec)  # raises ValueError on a bad strategy
    return spec


def _apply_layer_b(text: str, strategy: str, options: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Apply a Layer B rewrite strategy to *text*, rejecting if unavailable.

    Raises ValueError for an unconfigured/unavailable backend or model so the
    caller surfaces a 400 rather than a 500. Wraps runtime failures the same way.
    """
    from rewrite_text import LLM_TACTICS, apply_strategy, parse_strategy

    steps = parse_strategy(strategy)
    needs_llm = any(t in LLM_TACTICS for t, _ in steps)
    backend = os.environ.get("WATERMARKS_REWRITE_BACKEND", "print-prompt")
    if needs_llm:
        if backend not in ("openai-compatible", "ollama"):
            raise ValueError(
                "Layer B strategy needs an LLM rewrite backend (WATERMARKS_REWRITE_BACKEND)"
            )
        needs_key = backend == "openai-compatible"
        missing = not os.environ.get("WATERMARKS_REWRITE_MODEL") or not os.environ.get(
            "WATERMARKS_REWRITE_BASE_URL"
        )
        if needs_key:
            missing = missing or not os.environ.get("WATERMARKS_REWRITE_API_KEY")
        if missing:
            required = "WATERMARKS_REWRITE_MODEL/BASE_URL"
            if needs_key:
                required += "/API_KEY"
            raise ValueError(f"Layer B strategy needs the rewrite backend configured ({required})")
    if any(t == "mlm" for t, _ in steps):
        import importlib.util

        if importlib.util.find_spec("transformers") is None:
            raise ValueError("Layer B 'mlm' step requires transformers")
    base_url = os.environ.get("WATERMARKS_REWRITE_BASE_URL")
    if needs_llm and base_url:
        host = urlparse(base_url).hostname or ""
        allow_remote = os.environ.get("WATERMARKS_REWRITE_ALLOW_REMOTE", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        if host not in ("127.0.0.1", "localhost", "::1") and not allow_remote:
            raise ValueError(
                "Layer B strategy uses a remote rewrite endpoint; set "
                "WATERMARKS_REWRITE_ALLOW_REMOTE=1"
            )
    try:
        out, stats = apply_strategy(
            text,
            steps,
            backend=backend,
            model=os.environ.get("WATERMARKS_REWRITE_MODEL"),
            base_url=os.environ.get("WATERMARKS_REWRITE_BASE_URL"),
            api_key=os.environ.get("WATERMARKS_REWRITE_API_KEY"),
            temperature=float(os.environ.get("WATERMARKS_REWRITE_TEMPERATURE", "0.9")),
            reasoning_effort=(
                None
                if os.environ.get("WATERMARKS_REWRITE_REASONING_EFFORT") == "off"
                else os.environ.get("WATERMARKS_REWRITE_REASONING_EFFORT") or None
            ),
            style=options.get("style"),
            layer_a_after=bool(options.get("also_layer_a_text")),
        )
    except (RuntimeError, TimeoutError, urllib.error.URLError) as e:
        raise ValueError(f"Layer B rewrite failed: {e}") from e
    return out, stats


def _batch_items(
    body: dict[str, Any],
) -> list[tuple[str, bytes, dict[str, Any], str | None]]:
    """Decode a batch request's 'files' array into (name, data, options, error) tuples.

    A malformed individual entry (bad base64, unknown option) becomes an error
    string paired with that entry rather than raising, so one bad file never
    aborts the rest of the batch. Only 'files' itself being missing, empty, or
    over MAX_BATCH_FILES raises — that is a malformed request, not a per-file
    problem.
    """
    files = body.get("files")
    if not isinstance(files, list):
        raise ValueError("missing array field 'files'")
    if not files:
        raise ValueError("'files' must not be empty")
    if len(files) > MAX_BATCH_FILES:
        raise ValueError(f"'files' exceeds the {MAX_BATCH_FILES}-file batch limit")

    items: list[tuple[str, bytes, dict[str, Any], str | None]] = []
    for entry in files:
        if not isinstance(entry, dict):
            items.append(("", b"", {}, "each entry in 'files' must be an object"))
            continue
        try:
            data, name = _decode_input(entry)
        except ValueError as e:
            fallback_name = entry.get("name") if isinstance(entry.get("name"), str) else ""
            items.append((fallback_name, b"", {}, str(e)))
            continue
        try:
            options = _parse_clean_options(entry.get("options"))
        except ValueError as e:
            items.append((name, b"", {}, str(e)))
            continue
        items.append((name, data, options, None))
    return items


def _suspicious_report(report: dict[str, Any]) -> dict[str, Any]:
    """Break the collapsed suspicious boolean into explicit evidence classes.

    Informational Unicode findings remain visible in the report but do not
    independently make the overall verdict positive.
    """
    detectors = report.get("text_detectors") or []
    synthid_wm = synthid_is_watermarked(report.get("synthid"))
    detected_wm = (
        any(entry.get("available") and entry.get("is_watermarked") for entry in detectors)
        or synthid_wm
    )
    stylometry = report.get("stylometry") or {}
    styl_score = stylometry.get("score") or 0.0
    styl_present = stylometry.get("status") == "ok" and styl_score >= 0.65

    # Text reports use "hits"; container reports use "layer_a_hits".
    # Both carry per-hit confidence and count.
    layer_a_hits = report.get("hits") or report.get("layer_a_hits") or []

    actionable_total = 0
    informational_total = 0

    for hit in layer_a_hits:
        try:
            count = max(0, int(hit.get("count", 1) or 0))
        except (TypeError, ValueError):
            count = 1

        confidence = hit.get("confidence", "informational")

        if confidence in ("confirmed", "probable"):
            actionable_total += count
        elif confidence == "informational":
            informational_total += count

    classes = {
        "provenance": {
            "present": bool(report.get("has_c2pa") or report.get("has_ai_metadata")),
            "strength": "definitive",
            "description": _SUSPICIOUS_CLASS_DESCRIPTIONS["provenance"],
            "signals": {
                "has_c2pa": bool(report.get("has_c2pa")),
                "has_ai_metadata": bool(report.get("has_ai_metadata")),
            },
        },
        "layer_a_unicode": {
            "present": bool(report.get("suspicious_total")),
            "actionable": actionable_total > 0,
            "strength": "deterministic",
            "description": _SUSPICIOUS_CLASS_DESCRIPTIONS["layer_a_unicode"],
            "signals": {
                "suspicious_total": report.get("suspicious_total", 0),
                "actionable_total": actionable_total,
                "informational_total": informational_total,
            },
        },
        "watermark_detector": {
            "present": detected_wm,
            "strength": "scheme_specific",
            "description": _SUSPICIOUS_CLASS_DESCRIPTIONS["watermark_detector"],
            "signals": {
                "detected_any": detected_wm,
                "detectors": detectors,
                "synthid": report.get("synthid"),
            },
        },
        "stylometry": {
            "present": styl_present,
            "strength": "heuristic",
            "description": _SUSPICIOUS_CLASS_DESCRIPTIONS["stylometry"],
            "signals": {
                "score": stylometry.get("score"),
                "density_tier": stylometry.get("density_tier"),
            },
        },
    }

    verdict = (
        classes["provenance"]["present"]
        or classes["layer_a_unicode"]["actionable"]
        or classes["watermark_detector"]["present"]
        or classes["stylometry"]["present"]
    )

    return {
        "verdict": verdict,
        "description": (
            "Combined across heterogeneous evidence classes. A hint to inspect "
            "further, not a single provenance judgment: a file flagged here is "
            "not necessarily watermark-free or human-authored."
        ),
        "classes": classes,
    }


def _inspect_payload(data: bytes, name: str, run_detect: bool) -> dict[str, Any]:
    """Inspect a file and return findings plus a structured suspicious report."""
    kind = classify_bytes(data, Path(name).suffix)
    if kind == "unknown":
        return {
            "ok": True,
            "kind": "unknown",
            "report": {"note": "unrecognized format; use a filename with a known extension"},
            "suspicious": _suspicious_report({}),
        }
    with tempfile.TemporaryDirectory(prefix="wm-inspect-") as tmp:
        path = _tmp_path(Path(tmp), name or "input")
        path.write_bytes(data)
        if kind == "text":
            if looks_binary(data):
                raise ValueError(
                    "refusing to inspect bytes that look like a binary container as text"
                )
            raw_text = data.decode("utf-8", errors="surrogateescape")
            report = inspect_text(raw_text).to_dict()
            s_rep = score_text_stylometry(raw_text, path=name or "<text>")
            report["stylometry"] = s_rep.to_dict()
            if run_detect:
                report["text_detectors"] = run_all_text_detectors(raw_text)
        elif kind == "image":
            report = inspect_image(path, data=data).to_dict()
        elif kind == "av":
            report = inspect_av(path, data=data).to_dict()
        else:
            report = inspect_container(path, data=data).to_dict()
    synthid = report.get("synthid") or {}
    synthid_failed = isinstance(synthid, dict) and synthid.get("available") is False
    res: dict[str, Any] = {
        "ok": True,
        "kind": kind,
        "report": report,
        "suspicious": _suspicious_report(report),
    }
    if synthid_failed:
        res["synthid_probe_failed"] = True
    return res


def _detect_payload(data: bytes, name: str) -> dict[str, Any]:
    kind = classify_bytes(data, Path(name).suffix)
    with tempfile.TemporaryDirectory(prefix="wm-detect-") as tmp:
        path = _tmp_path(Path(tmp), name or "input")
        path.write_bytes(data)
        if kind == "text":
            if looks_binary(data):
                raise ValueError(
                    "refusing to detect bytes that look like a binary container as text"
                )
            raw_text = data.decode("utf-8", errors="surrogateescape")
            detections: list[dict[str, Any]] = run_all_text_detectors(raw_text)
            s_rep = score_text_stylometry(raw_text, path=name or "<text>")
            detections.append({"detector": "stylometry", "available": True, **s_rep.to_dict()})
            return {"ok": True, "kind": kind, "detections": detections}
        elif kind == "image":
            score = run_synthid_score(path, data=data)
            if score is None:
                score = {
                    "detector": "synthid",
                    "available": False,
                    "error": (
                        "no SynthID scorer configured (set "
                        "WATERMARKS_SYNTHID_SCORER_URL or REVERSE_SYNTHID_DIR)"
                    ),
                }
            else:
                score.setdefault("detector", "synthid")
            detections = [score]
            return {"ok": True, "kind": kind, "detections": detections}
        elif kind == "av":
            return {
                "ok": True,
                "kind": kind,
                "detections": [],
                "report": inspect_av(path, data=data).to_dict(),
            }
        else:
            detections = []
            report = inspect_container(path, data=data).to_dict()
            return {
                "ok": True,
                "kind": kind,
                "detections": detections,
                "report": report,
            }


def _clean_payload(data: bytes, name: str, options: dict[str, Any]) -> dict[str, Any]:
    kind = classify_bytes(data, Path(name).suffix)
    if kind == "unknown":
        raise ValueError(
            "unrecognized file format; use a filename with a known extension "
            "(e.g. notes.txt) or a supported image/container name"
        )

    with tempfile.TemporaryDirectory(prefix="wm-clean-") as tmp:
        tmpdir = Path(tmp)
        src = _tmp_path(tmpdir, name or "input")
        src.write_bytes(data)
        if kind == "text":
            if looks_binary(data):
                raise ValueError(
                    "refusing to clean bytes that look like a binary container as text"
                )
            text = data.decode("utf-8", errors="surrogateescape")
            detect_before = bool(options.get("detect_before"))
            detect_after = bool(options.get("detect_after"))
            detector_reports: dict[str, Any] = {}
            if detect_before:
                detector_reports["before"] = run_text_detectors(text)
            cleaned, stats = clean_text(
                text,
                nfkc=bool(options.get("nfkc")),
                aggressive_homoglyphs=bool(options.get("aggressive_homoglyphs")),
                normalize_spaces=bool(options.get("normalize_spaces", True)),
            )
            # Layer B is the default for text cleaning, but a caller can ask for
            # the deterministic half alone with options.layer_b: false (e.g. no
            # rewrite backend, or text that should not be sent to a model). When
            # enabled, always apply the default (or per-request) strategy and
            # reject (400) when no strategy is available or a step's backend
            # cannot run.
            layer_b_enabled = options.get("layer_b", True)
            if layer_b_enabled:
                strategy = options.get("strategy") or _DEFAULT_STRATEGY
                if not strategy:
                    raise ValueError(
                        "Layer B rewrite is required for text cleaning; configure a "
                        "default strategy (config/clean_strategy.json) or pass "
                        "options.strategy (or disable it with options.layer_b: false)"
                    )
                cleaned, layer_b = _apply_layer_b(cleaned, strategy, options)
            else:
                layer_b = None
            if detect_after:
                detector_reports["after"] = run_text_detectors(cleaned)
            cleaned_bytes = cleaned.encode("utf-8", errors="surrogateescape")
            report: dict[str, Any] = {"kind": "text", "stats": stats, "length": len(cleaned)}
            report["layer_b"] = layer_b
            if not layer_b_enabled:
                if detect_before and detect_after:
                    stages = (
                        "the before reading measures the original input and the "
                        "after reading measures the Layer A output"
                    )
                elif detect_before:
                    stages = "the before reading measures the original input"
                else:
                    stages = "the after reading measures the Layer A output"
                detected = detect_before or detect_after
                if detected:
                    report["note"] = (
                        "Layer A only: options.layer_b was false, so the text was "
                        f"not rewritten by Layer B; {stages}."
                    )
                else:
                    report["note"] = (
                        "Layer A only: options.layer_b was false, so statistical "
                        "watermarks were neither measured nor rewritten."
                    )
            if detector_reports:
                report["text_detectors"] = detector_reports
        elif kind == "image":
            ext = Path(name).suffix
            if not ext:
                from image_meta import detect_format

                fmt_name = detect_format(data)
                ext = f".{fmt_name}" if fmt_name != "unknown" else ".png"
            dest = _tmp_path(tmpdir, f"out{ext}")
            strip_all = not bool(options.get("keep_non_ai_metadata"))
            if "strip_all_metadata" in options:
                strip_all = bool(options["strip_all_metadata"])
            remove_pixel = options.get("remove_pixel")
            if remove_pixel not in (None, "ctrlregen", "diffusion"):
                raise ValueError("remove_pixel must be one of: ctrlregen, diffusion")
            result = clean_image(
                src,
                dest,
                strip_all_metadata=strip_all,
                remove_pixel=remove_pixel,
            )
            if bool(options.get("detect_before")) and result.get("synthid_before") is None:
                result["synthid_before"] = run_synthid_score(src)
            if bool(options.get("detect_after")) and result.get("synthid_after") is None:
                result["synthid_after"] = run_synthid_score(dest)
            cleaned_bytes = dest.read_bytes()
            report = {"kind": "image", **result}
        elif kind == "av":
            dest = _tmp_path(tmpdir, f"out{Path(name).suffix or '.bin'}")
            strip_all = not bool(options.get("keep_non_ai_metadata"))
            if "strip_all_metadata" in options:
                strip_all = bool(options["strip_all_metadata"])
            remove_pixel = options.get("remove_pixel")
            if remove_pixel not in (None, "ctrlregen", "diffusion"):
                raise ValueError("remove_pixel must be one of: ctrlregen, diffusion")
            result = clean_av(src, dest, strip_all_metadata=strip_all)
            # Only run the audio chain on audio-only media. WAV/MP3/FLAC/AAC are
            # definitive audio containers (no video stream possible); the
            # MP4-family/OGG audio names (.m4a/.aac/.ogg/.opus) could be a
            # mislabeled video, so only treat those as audio when a stream probe
            # confirms there is no video track (an inconclusive probe is not
            # "no video", to avoid dropping a video track via the -vn re-encode).
            fmt = result.get("format", "")
            definitely_audio = is_audio_format(fmt) and fmt != "ogg"
            is_audio = definitely_audio or (
                (fmt == "ogg" or is_audio_name(name)) and media_has_video(src) is False
            )
            if is_audio and options.get("remove_audio_watermark"):
                # The container-clean dest above is "out" + the input suffix, so an
                # .m4a input made both paths "out.m4a". ffmpeg refuses to edit a file
                # in place, which silently skipped the chain while /clean still 200'd,
                # so keep the re-encode dest literally distinct (an input suffix can
                # never be "-audio.m4a").
                audio_dest = _tmp_path(tmpdir, "out-audio.m4a")
                audio_res = audio_purify(dest, audio_dest)
                result["audio_mark_removal"] = audio_res
                if audio_res.get("available"):
                    dest = audio_dest
                    result["actions"].append(
                        f"destructive audio watermark chain (tempo {audio_res.get('tempo')}x, "
                        f"{audio_res.get('pitch_semitones'):+.1f} semitones, "
                        f"{audio_res.get('codec')})"
                    )
                    # The chain re-encodes to M4A, so the metadata-clean report
                    # fields are stale; recompute them from the final file and
                    # reflect the new container, not the source format.
                    after = inspect_av(dest)
                    result["format"] = after.format
                    result["bytes_out"] = dest.stat().st_size
                    result["changed"] = True
                    result["still_has_c2pa"] = after.has_c2pa
                    result["still_has_ai_metadata"] = after.has_ai_metadata
                    result["post_findings"] = after.findings
                else:
                    result["actions"].append(
                        "destructive audio watermark chain skipped: "
                        f"{audio_res.get('error', 'unknown error')}"
                    )
            elif remove_pixel:
                pix = video_purify(dest, dest, remove_pixel=remove_pixel)
                result["pixel_removal"] = pix
                engine = "CtrlRegen" if remove_pixel == "ctrlregen" else "DiffusionPurification"
                if pix.get("available"):
                    result["actions"].append(
                        f"{engine} per-frame video purification "
                        f"({pix.get('frames_purified')}/{pix.get('frames_total')} frames)"
                    )
                    # The remux re-encodes the video, so the metadata-clean
                    # report fields are stale; recompute them from the final file.
                    after = inspect_av(dest)
                    result["bytes_out"] = dest.stat().st_size
                    result["changed"] = True
                    result["still_has_c2pa"] = after.has_c2pa
                    result["still_has_ai_metadata"] = after.has_ai_metadata
                    result["post_findings"] = after.findings
                else:
                    result["actions"].append(
                        f"per-frame video purification skipped: {pix.get('error', 'unknown error')}"
                    )
            cleaned_bytes = dest.read_bytes()
            report = {"kind": "av", **result}
        else:
            ext = Path(name).suffix
            container_fmt = None
            if not ext:
                from container_meta import detect_container_format

                container_fmt = detect_container_format(Path("input"), data)
                ext_map = {
                    "svg": ".svg",
                    "pdf": ".pdf",
                    "docx": ".docx",
                    "xlsx": ".xlsx",
                    "pptx": ".pptx",
                    "odt": ".odt",
                    "epub": ".epub",
                    "html": ".html",
                    "markdown": ".md",
                }
                ext = ext_map.get(container_fmt, "")
            dest = _tmp_path(tmpdir, f"out{ext}")
            result = clean_container(
                src,
                dest,
                fmt=container_fmt,
                also_layer_a_text=bool(options.get("also_layer_a_text", True)),
                deep_images=str(options.get("deep_images", "auto")),
                clean_attachments=str(options.get("clean_attachments", DEFAULT_CLEAN_ATTACHMENTS)),
                normalize_spaces=bool(options.get("normalize_spaces", True)),
                strip_all_metadata=bool(options.get("strip_all_metadata", False)),
            )
            cleaned_bytes = dest.read_bytes()
            report = {"kind": "container", **result}
        report.pop("input", None)
        report.pop("output", None)

    return {
        "ok": True,
        "kind": kind,
        "cleaned": base64.b64encode(cleaned_bytes).decode("ascii"),
        "report": report,
    }


class Handler(BaseHTTPRequestHandler):
    server_version = f"watermarks-remover/{VERSION}"

    def log_message(self, fmt: str, *args: object) -> None:
        # Local time with UTC offset, e.g. "2026-08-27 14:03:11 +0300" — readable
        # without conversion, and unambiguous across timezones/DST.
        stamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
        eprint(f"[{stamp}] {self.address_string()} - {fmt % args}")

    def _authorized(self) -> bool:
        if not API_KEY:
            return True
        header = self.headers.get("Authorization", "")
        return header == f"Bearer {API_KEY}"

    def _read_json(self) -> dict[str, Any] | None:
        raw = self.headers.get("Content-Length")
        if raw is None or not raw.isdigit():
            return None
        length = int(raw)
        if length > MAX_BODY_BYTES:
            return None
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, OSError):
            return None
        if not isinstance(body, dict):
            return None
        return body

    def _respond(self, status: int, payload: dict[str, Any]) -> None:
        data = _json_ok(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if not self._authorized():
            self._respond(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "unauthorized"})
            return
        if path == "/health":
            self._respond(HTTPStatus.OK, {"ok": True, "version": VERSION})
        elif path == "/capabilities":
            self._respond(HTTPStatus.OK, {"ok": True, **capabilities()})
        elif path == "/openapi.json":
            self._respond(HTTPStatus.OK, openapi_spec())
        else:
            self._respond(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if not self._authorized():
            self._respond(HTTPStatus.UNAUTHORIZED, {"ok": False, "error": "unauthorized"})
            return
        if path not in (
            "/inspect",
            "/clean",
            "/detect",
            "/watermark",
            "/inspect/batch",
            "/detect/batch",
            "/clean/batch",
            "/watermark/batch",
        ):
            self._respond(HTTPStatus.NOT_FOUND, {"ok": False, "error": "not found"})
            return
        body = self._read_json()
        if body is None:
            raw_len = self.headers.get("Content-Length")
            oversized = raw_len is not None and raw_len.isdigit() and int(raw_len) > MAX_BODY_BYTES
            self._respond(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE if oversized else HTTPStatus.BAD_REQUEST,
                {"ok": False, "error": "invalid request body"},
            )
            return
        try:
            if path == "/inspect/batch":
                self._handle_inspect_batch(body)
            elif path == "/detect/batch":
                self._handle_detect_batch(body)
            elif path == "/clean/batch":
                self._handle_clean_batch(body)
            elif path == "/watermark/batch":
                self._handle_watermark_batch(body)
            elif path == "/watermark":
                self._handle_watermark(body)
            else:
                data, name = _decode_input(body)
                if path == "/inspect":
                    self._handle_inspect(data, name, body)
                elif path == "/detect":
                    self._handle_detect(data, name)
                else:
                    self._handle_clean(data, name, body)
        except ValueError as e:
            self._respond(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(e)})
        except Exception as e:
            self.log_error("error handling %s: %r", path, e)
            self._respond(
                HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": "internal error"}
            )

    def _handle_inspect(self, data: bytes, name: str, body: dict[str, Any]) -> None:
        run_detect = body.get("detect") is True
        self._respond(HTTPStatus.OK, _inspect_payload(data, name, run_detect))

    def _handle_inspect_batch(self, body: dict[str, Any]) -> None:
        items = _batch_items(body)
        run_detect = body.get("detect") is True
        results = []
        for name, data, _options, error in items:
            if error is not None:
                results.append({"name": name, "ok": False, "error": error})
                continue
            try:
                payload = _inspect_payload(data, name, run_detect)
            except ValueError as e:
                results.append({"name": name, "ok": False, "error": str(e)})
                continue
            except Exception as e:
                self.log_error("inspect batch entry error for %r: %r", name, e)
                results.append({"name": name, "ok": False, "error": "internal error"})
                continue
            results.append({"name": name, **payload})
        self._respond(HTTPStatus.OK, {"ok": True, "results": results})

    def _handle_detect(self, data: bytes, name: str) -> None:
        self._respond(HTTPStatus.OK, _detect_payload(data, name))

    def _handle_detect_batch(self, body: dict[str, Any]) -> None:
        items = _batch_items(body)
        results = []
        for name, data, _options, error in items:
            if error is not None:
                results.append({"name": name, "ok": False, "error": error})
                continue
            try:
                payload = _detect_payload(data, name)
            except ValueError as e:
                results.append({"name": name, "ok": False, "error": str(e)})
                continue
            except Exception as e:
                self.log_error("detect batch entry error for %r: %r", name, e)
                results.append({"name": name, "ok": False, "error": "internal error"})
                continue
            results.append({"name": name, **payload})
        self._respond(HTTPStatus.OK, {"ok": True, "results": results})

    def _handle_clean(self, data: bytes, name: str, body: dict[str, Any]) -> None:
        options = _parse_clean_options(body.get("options"))
        self._respond(HTTPStatus.OK, _clean_payload(data, name, options))

    def _handle_clean_batch(self, body: dict[str, Any]) -> None:
        items = _batch_items(body)
        results = []
        for name, data, options, error in items:
            if error is not None:
                results.append({"name": name, "ok": False, "error": error})
                continue
            try:
                payload = _clean_payload(data, name, options)
            except ValueError as e:
                results.append({"name": name, "ok": False, "error": str(e)})
                continue
            except Exception as e:
                self.log_error("clean batch entry error for %r: %r", name, e)
                results.append({"name": name, "ok": False, "error": "internal error"})
                continue
            results.append({"name": name, **payload})
        self._respond(HTTPStatus.OK, {"ok": True, "results": results})

    def _extract_text_input(self, body: dict[str, Any]) -> tuple[str, str]:
        """Extract raw text and optional name from a watermark request body."""
        name = body.get("name") if isinstance(body.get("name"), str) else ""
        if "text" in body:
            raw_text = body["text"]
            if not isinstance(raw_text, str) or not raw_text.strip():
                raise ValueError("'text' must be a non-empty string")
            return raw_text, name
        if "file" in body:
            data, decoded_name = _decode_input(body)
            if looks_binary(data):
                raise ValueError("refusing to treat binary content as text for watermarking")
            return data.decode("utf-8", errors="surrogateescape"), name or decoded_name
        raise ValueError("request must include 'text' or base64 'file'")

    def _handle_watermark(self, body: dict[str, Any]) -> None:
        text, _name = self._extract_text_input(body)
        keys = body.get("keys")
        options = parse_watermark_options(body.get("options"))
        timeout = resolve_timeout(None)
        res = generate_watermark_text(text, keys=keys, options=options, timeout=timeout)
        if res.get("ok"):
            self._respond(HTTPStatus.OK, res)
        else:
            self._respond(_watermark_error_status(res), res)

    def _handle_watermark_batch(self, body: dict[str, Any]) -> None:
        files = body.get("files")
        if not isinstance(files, list):
            raise ValueError("missing array field 'files'")
        if not files:
            raise ValueError("'files' must not be empty")
        if len(files) > MAX_BATCH_FILES:
            raise ValueError(f"'files' exceeds the {MAX_BATCH_FILES}-file batch limit")

        backend_configured = bool(
            os.environ.get("WATERMARKS_SYNTHID_TEXT_URL", "").strip()
            or os.environ.get("MARKLLM_DIR", "").strip()
        )
        if not backend_configured:
            self._respond(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {
                    "ok": False,
                    "error": (
                        "no text watermark generator configured (set WATERMARKS_SYNTHID_TEXT_URL "
                        "for the sidecar or MARKLLM_DIR for local execution)"
                    ),
                },
            )
            return

        batch_budget = resolve_timeout(None)
        deadline = time.monotonic() + batch_budget

        results = []
        timed_out = False
        for entry in files:
            if not isinstance(entry, dict):
                results.append(
                    {"name": "", "ok": False, "error": "each entry in 'files' must be an object"}
                )
                continue
            name = entry.get("name") if isinstance(entry.get("name"), str) else ""

            remaining = deadline - time.monotonic()
            if remaining <= 0 or timed_out:
                timed_out = True
                results.append({"name": name, "ok": False, "error": "batch deadline exceeded"})
                continue

            try:
                text, extracted_name = self._extract_text_input(entry)
                entry_name = name or extracted_name
                keys = entry.get("keys")
                options = parse_watermark_options(entry.get("options"))
                res = generate_watermark_text(text, keys=keys, options=options, timeout=remaining)
                if res.get("ok"):
                    results.append({"name": entry_name, **res})
                else:
                    err = res.get("error", "watermark generation failed")
                    if res.get("error_code") == "timeout":
                        timed_out = True
                    results.append({"name": entry_name, "ok": False, "error": err})
            except ValueError as e:
                results.append({"name": name, "ok": False, "error": str(e)})
            except Exception as e:
                self.log_error("watermark batch entry error for %r: %r", name, e)
                results.append({"name": name, "ok": False, "error": "internal error"})

        self._respond(HTTPStatus.OK, {"ok": True, "results": results})


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default=os.environ.get("WATERMARKS_SERVER_HOST", "127.0.0.1"))
    p.add_argument(
        "--port", type=int, default=int(os.environ.get("WATERMARKS_SERVER_PORT", "8765"))
    )
    # NOTE: no --api-key flag on purpose — keys on argv are visible in `ps`
    # and shell history. Set WATERMARKS_SERVER_API_KEY instead.
    p.add_argument(
        "--strategy-config",
        default=os.environ.get("WATERMARKS_CLEAN_STRATEGY_FILE", "config/clean_strategy.json"),
        help="Path to the Layer B strategy config JSON (default: "
        "config/clean_strategy.json; WATERMARKS_CLEAN_STRATEGY_FILE). A strategy "
        "step is 'tactic@intensity' (e.g. 'paraphrase@0.8,mlm@0.2').",
    )
    p.add_argument("-V", "--version", action="store_true", help="print version and exit")
    for arg in sys.argv[1:]:
        opt = arg.split("=", 1)[0]
        if len(opt) >= 3 and "--api-key".startswith(opt):
            print(
                "error: --api-key has been removed to avoid exposing bearer keys; "
                "set WATERMARKS_SERVER_API_KEY instead",
                file=sys.stderr,
            )
            return 2
    args = p.parse_args()

    if args.version:
        print(VERSION)
        return 0

    global _DEFAULT_STRATEGY  # noqa: PLW0603 — loaded once at startup
    _DEFAULT_STRATEGY = _load_default_strategy(Path(args.strategy_config))

    if args.host not in ("127.0.0.1", "localhost", "::1"):
        eprint(f"warning: binding {args.host} — intended for a trusted network only")
    if API_KEY:
        eprint("API key required for requests")
    else:
        eprint("warning: no API key set — only bind to loopback or a trusted network")

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    eprint(f"watermarks-remover service {VERSION} on http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        eprint("shutting down")
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
