#!/usr/bin/env python3
"""Lightweight non-ML pixel perturbation (grain, dithering, clean re-encoding).

Adapted from imgpipe's perturbation stage to disrupt low-level compression and
pixel-level statistical signatures without requiring PyTorch or diffusion
models. Requires optional ``Pillow`` and ``numpy`` packages.
"""

from __future__ import annotations

import importlib.util
import io
from pathlib import Path
from typing import Any

from common import safe_write_bytes

NOISE_MODES = ("luminance_grain", "gaussian", "none")
DITHER_MODES = ("bayer", "floyd_steinberg", "none")
REENCODE_FORMATS = ("png", "jpeg", "webp")
MAX_REENCODE_PASSES = 10

_BAYER_4X4_LIST = [
    [0, 8, 2, 10],
    [12, 4, 14, 6],
    [3, 11, 1, 9],
    [15, 7, 13, 5],
]


def is_available() -> bool:
    """Return True when optional Pillow and numpy dependencies are importable."""
    return (
        importlib.util.find_spec("PIL") is not None
        and importlib.util.find_spec("numpy") is not None
    )


def validate_params(
    *,
    noise_mode: str,
    noise_sigma: float,
    chroma_noise_ratio: float,
    dither_mode: str,
    dither_strength: float,
    reencode_format: str | None,
    reencode_quality: int,
    reencode_passes: int,
) -> None:
    """Validate perturbation parameters, raising ValueError on invalid values."""
    if noise_mode not in NOISE_MODES:
        raise ValueError(f"noise_mode must be one of {NOISE_MODES}, got {noise_mode!r}")
    if not 0.0 <= noise_sigma <= 25.0:
        raise ValueError(f"noise_sigma must be in [0, 25], got {noise_sigma}")
    if not 0.0 <= chroma_noise_ratio <= 1.0:
        raise ValueError(f"chroma_noise_ratio must be in [0, 1], got {chroma_noise_ratio}")
    if dither_mode not in DITHER_MODES:
        raise ValueError(f"dither_mode must be one of {DITHER_MODES}, got {dither_mode!r}")
    if not 0.0 <= dither_strength <= 0.25:
        raise ValueError(f"dither_strength must be in [0, 0.25], got {dither_strength}")
    if reencode_format is not None and reencode_format.lower() not in REENCODE_FORMATS:
        raise ValueError(
            f"reencode_format must be one of {REENCODE_FORMATS}, got {reencode_format!r}"
        )
    if not 1 <= reencode_quality <= 100:
        raise ValueError(f"reencode_quality must be in [1, 100], got {reencode_quality}")
    if not 1 <= reencode_passes <= MAX_REENCODE_PASSES:
        raise ValueError(
            f"reencode_passes must be in [1, {MAX_REENCODE_PASSES}], got {reencode_passes}"
        )


def validate_input_image(src: Path | bytes) -> None:
    """Validate that ``src`` is a decodable, non-animated image when Pillow/numpy are available."""
    if not is_available():
        return

    from PIL import Image

    source: Path | io.BytesIO = io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src
    try:
        with Image.open(source) as img:
            img.load()
            if getattr(img, "is_animated", False) or getattr(img, "n_frames", 1) > 1:
                raise ValueError("animated images are not supported by pixel perturbation")
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError(f"failed to decode image for pixel perturbation: {exc}") from exc


def _rgb_to_ycrcb(rgb: Any, np: Any) -> Any:
    """Convert float32 RGB [0, 255] to ITU-R BT.601 YCrCb."""
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cr = (r - y) * 0.713 + 128.0
    cb = (b - y) * 0.564 + 128.0
    return np.stack([y, cr, cb], axis=-1).astype(np.float32)


def _ycrcb_to_rgb(ycrcb: Any, np: Any) -> Any:
    """Convert float32 ITU-R BT.601 YCrCb back to RGB [0, 255]."""
    y = ycrcb[:, :, 0]
    cr = ycrcb[:, :, 1] - 128.0
    cb = ycrcb[:, :, 2] - 128.0
    r = y + 1.403 * cr
    g = y - 0.714 * cr - 0.344 * cb
    b = y + 1.773 * cb
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 255.0).astype(np.float32)


def _add_noise(
    rgb: Any,
    *,
    noise_mode: str,
    noise_sigma: float,
    chroma_noise_ratio: float,
    rng: Any,
    np: Any,
) -> Any:
    """Apply subtle Gaussian or midtone-weighted luminance grain in float32 space."""
    if noise_mode == "none" or noise_sigma <= 0.0:
        return rgb

    arr = rgb.astype(np.float32)
    if noise_mode == "gaussian":
        noise = rng.normal(0.0, noise_sigma, size=arr.shape).astype(np.float32)
        return np.clip(arr + noise, 0.0, 255.0)

    ycrcb = _rgb_to_ycrcb(arr, np)
    y_norm = np.clip(ycrcb[:, :, 0] / 255.0, 0.0, 1.0)
    # Midtone-weighted envelope: peaks at 1.0 in midtones, tapers at shadows/highlights.
    envelope = 0.25 + 0.75 * (4.0 * y_norm * (1.0 - y_norm))
    luma_noise = rng.normal(0.0, noise_sigma, size=y_norm.shape).astype(np.float32)
    ycrcb[:, :, 0] = np.clip(ycrcb[:, :, 0] + luma_noise * envelope, 0.0, 255.0)

    if chroma_noise_ratio > 0.0:
        chroma_sigma = noise_sigma * chroma_noise_ratio
        chroma_noise = rng.normal(
            0.0, chroma_sigma, size=(y_norm.shape[0], y_norm.shape[1], 2)
        ).astype(np.float32)
        ycrcb[:, :, 1:] = np.clip(ycrcb[:, :, 1:] + chroma_noise, 0.0, 255.0)

    return _ycrcb_to_rgb(ycrcb, np)


def _apply_dither(arr: Any, *, dither_mode: str, dither_strength: float, np: Any) -> Any:
    """Apply low-intensity ordered (4x4 Bayer) or Floyd-Steinberg dithering."""
    if dither_mode == "none" or dither_strength <= 0.0:
        return arr

    h, w, _ = arr.shape
    amplitude = dither_strength * 255.0

    if dither_mode == "bayer":
        bayer = np.array(_BAYER_4X4_LIST, dtype=np.float32) / 16.0 - 0.5
        tiled = np.tile(bayer, (h // 4 + 1, w // 4 + 1))[:h, :w]
        return np.clip(arr + tiled[:, :, None] * amplitude, 0.0, 255.0)

    # Floyd-Steinberg error-diffusion dithering blended back at dither_strength.
    step = max(2.0, round(amplitude))
    work = arr.copy()
    for y in range(h):
        for x in range(w):
            old_val = work[y, x]
            new_val = np.round(old_val / step) * step
            err = old_val - new_val
            work[y, x] = new_val
            if x + 1 < w:
                work[y, x + 1] += err * (7.0 / 16.0)
            if y + 1 < h:
                if x > 0:
                    work[y + 1, x - 1] += err * (3.0 / 16.0)
                work[y + 1, x] += err * (5.0 / 16.0)
                if x + 1 < w:
                    work[y + 1, x + 1] += err * (1.0 / 16.0)
    blended = arr * (1.0 - dither_strength) + work * dither_strength
    return np.clip(blended, 0.0, 255.0)


def _reencode_in_memory(
    image: Any,
    *,
    fmt: str,
    quality: int,
    passes: int,
    webp_lossless: bool,
    Image: Any,
    PngImagePlugin: Any,
    np: Any,
) -> Any:
    """Re-encode the image through an in-memory codec buffer with metadata stripped."""
    current = image
    for _ in range(passes):
        buf = io.BytesIO()
        if fmt == "jpeg":
            current.convert("RGB").save(
                buf,
                format="JPEG",
                quality=quality,
                optimize=True,
                exif=b"",
                icc_profile=None,
            )
        elif fmt == "webp":
            current.save(
                buf,
                format="WEBP",
                quality=quality,
                lossless=webp_lossless,
                exif=b"",
                icc_profile=None,
            )
        else:
            current.save(
                buf,
                format="PNG",
                pnginfo=PngImagePlugin.PngInfo(),
                optimize=True,
                icc_profile=None,
            )

        buf.seek(0)
        with Image.open(buf) as decoded:
            decoded.load()
            target_mode = "RGB" if fmt == "jpeg" else image.mode
            arr = np.array(decoded.convert(target_mode), dtype=np.uint8, copy=True)
            current = Image.fromarray(arr, mode=target_mode)
    return current


def _infer_reencode_format(path: Path, pil_format: str | None) -> str:
    ext = path.suffix.lower().lstrip(".")
    if ext in ("jpg", "jpeg"):
        return "jpeg"
    if ext in ("png", "webp"):
        return ext
    if pil_format and pil_format.lower() in REENCODE_FORMATS:
        return pil_format.lower()
    return "png"


def run_perturb_clean(
    src: Path,
    dest: Path,
    *,
    noise_mode: str = "luminance_grain",
    noise_sigma: float = 1.8,
    chroma_noise_ratio: float = 0.35,
    dither_mode: str = "bayer",
    dither_strength: float = 0.015,
    reencode_format: str | None = None,
    reencode_quality: int = 92,
    reencode_passes: int = 1,
    webp_lossless: bool = False,
    seed: int | None = None,
) -> dict[str, Any]:
    """Apply grain, dithering, and clean codec re-encoding to ``src`` and write ``dest``."""
    validate_params(
        noise_mode=noise_mode,
        noise_sigma=noise_sigma,
        chroma_noise_ratio=chroma_noise_ratio,
        dither_mode=dither_mode,
        dither_strength=dither_strength,
        reencode_format=reencode_format,
        reencode_quality=reencode_quality,
        reencode_passes=reencode_passes,
    )

    if not is_available():
        return {
            "available": False,
            "error": (
                "Pillow and numpy are required for perturb pixel removal (pip install pillow numpy)"
            ),
        }

    import numpy as np
    from PIL import Image, ImageOps, PngImagePlugin

    try:
        with Image.open(src) as img:
            img.load()
            if getattr(img, "is_animated", False) or getattr(img, "n_frames", 1) > 1:
                raise ValueError("animated images are not supported by pixel perturbation")
            oriented = ImageOps.exif_transpose(img)
            has_alpha = oriented.mode in ("RGBA", "LA", "PA") or (
                oriented.mode in ("P", "RGB", "L") and "transparency" in oriented.info
            )
            fmt = (reencode_format or _infer_reencode_format(dest, img.format)).lower()
            if has_alpha and fmt != "jpeg":
                rgba = oriented.convert("RGBA")
                alpha = rgba.getchannel("A")
                rgb_img = rgba.convert("RGB")
            else:
                alpha = None
                rgb_img = oriented.convert("RGB")
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError(f"failed to decode image for pixel perturbation: {exc}") from exc

    rng = np.random.default_rng(seed)
    rgb_arr = np.array(rgb_img, dtype=np.float32)
    noisy = _add_noise(
        rgb_arr,
        noise_mode=noise_mode,
        noise_sigma=noise_sigma,
        chroma_noise_ratio=chroma_noise_ratio,
        rng=rng,
        np=np,
    )
    dithered = _apply_dither(
        noisy,
        dither_mode=dither_mode,
        dither_strength=dither_strength,
        np=np,
    )
    out_rgb = Image.fromarray(np.clip(np.round(dithered), 0, 255).astype(np.uint8), mode="RGB")

    if alpha is not None:
        out_img = out_rgb.convert("RGBA")
        out_img.putalpha(alpha)
    else:
        out_img = out_rgb

    reencoded = _reencode_in_memory(
        out_img,
        fmt=fmt,
        quality=reencode_quality,
        passes=reencode_passes,
        webp_lossless=webp_lossless,
        Image=Image,
        PngImagePlugin=PngImagePlugin,
        np=np,
    )

    dest.parent.mkdir(parents=True, exist_ok=True)
    save_kwargs: dict[str, Any] = {}
    if fmt == "jpeg":
        save_kwargs = {"format": "JPEG", "quality": reencode_quality, "optimize": True, "exif": b""}
    elif fmt == "webp":
        save_kwargs = {
            "format": "WEBP",
            "quality": reencode_quality,
            "lossless": webp_lossless,
            "exif": b"",
        }
    else:
        save_kwargs = {"format": "PNG", "pnginfo": PngImagePlugin.PngInfo(), "optimize": True}

    buffer = io.BytesIO()
    reencoded.save(buffer, **save_kwargs)
    safe_write_bytes(dest, buffer.getvalue())

    return {
        "available": True,
        "device": "cpu",
        "noise_mode": noise_mode,
        "noise_sigma": noise_sigma,
        "dither_mode": dither_mode,
        "dither_strength": dither_strength,
        "reencode_format": fmt,
        "reencode_quality": reencode_quality,
        "reencode_passes": reencode_passes,
        "seed": seed,
    }
