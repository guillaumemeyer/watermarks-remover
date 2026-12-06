"""Tests for lightweight non-ML pixel perturbation (--remove-pixel perturb)."""

from __future__ import annotations

import json
import struct
import sys
import zlib
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "service" / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import clean_image as clean_image_cli
import pixel_perturb
import server
from image_meta import clean_image


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def _minimal_png_with_text(keyword: str, text: str) -> bytes:
    ihdr = struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)
    raw = b"\x00" + b"\x80\x80\x80" * 2 + b"\x00" + b"\x80\x80\x80" * 2
    idat = zlib.compress(raw)
    tEXt = keyword.encode("latin-1") + b"\x00" + text.encode("latin-1")
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"tEXt", tEXt)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def test_validate_params_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="noise_mode"):
        pixel_perturb.validate_params(
            noise_mode="invalid",
            noise_sigma=1.8,
            chroma_noise_ratio=0.35,
            dither_mode="bayer",
            dither_strength=0.015,
            reencode_format="png",
            reencode_quality=92,
            reencode_passes=1,
        )
    with pytest.raises(ValueError, match="noise_sigma"):
        pixel_perturb.validate_params(
            noise_mode="gaussian",
            noise_sigma=30.0,
            chroma_noise_ratio=0.35,
            dither_mode="none",
            dither_strength=0.0,
            reencode_format=None,
            reencode_quality=92,
            reencode_passes=1,
        )
    with pytest.raises(ValueError, match="dither_mode"):
        pixel_perturb.validate_params(
            noise_mode="none",
            noise_sigma=0.0,
            chroma_noise_ratio=0.0,
            dither_mode="bad",
            dither_strength=0.01,
            reencode_format=None,
            reencode_quality=92,
            reencode_passes=1,
        )
    with pytest.raises(ValueError, match="reencode_passes"):
        pixel_perturb.validate_params(
            noise_mode="none",
            noise_sigma=0.0,
            chroma_noise_ratio=0.0,
            dither_mode="none",
            dither_strength=0.0,
            reencode_format="png",
            reencode_quality=92,
            reencode_passes=0,
        )
    with pytest.raises(ValueError, match="reencode_passes"):
        pixel_perturb.validate_params(
            noise_mode="none",
            noise_sigma=0.0,
            chroma_noise_ratio=0.0,
            dither_mode="none",
            dither_strength=0.0,
            reencode_format="png",
            reencode_quality=92,
            reencode_passes=pixel_perturb.MAX_REENCODE_PASSES + 1,
        )
    # Upper bound itself is accepted.
    pixel_perturb.validate_params(
        noise_mode="none",
        noise_sigma=0.0,
        chroma_noise_ratio=0.0,
        dither_mode="none",
        dither_strength=0.0,
        reencode_format="png",
        reencode_quality=92,
        reencode_passes=pixel_perturb.MAX_REENCODE_PASSES,
    )


def test_run_perturb_clean_unavailable_gracefully(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = tmp_path / "in.png"
    src.write_bytes(_minimal_png_with_text("parameters", "prompt: test"))
    dest = tmp_path / "out.png"

    monkeypatch.setattr(pixel_perturb, "is_available", lambda: False)
    res = pixel_perturb.run_perturb_clean(src, dest)
    assert res["available"] is False
    assert "Pillow and numpy" in res["error"]

    clean_res = clean_image(src, dest, remove_pixel="perturb")
    assert clean_res["pixel_removal"]["available"] is False
    assert any("Pixel perturbation skipped" in a for a in clean_res["actions"])


def test_server_rejects_bool_for_numeric_perturb_option() -> None:
    with pytest.raises(ValueError, match="must be a number"):
        server._parse_clean_options({"perturb_noise_sigma": True})
    with pytest.raises(ValueError, match="must be a integer"):
        server._parse_clean_options({"perturb_seed": False})


def test_server_capabilities_and_openapi_include_perturb() -> None:
    caps = server.capabilities()
    assert "perturb" in caps["pixel_backends"]
    assert isinstance(caps["pixel_backends"]["perturb"], bool)
    spec = server.openapi_spec()
    caps_props = spec["paths"]["/capabilities"]["get"]["responses"]["200"]["content"][
        "application/json"
    ]["schema"]["properties"]
    assert "perturb" in caps_props["pixel_backends"]["properties"]


def test_run_perturb_clean_luminance_and_bayer_deterministic(tmp_path: Path) -> None:
    PIL = pytest.importorskip("PIL")
    np = pytest.importorskip("numpy")
    from PIL import Image

    src = tmp_path / "gradient.png"
    arr = np.zeros((32, 32, 3), dtype=np.uint8)
    arr[:, :, 0] = np.linspace(40, 220, 32, dtype=np.uint8)[None, :]
    arr[:, :, 1] = np.linspace(60, 180, 32, dtype=np.uint8)[:, None]
    arr[:, :, 2] = 128
    Image.fromarray(arr, mode="RGB").save(src)

    out1 = tmp_path / "out1.png"
    out2 = tmp_path / "out2.png"
    res1 = pixel_perturb.run_perturb_clean(
        src,
        out1,
        noise_mode="luminance_grain",
        noise_sigma=2.0,
        dither_mode="bayer",
        dither_strength=0.02,
        seed=42,
    )
    res2 = pixel_perturb.run_perturb_clean(
        src,
        out2,
        noise_mode="luminance_grain",
        noise_sigma=2.0,
        dither_mode="bayer",
        dither_strength=0.02,
        seed=42,
    )

    assert res1["available"] is True
    assert res2["available"] is True
    assert res1["device"] == "cpu"
    assert res1["reencode_format"] == "png"
    assert out1.read_bytes() == out2.read_bytes()

    with PIL.Image.open(out1) as img1:
        out_arr = np.array(img1.convert("RGB"))
    assert out_arr.shape == arr.shape
    assert not np.array_equal(out_arr, arr)


def test_run_perturb_clean_gaussian_floyd_jpeg_and_alpha(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    np = pytest.importorskip("numpy")
    from PIL import Image

    rgba_src = tmp_path / "rgba.png"
    rgba = np.full((16, 16, 4), 120, dtype=np.uint8)
    rgba[:, :, 3] = 200
    Image.fromarray(rgba, mode="RGBA").save(rgba_src)

    png_out = tmp_path / "rgba_out.png"
    res_png = pixel_perturb.run_perturb_clean(
        rgba_src,
        png_out,
        noise_mode="gaussian",
        noise_sigma=1.5,
        dither_mode="floyd_steinberg",
        dither_strength=0.02,
        seed=7,
    )
    assert res_png["available"] is True
    with Image.open(png_out) as img:
        assert img.mode == "RGBA"
        assert np.array(img)[:, :, 3].mean() == 200

    jpg_out = tmp_path / "out.jpg"
    res_jpg = pixel_perturb.run_perturb_clean(
        rgba_src,
        jpg_out,
        reencode_format="jpeg",
        reencode_quality=90,
        reencode_passes=2,
        seed=7,
    )
    assert res_jpg["reencode_format"] == "jpeg"
    assert jpg_out.read_bytes()[:2] == b"\xff\xd8"


def test_clean_image_and_cli_perturb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("PIL")
    pytest.importorskip("numpy")

    src = tmp_path / "sample.png"
    src.write_bytes(_minimal_png_with_text("parameters", "Steps: 20, Seed: 123"))
    dest = tmp_path / "cleaned.png"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "clean_image.py",
            str(src),
            "-o",
            str(dest),
            "--remove-pixel",
            "perturb",
            "--perturb-seed",
            "123",
            "--json",
        ],
    )
    rc = clean_image_cli.main()
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["still_has_ai_metadata"] is False
    assert payload["pixel_removal"]["available"] is True
    assert any("Pixel perturbation" in a for a in payload["actions"])


def test_server_clean_image_with_perturb() -> None:
    pytest.importorskip("PIL")
    pytest.importorskip("numpy")

    raw = _minimal_png_with_text("parameters", "Steps: 20")
    options = server._parse_clean_options(
        {
            "remove_pixel": "perturb",
            "perturb_noise_sigma": 2.0,
            "perturb_dither_mode": "bayer",
            "perturb_seed": 99,
        }
    )
    resp = server._clean_payload(raw, "sample.png", options)
    assert resp["ok"] is True
    assert resp["report"]["pixel_removal"]["available"] is True
    assert resp["report"]["pixel_removal"]["seed"] == 99


def test_clean_image_validates_perturb_before_writing_dest(tmp_path: Path) -> None:
    original = _minimal_png_with_text("parameters", "Steps: 20")
    target = tmp_path / "inplace.png"
    target.write_bytes(original)

    with pytest.raises(ValueError, match="noise_sigma"):
        clean_image(
            target,
            target,
            remove_pixel="perturb",
            perturb_noise_sigma=30.0,
        )
    # Destination must remain byte-identical when validation fails.
    assert target.read_bytes() == original


def test_clean_image_and_server_report_final_reencoded_format(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    pytest.importorskip("numpy")

    raw = _minimal_png_with_text("parameters", "Steps: 20")
    src = tmp_path / "in.png"
    src.write_bytes(raw)
    dest = tmp_path / "out.png"

    res = clean_image(
        src,
        dest,
        remove_pixel="perturb",
        perturb_reencode_format="jpeg",
        perturb_seed=5,
    )
    assert res["format"] == "jpeg"
    assert dest.read_bytes()[:2] == b"\xff\xd8"

    options = server._parse_clean_options(
        {
            "remove_pixel": "perturb",
            "perturb_reencode_format": "jpeg",
            "perturb_seed": 5,
        }
    )
    resp = server._clean_payload(raw, "in.png", options)
    assert resp["ok"] is True
    assert resp["report"]["format"] == "jpeg"


def test_decode_failure_raises_value_error_for_batch_contract(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    pytest.importorskip("numpy")

    bad = tmp_path / "signature_only.png"
    bad.write_bytes(b"\x89PNG\r\n\x1a\n")
    dest = tmp_path / "out.png"

    with pytest.raises(ValueError, match="failed to decode image"):
        pixel_perturb.run_perturb_clean(bad, dest)

    with pytest.raises(ValueError, match="failed to decode image"):
        server._clean_payload(
            b"\x89PNG\r\n\x1a\n",
            "signature_only.png",
            server._parse_clean_options({"remove_pixel": "perturb"}),
        )


def test_animated_gif_and_webp_are_rejected_without_writing(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    pytest.importorskip("numpy")
    from PIL import Image

    f1 = Image.new("RGB", (8, 8), (10, 20, 30))
    f2 = Image.new("RGB", (8, 8), (40, 50, 60))

    gif_path = tmp_path / "anim.gif"
    f1.save(gif_path, save_all=True, append_images=[f2], duration=100, loop=0)
    gif_dest = tmp_path / "anim_out.gif"

    with pytest.raises(ValueError, match="animated images are not supported"):
        pixel_perturb.run_perturb_clean(gif_path, gif_dest)
    assert not gif_dest.exists()

    webp_path = tmp_path / "anim.webp"
    f1.save(webp_path, save_all=True, append_images=[f2], duration=100, loop=0)
    webp_dest = tmp_path / "anim_out.webp"

    with pytest.raises(ValueError, match="animated images are not supported"):
        pixel_perturb.run_perturb_clean(webp_path, webp_dest)
    assert not webp_dest.exists()


def test_clean_image_rejects_animated_input_without_modifying_dest(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    pytest.importorskip("numpy")
    from PIL import Image

    f1 = Image.new("RGB", (8, 8), (10, 20, 30))
    f2 = Image.new("RGB", (8, 8), (40, 50, 60))

    gif_path = tmp_path / "anim_inplace.gif"
    f1.save(
        gif_path,
        save_all=True,
        append_images=[f2],
        duration=100,
        loop=0,
        comment=b"AI-generated test metadata",
    )
    original_gif = gif_path.read_bytes()

    with pytest.raises(ValueError, match="animated images are not supported"):
        clean_image(gif_path, gif_path, remove_pixel="perturb")
    assert gif_path.read_bytes() == original_gif

    webp_path = tmp_path / "anim_inplace.webp"
    f1.save(webp_path, save_all=True, append_images=[f2], duration=100, loop=0)
    original_webp = webp_path.read_bytes()

    with pytest.raises(ValueError, match="animated images are not supported"):
        clean_image(webp_path, webp_path, remove_pixel="perturb")
    assert webp_path.read_bytes() == original_webp


def test_clean_image_validates_cleaned_bytes_with_oversized_ztxt(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    pytest.importorskip("numpy")

    ihdr = struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)
    raw = b"\x00" + b"\x80\x80\x80" * 2 + b"\x00" + b"\x80\x80\x80" * 2
    idat = zlib.compress(raw)
    # 1,048,577-byte decompressed zTXt exceeds Pillow's MAX_TEXT_CHUNK (1 MiB).
    oversized_ztxt = b"parameters\x00\x00" + zlib.compress(b"A" * (1024 * 1024 + 1))
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"zTXt", oversized_ztxt)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )
    src = tmp_path / "oversized_ztxt.png"
    src.write_bytes(png_bytes)
    dest = tmp_path / "oversized_ztxt_cleaned.png"

    res = clean_image(src, dest, remove_pixel="perturb", perturb_seed=3)
    assert res["pixel_removal"]["available"] is True
    assert res["still_has_ai_metadata"] is False


def test_preserves_transparency_in_rgb_and_grayscale_png(tmp_path: Path) -> None:
    pytest.importorskip("PIL")
    np = pytest.importorskip("numpy")
    from PIL import Image

    # RGB PNG with tRNS color-key transparency.
    rgb_arr = np.full((8, 8, 3), 100, dtype=np.uint8)
    rgb_arr[:4, :, :] = (10, 20, 30)
    rgb_src = tmp_path / "rgb_trns.png"
    Image.fromarray(rgb_arr, mode="RGB").save(rgb_src, transparency=(10, 20, 30))
    rgb_dest = tmp_path / "rgb_trns_out.png"

    pixel_perturb.run_perturb_clean(rgb_src, rgb_dest, seed=11)
    with Image.open(rgb_dest) as out_img:
        assert out_img.mode == "RGBA"
        alpha = np.array(out_img)[:, :, 3]
        assert np.all(alpha[:4, :] == 0)
        assert np.all(alpha[4:, :] == 255)

    # Grayscale (L) PNG with tRNS transparency.
    l_arr = np.full((8, 8), 180, dtype=np.uint8)
    l_arr[:4, :] = 15
    l_src = tmp_path / "l_trns.png"
    Image.fromarray(l_arr, mode="L").save(l_src, transparency=15)
    l_dest = tmp_path / "l_trns_out.png"

    pixel_perturb.run_perturb_clean(l_src, l_dest, seed=11)
    with Image.open(l_dest) as out_img:
        assert out_img.mode == "RGBA"
        alpha = np.array(out_img)[:, :, 3]
        assert np.all(alpha[:4, :] == 0)
        assert np.all(alpha[4:, :] == 255)


def test_failed_save_does_not_truncate_existing_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("PIL")
    pytest.importorskip("numpy")
    from PIL import Image

    src = tmp_path / "src.png"
    src.write_bytes(_minimal_png_with_text("parameters", "Steps: 20"))
    dest = tmp_path / "dest.png"
    sentinel = b"EXISTING-VALID-OUTPUT-BYTES"
    dest.write_bytes(sentinel)

    original_save = Image.Image.save
    call_count = 0

    def failing_final_save(self: Image.Image, fp: object, *args: object, **kwargs: object) -> None:
        nonlocal call_count
        call_count += 1
        # First save is inside _reencode_in_memory; second is the final encode.
        if call_count >= 2:
            raise OSError("simulated encode failure")
        original_save(self, fp, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", failing_final_save)

    with pytest.raises(OSError, match="simulated encode failure"):
        pixel_perturb.run_perturb_clean(src, dest, reencode_passes=1, seed=1)

    assert dest.read_bytes() == sentinel
