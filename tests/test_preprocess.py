"""Tests for DECIMER preprocessing parity against TensorFlow golden references."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch

from decimer_torch.preprocess import (
    central_square_image,
    decode_image_stages,
    delete_empty_borders,
    gaussian_resize_antialias,
    get_bnw_image,
    get_resize,
    increase_brightness,
    preprocess_image,
)

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
IMAGES_DIR = GOLDEN_DIR / "images"


def _printed_golden_cases():
    files = sorted(GOLDEN_DIR.glob("printed__*.npz"))
    if not files:
        return [pytest.param(None, marks=pytest.mark.skip(reason="Golden reference .npz files not present"))]
    return files


@pytest.mark.parametrize("npz_path", _printed_golden_cases(), ids=lambda p: "missing" if p is None else p.stem)
def test_preprocess_matches_tf_golden(npz_path: Path) -> None:
    stem = npz_path.stem.split("__", 1)[1]
    img_path = IMAGES_DIR / f"{stem}.png"
    assert img_path.is_file(), f"Missing golden image {img_path}"

    ref = np.load(npz_path)
    stages = decode_image_stages(img_path)

    # 1. uint8 pre-resize stage must be bit-for-bit identical
    assert np.array_equal(stages["uint8_pre_resize"], ref["uint8_pre_resize"]), (
        f"uint8 mismatch on {stem}: max diff = "
        f"{np.max(np.abs(stages['uint8_pre_resize'].astype(int) - ref['uint8_pre_resize'].astype(int)))}"
    )

    # 2. Gaussian antialias resize float32
    diff_resize = float(np.max(np.abs(stages["resized_f32"] - ref["resized_f32"])))
    assert diff_resize < 2e-4, f"resized_f32 max diff {diff_resize:.3e} >= 2e-4"

    # 3. ImageNet normalized float32
    diff_norm = float(np.max(np.abs(stages["input_f32"] - ref["input_f32"])))
    assert diff_norm < 5e-6, f"input_f32 max diff {diff_norm:.3e} >= 5e-6"

    # 4. Tensor output check
    tensor = preprocess_image(img_path)
    assert tensor.shape == (3, 512, 512)
    assert tensor.dtype == torch.float32
    expected_chw = np.transpose(ref["input_f32"], (2, 0, 1))
    assert float(np.max(np.abs(tensor.numpy() - expected_chw))) < 5e-6


def test_preprocess_accepts_ndarray_and_pil(tmp_path: Path) -> None:
    pngs = sorted(IMAGES_DIR.glob("*.png"))
    if pngs:
        img_path = pngs[0]
    else:
        from PIL import ImageDraw

        synthetic = Image.new("RGB", (128, 128), (255, 255, 255))
        ImageDraw.Draw(synthetic).line([(20, 20), (108, 108)], fill=(0, 0, 0), width=3)
        img_path = tmp_path / "synthetic_mol.png"
        synthetic.save(img_path)

    pil_img = Image.open(img_path)
    arr_img = np.asarray(pil_img)

    t_path = preprocess_image(img_path)
    t_pil = preprocess_image(pil_img)
    t_arr = preprocess_image(arr_img)

    assert torch.allclose(t_path, t_pil, atol=1e-6)
    assert torch.allclose(t_path, t_arr, atol=1e-6)


def test_preprocess_blank_image_raises() -> None:
    blank = np.full((128, 128, 3), 255, dtype=np.uint8)
    with pytest.raises(ValueError, match="no foreground pixels"):
        preprocess_image(blank)


def _reference_remove_transparent(image: Image.Image) -> Image.Image:
    """Original alpha-composite path, kept to lock bit-exact preprocessing."""
    png = image.convert("RGBA")
    background = Image.new("RGBA", png.size, (255, 255, 255))
    return Image.alpha_composite(background, png)


def _reference_increase_contrast(image: Image.Image) -> Image.Image:
    arr = np.asarray(image)
    vmin = int(np.min(arr))
    vmax = int(np.max(arr))
    if vmax <= vmin:
        return image
    lut = np.zeros(256, dtype=np.uint8)
    lut[vmin : vmax + 1] = np.linspace(
        start=0, stop=255, num=(vmax - vmin) + 1, endpoint=True, dtype=np.uint8
    )
    return Image.fromarray(lut[arr])


def _reference_stages(image: Image.Image) -> dict[str, np.ndarray]:
    """Full original preprocessing pipeline starting from an already-loaded image."""
    img = _reference_remove_transparent(image)
    img = _reference_increase_contrast(img)
    img = get_bnw_image(img)
    img = get_resize(img)
    img = delete_empty_borders(img)
    img = central_square_image(img)
    img = increase_brightness(img)
    gray_u8 = np.asarray(img.convert("L"), dtype=np.uint8)
    uint8_pre_resize = np.repeat(gray_u8[:, :, None], 3, axis=2)
    resized_2d = gaussian_resize_antialias(gray_u8, 512, 512)
    resized_f32 = np.repeat(resized_2d[:, :, None], 3, axis=2)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    input_f32 = ((resized_f32 / np.float32(255.0)) - mean) / std
    return {
        "uint8_pre_resize": uint8_pre_resize,
        "resized_f32": resized_f32,
        "input_f32": input_f32.astype(np.float32),
    }


def test_contrast_lut_matches_reference_indexing() -> None:
    from decimer_torch.preprocess import increase_contrast

    rng = np.random.default_rng(0)
    samples = [
        rng.integers(0, 256, size=(48, 64, 4), dtype=np.uint8),
        rng.integers(40, 180, size=(80, 30, 3), dtype=np.uint8),
        np.full((16, 16, 4), 255, dtype=np.uint8),
        np.zeros((16, 16), dtype=np.uint8),
    ]
    samples[2][0, 0, 0] = 10
    for arr in samples:
        image = Image.fromarray(arr)
        got = np.asarray(increase_contrast(image))
        ref = np.asarray(_reference_increase_contrast(image))
        assert got.shape == ref.shape
        assert np.array_equal(got, ref)


def test_fast_preprocess_matches_reference_pipeline() -> None:
    from decimer_torch.preprocess import decode_image_stages

    rng = np.random.default_rng(1)
    cases: list[Image.Image] = []

    full = Image.new("RGB", (140, 90), (255, 255, 255))
    ImageDraw.Draw(full).rectangle([20, 15, 100, 70], outline=(0, 0, 0), width=3)
    cases.append(full)

    narrow = Image.fromarray(rng.integers(30, 200, size=(70, 110, 3), dtype=np.uint8))
    cases.append(narrow)

    gray = Image.fromarray(rng.integers(0, 256, size=(60, 80), dtype=np.uint8), mode="L")
    cases.append(gray)

    rgba = np.zeros((64, 96, 4), dtype=np.uint8)
    rgba[..., :3] = rng.integers(0, 256, size=(64, 96, 3), dtype=np.uint8)
    rgba[..., 3] = 255
    rgba[10:40, 10:40, 3] = rng.integers(0, 200, size=(30, 30), dtype=np.uint8)
    cases.append(Image.fromarray(rgba, mode="RGBA"))

    opaque = np.zeros((40, 50, 4), dtype=np.uint8)
    opaque[..., :3] = rng.integers(0, 180, size=(40, 50, 3), dtype=np.uint8)
    opaque[..., 3] = 255
    cases.append(Image.fromarray(opaque, mode="RGBA"))

    for image in cases:
        got = decode_image_stages(image)
        ref = _reference_stages(image)
        assert np.array_equal(got["uint8_pre_resize"], ref["uint8_pre_resize"])
        assert float(np.max(np.abs(got["resized_f32"] - ref["resized_f32"]))) == 0.0
        assert float(np.max(np.abs(got["input_f32"] - ref["input_f32"]))) == 0.0
