"""Tests for DECIMER preprocessing parity against TensorFlow golden references."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from decimer_torch.preprocess import decode_image_stages, preprocess_image

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
IMAGES_DIR = GOLDEN_DIR / "images"


def _printed_golden_cases():
    files = sorted(GOLDEN_DIR.glob("printed__*.npz"))
    if not files:
        return [pytest.param(None, marks=pytest.mark.skip(reason="Golden reference .npz files not present"))]
    return files


@pytest.mark.parametrize("npz_path", _printed_golden_cases(), ids=lambda p: p.stem)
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
