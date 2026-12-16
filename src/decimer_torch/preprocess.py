"""Exact 1:1 port of DECIMER 2.7.1 image preprocessing (DECIMER/config.py::decode_image)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageEnhance
import torch

ImageInput = Union[str, Path, np.ndarray, Image.Image]

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _open_image(path: str) -> Image.Image:
    try:
        return Image.open(path)
    except Exception as exc:
        if type(exc).__name__ == "UnidentifiedImageError":
            try:
                from pillow_heif import register_heif_opener
            except ImportError as heif_exc:
                raise RuntimeError(
                    f"Unidentified image {path!r}; install pillow-heif for HEIF support."
                ) from heif_exc
            register_heif_opener()
            return Image.open(path)
        raise


def _open_rgba(image_input: ImageInput) -> Image.Image:
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGBA")
    if isinstance(image_input, np.ndarray):
        return Image.fromarray(image_input).convert("RGBA")
    return _open_image(str(image_input)).convert("RGBA")


def _as_loaded_image(image_input: ImageInput) -> Image.Image:
    if isinstance(image_input, Image.Image):
        return image_input
    if isinstance(image_input, np.ndarray):
        return Image.fromarray(image_input)
    return _open_image(str(image_input))


def remove_transparent(image_input: ImageInput) -> Image.Image:
    """Alpha-composite an input image over a pure white RGBA background.

    Opaque RGB inputs convert straight to RGBA. ``Image.convert("RGBA")`` fills
    alpha with 255 and matches ``Image.alpha_composite`` onto white, without a
    second full-frame blend. Images that already have a non-opaque alpha still
    composite exactly as before.
    """
    im = _as_loaded_image(image_input)
    if im.mode == "RGB":
        return im.convert("RGBA")

    rgba = im if im.mode == "RGBA" else im.convert("RGBA")
    alpha = np.asarray(rgba)
    if (
        alpha.ndim == 3
        and alpha.shape[2] == 4
        and alpha.dtype == np.uint8
        and alpha.size > 0
        and int(alpha[..., 3].min()) == 255
    ):
        return rgba

    background = Image.new("RGBA", rgba.size, (255, 255, 255))
    return Image.alpha_composite(background, rgba)


def increase_contrast(image: Image.Image) -> Image.Image:
    """Apply min-max LUT contrast stretching across the image (matches TF DECIMER).

    The mapping is identical to ``lut[arr]`` where ``lut`` is a uint8 linspace
    from ``vmin`` to ``vmax``. A full 0-255 input range is that identity LUT, so
    it is returned unchanged. Every other range is applied with ``cv2.LUT``,
    which is the same table and much faster than NumPy fancy indexing.
    """
    arr = np.asarray(image)
    if arr.dtype != np.uint8:
        arr = np.ascontiguousarray(arr, dtype=np.uint8)
    else:
        arr = np.ascontiguousarray(arr)
    vmin = int(arr.min()) if arr.size else 0
    vmax = int(arr.max()) if arr.size else 0
    if vmax <= vmin:
        return image
    if vmin == 0 and vmax == 255:
        # np.linspace(0, 255, 256, dtype=uint8) is exactly arange(256).
        return image
    lut = np.zeros(256, dtype=np.uint8)
    lut[vmin : vmax + 1] = np.linspace(
        start=0, stop=255, num=(vmax - vmin) + 1, endpoint=True, dtype=np.uint8
    )
    return Image.fromarray(cv2.LUT(arr, lut))


def get_bnw_image(image: Image.Image) -> Image.Image:
    """Convert RGBA array via cv2.COLOR_BGR2GRAY and enhance contrast by 1.8x."""
    im_np = np.asarray(image)
    # Keep cv2.COLOR_BGR2GRAY verbatim on the RGBA array for bit-exact parity with DECIMER/config.py
    grayscale = cv2.cvtColor(im_np, cv2.COLOR_BGR2GRAY)
    im_pil = Image.fromarray(grayscale)
    return ImageEnhance.Contrast(im_pil).enhance(1.8)


def resize_byratio(image: Image.Image) -> Image.Image:
    """Upscale/resize image so its longer edge is 512 using LANCZOS."""
    maxwidth = 512
    ratio = maxwidth / max(image.width, image.height)
    new_size = (int(float(image.width) * ratio), int(float(image.height) * ratio))
    return image.resize(new_size, resample=Image.LANCZOS)


def get_resize(image: Image.Image) -> Image.Image:
    """DECIMER pre-crop resize rule."""
    width, height = image.size
    if (width == height) and (width < 512):
        return image.resize((512, 512), resample=Image.LANCZOS)
    if width >= 512 or height >= 512:
        return image
    return resize_byratio(image)


def delete_empty_borders(image: Image.Image) -> Image.Image:
    """Crop white margins (> 200) from grayscale image."""
    arr = np.asarray(image.convert("L"))
    mask = arr > 200
    rows = np.flatnonzero((~mask).sum(axis=1))
    cols = np.flatnonzero((~mask).sum(axis=0))
    if rows.size == 0 or cols.size == 0:
        raise ValueError("Input image has no foreground pixels (all pixels > 200)")
    crop = arr[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    return Image.fromarray(crop)


def central_square_image(image: Image.Image) -> Image.Image:
    """Pad cropped structure centered on a square white canvas of size max(512, int(1.2*max_side))."""
    max_wh = int(1.2 * max(image.size))
    if max_wh < 512:
        max_wh = 512
    new_im = Image.new(image.mode, (max_wh, max_wh), "white")
    paste_pos = (
        int((new_im.size[0] - image.size[0]) / 2),
        int((new_im.size[1] - image.size[1]) / 2),
    )
    new_im.paste(image, paste_pos)
    return new_im


def increase_brightness(image: Image.Image) -> Image.Image:
    """Enhance brightness by 1.6x."""
    return ImageEnhance.Brightness(image).enhance(1.6)


@lru_cache(maxsize=64)
def _gaussian_weight_matrix(in_size: int, out_size: int) -> np.ndarray:
    """Compute TF ScaleAndTranslate(kernel_type='gaussian', antialias=True) 1D weight matrix."""
    scale = np.float32(out_size / float(in_size))
    inv_scale = np.float32(1.0) / scale
    ks = np.float32(min(float(scale), 1.0))
    radius = np.float32(1.5) / ks
    sample_f = (np.arange(out_size, dtype=np.float32) + np.float32(0.5)) * inv_scale
    span_start = np.maximum(0, np.ceil(sample_f - radius - np.float32(0.5))).astype(np.int32)[:, None]
    span_end = np.minimum(in_size - 1, np.floor(sample_f + radius - np.float32(0.5))).astype(np.int32)[:, None]
    in_i = np.arange(in_size, dtype=np.int32)[None, :]
    in_span = (in_i >= span_start) & (in_i <= span_end)
    in_idx = np.arange(in_size, dtype=np.float32)[None, :]
    dist = np.abs((in_idx + np.float32(0.5) - sample_f[:, None]) * ks)
    w = np.where(
        in_span & (dist < np.float32(1.5)),
        np.exp(np.float32(-2.0) * dist * dist),
        np.float32(0.0),
    )
    w_sum = w.sum(axis=1, keepdims=True)
    return np.where(w_sum > 0.0, w / w_sum, np.float32(0.0)).astype(np.float32)


def gaussian_resize_antialias(
    img: np.ndarray,
    out_h: int = 512,
    out_w: int = 512,
) -> np.ndarray:
    """Separable Gaussian resize with antialiasing matching tf.image.resize(..., 'gaussian', antialias=True)."""
    in_h, in_w = img.shape[:2]
    wh = _gaussian_weight_matrix(in_h, out_h)
    ww = _gaussian_weight_matrix(in_w, out_w)
    if img.ndim == 2:
        return (wh @ img.astype(np.float32)) @ ww.T
    x = img.astype(np.float32)
    chans = [(wh @ x[:, :, c]) @ ww.T for c in range(x.shape[2])]
    return np.stack(chans, axis=2)


def decode_image_stages(image_input: ImageInput) -> Dict[str, np.ndarray]:
    """Run full DECIMER preprocessing and return intermediate stages in NHWC layout."""
    img = remove_transparent(image_input)
    img = increase_contrast(img)
    img = get_bnw_image(img)
    img = get_resize(img)
    img = delete_empty_borders(img)
    img = central_square_image(img)
    img = increase_brightness(img)

    # PIL "L" -> 3-channel uint8 (identical to PNG encode/decode(channels=3) for grayscale L image)
    gray_u8 = np.asarray(img.convert("L"), dtype=np.uint8)
    uint8_pre_resize = np.repeat(gray_u8[:, :, None], 3, axis=2)

    resized_2d = gaussian_resize_antialias(gray_u8, 512, 512)
    resized_f32 = np.repeat(resized_2d[:, :, None], 3, axis=2)
    input_f32 = ((resized_f32 / np.float32(255.0)) - _IMAGENET_MEAN) / _IMAGENET_STD

    return {
        "uint8_pre_resize": uint8_pre_resize,
        "resized_f32": resized_f32,
        "input_f32": input_f32.astype(np.float32),
    }


def preprocess_image(image_input: ImageInput) -> torch.Tensor:
    """Preprocess an image into a (3, 512, 512) float32 tensor ready for the encoder."""
    stages = decode_image_stages(image_input)
    # NHWC (512, 512, 3) -> CHW (3, 512, 512)
    chw = np.transpose(stages["input_f32"], (2, 0, 1))
    return torch.from_numpy(np.ascontiguousarray(chw, dtype=np.float32))
