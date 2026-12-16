"""Stage-by-stage verification of EfficientNetV2-M encoder against TF golden references."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from decimer_torch.weights import load_decimer_model

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
CAPTURE_BLOCKS = (2, 7, 12, 19, 33, 51, 56)


def _golden_files(prefix: str):
    return sorted(GOLDEN_DIR.glob(f"{prefix}__*.npz"))


def _cases(prefix: str):
    files = _golden_files(prefix)
    if not files:
        return [pytest.param(None, marks=pytest.mark.skip(reason=f"Golden reference .npz files for {prefix} not present"))]
    return files


@pytest.fixture(scope="module")
def printed_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return load_decimer_model(hand_drawn=False, device="cuda", dtype=torch.float32)


@pytest.fixture(scope="module")
def handdrawn_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return load_decimer_model(hand_drawn=True, device="cuda", dtype=torch.float32)


@pytest.mark.parametrize("npz_path", _cases("printed"), ids=lambda p: "missing" if p is None else p.stem)
@torch.inference_mode()
def test_printed_encoder_stages_cuda(printed_cuda, npz_path: Path) -> None:
    ref = np.load(npz_path)
    x_nhwc = ref["input_f32"]
    x = torch.from_numpy(np.ascontiguousarray(np.transpose(x_nhwc, (2, 0, 1)))).unsqueeze(0).cuda()

    _, stages = printed_cuda.encoder.forward_features(x, capture_blocks=CAPTURE_BLOCKS)
    stem_nhwc = stages["stem"][0].permute(1, 2, 0).cpu().numpy()
    stem_diff = float(np.max(np.abs(stem_nhwc - ref["stem_out"])))
    assert stem_diff < 1e-4, f"stem max diff {stem_diff:.3e}"

    for blk in CAPTURE_BLOCKS:
        got = stages[f"block_{blk}"][0].permute(1, 2, 0).cpu().numpy()
        exp = ref[f"stage_block_{blk}"]
        diff = float(np.max(np.abs(got - exp)))
        assert np.allclose(got, exp, rtol=1e-4, atol=1e-4) or diff < 2.5e-4, (
            f"block_{blk} max diff {diff:.3e}"
        )

    enc_out = printed_cuda.encode(x)[0].cpu().numpy()
    enc_diff = float(np.max(np.abs(enc_out - ref["enc_out"])))
    assert enc_diff < 1e-4, f"enc_out max diff {enc_diff:.3e}"


@pytest.mark.parametrize("npz_path", _cases("handdrawn"), ids=lambda p: "missing" if p is None else p.stem)
@torch.inference_mode()
def test_handdrawn_encoder_cuda(handdrawn_cuda, npz_path: Path) -> None:
    ref = np.load(npz_path)
    x_nhwc = ref["input_f32"]
    x = torch.from_numpy(np.ascontiguousarray(np.transpose(x_nhwc, (2, 0, 1)))).unsqueeze(0).cuda()

    enc_out = handdrawn_cuda.encode(x)[0].cpu().numpy()
    enc_diff = float(np.max(np.abs(enc_out - ref["enc_out"])))
    assert enc_diff < 1e-4, f"handdrawn enc_out max diff {enc_diff:.3e}"


@torch.inference_mode()
def test_printed_encoder_cpu_matches_golden() -> None:
    files = _golden_files("printed")
    if not files:
        pytest.skip("Golden reference .npz files for printed not present")
    npz_path = files[0]
    ref = np.load(npz_path)
    model_cpu = load_decimer_model(hand_drawn=False, device="cpu", dtype=torch.float32)
    x = torch.from_numpy(np.ascontiguousarray(np.transpose(ref["input_f32"], (2, 0, 1)))).unsqueeze(0)
    enc_out = model_cpu.encode(x)[0].numpy()
    assert float(np.max(np.abs(enc_out - ref["enc_out"]))) < 1e-4
