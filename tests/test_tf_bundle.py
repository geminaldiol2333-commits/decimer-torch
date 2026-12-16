"""Verify zero-TF pure-Python SavedModel bundle conversion produces bit-identical safetensors."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from safetensors.torch import load_file
import torch

from decimer_torch.tf_bundle import convert_savedmodel_to_safetensors

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_ROOT = Path(
    os.environ.get(
        "DECIMER_MODELS_ROOT",
        Path(os.environ.get("PYSTOW_HOME", Path.home() / ".data")) / "DECIMER-V2",
    )
)


@pytest.mark.parametrize(
    "sm_name,ref_name",
    [
        ("DECIMER_model", "decimer_v2.safetensors"),
        ("DECIMER_HandDrawn_model", "decimer_handdrawn.safetensors"),
    ],
)
def test_zero_tf_bundle_conversion_bit_exact(tmp_path: Path, sm_name: str, ref_name: str) -> None:
    sm_dir = MODELS_ROOT / sm_name
    ref_file = REPO_ROOT / "weights" / ref_name
    if not sm_dir.is_dir() or not ref_file.is_file():
        pytest.skip(f"Local SavedModel ({sm_dir}) or reference safetensors ({ref_file}) not present")

    out_file = tmp_path / ref_name
    info = convert_savedmodel_to_safetensors(sm_dir, out_file)
    assert info["fp32"]["tensors"] == 1115
    assert info["fp32"]["total_elements"] == 77874000

    got_sd = load_file(str(out_file), device="cpu")
    ref_sd = load_file(str(ref_file), device="cpu")
    assert set(got_sd.keys()) == set(ref_sd.keys())
    for k in ref_sd:
        assert torch.equal(got_sd[k], ref_sd[k]), f"Tensor mismatch at {k}"
