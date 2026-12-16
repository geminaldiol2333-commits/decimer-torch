"""Weight resolution, zero-TF auto-conversion/download, and safetensors loading."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from safetensors.torch import load_file
import torch

from decimer_torch.model import DECIMERModel
from decimer_torch.tf_bundle import (
    convert_savedmodel_to_safetensors,
    download_and_convert_weights,
)
from decimer_torch.tokenizer import SmilesTokenizer

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _weight_filenames(hand_drawn: bool, dtype: torch.dtype) -> tuple[str, str]:
    stem = "decimer_handdrawn" if hand_drawn else "decimer_v2"
    if dtype == torch.bfloat16:
        return f"{stem}_bf16.safetensors", f"{stem}.safetensors"
    return f"{stem}.safetensors", f"{stem}.safetensors"


def _default_cache_dir() -> Path:
    if local_app := os.environ.get("LOCALAPPDATA", "").strip():
        return Path(local_app) / "decimer-torch" / "weights"
    return Path.home() / ".cache" / "decimer-torch" / "weights"


def _candidate_dirs() -> list[Path]:
    dirs: list[Path] = []
    if env_dir := os.environ.get("DECIMER_TORCH_WEIGHTS_DIR", "").strip():
        dirs.append(Path(env_dir))
    dirs.append(_REPO_ROOT / "weights")
    dirs.append(_default_cache_dir())
    if _default_cache_dir() != Path.home() / ".cache" / "decimer-torch" / "weights":
        dirs.append(Path.home() / ".cache" / "decimer-torch" / "weights")
    return dirs


def _find_local_savedmodel(hand_drawn: bool) -> Optional[Path]:
    folder = "DECIMER_HandDrawn_model" if hand_drawn else "DECIMER_model"
    candidates: list[Path] = []
    if pystow_home := os.environ.get("PYSTOW_HOME", "").strip():
        candidates.append(Path(pystow_home) / "DECIMER-V2" / folder)
    candidates.append(Path.home() / ".data" / "DECIMER-V2" / folder)
    for c in candidates:
        if (c / "variables" / "variables.index").is_file():
            return c
    return None


def resolve_weights_path(
    hand_drawn: bool = False,
    dtype: torch.dtype = torch.float32,
    weights_path: Optional[str | Path] = None,
    auto_download: bool = True,
) -> Path:
    """Find safetensors weights, or auto-convert local SavedModel (zero-TF) / download from Zenodo."""
    if weights_path is not None:
        p = Path(weights_path)
        if not p.is_file():
            raise FileNotFoundError(f"Explicit weights_path not found: {p}")
        return p

    env_key = "DECIMER_TORCH_HANDDRAWN_WEIGHTS" if hand_drawn else "DECIMER_TORCH_WEIGHTS"
    if env_file := os.environ.get(env_key, "").strip():
        p = Path(env_file)
        if p.is_file():
            return p
        raise FileNotFoundError(f"{env_key}={p} does not exist")

    preferred_name, fallback_name = _weight_filenames(hand_drawn, dtype)
    searched: list[Path] = []
    for name in (preferred_name, fallback_name):
        for d in _candidate_dirs():
            cand = d / name
            searched.append(cand)
            if cand.is_file():
                return cand

    # Zero-TF automatic conversion if an upstream SavedModel already exists locally
    if local_sm := _find_local_savedmodel(hand_drawn):
        cache_dir = _default_cache_dir()
        stem = "decimer_handdrawn" if hand_drawn else "decimer_v2"
        out_fp32 = cache_dir / f"{stem}.safetensors"
        out_bf16 = (cache_dir / f"{stem}_bf16.safetensors") if dtype == torch.bfloat16 else None
        convert_savedmodel_to_safetensors(local_sm, out_fp32, out_bf16=out_bf16)
        return out_bf16 if out_bf16 is not None else out_fp32

    if auto_download:
        return download_and_convert_weights(
            hand_drawn=hand_drawn,
            cache_dir=_default_cache_dir(),
            save_bf16=(dtype == torch.bfloat16),
        )

    searched_str = "\n  - ".join(str(p) for p in searched)
    raise FileNotFoundError(
        f"Could not find DECIMER safetensors weights ({preferred_name}). Searched:\n  - {searched_str}\n"
        "Run `python tools/export_weights.py` or pass auto_download=True."
    )


def load_decimer_model(
    hand_drawn: bool = False,
    device: Optional[str | torch.device] = None,
    dtype: str | torch.dtype = torch.float32,
    weights_path: Optional[str | Path] = None,
    vocab_path: Optional[str | Path] = None,
    allow_tf32: bool = False,
    auto_download: bool = True,
) -> DECIMERModel:
    """Instantiate DECIMERModel, load safetensors weights with strict=True, and set eval mode."""
    if isinstance(dtype, str):
        dtype_map = {
            "fp32": torch.float32,
            "float32": torch.float32,
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
        }
        key = dtype.lower()
        if key not in dtype_map:
            raise ValueError(f"Unsupported dtype {dtype!r}; choose from fp32, bf16, fp16")
        torch_dtype = dtype_map[key]
    else:
        torch_dtype = dtype

    if device is None:
        torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        torch_device = torch.device(device)

    if torch_device.type == "cuda" and torch_dtype == torch.float32:
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32

    w_path = resolve_weights_path(
        hand_drawn=hand_drawn,
        dtype=torch_dtype,
        weights_path=weights_path,
        auto_download=auto_download,
    )
    tokenizer = SmilesTokenizer(vocab_path=vocab_path)
    model = DECIMERModel(tokenizer=tokenizer)

    state_dict = load_file(str(w_path), device="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.to(device=torch_device, dtype=torch_dtype)
    model.eval()
    return model
