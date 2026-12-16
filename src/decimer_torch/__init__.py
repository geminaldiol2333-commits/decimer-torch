"""DECIMER 2.7.1–2.8.1 pure PyTorch + CUDA inference package (zero TensorFlow dependency)."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch

from decimer_torch.model import DECIMERModel
from decimer_torch.preprocess import ImageInput, preprocess_image
from decimer_torch.weights import load_decimer_model

__version__ = "0.2.0"
__all__ = [
    "DECIMERModel",
    "load_model",
    "load_models",
    "predict_smiles",
    "predict_SMILES",
    "predict_batch",
    "predict_top_k",
]

_MODEL_CACHE: Dict[Tuple[bool, str, str, str], DECIMERModel] = {}
_CACHE_LOCK = threading.Lock()


def _normalize_device_dtype(
    device: Optional[str | torch.device],
    dtype: str | torch.dtype,
) -> Tuple[torch.device, torch.dtype]:
    torch_device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device is None
        else torch.device(device)
    )
    if isinstance(dtype, str):
        mapping = {
            "fp32": torch.float32,
            "float32": torch.float32,
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
        }
        key = dtype.lower()
        if key not in mapping:
            raise ValueError(f"Unsupported dtype {dtype!r}; choose from fp32, bf16, fp16")
        torch_dtype = mapping[key]
    else:
        torch_dtype = dtype
    return torch_device, torch_dtype


def load_model(
    hand_drawn: bool = False,
    device: Optional[str | torch.device] = None,
    dtype: str | torch.dtype = "fp32",
    weights_path: Optional[str | Path] = None,
    auto_download: bool = True,
) -> DECIMERModel:
    """Load and cache a DECIMERModel instance."""
    torch_device, torch_dtype = _normalize_device_dtype(device, dtype)
    key = (bool(hand_drawn), str(torch_device), str(torch_dtype), str(weights_path or ""))
    with _CACHE_LOCK:
        model = _MODEL_CACHE.get(key)
        if model is None:
            model = load_decimer_model(
                hand_drawn=hand_drawn,
                device=torch_device,
                dtype=torch_dtype,
                weights_path=weights_path,
                auto_download=auto_download,
            )
            _MODEL_CACHE[key] = model
        return model


def load_models(
    printed: bool = True,
    hand_drawn: bool = False,
    *,
    device: Optional[str | torch.device] = None,
    dtype: str | torch.dtype = "fp32",
    weights_path: Optional[str | Path] = None,
    auto_download: bool = True,
) -> None:
    """Eagerly load requested models into cache (API parity with DECIMER 2.8.1)."""
    if printed:
        load_model(
            hand_drawn=False,
            device=device,
            dtype=dtype,
            weights_path=weights_path,
            auto_download=auto_download,
        )
    if hand_drawn:
        load_model(
            hand_drawn=True,
            device=device,
            dtype=dtype,
            weights_path=weights_path,
            auto_download=auto_download,
        )


def predict_batch(
    images: Sequence[ImageInput],
    *,
    confidence: bool = False,
    hand_drawn: bool = False,
    batch_size: int = 32,
    device: Optional[str | torch.device] = None,
    dtype: str | torch.dtype = "fp32",
    use_cache: bool = True,
    use_cuda_graph: bool = True,
    beam_size: int = 1,
    length_penalty: float = 0.0,
    weights_path: Optional[str | Path] = None,
    auto_download: bool = True,
) -> List[Union[str, Tuple[str, List[Tuple[str, float]]]]]:
    """Predict SMILES (and optional token confidences) for a sequence of images."""
    if not images:
        return []
    model = load_model(
        hand_drawn=hand_drawn,
        device=device,
        dtype=dtype,
        weights_path=weights_path,
        auto_download=auto_download,
    )
    results: List[Union[str, Tuple[str, List[Tuple[str, float]]]]] = []
    step = max(1, int(batch_size))
    for start in range(0, len(images), step):
        chunk = images[start : start + step]
        batch_tensor = torch.stack([preprocess_image(img) for img in chunk], dim=0)
        if beam_size > 1:
            beams_batch = model.generate_beam(
                batch_tensor, beam_size=beam_size, length_penalty=length_penalty
            )
            toks_batch = [b[0][0] for b in beams_batch]
            confs_batch = [b[0][1] for b in beams_batch]
        else:
            toks_batch, confs_batch = model.generate(
                batch_tensor, use_cache=use_cache, use_cuda_graph=use_cuda_graph
            )
        for toks, confs in zip(toks_batch, confs_batch):
            smi = model.tokenizer.detokenize(toks)
            if confidence:
                tok_confs = model.tokenizer.detokenize_with_confidence(toks, confs)
                results.append((smi, tok_confs))
            else:
                results.append(smi)
    return results


def predict_smiles(
    image: ImageInput,
    confidence: bool = False,
    hand_drawn: bool = False,
    *,
    device: Optional[str | torch.device] = None,
    dtype: str | torch.dtype = "fp32",
    use_cache: bool = True,
    use_cuda_graph: bool = True,
    beam_size: int = 1,
    length_penalty: float = 0.0,
    weights_path: Optional[str | Path] = None,
    auto_download: bool = True,
) -> Union[str, Tuple[str, List[Tuple[str, float]]]]:
    """Predict SMILES for a single chemical structure image.

    Matches DECIMER 2.7.1–2.8.1 ``predict_SMILES(img, confidence=..., hand_drawn=...)``
    signature for both positional and keyword arguments.
    """
    return predict_batch(
        [image],
        confidence=confidence,
        hand_drawn=hand_drawn,
        batch_size=1,
        device=device,
        dtype=dtype,
        use_cache=use_cache,
        use_cuda_graph=use_cuda_graph,
        beam_size=beam_size,
        length_penalty=length_penalty,
        weights_path=weights_path,
        auto_download=auto_download,
    )[0]


predict_SMILES = predict_smiles


def predict_top_k(
    image: ImageInput,
    *,
    beam_size: int = 3,
    confidence: bool = False,
    hand_drawn: bool = False,
    device: Optional[str | torch.device] = None,
    dtype: str | torch.dtype = "fp32",
    length_penalty: float = 0.0,
    weights_path: Optional[str | Path] = None,
    auto_download: bool = True,
) -> Union[
    List[Tuple[str, float]],
    List[Tuple[str, float, List[Tuple[str, float]]]],
]:
    """Return deduplicated Top-K beam search SMILES candidates sorted descending by score."""
    model = load_model(
        hand_drawn=hand_drawn,
        device=device,
        dtype=dtype,
        weights_path=weights_path,
        auto_download=auto_download,
    )
    tensor = preprocess_image(image).unsqueeze(0)
    beams = model.generate_beam(tensor, beam_size=beam_size, length_penalty=length_penalty)[0]

    seen_smiles: set[str] = set()
    out = []
    for toks, confs, score in beams:
        smi = model.tokenizer.detokenize(toks)
        if not smi or smi in seen_smiles:
            continue
        seen_smiles.add(smi)
        if confidence:
            tok_confs = model.tokenizer.detokenize_with_confidence(toks, confs)
            out.append((smi, score, tok_confs))
        else:
            out.append((smi, score))
    return out
