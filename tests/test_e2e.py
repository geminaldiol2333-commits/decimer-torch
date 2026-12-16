"""End-to-end parity, confidence, API, and CLI tests against official TF DECIMER 2.7.1."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import decimer_torch
from decimer_torch import load_models, predict_SMILES, predict_batch, predict_smiles, predict_top_k

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
IMAGES_DIR = GOLDEN_DIR / "images"


def _cases(prefix: str):
    files = sorted(GOLDEN_DIR.glob(f"{prefix}__*.npz"))
    if not files:
        return [pytest.param(None, marks=pytest.mark.skip(reason=f"Golden reference .npz files for {prefix} not present"))]
    return files


@pytest.mark.parametrize("npz_path", _cases("printed"), ids=lambda p: "missing" if p is None else p.stem)
def test_e2e_printed_golden_smiles_and_confidence(npz_path: Path) -> None:
    stem = npz_path.stem.split("__", 1)[1]
    img_path = IMAGES_DIR / f"{stem}.png"
    ref = np.load(npz_path)

    smi, tok_confs = predict_smiles(img_path, confidence=True, device="cuda", dtype="fp32")
    assert smi == str(ref["smiles"])
    assert predict_SMILES(img_path, device="cuda", dtype="fp32") == str(ref["smiles"])

    # Compare per-token confidences (excluding <start> and <end>)
    tf_confs = ref["sm_confidences"][1:-1]
    got_confs = np.array([c for _, c in tok_confs], dtype=np.float32)
    assert len(got_confs) == len(tf_confs), f"Token count mismatch: {len(got_confs)} vs {len(tf_confs)}"
    if len(got_confs) > 0:
        max_diff = float(np.max(np.abs(got_confs - tf_confs)))
        assert max_diff < 1e-3, f"Confidence max diff {max_diff:.3e}"


@pytest.mark.parametrize("npz_path", _cases("handdrawn"), ids=lambda p: "missing" if p is None else p.stem)
def test_e2e_handdrawn_golden_smiles(npz_path: Path) -> None:
    stem = npz_path.stem.split("__", 1)[1]
    img_path = IMAGES_DIR / f"{stem}.png"
    ref = np.load(npz_path)

    smi, tok_confs = predict_smiles(
        img_path, confidence=True, hand_drawn=True, device="cuda", dtype="fp32"
    )
    assert smi == str(ref["smiles"])
    tf_confs = ref["sm_confidences"][1:-1]
    got_confs = np.array([c for _, c in tok_confs], dtype=np.float32)
    assert len(got_confs) == len(tf_confs)
    if len(got_confs) > 0:
        assert float(np.max(np.abs(got_confs - tf_confs))) < 1e-3


def test_e2e_manifest_100_printed_and_15_handdrawn() -> None:
    manifest_path = GOLDEN_DIR / "e2e_manifest.json"
    if not manifest_path.is_file():
        pytest.skip("tests/golden/e2e_manifest.json not present")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    printed_items = manifest["printed"]
    assert len(printed_items) >= 100
    printed_paths = [item["image_path"] for item in printed_items]
    printed_preds = predict_batch(printed_paths, hand_drawn=False, batch_size=16, device="cuda", dtype="fp32")

    mismatches = []
    for item, pred in zip(printed_items, printed_preds):
        if pred != item["tf_smiles"]:
            mismatches.append((item["image_id"], pred, item["tf_smiles"]))
    match_rate = (len(printed_items) - len(mismatches)) / len(printed_items)
    assert match_rate >= 0.995, (
        f"Printed exact match rate {match_rate:.3%} < 99.5%; mismatches: {mismatches[:5]}"
    )

    hand_items = manifest["hand_drawn"]
    assert len(hand_items) >= 15
    hand_paths = [item["image_path"] for item in hand_items]
    hand_preds = predict_batch(hand_paths, hand_drawn=True, batch_size=15, device="cuda", dtype="fp32")

    hand_mismatches = [
        (item["image_id"], pred, item["tf_smiles"])
        for item, pred in zip(hand_items, hand_preds)
        if pred != item["tf_smiles"]
    ]
    hand_rate = (len(hand_items) - len(hand_mismatches)) / len(hand_items)
    assert hand_rate >= 0.99, (
        f"HandDrawn exact match rate {hand_rate:.3%} < 99%; mismatches: {hand_mismatches[:5]}"
    )


def test_lazy_import_does_not_load_weights() -> None:
    # Fresh process must import decimer_torch without loading weights
    code = "import decimer_torch; assert len(decimer_torch._MODEL_CACHE) == 0"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_cli_smoke_and_lazy_import() -> None:
    img_path = IMAGES_DIR / "real_adamantane_acs.png"
    if not img_path.is_file():
        pytest.skip("Golden adamantane test image not present")
    res = subprocess.run(
        [sys.executable, "-m", "decimer_torch.cli", str(img_path), "--json", "--confidence"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(res.stdout)
    assert len(payload) == 1
    assert payload[0]["smiles"] == "C1C2CC3CC1CC(C2)C3"
    assert len(payload[0]["confidences"]) > 0

    # Test DECIMER 2.8.1 load_models compatibility & predict_top_k
    load_models(printed=True, hand_drawn=False, device="cuda", dtype="fp32")
    cands = predict_top_k(img_path, beam_size=3, confidence=True, device="cuda", dtype="fp32")
    assert len(cands) >= 1
    assert cands[0][0] == "C1C2CC3CC1CC(C2)C3"
    assert len(cands[0][2]) > 0

    # CLI --beam-size 3 --top-k --json
    res_k = subprocess.run(
        [sys.executable, "-m", "decimer_torch.cli", str(img_path), "--beam-size", "3", "--top-k", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    k_payload = json.loads(res_k.stdout)
    assert len(k_payload[0]["candidates"]) >= 1
    assert k_payload[0]["candidates"][0]["smiles"] == "C1C2CC3CC1CC(C2)C3"
