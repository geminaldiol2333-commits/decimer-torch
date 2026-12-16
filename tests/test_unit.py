"""Offline unit tests for decimer-torch (no pretrained weights or golden data required)."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw
import pytest
import torch

from decimer_torch.model import DECIMERModel
from decimer_torch.preprocess import preprocess_image
from decimer_torch.smiles import decoder as smiles_decoder, encoder as smiles_encoder
from decimer_torch.tokenizer import SmilesTokenizer


def test_smiles_placeholder_roundtrip() -> None:
    enc_r = smiles_encoder("R1-X20-Y9-Z3")
    assert "!" in enc_r and "$" in enc_r and "§" in enc_r and "€" in enc_r and "^" in enc_r
    assert smiles_decoder(enc_r).replace(" ", "") == "R1-X20-Y9-Z3"

    samples = [
        "C1C2CC3CC1CC(C2)C3",
        "CC(=O)Oc1ccccc1C(=O)O",
        "c1ccc2c(c1)ccc3c2ccc4c3cccc4",
        "[Na+].[Cl-]",
    ]
    for smi in samples:
        enc = smiles_encoder(smi)
        dec = smiles_decoder(enc)
        assert dec.replace(" ", "") == smi


def test_tokenizer_metadata_and_detokenize() -> None:
    tok = SmilesTokenizer()
    assert tok.vocab_size == 156
    assert tok.max_length == 302
    assert tok.start_token_id == 13
    assert tok.end_token_id == 14

    c_id = tok.word_index["C"]
    eq_id = tok.word_index["="]
    o_id = tok.word_index["O"]
    token_ids = [tok.start_token_id, c_id, eq_id, o_id, tok.end_token_id]
    assert tok.detokenize(token_ids) == "C=O"

    confs = [1.0, 0.9, 0.8, 0.7, 1.0]
    paired = tok.detokenize_with_confidence(token_ids, confs)
    assert paired == [("C", 0.9), ("=", 0.8), ("O", 0.7)]


def test_preprocess_synthetic_and_blank_error(tmp_path) -> None:
    img = Image.new("RGB", (200, 160), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.polygon([(40, 40), (160, 40), (160, 120), (40, 120)], outline=(0, 0, 0), width=4)
    img_path = tmp_path / "ring.png"
    img.save(img_path)

    tensor_path = preprocess_image(img_path)
    tensor_pil = preprocess_image(img)
    tensor_np = preprocess_image(np.asarray(img))

    assert tensor_path.shape == (3, 512, 512)
    assert tensor_path.dtype == torch.float32
    assert torch.allclose(tensor_path, tensor_pil, atol=1e-6)
    assert torch.allclose(tensor_path, tensor_np, atol=1e-6)

    blank = np.full((64, 64, 3), 255, dtype=np.uint8)
    with pytest.raises(ValueError, match="no foreground pixels"):
        preprocess_image(blank)


def test_decimer_model_architecture_counts() -> None:
    model = DECIMERModel()
    sd = {k: v for k, v in model.state_dict().items() if not k.endswith(".num_batches_tracked")}
    assert len(sd) == 1115
    assert sum(v.numel() for v in sd.values()) == 77874000
