#!/usr/bin/env python3
"""Export DECIMER 2.7.1–2.8.1 SavedModels to safetensors using zero-TF pure-Python bundle reader.

TensorFlow is NO LONGER required to convert SavedModel checkpoints to safetensors!
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

from decimer_torch.tf_bundle import convert_savedmodel_to_safetensors

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TF_PYTHON = Path(os.environ.get("DECIMER_TF_PYTHON", sys.executable))
DEFAULT_MODELS_ROOT = Path(
    os.environ.get(
        "DECIMER_MODELS_ROOT",
        Path(os.environ.get("PYSTOW_HOME", Path.home() / ".data")) / "DECIMER-V2",
    )
)


def _extract_vocab_with_tf(tf_python: Path, model_dir: Path, vocab_out: Path) -> None:
    code = (
        "import json, pickle, sys; "
        "from pathlib import Path; "
        "exec('try:\\n import keras.preprocessing.text\\nexcept ImportError:\\n import tf_keras.preprocessing.text as t; sys.modules.setdefault(\"keras.preprocessing\", sys.modules[\"tf_keras.preprocessing\"]); sys.modules[\"keras.preprocessing.text\"]=t'); "
        f"md = Path({str(model_dir)!r}); "
        "tok = pickle.load(open(md/'assets'/'tokenizer_SMILES.pkl','rb')); "
        "ml = int(pickle.load(open(md/'assets'/'max_length.pkl','rb'))); "
        "data = {'max_length': ml, 'vocab_size': len(tok.word_index), 'start_token_id': int(tok.word_index['<start>']), 'end_token_id': int(tok.word_index['<end>']), 'unk_token_id': int(tok.word_index['<unk>']), 'word_index': {str(k): int(v) for k,v in tok.word_index.items()}, 'index_word': {str(k): str(v) for k,v in tok.index_word.items()}}; "
        f"Path({str(vocab_out)!r}).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')"
    )
    subprocess.run([str(tf_python), "-c", code], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert DECIMER SavedModels to safetensors (zero-TF)")
    parser.add_argument("--models-root", type=Path, default=DEFAULT_MODELS_ROOT)
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "weights")
    parser.add_argument("--assets-dir", type=Path, default=ROOT / "assets")
    parser.add_argument("--tf-python", type=Path, default=DEFAULT_TF_PYTHON)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--refresh-vocab", action="store_true")
    args = parser.parse_args()

    printed_dir = args.models_root / "DECIMER_model"
    hand_dir = args.models_root / "DECIMER_HandDrawn_model"
    vocab_out = args.assets_dir / "vocab_smiles.json"

    if args.refresh_vocab or not vocab_out.is_file():
        _extract_vocab_with_tf(args.tf_python, printed_dir, vocab_out)
        print(f"Wrote {vocab_out}")

    print("Converting Printed DECIMER_model (zero-TF)...")
    printed_info = convert_savedmodel_to_safetensors(
        printed_dir,
        args.weights_dir / "decimer_v2.safetensors",
        None if args.no_bf16 else args.weights_dir / "decimer_v2_bf16.safetensors",
    )

    print("Converting HandDrawn DECIMER_HandDrawn_model (zero-TF)...")
    hand_info = convert_savedmodel_to_safetensors(
        hand_dir,
        args.weights_dir / "decimer_handdrawn.safetensors",
        None if args.no_bf16 else args.weights_dir / "decimer_handdrawn_bf16.safetensors",
    )

    model_card = {
        "name": "decimer-torch",
        "upstream_version": "DECIMER 2.7.1–2.8.1",
        "architecture": {
            "encoder": "efficientnetv2-m (headless, 57 blocks, input 512x512x3 -> 256x512)",
            "decoder": {
                "num_layers": 6,
                "d_model": 512,
                "num_heads": 8,
                "dff": 2048,
                "vocab_size": 156,
                "max_len": 302,
                "layer_norm_eps": 1e-6,
            },
            "active_tensors": 1115,
            "skipped_unused_head_tensors": 7,
        },
        "upstream_urls": {
            "DECIMER": "https://zenodo.org/record/8300489/files/models.zip",
            "DECIMER_HandDrawn": "https://zenodo.org/records/10781330/files/DECIMER_HandDrawn_model.zip",
        },
        "weights": {
            "printed": printed_info,
            "hand_drawn": hand_info,
        },
    }
    card_path = args.assets_dir / "model_card.json"
    card_path.write_text(json.dumps(model_card, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {card_path}")


if __name__ == "__main__":
    main()
