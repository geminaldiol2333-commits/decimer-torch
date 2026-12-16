"""Keras-free SMILES tokenizer backed by assets/vocab_smiles.json."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Tuple

from decimer_torch import smiles as smiles_codec


def _default_vocab_path() -> Path:
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "assets" / "vocab_smiles.json",
        pkg_dir.parent.parent / "assets" / "vocab_smiles.json",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        "vocab_smiles.json not found. Run tools/export_weights.py first."
    )


class SmilesTokenizer:
    """Tokenizer matching DECIMER's serialized Keras Tokenizer."""

    def __init__(self, vocab_path: str | Path | None = None) -> None:
        path = Path(vocab_path) if vocab_path is not None else _default_vocab_path()
        data = json.loads(path.read_text(encoding="utf-8"))
        self.max_length: int = int(data["max_length"])
        self.vocab_size: int = int(data["vocab_size"])
        self.start_token_id: int = int(data["start_token_id"])
        self.end_token_id: int = int(data["end_token_id"])
        self.unk_token_id: int = int(data.get("unk_token_id", 1))
        self.word_index: dict[str, int] = {
            str(k): int(v) for k, v in data["word_index"].items()
        }
        self.index_word: dict[int, str] = {
            int(k): str(v) for k, v in data["index_word"].items()
        }

    def detokenize(self, token_ids: Iterable[int]) -> str:
        """Convert predicted token IDs to final SMILES string."""
        tokens: List[str] = []
        for idx in token_ids:
            i = int(idx)
            if i == 0:
                continue
            tok = self.index_word.get(i, "")
            if tok in ("<start>", "<end>"):
                if tok == "<end>" and tokens:
                    break
                continue
            tokens.append(tok)
        return smiles_codec.decoder("".join(tokens))

    def detokenize_with_confidence(
        self,
        token_ids: Iterable[int],
        confidences: Iterable[float],
    ) -> List[Tuple[str, float]]:
        """Return [(decoded_token, confidence), ...] excluding <start> and <end>."""
        ids = [int(i) for i in token_ids]
        confs = [float(c) for c in confidences]
        out: List[Tuple[str, float]] = []
        for i, c in zip(ids, confs):
            if i == 0:
                continue
            tok = self.index_word.get(i)
            if tok is None or tok == "<start>":
                continue
            if tok == "<end>":
                break
            out.append((smiles_codec.decoder(tok), c))
        return out
