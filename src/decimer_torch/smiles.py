"""SMILES token encoding/decoding helpers ported from DECIMER/utils.py."""
from __future__ import annotations

import re

_PATTERN = re.compile(r"R([0-9]*)|X([0-9]*)|Y([0-9]*)|Z([0-9]*)")
_ADD_SPACE_RE = re.compile(r"^(\W+)|(\W+)$")


def split_and_modify_atoms(smiles: str) -> str:
    """Split SMILES into characters while keeping multi-character lowercase atom tails joined."""
    splitted = list(smiles)
    return re.sub(r"\s+(?=[a-z])", "", " ".join(map(str, splitted)))


def _replacer(match: re.Match[str]) -> str:
    part = match.group(0)
    return (
        part.replace("1", "!")
        .replace("2", "$")
        .replace("3", "^")
        .replace("4", "<")
        .replace("5", ">")
        .replace("6", "?")
        .replace("7", "£")
        .replace("8", "¢")
        .replace("9", "€")
        .replace("0", "§")
    )


def _add_space(match: re.Match[str]) -> str:
    if match.group(1) is not None:
        return f"{match.group(1)} "
    return f" {match.group(2)}"


def encoder(smiles: str) -> str:
    """Encode SMILES string into DECIMER space-separated token format."""
    replaced = _PATTERN.sub(_replacer, smiles)
    splitted = split_and_modify_atoms(replaced)
    return " ".join(_ADD_SPACE_RE.sub(_add_space, word) for word in splitted.split())


def decoder(predictions: str) -> str:
    """Decode DECIMER R/X/Y/Z digit placeholder symbols back to ASCII digits."""
    return (
        predictions.replace("!", "1")
        .replace("$", "2")
        .replace("^", "3")
        .replace("<", "4")
        .replace(">", "5")
        .replace("?", "6")
        .replace("£", "7")
        .replace("¢", "8")
        .replace("€", "9")
        .replace("§", "0")
    )
