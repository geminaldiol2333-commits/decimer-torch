"""Command-line interface for decimer-torch."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

from decimer_torch import predict_batch, predict_top_k

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".heic", ".heif"}


def _collect_inputs(paths: List[str]) -> List[Path]:
    files: List[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and child.suffix.lower() in IMAGE_EXTS:
                    files.append(child)
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"Input path not found: {raw}")
    return files


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="decimer-torch",
        description="Optical Chemical Structure Recognition (DECIMER 2.7.1–2.8.1 in pure PyTorch)",
    )
    parser.add_argument("paths", nargs="+", help="Image file(s) or directory of images")
    parser.add_argument("--hand-drawn", action="store_true", help="Use HandDrawn weights")
    parser.add_argument("--confidence", action="store_true", help="Include per-token confidences")
    parser.add_argument("--device", default=None, help="Target device (e.g. cuda, cpu)")
    parser.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--beam-size", type=int, default=1, help="Beam width (default 1 = greedy)")
    parser.add_argument("--top-k", action="store_true", help="Print all deduplicated beam candidates")
    parser.add_argument("--no-cache", action="store_true", help="Disable decoder KV-cache")
    parser.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph decoding")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    images = _collect_inputs(args.paths)
    if not images:
        print("No matching image files found.", file=sys.stderr)
        return 1

    if args.top_k and args.beam_size > 1:
        records = []
        for path in images:
            cands = predict_top_k(
                path,
                beam_size=args.beam_size,
                confidence=args.confidence,
                hand_drawn=args.hand_drawn,
                device=args.device,
                dtype=args.dtype,
            )
            if args.json:
                items = []
                for c in cands:
                    if args.confidence:
                        smi, sc, confs = c
                        items.append(
                            {
                                "smiles": smi,
                                "score": float(sc),
                                "confidences": [[tok, float(cf)] for tok, cf in confs],
                            }
                        )
                    else:
                        smi, sc = c
                        items.append({"smiles": smi, "score": float(sc)})
                records.append({"path": str(path), "candidates": items})
            else:
                if len(images) > 1:
                    print(f"==> {path} <==")
                for idx, c in enumerate(cands, 1):
                    smi, sc = c[0], c[1]
                    print(f"[{idx}] ({sc:.4f}) {smi}")
        if args.json:
            print(json.dumps(records, ensure_ascii=False, indent=2))
        return 0

    preds = predict_batch(
        images,
        confidence=args.confidence,
        hand_drawn=args.hand_drawn,
        batch_size=args.batch_size,
        device=args.device,
        dtype=args.dtype,
        use_cache=not args.no_cache,
        use_cuda_graph=not args.no_cuda_graph,
        beam_size=args.beam_size,
    )

    if args.json:
        records = []
        for path, pred in zip(images, preds):
            if args.confidence:
                smi, confs = pred
                records.append(
                    {
                        "path": str(path),
                        "smiles": smi,
                        "confidences": [[tok, float(c)] for tok, c in confs],
                    }
                )
            else:
                records.append({"path": str(path), "smiles": pred})
        print(json.dumps(records, ensure_ascii=False, indent=2))
        return 0

    single = len(images) == 1
    for path, pred in zip(images, preds):
        if args.confidence:
            smi, confs = pred
            avg_c = sum(c for _, c in confs) / max(1, len(confs))
            if single:
                print(smi)
                for tok, c in confs:
                    print(f"  {tok}\t{c:.6f}")
            else:
                print(f"{path}\t{smi}\tmean_conf={avg_c:.4f}")
        else:
            if single:
                print(pred)
            else:
                print(f"{path}\t{pred}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
