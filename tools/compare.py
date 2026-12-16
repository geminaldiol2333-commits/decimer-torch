#!/usr/bin/env python3
"""Parity and performance benchmark comparing decimer-torch (CUDA Graph, eager KV, Beam) vs TF."""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import torch

from decimer_torch import load_model, predict_batch, predict_top_k
from decimer_torch.preprocess import preprocess_image

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_DIR = ROOT / "tests" / "golden"


def _bench_mode(
    paths: list[str],
    refs: list[str],
    *,
    device: str,
    dtype: str,
    use_cache: bool,
    use_cuda_graph: bool,
    batch_size: int,
    label: str,
) -> dict:
    t_load0 = time.perf_counter()
    model = load_model(hand_drawn=False, device=device, dtype=dtype)
    if device == "cuda":
        torch.cuda.synchronize()
    load_s = time.perf_counter() - t_load0

    # Warmup (triggers CUDA Graph capture for batch_size)
    _ = predict_batch(
        paths[: min(len(paths), batch_size)],
        batch_size=batch_size,
        device=device,
        dtype=dtype,
        use_cache=use_cache,
        use_cuda_graph=use_cuda_graph,
    )
    if device == "cuda":
        torch.cuda.synchronize()

    # Full end-to-end (CPU preprocess + GPU/CPU inference)
    t0 = time.perf_counter()
    preds = predict_batch(
        paths,
        batch_size=batch_size,
        device=device,
        dtype=dtype,
        use_cache=use_cache,
        use_cuda_graph=use_cuda_graph,
    )
    if device == "cuda":
        torch.cuda.synchronize()
    total_s = time.perf_counter() - t0

    # Pure model inference latency on batch_size=1 (mean over first 10 items)
    per_img_infer_ms = []
    if batch_size == 1:
        tensors = [preprocess_image(p).unsqueeze(0) for p in paths[:10]]
        for t in tensors:
            if device == "cuda":
                torch.cuda.synchronize()
            ti0 = time.perf_counter()
            model.generate(t, use_cache=use_cache, use_cuda_graph=use_cuda_graph)
            if device == "cuda":
                torch.cuda.synchronize()
            per_img_infer_ms.append((time.perf_counter() - ti0) * 1000.0)

    exact = sum(1 for p, r in zip(preds, refs) if p == r)
    mismatches = [
        {"idx": i, "got": p, "ref": r}
        for i, (p, r) in enumerate(zip(preds, refs))
        if p != r
    ]
    res = {
        "label": label,
        "device": device,
        "dtype": dtype,
        "use_cache": use_cache,
        "use_cuda_graph": use_cuda_graph,
        "batch_size": batch_size,
        "n_images": len(paths),
        "exact_matches": exact,
        "match_rate_pct": round(100.0 * exact / len(paths), 2),
        "load_s": round(load_s, 3),
        "total_e2e_s": round(total_s, 3),
        "ms_per_img_e2e": round(1000.0 * total_s / len(paths), 2),
        "throughput_img_s": round(len(paths) / total_s, 2),
        "mismatches": mismatches[:5],
    }
    if per_img_infer_ms:
        res["mean_infer_ms"] = round(statistics.mean(per_img_infer_ms), 2)
        res["median_infer_ms"] = round(statistics.median(per_img_infer_ms), 2)
    return res


def main() -> None:
    manifest = json.loads((GOLDEN_DIR / "e2e_manifest.json").read_text(encoding="utf-8"))
    tf_base = json.loads((GOLDEN_DIR / "tf_baseline.json").read_text(encoding="utf-8"))

    tf_times = [s["total_s"] for s in tf_base["printed_samples"]]
    print("=== TF 2.15 CPU Baseline (10 golden images) ===")
    print(
        f"  load={tf_base['printed_load_s']:.2f}s  "
        f"mean={statistics.mean(tf_times)*1000:.1f}ms/img  "
        f"median={statistics.median(tf_times)*1000:.1f}ms/img  "
        f"({1.0/statistics.mean(tf_times):.2f} img/s)"
    )

    printed = manifest["printed"]
    paths = [x["image_path"] for x in printed]
    refs = [x["tf_smiles"] for x in printed]

    hand = manifest["hand_drawn"]
    h_paths = [x["image_path"] for x in hand]
    h_refs = [x["tf_smiles"] for x in hand]

    results = [
        _bench_mode(paths[:20], refs[:20], device="cuda", dtype="fp32", use_cache=True, use_cuda_graph=False, batch_size=1, label="CUDA fp32 (eager KV, b=1, n=20)"),
        _bench_mode(paths, refs, device="cuda", dtype="fp32", use_cache=True, use_cuda_graph=True, batch_size=1, label="CUDA fp32 (CUDA Graph, b=1, n=100)"),
        _bench_mode(paths, refs, device="cuda", dtype="fp32", use_cache=True, use_cuda_graph=True, batch_size=16, label="CUDA fp32 (CUDA Graph, b=16, n=100)"),
        _bench_mode(paths, refs, device="cuda", dtype="bf16", use_cache=True, use_cuda_graph=True, batch_size=1, label="CUDA bf16 (CUDA Graph, b=1, n=100)"),
        _bench_mode(paths, refs, device="cuda", dtype="bf16", use_cache=True, use_cuda_graph=True, batch_size=16, label="CUDA bf16 (CUDA Graph, b=16, n=100)"),
        _bench_mode(paths[:10], refs[:10], device="cpu", dtype="fp32", use_cache=True, use_cuda_graph=False, batch_size=1, label="CPU fp32 (KV-cache, b=1, n=10)"),
    ]

    # Beam search (beam_size=3, n=20)
    _ = predict_top_k(paths[0], beam_size=3, device="cuda", dtype="fp32")
    torch.cuda.synchronize()
    t_b0 = time.perf_counter()
    beam_top1, beam_top3 = 0, 0
    for p, r in zip(paths[:20], refs[:20]):
        cands = predict_top_k(p, beam_size=3, device="cuda", dtype="fp32")
        smis = [c[0] for c in cands]
        if smis and smis[0] == r:
            beam_top1 += 1
        if r in smis:
            beam_top3 += 1
    torch.cuda.synchronize()
    beam_ms = (time.perf_counter() - t_b0) * 1000.0 / 20.0

    h_preds = predict_batch(h_paths, hand_drawn=True, batch_size=15, device="cuda", dtype="fp32")
    h_exact = sum(1 for p, r in zip(h_preds, h_refs) if p == r)

    print("\n=== PyTorch Benchmark & Parity Summary ===")
    for r in results:
        infer_str = f"infer={r['mean_infer_ms']:.1f}ms " if "mean_infer_ms" in r else ""
        print(
            f"  {r['label']:38s} | exact {r['exact_matches']:3d}/{r['n_images']:3d} ({r['match_rate_pct']:6.2f}%) "
            f"| e2e={r['ms_per_img_e2e']:6.1f}ms/img {infer_str}| {r['throughput_img_s']:6.2f} img/s"
        )
    print(f"  CUDA fp32 (Beam=3, n=20)               | Top-1 {beam_top1}/20, Top-3 {beam_top3}/20 | e2e={beam_ms:.1f}ms/img")
    print(f"  HandDrawn CUDA fp32 (CUDA Graph, b=15) | exact {h_exact:3d}/{len(h_refs):3d}")

    out_path = GOLDEN_DIR / "benchmark_results.json"
    out_path.write_text(
        json.dumps(
            {
                "tf_baseline": tf_base,
                "pytorch_runs": results,
                "beam3_n20": {"top1": beam_top1, "top3": beam_top3, "ms_per_img_e2e": round(beam_ms, 2)},
                "handdrawn_exact": f"{h_exact}/{len(h_refs)}",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
