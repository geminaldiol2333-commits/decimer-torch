#!/usr/bin/env python3
"""Segmented inference timing for decimer-torch.

The published README table was measured on an RTX PRO 4000 Blackwell and is not
a baseline for this machine. This script times the local device. It does not
download weights and it does not read tests/golden unless --golden is passed.

Synthetic images are drawn in a temporary directory and are not part of the
repository. They are not chemical ground truth; token length is whatever the
loaded model emits, and a low-contrast disk often runs until the 302-token cap.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import tempfile
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw
from torch.utils.flop_counter import FlopCounterMode

from decimer_torch import load_model, predict_SMILES, predict_batch
from decimer_torch.preprocess import preprocess_image


def _draw_molecule(path: Path, width: int, height: int) -> None:
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    cx, cy = width // 2, height // 2
    radius = max(8, min(width, height) // 5)
    points = []
    for i in range(6):
        angle = math.pi * (i / 3.0 + 0.5)
        points.append((cx + radius * math.cos(angle), cy + radius * math.sin(angle)))
    width_px = max(2, min(width, height) // 80)
    draw.line(points + [points[0]], fill=(0, 0, 0), width=width_px)
    draw.line([points[0], (points[0][0] + radius, points[0][1] - radius)], fill=(0, 0, 0), width=width_px)
    image.save(path)


def _draw_stress(path: Path) -> None:
    """Low-contrast disk. Printed weights often decode this to the length cap."""
    image = Image.new("RGB", (300, 300), (180, 180, 180))
    ImageDraw.Draw(image).ellipse([40, 40, 200, 200], fill=(40, 40, 40))
    image.save(path)


def _warm_stats(samples_ms: list[float]) -> dict[str, float]:
    """Drop the first repeat. It is not process-cold; weights are already loaded."""
    warm = samples_ms[1:] if len(samples_ms) > 1 else samples_ms
    return {
        "first_repeat_ms": samples_ms[0],
        "n_warm": len(warm),
        "mean_ms": statistics.mean(warm),
        "stdev_ms": statistics.pstdev(warm) if len(warm) > 1 else 0.0,
        "min_ms": min(warm),
        "max_ms": max(warm),
    }


def _time_call(fn, repeats: int) -> list[float]:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return samples


def _encoder_gflops(model, tensor: torch.Tensor) -> float:
    with torch.inference_mode():
        with FlopCounterMode(display=False) as counter:
            model.encode(tensor)
    return counter.get_total_flops() / 1e9


def main() -> None:
    parser = argparse.ArgumentParser(description="Segmented decimer-torch inference timing")
    parser.add_argument("--device", default=None, help="cpu, cuda, or omit for auto")
    parser.add_argument("--dtype", default="fp32", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--repeats", type=int, default=6, help="Timed repeats per image, including one cold call")
    parser.add_argument("--golden", action="store_true", help="Also time tests/golden/e2e_manifest.json if present")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    cuda = torch.cuda.is_available()
    device = args.device
    if device is None:
        device = "cuda" if cuda else "cpu"
    if device == "cuda" and not cuda:
        raise SystemExit("CUDA was requested but torch.cuda.is_available() is False. Not inventing GPU timings.")

    report: dict = {
        "torch": torch.__version__,
        "cuda_available": cuda,
        "cuda_timed": bool(device == "cuda" and cuda),
        "device": device,
        "dtype": args.dtype,
        "repeats_per_measurement": args.repeats,
        "threads": torch.get_num_threads(),
        "notes": [
            "cold_load_s is weight load only, before any image.",
            "Image timings are warm: weights are loaded and one untimed predict already ran. first_repeat_ms is excluded from the mean.",
            "predict_SMILES time includes image decode, preprocessing, encoder, greedy decode, and detokenize.",
            "decode_estimate_ms = generate_ms - encode_ms on an already-preprocessed tensor (warm means).",
            "Synthetic images are not the OCSR-complex set used in the README Blackwell table.",
            "GPU numbers from README were not remeasured when cuda_timed is false.",
        ],
    }
    if not cuda:
        report["notes"].append("CUDA path was not run on this machine.")

    t_load = time.perf_counter()
    try:
        model = load_model(hand_drawn=False, device=device, dtype=args.dtype)
    except Exception as exc:
        report["weights_error"] = f"{type(exc).__name__}: {exc}"
        text = json.dumps(report, indent=2)
        print(text)
        if args.json_out:
            args.json_out.write_text(text + "\n", encoding="utf-8")
        raise SystemExit(2) from exc
    if device == "cuda":
        torch.cuda.synchronize()
    report["cold_load_s"] = time.perf_counter() - t_load

    with tempfile.TemporaryDirectory(prefix="decimer_bench_") as tmp:
        root = Path(tmp)
        specs = [(160, 120), (512, 512), (800, 600), (1600, 1200)]
        paths = []
        for w, h in specs:
            path = root / f"mol_{w}x{h}.png"
            _draw_molecule(path, w, h)
            paths.append(path)
        stress = root / "stress_low_contrast.png"
        _draw_stress(stress)
        paths.append(stress)

        # One forward so flop counting and cache warmup are outside the paired means.
        sample = preprocess_image(paths[1]).unsqueeze(0)
        gflops = _encoder_gflops(model, sample)
        report["encoder_gflops_batch1"] = gflops

        per_image = []
        for path in paths:
            smiles, conf = predict_SMILES(path, confidence=True, device=device, dtype=args.dtype)
            e2e = _time_call(
                lambda path=path: predict_SMILES(path, confidence=True, device=device, dtype=args.dtype),
                args.repeats,
            )
            pre = _time_call(lambda path=path: preprocess_image(path), args.repeats)
            tensor = preprocess_image(path).unsqueeze(0)

            def encode(tensor=tensor):
                with torch.inference_mode():
                    model.encode(tensor)
                if device == "cuda":
                    torch.cuda.synchronize()

            def generate(tensor=tensor):
                with torch.inference_mode():
                    model.generate(tensor, use_cache=True, use_cuda_graph=(device == "cuda"))
                if device == "cuda":
                    torch.cuda.synchronize()

            encode()
            generate()
            enc_stats = _warm_stats(_time_call(encode, args.repeats))
            gen_stats = _warm_stats(_time_call(generate, args.repeats))
            e2e_stats = _warm_stats(e2e)
            pre_stats = _warm_stats(pre)
            row = {
                "image": path.name,
                "pixels": f"{Image.open(path).size[0]}x{Image.open(path).size[1]}",
                "smiles": smiles,
                "n_tokens": len(conf),
                "e2e_predict_SMILES": e2e_stats,
                "preprocess": pre_stats,
                "encode": enc_stats,
                "generate_includes_encode": gen_stats,
                "decode_estimate_ms": gen_stats["mean_ms"] - enc_stats["mean_ms"],
            }
            if enc_stats["mean_ms"] > 0:
                row["encoder_gflops_per_s"] = gflops / (enc_stats["mean_ms"] / 1000.0)
            per_image.append(row)
            print(
                f"{path.name:28s} tokens={len(conf):3d}  "
                f"e2e {e2e_stats['mean_ms']:.1f}±{e2e_stats['stdev_ms']:.1f} ms  "
                f"pre {pre_stats['mean_ms']:.1f}±{pre_stats['stdev_ms']:.1f}  "
                f"enc {enc_stats['mean_ms']:.1f}±{enc_stats['stdev_ms']:.1f}  "
                f"dec~ {row['decode_estimate_ms']:.1f}"
            )

        report["images"] = per_image
        if per_image:
            enc = per_image[1]["encode"]["mean_ms"]
            report["ceiling"] = {
                "encoder_gflops": gflops,
                "encoder_ms_512": enc,
                "encoder_gflops_per_s": per_image[1].get("encoder_gflops_per_s"),
                "comment": (
                    "EfficientNetV2-M at 512px is about 56 GFLOP. On a small CPU that "
                    "rate is already a large fraction of fp32 throughput, so encoder "
                    "fp32 cannot approach a 100x cut without a different model or a "
                    "faster device. Decoder steps stream the full transformer weights "
                    "once per token and sit near DRAM bandwidth; sequence length, not "
                    "Python, dominates long SMILES."
                ),
            }

        batch_paths = paths[:4]
        def run_batch(batch_size: int):
            predict_batch(batch_paths, batch_size=batch_size, device=device, dtype=args.dtype)
            if device == "cuda":
                torch.cuda.synchronize()

        run_batch(1)
        batch_rows = []
        for batch_size in (1, 4):
            stats = _warm_stats(_time_call(lambda batch_size=batch_size: run_batch(batch_size), max(3, args.repeats // 2)))
            stats["batch_size"] = batch_size
            stats["n_images"] = len(batch_paths)
            stats["ms_per_image"] = stats["mean_ms"] / len(batch_paths)
            batch_rows.append(stats)
            print(
                f"batch {batch_size} x {len(batch_paths)} images  "
                f"total {stats['mean_ms']:.1f}±{stats['stdev_ms']:.1f} ms  "
                f"per image {stats['ms_per_image']:.1f}"
            )
        report["batch"] = batch_rows

    if args.golden:
        manifest = Path(__file__).resolve().parent.parent / "tests" / "golden" / "e2e_manifest.json"
        if not manifest.is_file():
            report["golden"] = "not present"
        else:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            golden_paths = [item["image_path"] for item in data["printed"]]
            start = time.perf_counter()
            predict_batch(golden_paths, batch_size=1, device=device, dtype=args.dtype)
            report["golden"] = {
                "n": len(golden_paths),
                "batch_size": 1,
                "total_s": time.perf_counter() - start,
            }

    text = json.dumps(report, indent=2)
    print(text)
    if args.json_out:
        args.json_out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
