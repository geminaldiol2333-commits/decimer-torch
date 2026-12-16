# decimer-torch

**DECIMER 2.7.1–2.8.1 in pure PyTorch + CUDA 13.0** — zero TensorFlow dependency, native Windows & Linux GPU inference, CUDA Graph acceleration, Beam Search (`predict_top_k`), zero-TF SavedModel bundle conversion, and exact numerical parity with the official TensorFlow SavedModels.

Supports both **Printed (`DECIMER_model`)** and **HandDrawn (`DECIMER_HandDrawn_model`)** weights in `safetensors`.

---

## Features

- **Zero TensorFlow at runtime AND conversion time**:
  - Runtime uses only `torch`, `safetensors`, `Pillow`, `opencv-python-headless`, and `numpy`.
  - Built-in pure-Python TensorFlow Checkpoint v2 bundle parser (`decimer_torch.tf_bundle`) reads LevelDB SSTable `variables.index` + `TrackableObjectGraph` + `variables.data-*-of-*` directly into `safetensors`, bit-for-bit identical across all 1,115 active tensors (`77,874,000` parameters/buffers).
- **DECIMER 2.8.1 API parity**: lazy loading on import (no model download/load on `import decimer_torch`), plus `load_models(printed=True, hand_drawn=False)`, `predict_SMILES`, `predict_smiles`, `predict_batch`, and `decimer-torch` CLI.
- **CUDA Graph KV-cache decoder**: captures the static-shape autoregressive step into `torch.cuda.CUDAGraph`, cutting single-image CUDA `fp32` inference latency by **4.3×** vs eager KV-cache (and **13.0×** end-to-end throughput at `batch_size=16` vs TF CPU) with **100/100** exact SMILES parity.
- **Beam Search (`predict_top_k`)**: KV-cached beam search returns deduplicated Top-K SMILES candidates sorted by log-probability (e.g., recovering the C9 carbonyl on 10-deacetylbaccatin missed by greedy decoding).
- **Drop-in DECIMER replacement**: fast in-process CUDA inference with Top-K beam candidates and zero TensorFlow runtime overhead.

---

## Installation

### From GitHub (with `uv` or `pip`)

```bash
pip install "git+https://github.com/geminaldiol2333-commits/decimer-torch.git"
```

Or clone and install in editable mode using `uv`:

```bash
git clone https://github.com/geminaldiol2333-commits/decimer-torch.git
cd decimer-torch
uv venv --python 3.12
uv pip install --index-url https://download.pytorch.org/whl/cu130 torch
uv pip install -e ".[dev]"
```

Optional HEIC/HEIF image support:

```bash
uv pip install -e ".[heif]"
```

---

## Weights & Zero-TF Conversion

Weights are resolved automatically in order:
1. Explicit `weights_path` argument
2. `DECIMER_TORCH_WEIGHTS` / `DECIMER_TORCH_HANDDRAWN_WEIGHTS`
3. `DECIMER_TORCH_WEIGHTS_DIR` → repo `weights/` → `%LOCALAPPDATA%/decimer-torch/weights` (or `~/.cache/decimer-torch/weights`)
4. Existing upstream SavedModels under `$PYSTOW_HOME/DECIMER-V2` or `~/.data/DECIMER-V2` (auto-converted to `safetensors` in ~1–2s with **zero TensorFlow**)
5. Automatic download on first use (`auto_download=True` by default) to fetch official Zenodo archives (`10.5281/zenodo.8300489`, `10.5281/zenodo.10781330`) and convert them into `safetensors`.

To convert local SavedModels explicitly:

```bash
python tools/export_weights.py --models-root /path/to/DECIMER-V2
```

---

## Python API

```python
from decimer_torch import (
    load_models,
    predict_SMILES,
    predict_smiles,
    predict_batch,
    predict_top_k,
    load_model,
)

# DECIMER 2.8.1 compatible lazy/eager loading
load_models(printed=True, hand_drawn=False)

# 1. Single image (printed, CUDA Graph fp32 by default)
smiles = predict_smiles("molecule.png")

# 2. Drop-in alias with per-token confidences
smiles, token_confidences = predict_SMILES("molecule.png", confidence=True)

# 3. Hand-drawn structure
smiles = predict_smiles("sketch.png", hand_drawn=True)

# 4. Top-K beam search candidates
top3 = predict_top_k("complex_cage.png", beam_size=3)  # [(smiles, score), ...]

# 5. Batched GPU inference
results = predict_batch(["a.png", "b.png", "c.png"], batch_size=16, device="cuda", dtype="fp32")
```

> **Precision note (`fp32` vs `bf16`)**: `fp32` disables TF32 on CUDA by default (`allow_tf32=False`) to achieve **100%** exact SMILES parity with TensorFlow DECIMER 2.7.1–2.8.1. `bf16` increases throughput further at the cost of occasional stereochemical/long-chain differences (~88–89% exact match on hard natural products).

---

## CLI Usage

```powershell
# Single image
decimer-torch path/to/mol.png

# Per-token confidences in JSON
decimer-torch path/to/mol.png --confidence --json

# Top-3 beam candidates
decimer-torch path/to/mol.png --beam-size 3 --top-k --json

# Batch directory with HandDrawn model
decimer-torch path/to/dir/ --hand-drawn --batch-size 16 --dtype fp32
```

---

## Parity & Benchmarks

Measured on **NVIDIA RTX PRO 4000 Blackwell** (CUDA 13.0, PyTorch `2.14.1+cu130`) vs official **TensorFlow 2.15.0 CPU** (`decimer==2.7.1`, model-identical to `2.8.1`) across 100 printed structures from `OCSR-complex` and 15 hand-drawn evaluations:

| Backend / Mode | Exact SMILES Match | Cold Load | Model Infer / Img | Mean E2E / Img | Throughput |
|---|---:|---:|---:|---:|---:|
| TF 2.15.0 CPU (`SavedModel`, n=10 golden) | reference | 14.35 s | — | 2547.7 ms | 0.39 img/s |
| `decimer-torch` CPU `fp32` (KV-cache, `b=1`, n=10) | **10 / 10 (100.0%)** | **0.33 s** | 469.5 ms | 521.1 ms | 1.92 img/s |
| `decimer-torch` CUDA `fp32` (eager KV, `b=1`, n=20) | **20 / 20 (100.0%)** | 0.50 s | 895.7 ms | 1001.6 ms | 1.00 img/s |
| `decimer-torch` CUDA `fp32` (**CUDA Graph**, `b=1`, n=100) | **100 / 100 (100.0%)** | 0.50 s | **209.6 ms** | **356.8 ms** | **2.80 img/s** |
| `decimer-torch` CUDA `fp32` (**CUDA Graph**, `b=16`, n=100) | **100 / 100 (100.0%)** | 0.50 s | — | **196.3 ms** | **5.09 img/s** |
| `decimer-torch` CUDA `bf16` (CUDA Graph, `b=1`, n=100) | 89 / 100 (89.0%) | 0.96 s | 126.5 ms | 343.4 ms | 2.91 img/s |
| `decimer-torch` CUDA `bf16` (CUDA Graph, `b=16`, n=100) | 88 / 100 (88.0%) | 0.96 s | — | **169.7 ms** | **5.89 img/s** |
| `decimer-torch` CUDA `fp32` (Beam=3, n=20) | Top-1 17/20, Top-3 18/20 | 0.50 s | — | 409.7 ms | 2.44 img/s |
| `decimer-torch` HandDrawn CUDA `fp32` (`b=15`, n=15) | **15 / 15 (100.0%)** | — | — | — | — |

The table above is the published Blackwell RTX PRO 4000 measurement. It is not a baseline for other machines, and this repository does not re-time that GPU here.

### CPU ceiling (fp32, no CUDA)

On a 4-vCPU Intel Xeon, PyTorch `2.15.0+cpu`, official Zenodo fp32 weights, warm calls (model already loaded; first repeat dropped; n=7 unless noted):

| Stage | Time | What limits it |
|---|---:|---|
| Cold weight load | 0.67 s | Reading the safetensors file. Not part of the warm number. |
| Preprocess, 512×512 synthetic | 13.9 ms → **10.8 ms** | PNG decode plus the DECIMER filter chain |
| Preprocess, 1600×1200 synthetic | 69.5±1.6 ms → **32.4±0.8 ms** (2.1×) | Same chain; the old contrast LUT indexed the whole frame in NumPy |
| Encoder, batch 1, 512px | **190±2 ms** (~56 GFLOP, ~300 GFLOP/s) | EfficientNetV2-M fp32 conv. Already most of a 4-core fp32 budget |
| Decoder | **~2.1 ms/token**, flat from step 15 to step 280 | Each step reads the transformer weights once. A 1 GB copy on this VM is ~22 GB/s |
| Warm `predict_SMILES`, 512×512, 11 tokens | ~350 ms (before 357±10, after 336±10) | Encoder, not preprocessing |
| Warm `predict_SMILES`, 1600×1200, 12 tokens | 434±38 ms → 361±9 ms | ~37 ms of that drop is the preprocess change; the baseline spread was ±38 ms |
| Warm `predict_SMILES`, 302-token stress image | ~1.0 s | Decoder. Preprocess is ~12 ms either way |

A 100× cut of the warm fp32 path would need the 512px call to land near 3–4 ms. That is below the encoder's fp32 arithmetic on this CPU, so it was not approached. Default fp32 still runs the full preprocess, the full encoder, and greedy decode until `<end>` or 302 tokens. `bf16`, TF32, and a lower resolution were not turned on: they are different numeric paths, and the table above already shows bf16 losing exact SMILES.

`python tools/bench_infer.py --device cpu --dtype fp32` prints the same split on the machine you run it on. CUDA is reported as not measured when `torch.cuda.is_available()` is false.

---

## Verification Tests

Run the test suite (`test_unit.py` runs offline without weights; golden parity tests run when `tests/golden/` and local SavedModels are present):

```bash
pytest -v
```

To re-run parity/speed benchmarks (requires `tests/golden/e2e_manifest.json`):

```bash
python tools/compare.py
```

Segmented timing that does not need the golden set (synthetic images, local device only):

```bash
python tools/bench_infer.py --device cpu --dtype fp32 --repeats 6
```

---

## Project Layout

```text
decimer-torch/
├─ pyproject.toml
├─ README.md
├─ src/decimer_torch/
│  ├─ __init__.py       # Lazy cache, load_models (2.8.1), predict_smiles, predict_top_k, predict_batch
│  ├─ tf_bundle.py      # Zero-TF LevelDB SSTable + protobuf SavedModel bundle reader & converter
│  ├─ preprocess.py     # Exact DECIMER decode_image + TF C++ Gaussian antialias resize
│  ├─ effnetv2.py       # EfficientNetV2-M backbone (57 blocks, TF SAME padding)
│  ├─ decoder.py        # 6-layer post-LN Transformer + KV-cache + CUDAGraphStepRunner
│  ├─ model.py          # DECIMERModel + greedy / CUDA Graph / beam search generation
│  ├─ tokenizer.py      # JSON vocabulary + detokenize_with_confidence
│  ├─ smiles.py         # R/X/Y/Z digit placeholder codec
│  ├─ weights.py        # Safetensors resolver, zero-TF local converter, & strict state_dict loader
│  └─ cli.py            # `decimer-torch` CLI
├─ tools/
│  ├─ export_weights.py
│  ├─ dump_tf_reference.py
│  └─ compare.py
├─ assets/
│  ├─ vocab_smiles.json
│  └─ model_card.json
└─ tests/
   ├─ test_unit.py       # Offline unit tests (codec, tokenizer, preprocess, model architecture)
   ├─ test_tf_bundle.py
   ├─ test_preprocess.py
   ├─ test_encoder.py
   ├─ test_decoder.py
   └─ test_e2e.py
```

---

## License & Attribution

- **Code**: Released under the [MIT License](LICENSE).
- **Upstream & Weights**:
  - Based on [Kohulan/DECIMER-Image_Transformer](https://github.com/Kohulan/DECIMER-Image_Transformer) (MIT License) and Google Research EfficientNetV2 (Apache License 2.0).
  - Pretrained weights are downloaded from official Zenodo releases ([Printed v2.7.1](https://zenodo.org/records/8300489), [HandDrawn](https://zenodo.org/records/10781330)) and are licensed under **CC BY 4.0**. See [NOTICE](NOTICE) for full details.
