#!/usr/bin/env python3
"""Dump golden TensorFlow DECIMER 2.7.1 reference outputs for verification.

MUST be executed with a Python environment that has TensorFlow + decimer installed:
    python tools/dump_tf_reference.py
"""
from __future__ import annotations

import json
import os
import pickle
import shutil
import sys
import time
import types
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
from PIL import Image, ImageDraw
import tensorflow as tf
from tensorflow.core.protobuf import trackable_object_graph_pb2 as tog

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_DIR = ROOT / "tests" / "golden"
IMAGES_DIR = GOLDEN_DIR / "images"
OCSR_ROOT = Path(os.environ.get("OCSR_BENCHMARK_ROOT", ROOT / "data" / "OCSR-complex"))
MODELS_ROOT = Path(
    os.environ.get(
        "DECIMER_MODELS_ROOT",
        Path(os.environ.get("PYSTOW_HOME", Path.home() / ".data")) / "DECIMER-V2",
    )
)


def install_decimer_stub():
    """Import DECIMER submodules without executing package __init__."""
    import site

    pkg_dir = None
    for entry in list(site.getsitepackages()) + list(sys.path):
        cand = Path(entry) / "DECIMER"
        if (cand / "Transformer_decoder.py").is_file():
            pkg_dir = str(cand)
            break
    if pkg_dir is None:
        raise SystemExit("DECIMER package not found")
    pkg = types.ModuleType("DECIMER")
    pkg.__path__ = [pkg_dir]
    pkg.__package__ = "DECIMER"
    sys.modules["DECIMER"] = pkg
    import DECIMER.Efficient_Net_encoder  # noqa: F401
    import DECIMER.Transformer_decoder  # noqa: F401
    import DECIMER.config  # noqa: F401
    import DECIMER.utils  # noqa: F401


def shim_tokenizer():
    try:
        import keras.preprocessing.text  # noqa: F401
    except ImportError:
        import tf_keras.preprocessing.text as text_mod

        sys.modules.setdefault("keras.preprocessing", sys.modules["tf_keras.preprocessing"])
        sys.modules["keras.preprocessing.text"] = text_mod


def load_keras_checkpoint(model_dir: Path):
    ckpt = str(model_dir / "variables" / "variables")
    reader = tf.train.load_checkpoint(ckpt)
    valid = set(reader.get_variable_to_shape_map())
    raw = reader.get_tensor("_CHECKPOINTABLE_OBJECT_GRAPH")
    graph = tog.TrackableObjectGraph()
    graph.ParseFromString(bytes(raw))
    keras_to_key = {}

    def score(key):
        if "/keras_api/" in key:
            return 3
        if "trainable_variables" in key or "non_trainable" in key:
            return 2
        return 0

    def walk(nid, path):
        node = graph.nodes[nid]
        names = [a.full_name for a in node.attributes if a.full_name]
        if names:
            key = path + "/.ATTRIBUTES/VARIABLE_VALUE"
            if key in valid:
                for name in names:
                    old = keras_to_key.get(name)
                    if old is None or score(key) < score(old):
                        keras_to_key[name] = key
        for child in node.children:
            cp = f"{path}/{child.local_name}" if path else child.local_name
            walk(child.node_id, cp)

    walk(0, "")
    return reader, keras_to_key


def assign_by_keras_name(reader, keras_to_key, model, label):
    names = list(keras_to_key)
    copied = 0
    for var in model.weights:
        name = var.name.split(":")[0]
        key = keras_to_key.get(name)
        if key is None:
            hits = [
                keras_to_key[c]
                for c in names
                if c.endswith("/" + name) or name.endswith("/" + c)
            ]
            key = hits[0] if len(hits) == 1 else None
        if key is None:
            raise RuntimeError(f"{label}: missing {name}")
        tensor = reader.get_tensor(key)
        if tuple(tensor.shape) != tuple(var.shape):
            raise RuntimeError(f"{label}: shape mismatch {name}: {tensor.shape} vs {var.shape}")
        var.assign(tensor)
        copied += 1
    print(f"  {label}: restored {copied}/{len(model.weights)} weights", flush=True)


def build_keras_models(config, encoder_mod, vocab_len: int, max_len: int):
    testing = config.Config()
    testing.initialize_encoder_config(
        image_embedding_dim=(256, 512),
        preprocessing_fn=tf.keras.applications.efficientnet.preprocess_input,
        backbone_fn=encoder_mod.get_efficientnetv2_backbone,
        image_shape=(512, 512, 3),
        do_permute=False,
    )
    testing.initialize_transformer_config(
        vocab_len=vocab_len,
        max_len=max_len,
        n_transformer_layers=6,
        transformer_d_dff=2048,
        transformer_n_heads=8,
        image_embedding_dim=512,
    )
    _opt, encoder, transformer = config.prepare_models(
        encoder_config=testing.encoder_config,
        transformer_config=testing.transformer_config,
        replica_batch_size=1,
        verbose=0,
    )
    transformer(tf.ones((1, 2), dtype=tf.int32), tf.zeros((1, 256, 512)), training=False)
    return encoder, transformer


def create_synthetic_images():
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Transparent RGBA PNG (benzene + phenol-like shape on transparent background)
    rgba = Image.new("RGBA", (220, 180), (255, 255, 255, 0))
    draw = ImageDraw.Draw(rgba)
    cx, cy, r = 90, 90, 42
    pts = [
        (cx + r * np.cos(a), cy + r * np.sin(a))
        for a in np.linspace(0, 2 * np.pi, 7)
    ]
    draw.line(pts, fill=(10, 10, 10, 255), width=3)
    draw.line([(cx + r, cy), (cx + r + 35, cy)], fill=(200, 20, 20, 255), width=3)
    rgba_path = IMAGES_DIR / "synth_rgba_transparent.png"
    rgba.save(rgba_path)

    # 2. Tiny 128x128 square image
    tiny = Image.new("RGB", (128, 128), (255, 255, 255))
    draw2 = ImageDraw.Draw(tiny)
    pts2 = [
        (64 + 30 * np.cos(a), 64 + 30 * np.sin(a))
        for a in np.linspace(0, 2 * np.pi, 7)
    ]
    draw2.line(pts2, fill=(0, 0, 0), width=2)
    draw2.line([(64 + 22 * np.cos(a), 64 + 22 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 7)], fill=(0, 0, 0), width=1)
    tiny_path = IMAGES_DIR / "synth_tiny_128x128.png"
    tiny.save(tiny_path)
    return [rgba_path, tiny_path]


def select_golden_real_images():
    """Pick 8 diverse real molecules from OCSR-complex benchmark."""
    candidates = [
        ("real_adamantane_acs", OCSR_ROOT / "benchmark/organic/images/acs1996/adamantane/v0_orig.png"),
        ("real_aflatoxin_nature", OCSR_ROOT / "benchmark/organic/images/nature/aflatoxin-b1/v0_orig.png"),
        ("real_10dab_angewandte", OCSR_ROOT / "benchmark/organic/images/angewandte/10-deacetylbaccatin/v0_orig.png"),
        ("real_aconitine_thieme", OCSR_ROOT / "benchmark/organic/images/thieme/aconitine/v0_orig.png"),
        ("real_abiraterone_rsc_tilty", OCSR_ROOT / "benchmark/organic/images/rsc/abiraterone/tilt_y.png"),
        ("real_acetylferrocene_acs", OCSR_ROOT / "benchmark/coordination/images/acs1996/acetylferrocene/v0_orig.png"),
        ("real_strychnine_acs", OCSR_ROOT / "benchmark/organic/images/acs1996/strychnine/v0_orig.png"),
        ("real_taxol_acs", OCSR_ROOT / "benchmark/organic/images/acs1996/paclitaxel/v0_orig.png"),
    ]
    out = []
    # Fallback search if any specific compound name differs
    available = sorted((OCSR_ROOT / "benchmark/organic/images/acs1996").glob("*/v0_orig.png"))
    used_src = set()
    for name, path in candidates:
        if not path.is_file():
            for cand in available:
                if cand not in used_src:
                    path = cand
                    name = f"real_{cand.parent.name}_acs"
                    break
        used_src.add(path)
        dst = IMAGES_DIR / f"{name}.png"
        shutil.copy2(path, dst)
        out.append((name, dst))
    return out


def decode_with_intermediates(config, image_path: Path):
    import efficientnet.tfkeras as efn

    img = config.remove_transparent(str(image_path))
    img = config.increase_contrast(img)
    img = config.get_bnw_image(img)
    img = config.get_resize(img)
    img = config.delete_empty_borders(img)
    img = config.central_square_image(img)
    img = config.increase_brightness(img)
    bio = config.PIL_im_to_BytesIO(img)
    uint8_pre = tf.image.decode_png(bio.getvalue(), channels=3)
    resized_f32 = tf.image.resize(uint8_pre, (512, 512), method="gaussian", antialias=True)
    input_f32 = efn.preprocess_input(resized_f32)
    return uint8_pre.numpy(), resized_f32.numpy(), input_f32.numpy()


def dump_for_model(
    model_tag: str,
    model_dir: Path,
    image_items: list[tuple[str, Path]],
    config,
    encoder_mod,
    td,
    utils,
    tokenizer,
    max_len: int,
    keras_pair=None,
):
    print(f"\n=== Dumping golden references for {model_tag} ({model_dir}) ===", flush=True)
    start_id = int(tokenizer.word_index["<start>"])
    vocab_len = len(tokenizer.word_index)

    t0 = time.perf_counter()
    saved = tf.saved_model.load(str(model_dir))
    load_s = time.perf_counter() - t0
    print(f"  SavedModel load: {load_s:.2f}s", flush=True)

    if keras_pair is None:
        encoder, transformer = build_keras_models(config, encoder_mod, vocab_len, max_len)
    else:
        encoder, transformer = keras_pair
    reader, k2k = load_keras_checkpoint(model_dir)
    assign_by_keras_name(reader, k2k, encoder, f"{model_tag}-encoder")
    assign_by_keras_name(reader, k2k, transformer, f"{model_tag}-decoder")

    stage_blocks = [2, 7, 12, 19, 33, 51, 56]
    timings = []

    for name, img_path in image_items:
        t_start = time.perf_counter()
        uint8_pre, resized_f32, input_f32 = decode_with_intermediates(config, img_path)
        t_pre = time.perf_counter() - t_start

        inp_t = tf.expand_dims(tf.constant(input_f32), 0)
        t_e0 = time.perf_counter()
        enc_out = encoder(inp_t, training=False)
        t_enc = time.perf_counter() - t_e0

        ep = encoder.encoder_backbone.endpoints
        stem_out = ep["stem"].numpy()[0]
        stage_outs = {f"block_{b}": ep[f"block_{b}"].numpy()[0] for b in stage_blocks}
        enc_np = enc_out.numpy()[0]

        # Official SavedModel inference
        t_sm0 = time.perf_counter()
        sm_tokens, sm_confs = saved(tf.constant(input_f32))
        t_sm = time.perf_counter() - t_sm0

        sm_tok_np = sm_tokens.numpy()[0].astype(np.int32)
        sm_conf_np = sm_confs.numpy().astype(np.float32)

        words = [tokenizer.index_word[int(i)] for i in sm_tok_np]
        raw_smi = "".join(words).replace("<start>", "").replace("<end>", "")
        smiles = utils.decoder(raw_smi)

        # Teacher-forced 11 steps from eager transformer
        forced = [start_id]
        teacher_probs = []
        for _ in range(11):
            ids_t = tf.constant([forced], dtype=tf.int32)
            mask = td.create_masks_decoder(ids_t)
            pred = transformer(ids_t, enc_out, training=False, look_ahead_mask=mask)
            probs = pred[0, -1, :].numpy()
            teacher_probs.append(probs)
            forced.append(int(np.argmax(probs)))

        out_npz = GOLDEN_DIR / f"{model_tag}__{name}.npz"
        save_kwargs = {
            "uint8_pre_resize": uint8_pre,
            "resized_f32": resized_f32,
            "input_f32": input_f32,
            "stem_out": stem_out,
            "enc_out": enc_np,
            "teacher_tokens": np.array(forced, dtype=np.int32),
            "teacher_probs": np.stack(teacher_probs, axis=0).astype(np.float32),
            "sm_tokens": sm_tok_np,
            "sm_confidences": sm_conf_np,
            "smiles": np.array(smiles),
            "tf_preprocess_s": np.array(t_pre, dtype=np.float64),
            "tf_savedmodel_s": np.array(t_sm, dtype=np.float64),
        }
        for k, v in stage_outs.items():
            save_kwargs[f"stage_{k}"] = v
        np.savez(out_npz, **save_kwargs)

        timings.append(
            {
                "name": name,
                "n_tokens": int(len(sm_tok_np)),
                "preprocess_s": round(t_pre, 4),
                "savedmodel_s": round(t_sm, 4),
                "total_s": round(t_pre + t_sm, 4),
                "smiles": smiles,
            }
        )
        print(f"  {name:28s} | pre={t_pre*1000:5.1f}ms sm={t_sm:.3f}s len={len(sm_tok_np):3d} | {smiles[:55]}", flush=True)

    return {"load_s": round(load_s, 3), "samples": timings, "saved_model": saved, "keras_pair": (encoder, transformer)}


def build_e2e_manifest(config, utils, tokenizer, printed_saved, hand_saved):
    pred_jsonl = OCSR_ROOT / "predictions" / "decimer.jsonl"
    by_compound = {}
    all_rows = []
    with open(pred_jsonl, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            img_path = OCSR_ROOT / "benchmark" / Path(*row["image_path"].split("/"))
            if not img_path.is_file():
                continue
            row["abs_path"] = str(img_path)
            all_rows.append(row)
            comp = row["image_id"].split("__")[0]
            if comp not in by_compound or row["image_id"].endswith("__v0_orig"):
                if comp not in by_compound or not by_compound[comp]["image_id"].endswith("__v0_orig"):
                    by_compound[comp] = row

    # 100 printed images: take unique compounds first (preferring v0_orig), then fill with diverse variants
    selected = list(by_compound.values())[:75]
    seen_ids = {r["image_id"] for r in selected}
    for row in all_rows:
        if len(selected) >= 100:
            break
        if row["image_id"] not in seen_ids and not row["image_id"].endswith("__v0_orig"):
            selected.append(row)
            seen_ids.add(row["image_id"])

    # Spot-check first 5 against live TF SavedModel to confirm decimer.jsonl parity
    print("\n=== Spot-checking decimer.jsonl against live TF SavedModel ===", flush=True)
    for row in selected[:5]:
        inp = config.decode_image(row["abs_path"])
        toks, _ = printed_saved(tf.constant(inp))
        words = [tokenizer.index_word[int(i)] for i in toks.numpy()[0]]
        smi = utils.decoder("".join(words).replace("<start>", "").replace("<end>", ""))
        assert smi == row["prediction"], f"Spot-check mismatch for {row['image_id']}: {smi} vs {row['prediction']}"
    print("  Spot-check 5/5 exact match!", flush=True)

    printed_entries = [
        {
            "image_id": r["image_id"],
            "image_path": r["abs_path"],
            "tf_smiles": r["prediction"],
        }
        for r in selected[:100]
    ]

    # 15 hand-drawn evaluations via live DECIMER_HandDrawn_model
    print("\n=== Evaluating 15 images with DECIMER_HandDrawn_model ===", flush=True)
    hand_entries = []
    for r in selected[:15]:
        inp = config.decode_image(r["abs_path"])
        toks, confs = hand_saved(tf.constant(inp))
        tok_list = [int(i) for i in toks.numpy()[0]]
        words = [tokenizer.index_word[i] for i in tok_list]
        smi = utils.decoder("".join(words).replace("<start>", "").replace("<end>", ""))
        hand_entries.append(
            {
                "image_id": r["image_id"],
                "image_path": r["abs_path"],
                "tf_smiles": smi,
                "tf_tokens": tok_list,
                "tf_confidences": [float(x) for x in confs.numpy()],
            }
        )
        print(f"  hand {r['image_id']:36s} -> {smi[:55]}", flush=True)

    manifest = {
        "printed": printed_entries,
        "hand_drawn": hand_entries,
    }
    (GOLDEN_DIR / "e2e_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Wrote e2e_manifest.json ({len(printed_entries)} printed, {len(hand_entries)} hand_drawn)")


def main():
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    install_decimer_stub()
    shim_tokenizer()
    import DECIMER.Efficient_Net_encoder as encoder_mod
    import DECIMER.Transformer_decoder as td
    import DECIMER.config as config
    import DECIMER.utils as utils

    printed_dir = MODELS_ROOT / "DECIMER_model"
    hand_dir = MODELS_ROOT / "DECIMER_HandDrawn_model"
    with open(printed_dir / "assets" / "tokenizer_SMILES.pkl", "rb") as fh:
        tokenizer = pickle.load(fh)
    with open(printed_dir / "assets" / "max_length.pkl", "rb") as fh:
        max_len = int(pickle.load(fh))

    synth = create_synthetic_images()
    synth_items = [(p.stem, p) for p in synth]
    real_items = select_golden_real_images()
    all_golden = real_items + synth_items

    printed_res = dump_for_model(
        "printed", printed_dir, all_golden, config, encoder_mod, td, utils, tokenizer, max_len
    )
    hand_res = dump_for_model(
        "handdrawn", hand_dir, all_golden[:3], config, encoder_mod, td, utils, tokenizer, max_len,
        keras_pair=printed_res["keras_pair"],
    )

    build_e2e_manifest(
        config, utils, tokenizer, printed_res["saved_model"], hand_res["saved_model"]
    )

    baseline = {
        "tf_version": tf.__version__,
        "device": "CPU (Intel)",
        "printed_load_s": printed_res["load_s"],
        "handdrawn_load_s": hand_res["load_s"],
        "printed_samples": printed_res["samples"],
        "handdrawn_samples": hand_res["samples"],
    }
    (GOLDEN_DIR / "tf_baseline.json").write_text(
        json.dumps(baseline, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Done dumping golden TF references!")


if __name__ == "__main__":
    main()
