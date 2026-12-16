"""Zero-TensorFlow pure-Python reader for TensorFlow SavedModel v2 checkpoint bundles.

Parses ``variables/variables.index`` (LevelDB SSTable) + ``variables.data-*-of-*``
and ``TrackableObjectGraph`` directly into NumPy arrays and safetensors without
requiring TensorFlow or protobuf packages.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import struct
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

_LEVELDB_MAGIC = 0xDB4775248B80FB57

ZENODO_URLS = {
    "printed": "https://zenodo.org/record/8300489/files/models.zip",
    "hand_drawn": "https://zenodo.org/records/10781330/files/DECIMER_HandDrawn_model.zip",
}


# ---------------------------------------------------------------------------
# Minimal wire helpers (varint, Snappy, LevelDB SSTable, Protobuf wire)
# ---------------------------------------------------------------------------

def _read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _snappy_decompress(src: bytes) -> bytes:
    """Pure-Python Snappy block decompressor (used if an SSTable block has compression=1)."""
    uncompressed_len, pos = _read_varint(src, 0)
    out = bytearray()
    n = len(src)
    while pos < n:
        tag = src[pos]
        pos += 1
        kind = tag & 0x03
        if kind == 0:
            # Literal
            length_m1 = tag >> 2
            if length_m1 < 60:
                lit_len = length_m1 + 1
            else:
                extra = length_m1 - 59
                lit_len = int.from_bytes(src[pos : pos + extra], "little") + 1
                pos += extra
            out.extend(src[pos : pos + lit_len])
            pos += lit_len
        elif kind == 1:
            # Copy with 1-byte offset
            length = ((tag >> 2) & 0x07) + 4
            offset = ((tag & 0xE0) << 3) | src[pos]
            pos += 1
            for _ in range(length):
                out.append(out[-offset])
        elif kind == 2:
            # Copy with 2-byte offset
            length = (tag >> 2) + 1
            offset = struct.unpack_from("<H", src, pos)[0]
            pos += 2
            for _ in range(length):
                out.append(out[-offset])
        else:
            # Copy with 4-byte offset
            length = (tag >> 2) + 1
            offset = struct.unpack_from("<I", src, pos)[0]
            pos += 4
            for _ in range(length):
                out.append(out[-offset])
    if len(out) != uncompressed_len:
        raise ValueError(f"Snappy length mismatch: {len(out)} != {uncompressed_len}")
    return bytes(out)


def _read_sstable_block(data: bytes, offset: int, size: int) -> bytes:
    block = data[offset : offset + size]
    compression = data[offset + size]
    if compression == 0:
        return block
    if compression == 1:
        return _snappy_decompress(block)
    raise ValueError(f"Unsupported SSTable block compression type: {compression}")


def _iter_block_entries(block: bytes):
    num_restarts = struct.unpack_from("<I", block, len(block) - 4)[0]
    end = len(block) - 4 * (num_restarts + 1)
    pos = 0
    prev_key = b""
    while pos < end:
        shared, pos = _read_varint(block, pos)
        non_shared, pos = _read_varint(block, pos)
        val_len, pos = _read_varint(block, pos)
        key = prev_key[:shared] + block[pos : pos + non_shared]
        pos += non_shared
        val = block[pos : pos + val_len]
        pos += val_len
        prev_key = key
        yield key, val


def read_sstable(index_path: Path) -> Dict[bytes, bytes]:
    """Parse a TensorFlow LevelDB SSTable (variables.index) into {key_bytes: value_bytes}."""
    data = index_path.read_bytes()
    if len(data) < 48:
        raise ValueError(f"SSTable too short: {index_path}")
    magic = struct.unpack_from("<Q", data, len(data) - 8)[0]
    if magic != _LEVELDB_MAGIC:
        raise ValueError(f"Bad SSTable magic 0x{magic:016x} in {index_path}")

    fpos = len(data) - 48
    _mi_off, fpos = _read_varint(data, fpos)
    _mi_sz, fpos = _read_varint(data, fpos)
    ix_off, fpos = _read_varint(data, fpos)
    ix_sz, _fpos = _read_varint(data, fpos)

    ix_block = _read_sstable_block(data, ix_off, ix_sz)
    entries: Dict[bytes, bytes] = {}
    for _sep_key, handle_bytes in _iter_block_entries(ix_block):
        b_off, hp = _read_varint(handle_bytes, 0)
        b_sz, _hp = _read_varint(handle_bytes, hp)
        data_block = _read_sstable_block(data, b_off, b_sz)
        for k, v in _iter_block_entries(data_block):
            entries[k] = v
    return entries


def _iter_proto_fields(buf: bytes):
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            yield field_num, wire_type, val
        elif wire_type == 1:
            val = buf[pos : pos + 8]
            pos += 8
            yield field_num, wire_type, val
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            val = buf[pos : pos + length]
            pos += length
            yield field_num, wire_type, val
        elif wire_type == 5:
            val = buf[pos : pos + 4]
            pos += 4
            yield field_num, wire_type, val
        else:
            raise ValueError(f"Unsupported protobuf wire_type={wire_type}")


def _parse_bundle_header(buf: bytes) -> int:
    num_shards = 1
    for fn, wt, val in _iter_proto_fields(buf):
        if fn == 1 and wt == 0:
            num_shards = int(val)
    return num_shards


def _parse_tensor_shape(buf: bytes) -> Tuple[int, ...]:
    dims: List[int] = []
    for fn, wt, val in _iter_proto_fields(buf):
        if fn == 2 and wt == 2:
            dim_size = 0
            for dfn, dwt, dval in _iter_proto_fields(val):
                if dfn == 1 and dwt == 0:
                    dim_size = int(dval)
            dims.append(dim_size)
    return tuple(dims)


def _parse_bundle_entry(buf: bytes) -> dict:
    entry = {"dtype": 0, "shape": (), "shard_id": 0, "offset": 0, "size": 0}
    for fn, wt, val in _iter_proto_fields(buf):
        if fn == 1 and wt == 0:
            entry["dtype"] = int(val)
        elif fn == 2 and wt == 2:
            entry["shape"] = _parse_tensor_shape(val)
        elif fn == 3 and wt == 0:
            entry["shard_id"] = int(val)
        elif fn == 4 and wt == 0:
            entry["offset"] = int(val)
        elif fn == 5 and wt == 0:
            entry["size"] = int(val)
    return entry


def _parse_trackable_object_graph(raw_tensor_bytes: bytes) -> Dict[str, str]:
    """Parse DT_STRING scalar payload holding TrackableObjectGraph -> {keras_name: ckpt_key}."""
    from collections import deque

    str_len, pos = _read_varint(raw_tensor_bytes, 0)
    proto_bytes = raw_tensor_bytes[pos : pos + str_len]

    keras_to_key: Dict[str, str] = {}
    nodes: List[Tuple[List[Tuple[int, str]], List[str]]] = []

    def score(key: str) -> int:
        if "/keras_api/" in key:
            return 3
        if "trainable_variables" in key or "non_trainable" in key:
            return 2
        return 0

    for fn, wt, node_buf in _iter_proto_fields(proto_bytes):
        if fn != 1 or wt != 2:
            continue
        children: List[Tuple[int, str]] = []
        full_names: List[str] = []
        for nfn, nwt, nval in _iter_proto_fields(node_buf):
            if nfn == 1 and nwt == 2:
                cid = 0
                lname = ""
                for cfn, cwt, cval in _iter_proto_fields(nval):
                    if cfn == 1 and cwt == 0:
                        cid = int(cval)
                    elif cfn == 2 and cwt == 2:
                        lname = cval.decode("utf-8")
                children.append((cid, lname))
            elif nfn == 2 and nwt == 2:
                fnm = ""
                ck = ""
                for afn, awt, aval in _iter_proto_fields(nval):
                    if afn == 2 and awt == 2:
                        fnm = aval.decode("utf-8")
                    elif afn == 3 and awt == 2:
                        ck = aval.decode("utf-8")
                if fnm:
                    if ck:
                        old = keras_to_key.get(fnm)
                        if old is None or score(ck) < score(old):
                            keras_to_key[fnm] = ck
                    else:
                        full_names.append(fnm)
        nodes.append((children, full_names))

    # Cycle-safe BFS fallback for any attributes that lacked explicit checkpoint_key
    if any(fnms for _, fnms in nodes):
        visited = {0}
        q = deque([(0, "")])
        while q:
            nid, path = q.popleft()
            children, full_names = nodes[nid]
            if full_names:
                ckpt_key = f"{path}/.ATTRIBUTES/VARIABLE_VALUE"
                for name in full_names:
                    old = keras_to_key.get(name)
                    if old is None or score(ckpt_key) < score(old):
                        keras_to_key[name] = ckpt_key
            for cid, lname in children:
                if cid not in visited:
                    visited.add(cid)
                    child_path = f"{path}/{lname}" if path else lname
                    q.append((cid, child_path))

    return keras_to_key


# ---------------------------------------------------------------------------
# Checkpoint tensor extraction & mapping to PyTorch state_dict
# ---------------------------------------------------------------------------

def read_tf_savedmodel_vars(savedmodel_dir: str | Path) -> Dict[str, np.ndarray]:
    """Read all Keras variables from a TF SavedModel directory without TensorFlow."""
    var_dir = Path(savedmodel_dir) / "variables"
    index_path = var_dir / "variables.index"
    if not index_path.is_file():
        raise FileNotFoundError(f"SavedModel variables.index not found: {index_path}")

    entries = read_sstable(index_path)
    num_shards = _parse_bundle_header(entries.get(b"", b""))
    shard_cache: Dict[int, bytes] = {}

    def _get_shard(shard_id: int) -> bytes:
        if shard_id not in shard_cache:
            shard_path = var_dir / f"variables.data-{shard_id:05d}-of-{num_shards:05d}"
            shard_cache[shard_id] = shard_path.read_bytes()
        return shard_cache[shard_id]

    graph_entry = _parse_bundle_entry(entries[b"_CHECKPOINTABLE_OBJECT_GRAPH"])
    graph_bytes = _get_shard(graph_entry["shard_id"])[
        graph_entry["offset"] : graph_entry["offset"] + graph_entry["size"]
    ]
    keras_to_key = _parse_trackable_object_graph(graph_bytes)

    dtype_map = {
        1: np.dtype("<f4"),
        2: np.dtype("<f8"),
        3: np.dtype("<i4"),
        9: np.dtype("<i8"),
    }

    tf_vars: Dict[str, np.ndarray] = {}
    for keras_name, ckpt_key in keras_to_key.items():
        b_key = ckpt_key.encode("utf-8")
        if b_key not in entries:
            continue
        meta = _parse_bundle_entry(entries[b_key])
        np_dt = dtype_map.get(meta["dtype"])
        if np_dt is None:
            continue
        raw = _get_shard(meta["shard_id"])[meta["offset"] : meta["offset"] + meta["size"]]
        arr = np.frombuffer(raw, dtype=np_dt).reshape(meta["shape"]).copy()
        tf_vars[keras_name] = arr
    return tf_vars


def _bn_map(
    tf_vars: Dict[str, np.ndarray],
    tf_bn_prefix: str,
    pt_bn_prefix: str,
    out: Dict[str, np.ndarray],
    used: set[str],
) -> None:
    mapping = {
        "gamma": "weight",
        "beta": "bias",
        "moving_mean": "running_mean",
        "moving_variance": "running_var",
    }
    for tf_k, pt_k in mapping.items():
        full_tf = f"{tf_bn_prefix}/{tf_k}"
        out[f"{pt_bn_prefix}.{pt_k}"] = np.ascontiguousarray(tf_vars[full_tf], dtype=np.float32)
        used.add(full_tf)


def _conv_kernel(
    tf_vars: Dict[str, np.ndarray],
    tf_key: str,
    used: set[str],
    depthwise: bool = False,
) -> np.ndarray:
    arr = tf_vars[tf_key]
    used.add(tf_key)
    if depthwise:
        return np.ascontiguousarray(np.transpose(arr, (2, 3, 0, 1)), dtype=np.float32)
    return np.ascontiguousarray(np.transpose(arr, (3, 2, 0, 1)), dtype=np.float32)


def _dense(
    tf_vars: Dict[str, np.ndarray],
    tf_prefix: str,
    pt_prefix: str,
    out: Dict[str, np.ndarray],
    used: set[str],
) -> None:
    k_name = f"{tf_prefix}/kernel"
    b_name = f"{tf_prefix}/bias"
    out[f"{pt_prefix}.weight"] = np.ascontiguousarray(tf_vars[k_name].T, dtype=np.float32)
    out[f"{pt_prefix}.bias"] = np.ascontiguousarray(tf_vars[b_name], dtype=np.float32)
    used.update((k_name, b_name))


def map_tf_to_torch(tf_vars: Dict[str, np.ndarray]) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    """Map raw DECIMER SavedModel variable dict to PyTorch state_dict (float32)."""
    out: Dict[str, np.ndarray] = {}
    used: set[str] = set()

    # 1. Encoder Stem
    out["encoder.stem.conv.weight"] = _conv_kernel(
        tf_vars, "eff_net_v2_model/stem/conv2d/kernel", used
    )
    _bn_map(
        tf_vars,
        "eff_net_v2_model/stem/tpu_batch_normalization",
        "encoder.stem.bn",
        out,
        used,
    )

    # 2. Encoder 57 blocks
    for i in range(57):
        tf_blk = f"eff_net_v2_model/blocks_{i}"
        pt_blk = f"encoder.blocks.{i}"
        if i <= 2:
            out[f"{pt_blk}.project_conv.weight"] = _conv_kernel(tf_vars, f"{tf_blk}/conv2d/kernel", used)
            _bn_map(tf_vars, f"{tf_blk}/tpu_batch_normalization", f"{pt_blk}.project_bn", out, used)
        elif i <= 12:
            out[f"{pt_blk}.expand_conv.weight"] = _conv_kernel(tf_vars, f"{tf_blk}/conv2d/kernel", used)
            _bn_map(tf_vars, f"{tf_blk}/tpu_batch_normalization", f"{pt_blk}.expand_bn", out, used)
            out[f"{pt_blk}.project_conv.weight"] = _conv_kernel(tf_vars, f"{tf_blk}/conv2d_1/kernel", used)
            _bn_map(tf_vars, f"{tf_blk}/tpu_batch_normalization_1", f"{pt_blk}.project_bn", out, used)
        else:
            out[f"{pt_blk}.expand_conv.weight"] = _conv_kernel(tf_vars, f"{tf_blk}/conv2d/kernel", used)
            _bn_map(tf_vars, f"{tf_blk}/tpu_batch_normalization", f"{pt_blk}.expand_bn", out, used)
            out[f"{pt_blk}.dw_conv.weight"] = _conv_kernel(
                tf_vars, f"{tf_blk}/depthwise_conv2d/depthwise_kernel", used, depthwise=True
            )
            _bn_map(tf_vars, f"{tf_blk}/tpu_batch_normalization_1", f"{pt_blk}.dw_bn", out, used)
            out[f"{pt_blk}.se.reduce.weight"] = _conv_kernel(tf_vars, f"{tf_blk}/se/conv2d/kernel", used)
            out[f"{pt_blk}.se.reduce.bias"] = np.ascontiguousarray(
                tf_vars[f"{tf_blk}/se/conv2d/bias"], dtype=np.float32
            )
            used.add(f"{tf_blk}/se/conv2d/bias")
            out[f"{pt_blk}.se.expand.weight"] = _conv_kernel(tf_vars, f"{tf_blk}/se/conv2d_1/kernel", used)
            out[f"{pt_blk}.se.expand.bias"] = np.ascontiguousarray(
                tf_vars[f"{tf_blk}/se/conv2d_1/bias"], dtype=np.float32
            )
            used.add(f"{tf_blk}/se/conv2d_1/bias")
            out[f"{pt_blk}.project_conv.weight"] = _conv_kernel(tf_vars, f"{tf_blk}/conv2d_1/kernel", used)
            _bn_map(tf_vars, f"{tf_blk}/tpu_batch_normalization_2", f"{pt_blk}.project_bn", out, used)

    # 3. Decoder embedding
    emb_key = "decoder/embedding/embeddings"
    out["decoder.tok_emb.weight"] = np.ascontiguousarray(tf_vars[emb_key], dtype=np.float32)
    used.add(emb_key)

    # 4. Decoder layers 0..5
    for k in range(6):
        layer_pfx = "decoder/decoder_layer" if k == 0 else f"decoder/decoder_layer_{k}"
        mha1_pfx = "multi_head_attention" if k == 0 else f"multi_head_attention_{2 * k}"
        mha2_pfx = f"multi_head_attention_{2 * k + 1}"
        pt_layer = f"decoder.layers.{k}"

        for ln_offset, ln_pt in ((0, "ln1"), (1, "ln2"), (2, "ln3")):
            ln_idx = 3 * k + ln_offset
            ln_tf = "layer_normalization" if ln_idx == 0 else f"layer_normalization_{ln_idx}"
            g_k = f"{layer_pfx}/{ln_tf}/gamma"
            b_k = f"{layer_pfx}/{ln_tf}/beta"
            out[f"{pt_layer}.{ln_pt}.weight"] = np.ascontiguousarray(tf_vars[g_k], dtype=np.float32)
            out[f"{pt_layer}.{ln_pt}.bias"] = np.ascontiguousarray(tf_vars[b_k], dtype=np.float32)
            used.update((g_k, b_k))

        base = 10 * k
        for offset, proj in ((1, "wq"), (2, "wk"), (3, "wv"), (4, "out")):
            _dense(tf_vars, f"{layer_pfx}/{mha1_pfx}/dense_{base + offset}", f"{pt_layer}.self_attn.{proj}", out, used)
        for offset, proj in ((5, "wq"), (6, "wk"), (7, "wv"), (8, "out")):
            _dense(tf_vars, f"{layer_pfx}/{mha2_pfx}/dense_{base + offset}", f"{pt_layer}.cross_attn.{proj}", out, used)

        _dense(tf_vars, f"dense_{base + 9}", f"{pt_layer}.ffn.0", out, used)
        _dense(tf_vars, f"dense_{base + 10}", f"{pt_layer}.ffn.2", out, used)

    # 5. Final head
    _dense(tf_vars, "decoder/dense_61", "decoder.head", out, used)

    unused = sorted(set(tf_vars.keys()) - used)
    expected_unused = {
        "head/conv2d/kernel",
        "head/dense/bias",
        "head/dense/kernel",
        "head/tpu_batch_normalization/beta",
        "head/tpu_batch_normalization/gamma",
        "head/tpu_batch_normalization/moving_mean",
        "head/tpu_batch_normalization/moving_variance",
    }
    if set(unused) != expected_unused:
        raise RuntimeError(f"Unexpected unused TF variables: {set(unused) ^ expected_unused}")

    meta = {
        "active_tensors": str(len(out)),
        "skipped_head_tensors": str(len(unused)),
        "total_elements": str(sum(int(v.size) for v in out.values())),
    }
    return out, meta


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def convert_savedmodel_to_safetensors(
    savedmodel_dir: str | Path,
    out_fp32: str | Path,
    out_bf16: Optional[str | Path] = None,
) -> dict:
    """Convert a DECIMER SavedModel directory to safetensors with zero TensorFlow dependency."""
    import torch
    from safetensors.torch import save_file

    tf_vars = read_tf_savedmodel_vars(savedmodel_dir)
    torch_np, meta = map_tf_to_torch(tf_vars)
    state_fp32 = {k: torch.from_numpy(v) for k, v in torch_np.items()}

    out_fp32_p = Path(out_fp32)
    out_fp32_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_fp32 = out_fp32_p.with_suffix(".safetensors.tmp")
    save_file(state_fp32, str(tmp_fp32), metadata=meta)
    os.replace(tmp_fp32, out_fp32_p)

    info = {
        "fp32": {
            "path": out_fp32_p.name,
            "bytes": out_fp32_p.stat().st_size,
            "sha256": _sha256(out_fp32_p),
            "tensors": len(state_fp32),
            "total_elements": int(meta["total_elements"]),
        }
    }

    if out_bf16 is not None:
        out_bf16_p = Path(out_bf16)
        out_bf16_p.parent.mkdir(parents=True, exist_ok=True)
        state_bf16 = {k: v.to(torch.bfloat16) for k, v in state_fp32.items()}
        tmp_bf16 = out_bf16_p.with_suffix(".safetensors.tmp")
        save_file(state_bf16, str(tmp_bf16), metadata={**meta, "dtype": "bfloat16"})
        os.replace(tmp_bf16, out_bf16_p)
        info["bf16"] = {
            "path": out_bf16_p.name,
            "bytes": out_bf16_p.stat().st_size,
            "sha256": _sha256(out_bf16_p),
            "tensors": len(state_bf16),
        }

    return info


def download_and_convert_weights(
    hand_drawn: bool = False,
    cache_dir: Optional[str | Path] = None,
    save_bf16: bool = False,
) -> Path:
    """Download official Zenodo DECIMER SavedModel archive and convert to safetensors (zero TF)."""
    key = "hand_drawn" if hand_drawn else "printed"
    url = ZENODO_URLS[key]
    stem = "decimer_handdrawn" if hand_drawn else "decimer_v2"

    if cache_dir is None:
        if local_app := os.environ.get("LOCALAPPDATA", "").strip():
            target_dir = Path(local_app) / "decimer-torch" / "weights"
        else:
            target_dir = Path.home() / ".cache" / "decimer-torch" / "weights"
    else:
        target_dir = Path(cache_dir)

    target_dir.mkdir(parents=True, exist_ok=True)
    out_fp32 = target_dir / f"{stem}.safetensors"
    out_bf16 = (target_dir / f"{stem}_bf16.safetensors") if save_bf16 else None

    with tempfile.TemporaryDirectory(prefix="decimer_dl_") as tmpdir:
        tmp_path = Path(tmpdir)
        zip_path = tmp_path / "model.zip"
        print(f"Downloading {key} model from {url} ...", flush=True)
        urllib.request.urlretrieve(url, str(zip_path))

        extract_dir = tmp_path / "extracted"
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        zip_path.unlink(missing_ok=True)

        candidates = list(extract_dir.rglob("variables.index"))
        if not candidates:
            raise FileNotFoundError(f"No variables.index found inside {url}")
        savedmodel_dir = candidates[0].parent.parent
        print(f"Converting {savedmodel_dir} -> {out_fp32} (zero-TF)...", flush=True)
        convert_savedmodel_to_safetensors(savedmodel_dir, out_fp32, out_bf16=out_bf16)

    return out_fp32
