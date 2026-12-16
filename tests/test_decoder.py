"""Verification of TransformerDecoder (full-prefix, KV-cache, and batching) against TF golden."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from decimer_torch.weights import load_decimer_model

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"


def _golden_files(prefix: str):
    return sorted(GOLDEN_DIR.glob(f"{prefix}__*.npz"))


def _cases(prefix: str):
    files = _golden_files(prefix)
    if not files:
        return [pytest.param(None, marks=pytest.mark.skip(reason=f"Golden reference .npz files for {prefix} not present"))]
    return files


@pytest.fixture(scope="module")
def printed_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return load_decimer_model(hand_drawn=False, device="cuda", dtype=torch.float32)


@pytest.fixture(scope="module")
def handdrawn_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    return load_decimer_model(hand_drawn=True, device="cuda", dtype=torch.float32)


@pytest.mark.parametrize("npz_path", _cases("printed"), ids=lambda p: "missing" if p is None else p.stem)
@torch.inference_mode()
def test_decoder_teacher_forced_matches_tf_golden(printed_cuda, npz_path: Path) -> None:
    ref = np.load(npz_path)
    enc = torch.from_numpy(ref["enc_out"]).unsqueeze(0).cuda()
    teacher_tokens = ref["teacher_tokens"]  # length 12 (start + 11 steps)
    teacher_probs = ref["teacher_probs"]    # (11, 156)

    # 1. Full-prefix forward across all 11 steps
    prefix_in = torch.from_numpy(teacher_tokens[:11]).long().unsqueeze(0).cuda()
    logits_full = printed_cuda.decoder(prefix_in, enc)
    probs_full = F.softmax(logits_full.float(), dim=-1)[0].cpu().numpy()

    diff_full = float(np.max(np.abs(probs_full - teacher_probs)))
    assert diff_full < 1e-4, f"Full-prefix probs max diff {diff_full:.3e}"

    # 2. KV-cache step-by-step must match full-prefix to < 1e-5 and TF to < 1e-4
    cross_kv = printed_cuda.decoder.precompute_cross_kv(enc)
    self_k, self_v = printed_cuda.decoder.allocate_self_kv_cache(1, enc.dtype, enc.device)
    cached_probs = []
    for t in range(11):
        tok_t = torch.tensor([[int(teacher_tokens[t])]], dtype=torch.long, device=enc.device)
        logits_t = printed_cuda.decoder.step(tok_t, t, cross_kv, self_k, self_v)[:, 0, :]
        cached_probs.append(F.softmax(logits_t.float(), dim=-1)[0].cpu().numpy())
    cached_arr = np.stack(cached_probs, axis=0)

    diff_cache_vs_full = float(np.max(np.abs(cached_arr - probs_full)))
    assert diff_cache_vs_full < 1e-5, f"KV-cache vs full-prefix max diff {diff_cache_vs_full:.3e}"
    diff_cache_vs_tf = float(np.max(np.abs(cached_arr - teacher_probs)))
    assert diff_cache_vs_tf < 1e-4, f"KV-cache vs TF golden max diff {diff_cache_vs_tf:.3e}"


@pytest.mark.parametrize("npz_path", _cases("handdrawn"), ids=lambda p: "missing" if p is None else p.stem)
@torch.inference_mode()
def test_handdrawn_decoder_matches_tf_golden(handdrawn_cuda, npz_path: Path) -> None:
    ref = np.load(npz_path)
    enc = torch.from_numpy(ref["enc_out"]).unsqueeze(0).cuda()
    teacher_tokens = ref["teacher_tokens"]
    teacher_probs = ref["teacher_probs"]

    prefix_in = torch.from_numpy(teacher_tokens[:11]).long().unsqueeze(0).cuda()
    probs_full = F.softmax(handdrawn_cuda.decoder(prefix_in, enc).float(), dim=-1)[0].cpu().numpy()
    assert float(np.max(np.abs(probs_full - teacher_probs))) < 1e-4


@torch.inference_mode()
def test_generate_cache_and_batch_parity(printed_cuda) -> None:
    cases = _golden_files("printed")[:4]
    if len(cases) < 4:
        pytest.skip("Golden reference .npz files for printed not present")
    tensors = []
    for p in cases:
        ref = np.load(p)
        tensors.append(torch.from_numpy(np.ascontiguousarray(np.transpose(ref["input_f32"], (2, 0, 1)))))
    batch = torch.stack(tensors, dim=0).cuda()

    # Single-item uncached vs eager KV-cache vs CUDA Graph KV-cache
    single_toks_cached, single_confs_cached = [], []
    for i in range(4):
        tc, cc = printed_cuda.generate(batch[i : i + 1], use_cache=True, use_cuda_graph=False)
        tu, cu = printed_cuda.generate(batch[i : i + 1], use_cache=False)
        tg, cg = printed_cuda.generate(batch[i : i + 1], use_cache=True, use_cuda_graph=True)
        assert tc[0] == tu[0], f"Cached vs uncached token mismatch on item {i}"
        assert tg[0] == tc[0], f"CUDA Graph vs eager KV-cache token mismatch on item {i}"
        assert float(np.max(np.abs(np.array(cc[0]) - np.array(cu[0])))) < 1e-5
        assert float(np.max(np.abs(np.array(cg[0]) - np.array(cc[0])))) < 1e-5
        single_toks_cached.append(tc[0])
        single_confs_cached.append(cc[0])

    # Batched (B=4) cached & CUDA Graph vs single-item cached
    batch_toks, batch_confs = printed_cuda.generate(batch, use_cache=True, use_cuda_graph=False)
    graph_btoks, graph_bconfs = printed_cuda.generate(batch, use_cache=True, use_cuda_graph=True)
    for i in range(4):
        assert batch_toks[i] == single_toks_cached[i], f"Batched token mismatch on item {i}"
        assert graph_btoks[i] == single_toks_cached[i], f"Batched CUDA Graph token mismatch on item {i}"
        assert float(np.max(np.abs(np.array(batch_confs[i]) - np.array(single_confs_cached[i])))) < 1e-5
        assert float(np.max(np.abs(np.array(graph_bconfs[i]) - np.array(single_confs_cached[i])))) < 1e-5


@torch.inference_mode()
def test_beam_search_matches_greedy_and_returns_valid_candidates(printed_cuda) -> None:
    cases = _golden_files("printed")
    if not cases:
        pytest.skip("Golden reference .npz files for printed not present")
    ref = np.load(cases[0])
    x = torch.from_numpy(np.ascontiguousarray(np.transpose(ref["input_f32"], (2, 0, 1)))).unsqueeze(0).cuda()
    g_toks, _ = printed_cuda.generate(x, use_cache=True, use_cuda_graph=True)
    b1 = printed_cuda.generate_beam(x, beam_size=1)[0]
    assert b1[0][0] == g_toks[0]

    b3 = printed_cuda.generate_beam(x, beam_size=3)[0]
    assert len(b3) == 3
    assert b3[0][2] >= b3[1][2] >= b3[2][2]
    decoded = [printed_cuda.tokenizer.detokenize(toks) for toks, _, _ in b3]
    assert str(ref["smiles"]) in decoded
