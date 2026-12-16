"""Pure PyTorch post-LN Transformer decoder with KV-cache matching DECIMER 2.7.1."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _get_angles(pos: np.ndarray, i: np.ndarray, d_model: int) -> np.ndarray:
    angle_rates = 1.0 / np.power(10000.0, (2 * (i // 2)) / np.float32(d_model))
    return pos * angle_rates


def positional_encoding_1d(position: int, d_model: int) -> torch.Tensor:
    """Exact port of DECIMER/Transformer_decoder.py::positional_encoding_1d."""
    angle_rads = _get_angles(
        np.arange(position)[:, np.newaxis],
        np.arange(d_model)[np.newaxis, :],
        d_model,
    )
    angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])
    angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])
    pos_encoding = angle_rads[np.newaxis, ...].astype(np.float32)
    return torch.from_numpy(pos_encoding)


def positional_encoding_2d(row: int, col: int, d_model: int) -> torch.Tensor:
    """Exact port of DECIMER/Transformer_decoder.py::positional_encoding_2d."""
    assert d_model % 2 == 0
    row_pos = np.repeat(np.arange(row), col)[:, np.newaxis]
    col_pos = np.repeat(np.expand_dims(np.arange(col), 0), row, axis=0).reshape(-1, 1)

    angle_rads_row = _get_angles(
        row_pos, np.arange(d_model // 2)[np.newaxis, :], d_model // 2
    )
    angle_rads_col = _get_angles(
        col_pos, np.arange(d_model // 2)[np.newaxis, :], d_model // 2
    )

    angle_rads_row[:, 0::2] = np.sin(angle_rads_row[:, 0::2])
    angle_rads_row[:, 1::2] = np.cos(angle_rads_row[:, 1::2])
    angle_rads_col[:, 0::2] = np.sin(angle_rads_col[:, 0::2])
    angle_rads_col[:, 1::2] = np.cos(angle_rads_col[:, 1::2])
    pos_encoding = np.concatenate([angle_rads_row, angle_rads_col], axis=1)[
        np.newaxis, ...
    ].astype(np.float32)
    return torch.from_numpy(pos_encoding)


def create_masks_decoder(tar: torch.Tensor) -> torch.Tensor:
    """Create combined causal + padding mask matching TF DECIMER (1 = masked, 0 = kept)."""
    seq_len = tar.shape[1]
    look_ahead = torch.triu(
        torch.ones((seq_len, seq_len), device=tar.device, dtype=torch.float32),
        diagonal=1,
    ).unsqueeze(0).unsqueeze(0)  # (1, 1, L, L)
    pad_mask = (tar == 0).to(torch.float32).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L)
    return torch.maximum(pad_mask, look_ahead)


class MultiHeadAttention(nn.Module):
    """Multi-head attention with positional offsets added to Q and K after projection."""

    def __init__(self, d_model: int = 512, num_heads: int = 8) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.depth = d_model // num_heads
        self.scale = math.sqrt(self.depth)

        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, seq, _ = x.shape
        return x.view(b, seq, self.num_heads, self.depth).transpose(1, 2)

    def _combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, _, seq, _ = x.shape
        return x.transpose(1, 2).contiguous().view(b, seq, self.d_model)

    def _attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        logits = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        if mask is not None:
            logits = logits + mask.to(logits.dtype) * (-1e9)
        weights = F.softmax(logits.float(), dim=-1).to(v.dtype)
        return torch.matmul(weights, v)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        q_pos: Optional[torch.Tensor] = None,
        k_pos: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_proj = self.wq(q)
        k_proj = self.wk(k)
        v_proj = self.wv(v)

        if q_pos is not None:
            q_proj = q_proj + q_pos.to(q_proj.dtype)
        if k_pos is not None:
            k_proj = k_proj + k_pos.to(k_proj.dtype)

        qh = self._split_heads(q_proj)
        kh = self._split_heads(k_proj)
        vh = self._split_heads(v_proj)

        attn = self._attend(qh, kh, vh, mask)
        return self.out(self._combine_heads(attn))

    def project_kv(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        k_pos: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        k_proj = self.wk(k)
        if k_pos is not None:
            k_proj = k_proj + k_pos.to(k_proj.dtype)
        v_proj = self.wv(v)
        return self._split_heads(k_proj), self._split_heads(v_proj)

    def forward_with_kv(
        self,
        q: torch.Tensor,
        kh: torch.Tensor,
        vh: torch.Tensor,
        q_pos: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q_proj = self.wq(q)
        if q_pos is not None:
            q_proj = q_proj + q_pos.to(q_proj.dtype)
        qh = self._split_heads(q_proj)
        attn = self._attend(qh, kh, vh, mask)
        return self.out(self._combine_heads(attn))


class DecoderLayer(nn.Module):
    """Post-LN Transformer decoder layer matching DECIMER/Transformer_decoder.py."""

    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        dff: int = 2048,
        rate: float = 0.1,
    ) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dff),
            nn.ReLU(),
            nn.Linear(dff, d_model),
        )
        self.ln1 = nn.LayerNorm(d_model, eps=1e-6)
        self.ln2 = nn.LayerNorm(d_model, eps=1e-6)
        self.ln3 = nn.LayerNorm(d_model, eps=1e-6)
        self.dropout1 = nn.Dropout(rate)
        self.dropout2 = nn.Dropout(rate)
        self.dropout3 = nn.Dropout(rate)

    def forward(
        self,
        x: torch.Tensor,
        enc_output: torch.Tensor,
        enc_pos: torch.Tensor,
        dec_pos: torch.Tensor,
        look_ahead_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        attn1 = self.self_attn(x, x, x, q_pos=dec_pos, k_pos=dec_pos, mask=look_ahead_mask)
        out1 = self.ln1(self.dropout1(attn1) + x)

        attn2 = self.cross_attn(out1, enc_output, enc_output, q_pos=dec_pos, k_pos=enc_pos)
        out2 = self.ln2(self.dropout2(attn2) + out1)

        ffn_out = self.ffn(out2)
        return self.ln3(self.dropout3(ffn_out) + out2)

    def forward_step(
        self,
        x: torch.Tensor,
        pos_t: torch.Tensor,
        step_idx: int,
        self_k_cache: torch.Tensor,
        self_v_cache: torch.Tensor,
        cross_k: torch.Tensor,
        cross_v: torch.Tensor,
    ) -> torch.Tensor:
        q_proj = self.self_attn.wq(x) + pos_t
        k_proj = self.self_attn.wk(x) + pos_t
        v_proj = self.self_attn.wv(x)

        qh = self.self_attn._split_heads(q_proj)
        kh = self.self_attn._split_heads(k_proj)
        vh = self.self_attn._split_heads(v_proj)

        self_k_cache[:, :, step_idx : step_idx + 1, :] = kh
        self_v_cache[:, :, step_idx : step_idx + 1, :] = vh

        k_all = self_k_cache[:, :, : step_idx + 1, :]
        v_all = self_v_cache[:, :, : step_idx + 1, :]

        attn1_h = self.self_attn._attend(qh, k_all, v_all, mask=None)
        attn1 = self.self_attn.out(self.self_attn._combine_heads(attn1_h))
        out1 = self.ln1(attn1 + x)

        attn2 = self.cross_attn.forward_with_kv(out1, cross_k, cross_v, q_pos=pos_t, mask=None)
        out2 = self.ln2(attn2 + out1)

        ffn_out = self.ffn(out2)
        return self.ln3(ffn_out + out2)


class TransformerDecoder(nn.Module):
    """6-layer post-LN Transformer decoder returning raw logits."""

    def __init__(
        self,
        num_layers: int = 6,
        d_model: int = 512,
        num_heads: int = 8,
        dff: int = 2048,
        vocab_size: int = 156,
        max_len: int = 302,
        rate: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.d_model = d_model
        self.num_heads = num_heads
        self.depth = d_model // num_heads
        self.max_len = max_len
        self.vocab_size = vocab_size
        self.scale = math.sqrt(d_model)

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.register_buffer("pos_encoding_1d", positional_encoding_1d(max_len, d_model), persistent=False)
        self.register_buffer("pos_encoding_2d", positional_encoding_2d(16, 16, d_model), persistent=False)

        self.layers = nn.ModuleList(
            [DecoderLayer(d_model, num_heads, dff, rate) for _ in range(num_layers)]
        )
        self.head = nn.Linear(d_model, vocab_size)
        self._graph_runners: Dict[Tuple[int, int, str, int], CUDAGraphStepRunner] = {}

    def forward(
        self,
        tokens: torch.Tensor,
        enc_output: torch.Tensor,
        look_ahead_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        seq_len = tokens.shape[1]
        if look_ahead_mask is None:
            look_ahead_mask = create_masks_decoder(tokens)
        dec_pos = self.pos_encoding_1d[:, :seq_len, :]
        x = self.tok_emb(tokens) * self.scale
        for layer in self.layers:
            x = layer(x, enc_output, self.pos_encoding_2d, dec_pos, look_ahead_mask=look_ahead_mask)
        return self.head(x)

    def precompute_cross_kv(
        self, enc_output: torch.Tensor
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        return [
            layer.cross_attn.project_kv(enc_output, enc_output, k_pos=self.pos_encoding_2d)
            for layer in self.layers
        ]

    def allocate_self_kv_cache(
        self, batch_size: int, dtype: torch.dtype, device: torch.device, max_len: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        length = max_len or self.max_len
        shape = (self.num_layers, batch_size, self.num_heads, length, self.depth)
        return (
            torch.zeros(shape, dtype=dtype, device=device),
            torch.zeros(shape, dtype=dtype, device=device),
        )

    def step(
        self,
        token_t: torch.Tensor,
        step_idx: int,
        cross_kv: List[Tuple[torch.Tensor, torch.Tensor]],
        self_k_cache: torch.Tensor,
        self_v_cache: torch.Tensor,
    ) -> torch.Tensor:
        """Run single-token cached decode step. token_t: (B, 1) -> logits: (B, 1, vocab_size)."""
        x = self.tok_emb(token_t) * self.scale
        pos_t = self.pos_encoding_1d[:, step_idx : step_idx + 1, :].to(x.dtype)
        for i, layer in enumerate(self.layers):
            ck, cv = cross_kv[i]
            x = layer.forward_step(
                x,
                pos_t,
                step_idx,
                self_k_cache[i],
                self_v_cache[i],
                ck,
                cv,
            )
        return self.head(x)

    def get_cuda_graph_runner(
        self, batch_size: int, max_len: int, dtype: torch.dtype, device: torch.device
    ) -> "CUDAGraphStepRunner":
        key = (batch_size, max_len, str(dtype), int(device.index or 0))
        runner = self._graph_runners.get(key)
        if runner is None:
            runner = CUDAGraphStepRunner(self, batch_size, max_len, dtype, device)
            self._graph_runners[key] = runner
        return runner

    def generate_cuda_graph(
        self,
        enc_output: torch.Tensor,
        start_id: int,
        end_id: int,
        limit: int,
    ) -> Tuple[List[List[int]], List[List[float]]]:
        runner = self.get_cuda_graph_runner(
            batch_size=enc_output.shape[0],
            max_len=limit,
            dtype=enc_output.dtype,
            device=enc_output.device,
        )
        return runner.run_greedy(enc_output, start_id=start_id, end_id=end_id, limit=limit)


class CUDAGraphStepRunner:
    """Static-shape CUDA Graph runner for zero-launch-overhead greedy KV-cache decoding."""

    def __init__(
        self,
        decoder: TransformerDecoder,
        batch_size: int,
        max_len: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.decoder = decoder
        self.batch_size = batch_size
        self.max_len = max_len
        self.dtype = dtype
        self.device = device

        n_layers = decoder.num_layers
        n_heads = decoder.num_heads
        depth = decoder.depth
        d_model = decoder.d_model

        self.static_token = torch.zeros((batch_size, 1), dtype=torch.long, device=device)
        self.static_step_idx = torch.zeros((1,), dtype=torch.long, device=device)
        self.static_pos_t = torch.zeros((1, 1, d_model), dtype=dtype, device=device)
        self.static_mask = torch.zeros((1, 1, 1, max_len), dtype=torch.float32, device=device)
        self.static_cross_k = torch.zeros((n_layers, batch_size, n_heads, 256, depth), dtype=dtype, device=device)
        self.static_cross_v = torch.zeros((n_layers, batch_size, n_heads, 256, depth), dtype=dtype, device=device)
        self.static_self_k = torch.zeros((n_layers, batch_size, n_heads, max_len, depth), dtype=dtype, device=device)
        self.static_self_v = torch.zeros((n_layers, batch_size, n_heads, max_len, depth), dtype=dtype, device=device)
        self.static_next_tok = torch.zeros((batch_size,), dtype=torch.long, device=device)
        self.static_step_conf = torch.zeros((batch_size,), dtype=torch.float32, device=device)

        self.step_idx_table = torch.arange(max_len, dtype=torch.long, device=device).unsqueeze(1)
        self.pos_table = (
            decoder.pos_encoding_1d[0, :max_len, :]
            .to(device=device, dtype=dtype)
            .unsqueeze(1)
            .unsqueeze(1)
            .contiguous()
        )
        triu = torch.triu(torch.ones((max_len, max_len), dtype=torch.float32, device=device), diagonal=1)
        self.mask_table = triu.view(max_len, 1, 1, 1, max_len).contiguous()

        def _graph_step() -> None:
            x = decoder.tok_emb(self.static_token) * decoder.scale
            for i, layer in enumerate(decoder.layers):
                q_proj = layer.self_attn.wq(x) + self.static_pos_t
                k_proj = layer.self_attn.wk(x) + self.static_pos_t
                v_proj = layer.self_attn.wv(x)

                qh = layer.self_attn._split_heads(q_proj)
                kh = layer.self_attn._split_heads(k_proj)
                vh = layer.self_attn._split_heads(v_proj)

                self.static_self_k[i].index_copy_(2, self.static_step_idx, kh)
                self.static_self_v[i].index_copy_(2, self.static_step_idx, vh)

                attn1_h = layer.self_attn._attend(
                    qh, self.static_self_k[i], self.static_self_v[i], mask=self.static_mask
                )
                attn1 = layer.self_attn.out(layer.self_attn._combine_heads(attn1_h))
                out1 = layer.ln1(attn1 + x)

                attn2 = layer.cross_attn.forward_with_kv(
                    out1,
                    self.static_cross_k[i],
                    self.static_cross_v[i],
                    q_pos=self.static_pos_t,
                    mask=None,
                )
                out2 = layer.ln2(attn2 + out1)
                x = layer.ln3(layer.ffn(out2) + out2)

            logits = decoder.head(x)[:, 0, :]
            probs = F.softmax(logits.float(), dim=-1)
            step_conf, next_tok = probs.max(dim=-1)
            self.static_step_conf.copy_(step_conf)
            self.static_next_tok.copy_(next_tok)

        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device=device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                _graph_step()
        torch.cuda.current_stream(device=device).wait_stream(stream)

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            _graph_step()

    @torch.inference_mode()
    def run_greedy(
        self,
        enc_output: torch.Tensor,
        start_id: int,
        end_id: int,
        limit: int,
    ) -> Tuple[List[List[int]], List[List[float]]]:
        cross_kv = self.decoder.precompute_cross_kv(enc_output)
        for i, (ck, cv) in enumerate(cross_kv):
            self.static_cross_k[i].copy_(ck)
            self.static_cross_v[i].copy_(cv)
        self.static_self_k.zero_()
        self.static_self_v.zero_()

        b = self.batch_size
        out_tokens = torch.empty((b, limit + 1), dtype=torch.long, device=self.device)
        out_confs = torch.zeros((b, limit + 1), dtype=torch.float32, device=self.device)
        out_tokens[:, 0].fill_(start_id)

        cur_tok = torch.full((b, 1), start_id, dtype=torch.long, device=self.device)
        finished = torch.zeros((b,), dtype=torch.bool, device=self.device)
        actual_steps = 0

        for t in range(limit):
            self.static_token.copy_(cur_tok)
            self.static_step_idx.copy_(self.step_idx_table[t])
            self.static_pos_t.copy_(self.pos_table[t])
            self.static_mask.copy_(self.mask_table[t])
            self.graph.replay()

            actual_steps = t + 1
            if b == 1:
                out_tokens[:, t + 1].copy_(self.static_next_tok)
                out_confs[:, t + 1].copy_(self.static_step_conf)
                tok_val = int(self.static_next_tok[0].item())
                if tok_val == end_id:
                    break
                cur_tok.copy_(self.static_next_tok.unsqueeze(1))
            else:
                step_tok = torch.where(finished, end_id, self.static_next_tok)
                step_c = torch.where(finished, 0.0, self.static_step_conf)
                out_tokens[:, t + 1].copy_(step_tok)
                out_confs[:, t + 1].copy_(step_c)
                finished = finished | (self.static_next_tok == end_id)
                if bool(finished.all().item()):
                    break
                cur_tok.copy_(step_tok.unsqueeze(1))

        tok_mat = out_tokens[:, : actual_steps + 1].cpu().tolist()
        conf_mat = out_confs[:, : actual_steps + 1].cpu().tolist()

        trimmed_tokens: List[List[int]] = []
        trimmed_confs: List[List[float]] = []
        for toks, confs in zip(tok_mat, conf_mat):
            if end_id in toks[1:]:
                end_pos = toks.index(end_id, 1) + 1
                trimmed_tokens.append(toks[:end_pos])
                trimmed_confs.append(confs[:end_pos])
            else:
                trimmed_tokens.append(toks)
                trimmed_confs.append(confs)
        return trimmed_tokens, trimmed_confs
