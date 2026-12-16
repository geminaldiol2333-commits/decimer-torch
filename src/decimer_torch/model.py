"""DECIMERModel combining EfficientNetV2-M encoder, Transformer decoder, greedy + CUDA Graph + beam search."""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from decimer_torch.decoder import TransformerDecoder
from decimer_torch.effnetv2 import EfficientNetV2MEncoder
from decimer_torch.tokenizer import SmilesTokenizer


class DECIMERModel(nn.Module):
    """End-to-end DECIMER 2.7.1–2.8.1 image-to-SMILES PyTorch model."""

    def __init__(self, tokenizer: Optional[SmilesTokenizer] = None) -> None:
        super().__init__()
        self.tokenizer = tokenizer or SmilesTokenizer()
        self.encoder = EfficientNetV2MEncoder()
        self.decoder = TransformerDecoder(
            num_layers=6,
            d_model=512,
            num_heads=8,
            dff=2048,
            vocab_size=self.tokenizer.vocab_size,
            max_len=self.tokenizer.max_length,
            rate=0.1,
        )

    def encode(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Encode (B, 3, 512, 512) tensor to (B, 256, 512) spatial embeddings."""
        return self.encoder(pixel_values)

    @torch.inference_mode()
    def generate(
        self,
        pixel_values: torch.Tensor,
        *,
        max_len: Optional[int] = None,
        use_cache: bool = True,
        use_cuda_graph: bool = True,
    ) -> Tuple[List[List[int]], List[List[float]]]:
        """Run greedy decoding for a batch of preprocessed images (B, 3, 512, 512)."""
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        pixel_values = pixel_values.to(device=device, dtype=dtype, non_blocking=True)

        limit = int(max_len or self.tokenizer.max_length)
        start_id = self.tokenizer.start_token_id
        end_id = self.tokenizer.end_token_id
        batch_size = pixel_values.shape[0]

        enc_out = self.encode(pixel_values)

        if use_cache and use_cuda_graph and device.type == "cuda":
            try:
                return self.decoder.generate_cuda_graph(
                    enc_out, start_id=start_id, end_id=end_id, limit=limit
                )
            except Exception:
                pass

        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        token_cols: List[torch.Tensor] = [
            torch.full((batch_size,), start_id, dtype=torch.long, device=device)
        ]
        conf_cols: List[torch.Tensor] = [
            torch.zeros((batch_size,), dtype=torch.float32, device=device)
        ]

        if use_cache:
            cross_kv = self.decoder.precompute_cross_kv(enc_out)
            self_k, self_v = self.decoder.allocate_self_kv_cache(
                batch_size, dtype=enc_out.dtype, device=device, max_len=limit
            )
            cur_tok = torch.full((batch_size, 1), start_id, dtype=torch.long, device=device)
            for t in range(limit):
                logits = self.decoder.step(cur_tok, t, cross_kv, self_k, self_v)[:, 0, :]
                probs = F.softmax(logits.float(), dim=-1)
                step_conf, next_tok = probs.max(dim=-1)

                token_cols.append(torch.where(finished, end_id, next_tok))
                conf_cols.append(torch.where(finished, 0.0, step_conf))
                finished = finished | (next_tok == end_id)
                if bool(finished.all().item()):
                    break
                cur_tok = torch.where(finished, end_id, next_tok).unsqueeze(1)
        else:
            prefix = torch.full((batch_size, 1), start_id, dtype=torch.long, device=device)
            for _t in range(limit):
                logits = self.decoder(prefix, enc_out)[:, -1, :]
                probs = F.softmax(logits.float(), dim=-1)
                step_conf, next_tok = probs.max(dim=-1)

                token_cols.append(torch.where(finished, end_id, next_tok))
                conf_cols.append(torch.where(finished, 0.0, step_conf))
                finished = finished | (next_tok == end_id)
                if bool(finished.all().item()):
                    break
                step_in = torch.where(finished, end_id, next_tok).unsqueeze(1)
                prefix = torch.cat([prefix, step_in], dim=1)

        tok_mat = torch.stack(token_cols, dim=1).cpu().tolist()
        conf_mat = torch.stack(conf_cols, dim=1).cpu().tolist()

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

    @torch.inference_mode()
    def generate_beam(
        self,
        pixel_values: torch.Tensor,
        *,
        beam_size: int = 3,
        max_len: Optional[int] = None,
        length_penalty: float = 0.0,
    ) -> List[List[Tuple[List[int], List[float], float]]]:
        """Run KV-cached beam search for each image in ``pixel_values`` (B, 3, 512, 512).

        Returns per-image list of ``(token_ids, confidences, score)`` sorted descending by score.
        """
        if beam_size <= 1:
            toks_b, confs_b = self.generate(pixel_values, max_len=max_len, use_cache=True)
            return [[(toks, confs, 0.0)] for toks, confs in zip(toks_b, confs_b)]

        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        pixel_values = pixel_values.to(device=device, dtype=dtype, non_blocking=True)

        limit = int(max_len or self.tokenizer.max_length)
        start_id = self.tokenizer.start_token_id
        end_id = self.tokenizer.end_token_id
        vocab_size = self.tokenizer.vocab_size
        k = int(beam_size)

        enc_batch = self.encode(pixel_values)
        results: List[List[Tuple[List[int], List[float], float]]] = []

        for idx in range(enc_batch.shape[0]):
            enc_single = enc_batch[idx : idx + 1].expand(k, -1, -1).contiguous()
            cross_kv = self.decoder.precompute_cross_kv(enc_single)
            self_k, self_v = self.decoder.allocate_self_kv_cache(
                k, dtype=enc_batch.dtype, device=device, max_len=limit
            )

            # Step 0 from <start> on beam 0 only, then broadcast KV state to all k beams
            cross_kv_0 = [(ck[0:1], cv[0:1]) for ck, cv in cross_kv]
            start_tok = torch.tensor([[start_id]], dtype=torch.long, device=device)
            logits0 = self.decoder.step(start_tok, 0, cross_kv_0, self_k[:, 0:1], self_v[:, 0:1])[:, 0, :]
            # Copy step-0 KV from beam 0 to beams 1..k-1
            self_k[:, 1:, :, 0:1, :].copy_(self_k[:, 0:1, :, 0:1, :].expand(-1, k - 1, -1, -1, -1))
            self_v[:, 1:, :, 0:1, :].copy_(self_v[:, 0:1, :, 0:1, :].expand(-1, k - 1, -1, -1, -1))

            log_probs0 = F.log_softmax(logits0.float(), dim=-1)[0]
            probs0 = log_probs0.exp()
            top_scores, top_ids = torch.topk(log_probs0, k=k)
            top_confs = probs0[top_ids]

            beam_tokens = torch.full((k, limit + 1), end_id, dtype=torch.long, device=device)
            beam_confs = torch.zeros((k, limit + 1), dtype=torch.float32, device=device)
            beam_tokens[:, 0] = start_id
            beam_tokens[:, 1] = top_ids
            beam_confs[:, 1] = top_confs
            beam_scores = top_scores.clone()
            finished = top_ids == end_id
            cur_tok = top_ids.unsqueeze(1)
            actual_steps = 1

            for t in range(1, limit):
                if bool(finished.all().item()):
                    break
                logits = self.decoder.step(cur_tok, t, cross_kv, self_k, self_v)[:, 0, :]
                log_probs = F.log_softmax(logits.float(), dim=-1)
                probs = log_probs.exp()

                if bool(finished.any().item()):
                    fin_mask = finished.unsqueeze(1)
                    done_row = torch.full((1, vocab_size), -1e9, dtype=torch.float32, device=device)
                    done_row[0, end_id] = 0.0
                    log_probs = torch.where(fin_mask, done_row, log_probs)
                    probs = torch.where(fin_mask, torch.zeros_like(probs), probs)

                cand_scores = beam_scores.unsqueeze(1) + log_probs  # (K, V)
                flat_scores = cand_scores.view(-1)
                top_scores, top_flat_idx = torch.topk(flat_scores, k=k)

                parent = torch.div(top_flat_idx, vocab_size, rounding_mode="floor")
                next_tok = top_flat_idx % vocab_size

                # Reorder KV caches for steps 0..t according to parent beam indices
                self_k[:, :, :, : t + 1, :] = self_k[:, parent, :, : t + 1, :]
                self_v[:, :, :, : t + 1, :] = self_v[:, parent, :, : t + 1, :]

                parent_finished = finished[parent]
                next_tok = torch.where(parent_finished, end_id, next_tok)
                next_conf = torch.where(parent_finished, 0.0, probs[parent, next_tok])

                beam_tokens[:, : t + 1] = beam_tokens[parent, : t + 1]
                beam_confs[:, : t + 1] = beam_confs[parent, : t + 1]
                beam_tokens[:, t + 1] = next_tok
                beam_confs[:, t + 1] = next_conf
                beam_scores = top_scores
                finished = parent_finished | (next_tok == end_id)
                cur_tok = next_tok.unsqueeze(1)
                actual_steps = t + 1

            tok_mat = beam_tokens[:, : actual_steps + 1].cpu().tolist()
            conf_mat = beam_confs[:, : actual_steps + 1].cpu().tolist()
            score_list = beam_scores.cpu().tolist()

            beams_out: List[Tuple[List[int], List[float], float]] = []
            for toks, confs, raw_sc in zip(tok_mat, conf_mat, score_list):
                if end_id in toks[1:]:
                    end_pos = toks.index(end_id, 1) + 1
                    toks = toks[:end_pos]
                    confs = confs[:end_pos]
                norm_sc = float(raw_sc)
                if length_penalty > 0.0:
                    norm_sc = norm_sc / (max(1, len(toks) - 1) ** length_penalty)
                beams_out.append((toks, confs, norm_sc))

            beams_out.sort(key=lambda item: item[2], reverse=True)
            results.append(beams_out)

        return results
