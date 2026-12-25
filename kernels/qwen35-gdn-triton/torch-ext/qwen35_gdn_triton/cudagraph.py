"""Reusable CUDA Graph static-decode wrapper for kernelized Qwen3.5 models.

Because `qwen35_gdn_triton` updates `conv_state` and `recurrent_state` 100% in-place
with fixed shapes, pairing it with `transformers.StaticCache` lets the entire 24-layer
decode step + argmax capture cleanly into a single `torch.cuda.CUDAGraph` replay.
"""

from __future__ import annotations

import torch
from transformers import StaticCache


class CUDAGraphDecoder:
    """Zero-allocation, single-graph-replay greedy decoder for Qwen3.5 models."""

    def __init__(self, model: torch.nn.Module, max_cache_len: int = 512) -> None:
        self.model = model
        self.max_cache_len = max_cache_len
        self.device = next(model.parameters()).device
        self.dtype = next(p for p in model.parameters() if p.is_floating_point()).dtype
        self.cache = StaticCache(config=model.config, max_cache_len=max_cache_len)
        self._graph: torch.cuda.CUDAGraph | None = None
        self._static_tok: torch.Tensor | None = None
        self._static_out_tok: torch.Tensor | None = None
        self._static_cache_pos: torch.Tensor | None = None
        self._static_pos_ids: torch.Tensor | None = None
        self._static_mask: torch.Tensor | None = None
        self._min_val = torch.finfo(self.dtype).min

    def _ensure_captured(self, warmup_prompt: torch.Tensor) -> None:
        if self._graph is not None:
            return
        P = warmup_prompt.shape[1]
        with torch.inference_mode():
            prefill_pos = torch.arange(P, device=self.device, dtype=torch.long)
            _ = self.model(
                warmup_prompt,
                cache=self.cache,
                cache_position=prefill_pos,
                position_ids=prefill_pos.unsqueeze(0),
                use_cache=True,
            )

            self._static_tok = torch.zeros((1, 1), dtype=torch.long, device=self.device)
            self._static_cache_pos = torch.tensor([P], dtype=torch.long, device=self.device)
            self._static_pos_ids = torch.tensor([[P]], dtype=torch.long, device=self.device)
            self._static_mask = torch.full(
                (1, 1, 1, self.max_cache_len), self._min_val, dtype=self.dtype, device=self.device
            )
            self._static_mask[:, :, :, : P + 1] = 0
            mask_dict = {"full_attention": self._static_mask, "linear_attention": None}

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    out = self.model(
                        self._static_tok,
                        attention_mask=mask_dict,
                        position_ids=self._static_pos_ids,
                        cache=self.cache,
                        cache_position=self._static_cache_pos,
                        use_cache=True,
                    )
                    self._static_out_tok = out.logits[:, -1:, :].argmax(-1)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()

            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                out = self.model(
                    self._static_tok,
                    attention_mask=mask_dict,
                    position_ids=self._static_pos_ids,
                    cache=self.cache,
                    cache_position=self._static_cache_pos,
                    use_cache=True,
                )
                self._static_out_tok = out.logits[:, -1:, :].argmax(-1)
            torch.cuda.synchronize()

    @torch.inference_mode()
    def generate(self, prompt_ids: torch.Tensor, max_new_tokens: int = 64, pipelined: bool = False) -> list[int]:
        """Generate `max_new_tokens` greedily using a single captured CUDA Graph per step."""
        assert prompt_ids.shape[0] == 1, "CUDAGraphDecoder supports batch_size=1"
        P = prompt_ids.shape[1]
        assert P + max_new_tokens + 2 <= self.max_cache_len, (
            f"Sequence length {P + max_new_tokens} exceeds max_cache_len={self.max_cache_len}"
        )

        self._ensure_captured(prompt_ids)
        self.cache.reset()

        prefill_pos = torch.arange(P, device=self.device, dtype=torch.long)
        prefill_out = self.model(
            prompt_ids,
            cache=self.cache,
            cache_position=prefill_pos,
            position_ids=prefill_pos.unsqueeze(0),
            use_cache=True,
        )
        first_tok = prefill_out.logits[:, -1:, :].argmax(-1)
        first_id = int(first_tok.item())
        if max_new_tokens == 1:
            return [first_id]

        assert self._graph is not None
        assert self._static_tok is not None
        assert self._static_out_tok is not None
        assert self._static_cache_pos is not None
        assert self._static_pos_ids is not None
        assert self._static_mask is not None

        self._static_tok.copy_(first_tok)
        self._static_mask.fill_(self._min_val)
        self._static_mask[:, :, :, :P] = 0
        pos_steps = torch.arange(P, P + max_new_tokens, device=self.device, dtype=torch.long)
        zero_scalar = torch.zeros((1,), dtype=self.dtype, device=self.device)

        if pipelined:
            out_buf = torch.empty((max_new_tokens - 1,), dtype=torch.long, device=self.device)
            for step in range(max_new_tokens - 1):
                p = P + step
                self._static_cache_pos.copy_(pos_steps[step : step + 1])
                self._static_pos_ids.copy_(pos_steps[step : step + 1].unsqueeze(0))
                self._static_mask[0, 0, 0, p : p + 1].copy_(zero_scalar)
                self._graph.replay()
                self._static_tok.copy_(self._static_out_tok)
                out_buf[step : step + 1].copy_(self._static_out_tok.view(1))
            return [first_id] + out_buf.cpu().tolist()

        toks = [first_id]
        for step in range(max_new_tokens - 1):
            p = P + step
            self._static_cache_pos.copy_(pos_steps[step : step + 1])
            self._static_pos_ids.copy_(pos_steps[step : step + 1].unsqueeze(0))
            self._static_mask[0, 0, 0, p : p + 1].copy_(zero_scalar)
            self._graph.replay()
            self._static_tok.copy_(self._static_out_tok)
            toks.append(int(self._static_out_tok.item()))
        return toks
