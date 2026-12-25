"""CUDA Graph static-decode benchmark for `qwen35-gdn-triton` and double-stack GGUF on RTX 3050.

Demonstrates why in-place Triton state updates + StaticCache unlock near-roofline decode speed
by collapsing all host/Python/WSL2 launch overhead into a single `CUDAGraph.replay()` per token:
  1. `Qwen/Qwen3.5-0.8B` (FP16): Vanilla eager vs `qwen35-gdn-triton` eager vs `qwen35-gdn-triton` + CUDA Graph
  2. `unsloth/Qwen3.5-2B-GGUF` (`Q4_K_M`): Vanilla CUDA vs Double-Stack eager vs Double-Stack + CUDA Graph
"""

from __future__ import annotations

import gc
import json
import logging
import time
from pathlib import Path

import torch
from kernels import (
    LocalLayerRepository,
    Mode,
    get_local_kernel,
    kernelize,
    use_kernel_mapping,
)
from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache
import transformers.integrations.gguf.kernels as hf_gguf_kernels

logging.getLogger("kernels").setLevel(logging.ERROR)

ROOT = Path("/mnt/c/Users/soumy/Desktop/hf-kernel-forge")
GDN_REPO = ROOT / "kernels" / "qwen35-gdn-triton"
GGUF_REPO = ROOT / "kernels" / "gguf-cuda-triton"
OUT_FILE = ROOT / "benchmarks" / "cudagraph_results.json"


def _kernelize_qwen35(model) -> None:
    mapping = {
        "Qwen3_5GatedDeltaNet": {
            "cuda": {Mode.INFERENCE: LocalLayerRepository(repo_path=GDN_REPO, layer_name="Qwen3_5GatedDeltaNet")}
        },
        "RMSNormZeroCentered": {
            "cuda": {Mode.INFERENCE: LocalLayerRepository(repo_path=GDN_REPO, layer_name="RMSNormZeroCentered")}
        },
        "RMSNormGated": {
            "cuda": {Mode.INFERENCE: LocalLayerRepository(repo_path=GDN_REPO, layer_name="RMSNormGated")}
        },
    }
    with use_kernel_mapping(mapping, inherit_mapping=False):
        kernelize(model, mode=Mode.INFERENCE, device="cuda")


def _run_eager_reference(model, prompt_ids: torch.Tensor, gen_tokens: int = 64) -> tuple[float, list[int]]:
    with torch.inference_mode():
        out = model(prompt_ids, use_cache=True)
        cache = out.past_key_values
        nxt = out.logits[:, -1:, :].argmax(-1)
        toks = [int(nxt.item())]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(gen_tokens - 1):
            out = model(nxt, cache=cache, use_cache=True)
            cache = out.past_key_values
            nxt = out.logits[:, -1:, :].argmax(-1)
            toks.append(int(nxt.item()))
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    return (gen_tokens - 1) / dt, toks


def _run_cudagraph_decode(model, prompt_ids: torch.Tensor, gen_tokens: int = 64, max_cache_len: int = 256) -> tuple[float, float, list[int]]:
    """Capture a single static CUDA Graph for the entire 24-layer decode step using StaticCache."""
    device = prompt_ids.device
    dtype = next(p for p in model.parameters() if p.is_floating_point()).dtype
    B, P = prompt_ids.shape
    assert B == 1 and P + gen_tokens + 8 <= max_cache_len

    # 1. Build a warmup/capture StaticCache and capture the single-token decode graph once
    cap_cache = StaticCache(config=model.config, max_cache_len=max_cache_len)
    with torch.inference_mode():
        prefill_pos = torch.arange(P, device=device, dtype=torch.long)
        _ = model(
            prompt_ids,
            cache=cap_cache,
            cache_position=prefill_pos,
            position_ids=prefill_pos.unsqueeze(0),
            use_cache=True,
        )

        # Static graph input/output buffers
        static_tok = torch.zeros((1, 1), dtype=torch.long, device=device)
        static_cache_pos = torch.tensor([P], dtype=torch.long, device=device)
        static_pos_ids = torch.tensor([[P]], dtype=torch.long, device=device)
        # Explicit static 4D causal mask for full_attention + None for linear_attention (zero dynamic allocations!)
        min_val = torch.finfo(dtype).min
        static_attn_mask = torch.full((1, 1, 1, max_cache_len), min_val, dtype=dtype, device=device)
        static_attn_mask[:, :, :, : P + 1] = 0
        mask_dict = {"full_attention": static_attn_mask, "linear_attention": None}

        # Warmup on side stream before CUDA Graph capture (required by PyTorch/Triton/cuBLAS)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                out = model(
                    static_tok,
                    attention_mask=mask_dict,
                    position_ids=static_pos_ids,
                    cache=cap_cache,
                    cache_position=static_cache_pos,
                    use_cache=True,
                )
                static_out_tok = out.logits[:, -1:, :].argmax(-1)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        # Capture the ENTIRE 24-layer decode step + argmax into ONE CUDA Graph!
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = model(
                static_tok,
                attention_mask=mask_dict,
                position_ids=static_pos_ids,
                cache=cap_cache,
                cache_position=static_cache_pos,
                use_cache=True,
            )
            static_out_tok = out.logits[:, -1:, :].argmax(-1)
        torch.cuda.synchronize()

        # 2. Reset cap_cache cleanly in-place & run real prefill + CUDA-graphed decode!
        cap_cache.reset()
        prefill_out = model(
            prompt_ids,
            cache=cap_cache,
            cache_position=prefill_pos,
            position_ids=prefill_pos.unsqueeze(0),
            use_cache=True,
        )
        first_tok = prefill_out.logits[:, -1:, :].argmax(-1)
        toks = [int(first_tok.item())]

        # Pre-build host/device position step tensors outside the timed loop
        static_tok.copy_(first_tok)
        static_attn_mask.fill_(min_val)
        static_attn_mask[:, :, :, :P] = 0
        pos_steps = torch.arange(P, P + gen_tokens, device=device, dtype=torch.long)
        zero_scalar = torch.zeros((1,), dtype=dtype, device=device)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for step in range(gen_tokens - 1):
            p = P + step
            static_cache_pos.copy_(pos_steps[step : step + 1])
            static_pos_ids.copy_(pos_steps[step : step + 1].unsqueeze(0))
            static_attn_mask[0, 0, 0, p : p + 1].copy_(zero_scalar)
            g.replay()
            static_tok.copy_(static_out_tok)
            toks.append(int(static_out_tok.item()))
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        # Also measure pure GPU throughput without per-step CPU `.item()` sync (streamed decode)
        cap_cache.reset()
        prefill_out = model(
            prompt_ids,
            cache=cap_cache,
            cache_position=prefill_pos,
            position_ids=prefill_pos.unsqueeze(0),
            use_cache=True,
        )
        static_tok.copy_(prefill_out.logits[:, -1:, :].argmax(-1))
        static_attn_mask.fill_(min_val)
        static_attn_mask[:, :, :, :P] = 0
        out_buf = torch.empty((gen_tokens - 1,), dtype=torch.long, device=device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for step in range(gen_tokens - 1):
            p = P + step
            static_cache_pos.copy_(pos_steps[step : step + 1])
            static_pos_ids.copy_(pos_steps[step : step + 1].unsqueeze(0))
            static_attn_mask[0, 0, 0, p : p + 1].copy_(zero_scalar)
            g.replay()
            static_tok.copy_(static_out_tok)
            out_buf[step : step + 1].copy_(static_out_tok.view(1))
        torch.cuda.synchronize()
        dt_async = time.perf_counter() - t0
        toks_async = [toks[0]] + out_buf.cpu().tolist()
        assert toks_async == toks, "Async vs synced CUDA Graph tokens diverged!"

    return (gen_tokens - 1) / dt, (gen_tokens - 1) / dt_async, toks


def main() -> None:
    prompt = "Explain GPU memory bandwidth and why kernel fusion speeds up LLM decoding:"
    results: dict = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}

    # ==================================================================
    # 1. Qwen/Qwen3.5-0.8B (FP16) — Eager vs CUDA Graph
    # ==================================================================
    print("=== 1. Qwen/Qwen3.5-0.8B (FP16) CUDA Graph Decode ===")
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B", local_files_only=True)
    inp = tok(prompt, return_tensors="pt").input_ids.cuda()

    m = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.float16, local_files_only=True).cuda().eval()
    _kernelize_qwen35(m)
    # Warmup eager
    _, _ = _run_eager_reference(m, inp, gen_tokens=6)
    eager_tps, eager_toks = _run_eager_reference(m, inp, gen_tokens=64)
    cg_sync_tps, cg_async_tps, cg_toks = _run_cudagraph_decode(m, inp, gen_tokens=64)
    exact = (eager_toks == cg_toks)
    print(f"  Eager `qwen35-gdn-triton`:          {eager_tps:.2f} tok/s ({1000/eager_tps:.2f} ms/tok)")
    print(f"  CUDA Graph (per-token sync):        {cg_sync_tps:.2f} tok/s ({1000/cg_sync_tps:.2f} ms/tok)")
    print(f"  CUDA Graph (pipelined GPU decode):  {cg_async_tps:.2f} tok/s ({1000/cg_async_tps:.2f} ms/tok)")
    print(f"  64-token exact match with eager:    {exact}")
    results["qwen35_0_8b_fp16"] = {
        "eager_triton_tps": round(eager_tps, 2),
        "cudagraph_sync_tps": round(cg_sync_tps, 2),
        "cudagraph_sync_ms_per_tok": round(1000.0 / cg_sync_tps, 2),
        "cudagraph_async_tps": round(cg_async_tps, 2),
        "cudagraph_async_ms_per_tok": round(1000.0 / cg_async_tps, 2),
        "exact_64tok_match": exact,
    }
    del m
    gc.collect()
    torch.cuda.empty_cache()

    # ==================================================================
    # 2. unsloth/Qwen3.5-2B-GGUF (Q4_K_M) — Double-Stack + CUDA Graph!
    # ==================================================================
    print("\n=== 2. unsloth/Qwen3.5-2B-GGUF (Q4_K_M) Double-Stack + CUDA Graph Decode ===")
    hf_gguf_kernels.kernelize_ggml_layers = lambda model: None
    gguf_mod = get_local_kernel(GGUF_REPO)
    hf_gguf_kernels._gguf_kernel = hf_gguf_kernels.GgufKernel(gguf_mod)

    m2 = AutoModelForCausalLM.from_pretrained(
        "unsloth/Qwen3.5-2B-GGUF",
        gguf_file="Qwen3.5-2B-Q4_K_M.gguf",
        dtype=torch.float32,
        device_map={"": "cuda:0"},
        local_files_only=True,
        use_kernels=False,
    ).eval()
    _kernelize_qwen35(m2)
    vram_mb = torch.cuda.memory_allocated() / 1e6

    _, _ = _run_eager_reference(m2, inp, gen_tokens=6)
    eager2_tps, eager2_toks = _run_eager_reference(m2, inp, gen_tokens=64)
    cg2_sync_tps, cg2_async_tps, cg2_toks = _run_cudagraph_decode(m2, inp, gen_tokens=64)
    exact2 = (eager2_toks == cg2_toks)
    peak2_mb = torch.cuda.max_memory_allocated() / 1e6

    print(f"  Loaded VRAM: {vram_mb:.1f} MB | Peak VRAM: {peak2_mb:.1f} MB")
    print(f"  Eager Double-Stack (GGUF v3 + GDN): {eager2_tps:.2f} tok/s ({1000/eager2_tps:.2f} ms/tok)")
    print(f"  CUDA Graph (per-token sync):        {cg2_sync_tps:.2f} tok/s ({1000/cg2_sync_tps:.2f} ms/tok)")
    print(f"  CUDA Graph (pipelined GPU decode):  {cg2_async_tps:.2f} tok/s ({1000/cg2_async_tps:.2f} ms/tok)")
    print(f"  64-token exact match with eager:    {exact2}")
    print(f"  Sample: {tok.decode(cg2_toks[:36], skip_special_tokens=True)!r}")

    results["qwen35_2b_q4km_double_stack"] = {
        "loaded_vram_mb": round(vram_mb, 1),
        "peak_vram_mb": round(peak2_mb, 1),
        "eager_double_stack_tps": round(eager2_tps, 2),
        "cudagraph_sync_tps": round(cg2_sync_tps, 2),
        "cudagraph_sync_ms_per_tok": round(1000.0 / cg2_sync_tps, 2),
        "cudagraph_async_tps": round(cg2_async_tps, 2),
        "cudagraph_async_ms_per_tok": round(1000.0 / cg2_async_tps, 2),
        "exact_64tok_match": exact2,
    }

    OUT_FILE.write_text(json.dumps(results, indent=2))
    print(f"\nSaved CUDA Graph results to {OUT_FILE}")


if __name__ == "__main__":
    main()
