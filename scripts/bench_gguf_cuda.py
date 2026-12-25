"""End-to-end & op-level benchmark for `gguf-cuda-triton` (+ composition with `qwen35-gdn-triton`).

Proves:
  1. Op-level Triton fused GEMV (`mul_mat_vec`) & `dequantize` speedup over `transformers`'s
     pure-PyTorch `dequantize() + matmul` fallback across Q4_K, Q5_K, Q6_K, Q8_0, Q4_0.
  2. Real-model CUDA GGUF inference on a 4 GB RTX 3050 Laptop GPU where vanilla `transformers`
     has NO CUDA GGUF kernel (`ggml-org/ggml-quantization` is Metal-only) and falls back to
     full FP16/FP32 dequantization (OOMing 2B-3B models on 4 GB VRAM!).
  3. Composing BOTH our Hub kernels (`gguf-cuda-triton` + `qwen35-gdn-triton`) on
     `unsloth/Qwen3.5-2B-GGUF` (`Qwen3.5-2B-Q4_K_M.gguf`) — the CUDA counterpart to
     Hugging Face's Apple Metal GGUF + Qwen3.5 stack!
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
    get_kernelized_layers,
    get_local_kernel,
    kernelize,
    use_kernel_mapping,
)
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.integrations.gguf.dequant import GGML_BLOCK, GGML_NAME, dequantize as ref_dequantize
import transformers.integrations.gguf.kernels as hf_gguf_kernels

logging.getLogger("kernels").setLevel(logging.ERROR)

ROOT = Path("/mnt/c/Users/soumy/Desktop/hf-kernel-forge")
GGUF_KERNEL_REPO = ROOT / "kernels" / "gguf-cuda-triton"
GDN_KERNEL_REPO = ROOT / "kernels" / "qwen35-gdn-triton"
OUT_DIR = ROOT / "benchmarks"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _make_gguf_blocks(rows: int, cols: int, ggml_type: int) -> torch.Tensor:
    block_elems, block_bytes = GGML_BLOCK[ggml_type]
    num_blocks = cols // block_elems
    raw = torch.randint(0, 256, (rows, num_blocks, block_bytes), dtype=torch.uint8, device="cuda")
    scales = (torch.randn(rows, num_blocks, 1, dtype=torch.float16, device="cuda") * 0.05).view(torch.uint8)
    dmins = (torch.randn(rows, num_blocks, 1, dtype=torch.float16, device="cuda") * 0.02).view(torch.uint8)
    if ggml_type in (2, 8):
        raw[:, :, 0:2] = scales
    elif ggml_type in (12, 13):
        raw[:, :, 0:2] = scales
        raw[:, :, 2:4] = dmins
    elif ggml_type == 14:
        raw[:, :, 208:210] = scales
    return raw.reshape(rows, num_blocks * block_bytes).contiguous()


def bench_op_level(gguf_mod) -> list[dict]:
    """Benchmark (N=4096, K=2048) GEMV (M=1) and dequantize across all 5 quant types."""
    N, K = 4096, 2048
    x = torch.randn(1, K, dtype=torch.float16, device="cuda")
    # Boost GPU clocks before timing the first quant format
    _warm = torch.randn(2048, 2048, dtype=torch.float16, device="cuda")
    for _ in range(10):
        _ = _warm @ _warm
    torch.cuda.synchronize()
    del _warm

    rows_out = []
    print("\n=== Op-level GGUF Benchmark (N=4096, K=2048, M=1, FP16 input) ===")
    for qtype in (12, 13, 14, 8, 2):
        name = GGML_NAME[qtype]
        w = _make_gguf_blocks(N, K, qtype)
        # Warmup
        _ = gguf_mod.mul_mat_vec(w, x, qtype, N)
        _ = gguf_mod.dequantize(w, qtype, N, K, torch.float16)
        w_ref = ref_dequantize(w, qtype, torch.float16).reshape(N, K)
        _ = x @ w_ref.T
        torch.cuda.synchronize()

        # Pure-PyTorch fallback: dequantize on the fly + matmul
        iters = 30
        t0 = time.perf_counter()
        for _ in range(iters):
            wu = ref_dequantize(w, qtype, torch.float16).reshape(N, K)
            _ = x @ wu.T
        torch.cuda.synchronize()
        py_gemv_ms = (time.perf_counter() - t0) * 1000.0 / iters

        # Our fused Triton mul_mat_vec
        iters_opt = 100
        t0 = time.perf_counter()
        for _ in range(iters_opt):
            y_opt = gguf_mod.mul_mat_vec(w, x, qtype, N)
        torch.cuda.synchronize()
        tri_gemv_ms = (time.perf_counter() - t0) * 1000.0 / iters_opt

        # Compare dequantize speed too (prefill path)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = ref_dequantize(w, qtype, torch.float16).reshape(N, K)
        torch.cuda.synchronize()
        py_deq_ms = (time.perf_counter() - t0) * 1000.0 / iters

        t0 = time.perf_counter()
        for _ in range(iters_opt):
            _ = gguf_mod.dequantize(w, qtype, N, K, torch.float16)
        torch.cuda.synchronize()
        tri_deq_ms = (time.perf_counter() - t0) * 1000.0 / iters_opt

        # Effective memory bandwidth of our fused GEMV (reading packed weight bytes)
        gb_s = (w.numel() / (tri_gemv_ms * 1e-3)) / 1e9
        max_err = (y_opt - (x.float() @ ref_dequantize(w, qtype, torch.float32).reshape(N, K).T)).abs().max().item()

        entry = {
            "quant": name,
            "ggml_type": qtype,
            "packed_mb": round(w.numel() / 1e6, 2),
            "fp16_mb": round(N * K * 2 / 1e6, 2),
            "pytorch_fallback_gemv_ms": round(py_gemv_ms, 3),
            "triton_fused_gemv_ms": round(tri_gemv_ms, 3),
            "gemv_speedup_x": round(py_gemv_ms / tri_gemv_ms, 2),
            "triton_effective_gb_s": round(gb_s, 1),
            "pytorch_dequant_ms": round(py_deq_ms, 3),
            "triton_dequant_ms": round(tri_deq_ms, 3),
            "dequant_speedup_x": round(py_deq_ms / tri_deq_ms, 2),
            "max_abs_err": round(max_err, 5),
        }
        rows_out.append(entry)
        print(
            f"  {name:4s}: PyTorch fallback={py_gemv_ms:.3f}ms -> Triton GEMV={tri_gemv_ms:.3f}ms "
            f"({entry['gemv_speedup_x']:.1f}x, {gb_s:.1f} GB/s) | dequant {entry['dequant_speedup_x']:.1f}x | err={max_err:.5f}"
        )
    return rows_out


def _measure_decode_loop(model, input_ids: torch.Tensor, gen_tokens: int = 48) -> tuple[float, float, list[int]]:
    with torch.inference_mode():
        out = model(input_ids, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1:, :].argmax(-1)
        toks = [int(nxt.item())]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(gen_tokens - 1):
            out = model(nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1:, :].argmax(-1)
            toks.append(int(nxt.item()))
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    return (gen_tokens - 1) / dt, (dt * 1000.0) / (gen_tokens - 1), toks


def bench_gguf_model(repo_id: str, gguf_file: str, also_kernelize_gdn: bool = False, tokenizer_repo: str | None = None) -> dict:
    """Test vanilla transformers CUDA load (expected OOM or slow unpack) vs our gguf-cuda-triton."""
    print(f"\n=== Real GGUF Model Benchmark: {repo_id} / {gguf_file} ===")
    result: dict = {"repo_id": repo_id, "gguf_file": gguf_file}

    # Prevent upstream transformers bug where kernelize_ggml_layers downloads mps-only Metal repos on CUDA
    hf_gguf_kernels.kernelize_ggml_layers = lambda model: None
    tok = AutoTokenizer.from_pretrained(tokenizer_repo or repo_id, gguf_file=None if tokenizer_repo else gguf_file, local_files_only=True)
    prompt = "Explain GPU memory bandwidth in one concise paragraph:"
    inp = tok(prompt, return_tensors="pt").input_ids.cuda()

    # 1. Vanilla transformers (no CUDA GGUF kernel -> forces full dequantization)
    hf_gguf_kernels._gguf_kernel = False
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        t0 = time.perf_counter()
        m_van = AutoModelForCausalLM.from_pretrained(
            repo_id,
            gguf_file=gguf_file,
            dtype=torch.float16,
            device_map={"": "cuda:0"},
            local_files_only=True,
            use_kernels=False,
        ).eval()
        load_s = time.perf_counter() - t0
        vram_mb = torch.cuda.memory_allocated() / 1e6
        _ = _measure_decode_loop(m_van, inp, gen_tokens=6)
        tps, ms_tok, _ = _measure_decode_loop(m_van, inp, gen_tokens=32)
        result["vanilla_cuda"] = {
            "status": "ok",
            "load_s": round(load_s, 2),
            "vram_mb": round(vram_mb, 1),
            "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
            "decode_tps": round(tps, 2),
            "decode_ms_per_tok": round(ms_tok, 2),
        }
        print(f"  [VANILLA CUDA] loaded={vram_mb:.1f} MB | peak={result['vanilla_cuda']['peak_vram_mb']:.1f} MB | decode={tps:.2f} tok/s ({ms_tok:.2f} ms/tok)")
        del m_van
    except Exception as e:
        peak = torch.cuda.max_memory_allocated() / 1e6
        result["vanilla_cuda"] = {
            "status": "OOM" if "OutOfMemory" in type(e).__name__ or "out of memory" in str(e).lower() else "error",
            "error": f"{type(e).__name__}: {str(e)[:220]}",
            "peak_vram_before_fail_mb": round(peak, 1),
        }
        print(f"  [VANILLA CUDA] FAILED ({result['vanilla_cuda']['status']}): {result['vanilla_cuda']['error']}")

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # 2. Load with our `gguf-cuda-triton` kernel registered!
    # Pass dtype=torch.float32 as transformers recommends for packed GGUF (weights stay uint8 -> zero extra VRAM, zero fp16<->fp32 casts!)
    gguf_mod = get_local_kernel(GGUF_KERNEL_REPO)
    hf_gguf_kernels._gguf_kernel = hf_gguf_kernels.GgufKernel(gguf_mod)

    t0 = time.perf_counter()
    m = AutoModelForCausalLM.from_pretrained(
        repo_id,
        gguf_file=gguf_file,
        dtype=torch.float32,
        device_map={"": "cuda:0"},
        local_files_only=True,
        use_kernels=False,
    ).eval()
    load_s = time.perf_counter() - t0
    vram_mb = torch.cuda.memory_allocated() / 1e6
    num_gguf_lin = sum(1 for mod in m.modules() if type(mod).__name__ == "GgufLinear")
    num_gguf_emb = sum(1 for mod in m.modules() if type(mod).__name__ == "GgufEmbedding")
    print(
        f"  [GGUF-CUDA-TRITON] loaded in {load_s:.2f}s | VRAM={vram_mb:.1f} MB | "
        f"packed modules: {num_gguf_lin} GgufLinear + {num_gguf_emb} GgufEmbedding"
    )

    # Warmup + measure decode
    _ = _measure_decode_loop(m, inp, gen_tokens=6)
    tps_gguf, ms_gguf, gen_toks_gguf = _measure_decode_loop(m, inp, gen_tokens=48)
    sample_text = tok.decode(gen_toks_gguf, skip_special_tokens=True)
    peak_gguf = torch.cuda.max_memory_allocated() / 1e6

    result["gguf_cuda_triton"] = {
        "status": "ok",
        "load_s": round(load_s, 2),
        "vram_mb": round(vram_mb, 1),
        "peak_vram_mb": round(peak_gguf, 1),
        "num_gguf_linear": num_gguf_lin,
        "num_gguf_embedding": num_gguf_emb,
        "decode_tps": round(tps_gguf, 2),
        "decode_ms_per_tok": round(ms_gguf, 2),
        "sample_output": sample_text[:200],
    }
    print(f"  [GGUF-CUDA-TRITON] decode={tps_gguf:.2f} tok/s ({ms_gguf:.2f} ms/tok) | peak={peak_gguf:.1f} MB")
    print(f"  [SAMPLE] {sample_text[:140]!r}")

    # 3. Optional double-stack: compose with `qwen35-gdn-triton` too!
    if also_kernelize_gdn:
        mapping = {
            "Qwen3_5GatedDeltaNet": {
                "cuda": {Mode.INFERENCE: LocalLayerRepository(repo_path=GDN_KERNEL_REPO, layer_name="Qwen3_5GatedDeltaNet")}
            },
            "RMSNormZeroCentered": {
                "cuda": {Mode.INFERENCE: LocalLayerRepository(repo_path=GDN_KERNEL_REPO, layer_name="RMSNormZeroCentered")}
            },
            "RMSNormGated": {
                "cuda": {Mode.INFERENCE: LocalLayerRepository(repo_path=GDN_KERNEL_REPO, layer_name="RMSNormGated")}
            },
        }
        with use_kernel_mapping(mapping, inherit_mapping=False):
            kernelize(m, mode=Mode.INFERENCE, device="cuda")
        kl = get_kernelized_layers(m)
        _ = _measure_decode_loop(m, inp, gen_tokens=6)
        tps_both, ms_both, gen_toks_both = _measure_decode_loop(m, inp, gen_tokens=48)
        sample_both = tok.decode(gen_toks_both, skip_special_tokens=True)
        peak_both = torch.cuda.max_memory_allocated() / 1e6
        result["gguf_plus_gdn_triton"] = {
            "status": "ok",
            "num_kernelized_layers": len(kl.layers),
            "peak_vram_mb": round(peak_both, 1),
            "decode_tps": round(tps_both, 2),
            "decode_ms_per_tok": round(ms_both, 2),
            "speedup_over_gguf_only_x": round(tps_both / tps_gguf, 2),
            "exact_token_match_with_gguf_only": gen_toks_both == gen_toks_gguf,
            "sample_output": sample_both[:200],
        }
        print(
            f"  [GGUF + GDN TRITON] decode={tps_both:.2f} tok/s ({ms_both:.2f} ms/tok) "
            f"[{tps_both/tps_gguf:.2f}x over GGUF-only!] | exact_match={gen_toks_both == gen_toks_gguf}"
        )

    del m
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> None:
    gguf_mod = get_local_kernel(GGUF_KERNEL_REPO)
    op_results = bench_op_level(gguf_mod)

    models = []
    # Check which GGUFs are present in local cache and benchmark them
    from huggingface_hub import try_to_load_from_cache

    candidates = [
        ("unsloth/Qwen3.5-2B-GGUF", "Qwen3.5-2B-Q4_K_M.gguf", True, "Qwen/Qwen3.5-0.8B"),
        ("Qwen/Qwen2.5-3B-Instruct-GGUF", "qwen2.5-3b-instruct-q4_k_m.gguf", False, None),
    ]
    for repo_id, fname, is_qwen35, tok_repo in candidates:
        cached = try_to_load_from_cache(repo_id=repo_id, filename=fname)
        if cached and isinstance(cached, str) and Path(cached).exists():
            models.append(bench_gguf_model(repo_id, fname, also_kernelize_gdn=is_qwen35, tokenizer_repo=tok_repo))
        else:
            print(f"Skipping {repo_id}/{fname} (not yet downloaded)")

    out = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "op_level": op_results,
        "models": models,
    }
    out_file = OUT_DIR / "gguf_cuda_results.json"
    out_file.write_text(json.dumps(out, indent=2))
    print(f"\nSaved GGUF CUDA results to {out_file}")


if __name__ == "__main__":
    main()
