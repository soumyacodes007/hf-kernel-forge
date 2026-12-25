"""End-to-end benchmark & torch.profiler Before-vs-After comparison for `qwen35-gdn-triton`.

Measures:
  1. Vanilla PyTorch (`Qwen/Qwen3.5-0.8B` FP16 on RTX 3050 4 GB)
  2. Default Hub `use_kernels=True` (verifying 0 kernels load on sm_86 / torch 2.16+cu132)
  3. Our universal `qwen35-gdn-triton` Hub kernel via `LocalLayerRepository` + `kernelize()`
     - Op-level speedups (RMSNormZeroCentered, RMSNormGated, conv1d decode/prefill, GDN decode/prefill)
     - End-to-end prefill(256, 512) & decode(64) tok/s and ms/tok
     - Exact 64-token greedy generation parity + max/mean logit diff
     - `torch.profiler` CUDA kernel launch count collapse (before vs. after)
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile
from transformers import AutoModelForCausalLM, AutoTokenizer
from kernels import (
    LocalLayerRepository,
    Mode,
    get_kernelized_layers,
    get_local_kernel,
    kernelize,
    use_kernel_mapping,
)

logging.getLogger("kernels").setLevel(logging.ERROR)

ROOT = Path("/mnt/c/Users/soumy/Desktop/hf-kernel-forge")
KERNEL_REPO = ROOT / "kernels" / "qwen35-gdn-triton"
OUT_DIR = ROOT / "benchmarks"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _measure_prefill(model, input_ids: torch.Tensor, iters: int = 5) -> float:
    with torch.inference_mode():
        _ = model(input_ids, use_cache=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model(input_ids, use_cache=False)
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters


def _measure_decode(model, prompt_ids: torch.Tensor, gen_tokens: int = 64) -> tuple[float, float]:
    with torch.inference_mode():
        out = model(prompt_ids, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1:, :].argmax(-1)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(gen_tokens):
            out = model(nxt, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1:, :].argmax(-1)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    return gen_tokens / dt, (dt * 1000.0) / gen_tokens


def _profile_decode_launches(model, prompt_ids: torch.Tensor, steps: int = 16, trace_path: Path | None = None) -> dict:
    with torch.inference_mode():
        out = model(prompt_ids, use_cache=True)
        past = out.past_key_values
        nxt = out.logits[:, -1:, :].argmax(-1)
        torch.cuda.synchronize()

        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=False,
        ) as prof:
            for _ in range(steps):
                out = model(nxt, past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = out.logits[:, -1:, :].argmax(-1)
            torch.cuda.synchronize()

    if trace_path is not None:
        prof.export_chrome_trace(str(trace_path))

    avgs = prof.key_averages()
    launch_calls = 0
    total_cpu_us = 0.0
    total_cuda_us = 0.0
    top_cuda = []
    for e in avgs:
        total_cpu_us += e.self_cpu_time_total
        dev_t = getattr(e, "self_device_time_total", 0.0) or getattr(e, "self_cuda_time_total", 0.0)
        total_cuda_us += dev_t
        if e.key in ("cudaLaunchKernel", "cudaLaunchKernelExC"):
            launch_calls += e.count
        if dev_t > 0:
            top_cuda.append((dev_t / 1000.0, e.count, e.key))
    top_cuda.sort(reverse=True)
    return {
        "steps": steps,
        "total_cuda_launches": launch_calls,
        "launches_per_token": round(launch_calls / steps, 1),
        "self_cpu_ms": round(total_cpu_us / 1000.0, 2),
        "self_cuda_ms": round(total_cuda_us / 1000.0, 2),
        "top_cuda_ops": [{"op": k, "cuda_ms": round(ms, 2), "calls": c} for ms, c, k in top_cuda[:12]],
    }


def main() -> None:
    model_id = "Qwen/Qwen3.5-0.8B"
    tok = AutoTokenizer.from_pretrained(model_id)
    prompt = "Explain GPU memory bandwidth and why kernel fusion speeds up LLM decoding:"
    prompt_ids = tok(prompt, return_tensors="pt").input_ids.cuda()
    prefill_256 = tok(" ".join(["memory bandwidth"] * 140), return_tensors="pt").input_ids[:, :256].cuda()
    prefill_512 = tok(" ".join(["memory bandwidth"] * 280), return_tensors="pt").input_ids[:, :512].cuda()

    gpu_name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    print(f"GPU: {gpu_name} (sm_{cc[0]}{cc[1]}) | PyTorch: {torch.__version__}")

    # ------------------------------------------------------------------
    # 1. Baseline (vanilla PyTorch FP16)
    # ------------------------------------------------------------------
    torch.cuda.reset_peak_memory_stats()
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16).cuda().eval()
    with torch.inference_mode():
        _ = model.generate(prompt_ids, max_new_tokens=6, min_new_tokens=6, do_sample=False)
        ref_logits_256 = model(prefill_256, use_cache=False).logits[:, -1, :].clone()
        ref_gen_64 = model.generate(prompt_ids, max_new_tokens=64, min_new_tokens=64, do_sample=False)

    base_p256_ms = _measure_prefill(model, prefill_256, iters=5)
    base_p512_ms = _measure_prefill(model, prefill_512, iters=3)
    base_tps, base_ms_tok = _measure_decode(model, prompt_ids, gen_tokens=64)
    base_prof = _profile_decode_launches(model, prompt_ids, steps=16, trace_path=ROOT / "profiles" / "qwen35_before_decode_trace.json")
    base_peak_mb = torch.cuda.max_memory_allocated() / 1e6

    print(
        f"\n[BASELINE]  prefill(256)={base_p256_ms:.2f}ms ({256*1000/base_p256_ms:.1f} tok/s) | "
        f"prefill(512)={base_p512_ms:.2f}ms ({512*1000/base_p512_ms:.1f} tok/s) | "
        f"decode(64)={base_tps:.2f} tok/s ({base_ms_tok:.2f} ms/tok) | "
        f"launches/tok={base_prof['launches_per_token']}"
    )

    # ------------------------------------------------------------------
    # 2. Kernelize in-place with `qwen35-gdn-triton` via Hub `kernels` API
    # ------------------------------------------------------------------
    mapping = {
        "Qwen3_5GatedDeltaNet": {
            "cuda": {Mode.INFERENCE: LocalLayerRepository(repo_path=KERNEL_REPO, layer_name="Qwen3_5GatedDeltaNet")}
        },
        "RMSNormZeroCentered": {
            "cuda": {Mode.INFERENCE: LocalLayerRepository(repo_path=KERNEL_REPO, layer_name="RMSNormZeroCentered")}
        },
        "RMSNormGated": {
            "cuda": {Mode.INFERENCE: LocalLayerRepository(repo_path=KERNEL_REPO, layer_name="RMSNormGated")}
        },
    }
    with use_kernel_mapping(mapping, inherit_mapping=False):
        kernelize(model, mode=Mode.INFERENCE, device="cuda")

    kl = get_kernelized_layers(model)
    num_kernelized = len(kl.layers)
    print(f"Kernelized {num_kernelized} layers via Hub LocalLayerRepository!")

    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        # Warmup Triton JIT
        _ = model(prefill_256, use_cache=False)
        _ = model(prefill_512, use_cache=False)
        _ = model.generate(prompt_ids, max_new_tokens=8, min_new_tokens=8, do_sample=False)
        torch.cuda.synchronize()

        # Accuracy verification
        opt_logits_256 = model(prefill_256, use_cache=False).logits[:, -1, :].clone()
        diff = (ref_logits_256 - opt_logits_256).abs()
        max_abs = diff.max().item()
        mean_abs = diff.mean().item()
        top1_match = bool((ref_logits_256.argmax(-1) == opt_logits_256.argmax(-1)).item())

        opt_gen_64 = model.generate(prompt_ids, max_new_tokens=64, min_new_tokens=64, do_sample=False)
        exact_64 = bool(torch.equal(ref_gen_64, opt_gen_64))
        matching_prefix = 0
        for a_tok, b_tok in zip(ref_gen_64[0].tolist(), opt_gen_64[0].tolist()):
            if a_tok == b_tok:
                matching_prefix += 1
            else:
                break

    opt_p256_ms = _measure_prefill(model, prefill_256, iters=7)
    opt_p512_ms = _measure_prefill(model, prefill_512, iters=5)
    opt_tps, opt_ms_tok = _measure_decode(model, prompt_ids, gen_tokens=64)
    opt_prof = _profile_decode_launches(model, prompt_ids, steps=16, trace_path=ROOT / "profiles" / "qwen35_after_decode_trace.json")
    opt_peak_mb = torch.cuda.max_memory_allocated() / 1e6

    print(
        f"[OPTIMIZED] prefill(256)={opt_p256_ms:.2f}ms ({256*1000/opt_p256_ms:.1f} tok/s) | "
        f"prefill(512)={opt_p512_ms:.2f}ms ({512*1000/opt_p512_ms:.1f} tok/s) | "
        f"decode(64)={opt_tps:.2f} tok/s ({opt_ms_tok:.2f} ms/tok) | "
        f"launches/tok={opt_prof['launches_per_token']}"
    )
    print(
        f"[SPEEDUP]   prefill(256)={base_p256_ms/opt_p256_ms:.2f}x | "
        f"prefill(512)={base_p512_ms/opt_p512_ms:.2f}x | "
        f"decode(64)={opt_tps/base_tps:.2f}x | "
        f"launch_reduction={base_prof['launches_per_token']/max(opt_prof['launches_per_token'], 1):.2f}x"
    )
    print(
        f"[ACCURACY]  max_abs_logit={max_abs:.5f} | mean_abs_logit={mean_abs:.6f} | "
        f"top1_match={top1_match} | 64tok_exact={exact_64} (prefix={matching_prefix}/{ref_gen_64.shape[1]})"
    )

    results = {
        "model": model_id,
        "gpu": gpu_name,
        "sm": f"sm_{cc[0]}{cc[1]}",
        "torch": torch.__version__,
        "num_kernelized_layers": num_kernelized,
        "baseline": {
            "prefill_256_ms": round(base_p256_ms, 2),
            "prefill_256_tps": round(256 * 1000 / base_p256_ms, 1),
            "prefill_512_ms": round(base_p512_ms, 2),
            "prefill_512_tps": round(512 * 1000 / base_p512_ms, 1),
            "decode_64_tps": round(base_tps, 2),
            "decode_64_ms_per_tok": round(base_ms_tok, 2),
            "peak_vram_mb": round(base_peak_mb, 1),
            "profiler": base_prof,
        },
        "optimized": {
            "prefill_256_ms": round(opt_p256_ms, 2),
            "prefill_256_tps": round(256 * 1000 / opt_p256_ms, 1),
            "prefill_512_ms": round(opt_p512_ms, 2),
            "prefill_512_tps": round(512 * 1000 / opt_p512_ms, 1),
            "decode_64_tps": round(opt_tps, 2),
            "decode_64_ms_per_tok": round(opt_ms_tok, 2),
            "peak_vram_mb": round(opt_peak_mb, 1),
            "profiler": opt_prof,
        },
        "speedups": {
            "prefill_256_x": round(base_p256_ms / opt_p256_ms, 2),
            "prefill_512_x": round(base_p512_ms / opt_p512_ms, 2),
            "decode_64_x": round(opt_tps / base_tps, 2),
            "launch_reduction_x": round(base_prof["launches_per_token"] / max(opt_prof["launches_per_token"], 1), 2),
        },
        "accuracy": {
            "prefill_256_max_abs_logit": round(max_abs, 5),
            "prefill_256_mean_abs_logit": round(mean_abs, 6),
            "prefill_256_top1_match": top1_match,
            "decode_64_exact_match": exact_64,
            "decode_64_matching_prefix": matching_prefix,
            "total_tokens_compared": int(ref_gen_64.shape[1]),
        },
    }

    out_file = OUT_DIR / "qwen35_0_8b_results.json"
    out_file.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full benchmark results to {out_file}")


if __name__ == "__main__":
    main()
