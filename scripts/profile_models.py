"""Multi-model torch.profiler baseline harness for RTX 3050 (4 GB, sm_86) & CPU.

Profiles candidate Hugging Face models during prefill and autoregressive decode,
saving Chrome traces, op-level breakdown tables, and a structured JSON summary so
we optimize the real measured bottleneck rather than guessing.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT_DIR = Path(__file__).resolve().parent.parent / "profiles"
PROMPT = (
    "Explain why GPU memory bandwidth is the main bottleneck during autoregressive "
    "LLM token generation, and how operator fusion helps on a 4 GB laptop GPU."
)

DEFAULT_MODELS = [
    {"slug": "qwen3_5_0_8b", "repo": "Qwen/Qwen3.5-0.8B", "dtype": "float16", "gguf_file": None},
    {"slug": "qwen3_1_7b", "repo": "Qwen/Qwen3-1.7B", "dtype": "float16", "gguf_file": None},
    {"slug": "smollm2_1_7b", "repo": "HuggingFaceTB/SmolLM2-1.7B-Instruct", "dtype": "float16", "gguf_file": None},
    {
        "slug": "qwen2_5_3b_gguf_q4km",
        "repo": "Qwen/Qwen2.5-3B-Instruct-GGUF",
        "dtype": "float16",
        "gguf_file": "qwen2.5-3b-instruct-q4_k_m.gguf",
    },
]


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _dtype_from_str(name: str) -> torch.dtype:
    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[name]


def _profile_one(spec: dict, *, device: str, decode_steps: int, prefill_len: int) -> dict:
    slug = spec["slug"]
    repo = spec["repo"]
    gguf_file = spec.get("gguf_file")
    dtype = _dtype_from_str(spec["dtype"])

    print(f"\n==================== {slug} ({repo}) ====================", flush=True)
    _clear_cuda()
    t_load0 = time.perf_counter()

    load_kwargs: dict = {"dtype": dtype, "low_cpu_mem_usage": True}
    if gguf_file:
        load_kwargs["gguf_file"] = gguf_file

    tok_kwargs = {"gguf_file": gguf_file} if gguf_file else {}
    tokenizer = AutoTokenizer.from_pretrained(repo, **tok_kwargs)
    model = AutoModelForCausalLM.from_pretrained(repo, **load_kwargs)
    model = model.to(device).eval()
    load_s = time.perf_counter() - t_load0

    param_count = sum(p.numel() for p in model.parameters())
    vram_after_load_mb = (
        torch.cuda.memory_allocated() / (1024**2) if device == "cuda" else 0.0
    )
    print(
        f"Loaded in {load_s:.1f}s | params={param_count/1e6:.1f}M | "
        f"VRAM_loaded={vram_after_load_mb:.1f} MB | model_type={getattr(model.config, 'model_type', '?')}",
        flush=True,
    )

    # Build exact-length prompt tensor for apples-to-apples prefill + decode
    base_ids = tokenizer(PROMPT, return_tensors="pt").input_ids
    reps = max(1, (prefill_len + base_ids.shape[1] - 1) // base_ids.shape[1])
    input_ids = base_ids.repeat(1, reps)[:, :prefill_len].to(device)
    attn_mask = torch.ones_like(input_ids)

    # Warmup
    with torch.inference_mode():
        _ = model.generate(
            input_ids,
            attention_mask=attn_mask,
            max_new_tokens=8,
            min_new_tokens=8,
            do_sample=False,
            use_cache=True,
        )
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    # 1. Measure prefill latency cleanly
    prefill_times_ms = []
    with torch.inference_mode():
        for _ in range(3):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=True)
            if device == "cuda":
                torch.cuda.synchronize()
            prefill_times_ms.append((time.perf_counter() - t0) * 1000.0)
            del out
    prefill_ms = sorted(prefill_times_ms)[1]

    # 2. Measure clean decode throughput (token-by-token loop with KV cache so we isolate decode!)
    with torch.inference_mode():
        out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        if device == "cuda":
            torch.cuda.synchronize()
        t_dec0 = time.perf_counter()
        for _ in range(decode_steps):
            out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
            past = out.past_key_values
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        if device == "cuda":
            torch.cuda.synchronize()
        decode_s = time.perf_counter() - t_dec0
        decode_tok_s = decode_steps / decode_s
        del out, past

    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024**2) if device == "cuda" else 0.0
    )

    # 3. torch.profiler capture on 1 prefill + 16 decode steps
    activities = [ProfilerActivity.CPU]
    if device == "cuda":
        activities.append(ProfilerActivity.CUDA)

    prof_steps = min(16, decode_steps)
    with torch.inference_mode():
        out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        if device == "cuda":
            torch.cuda.synchronize()

        with profile(
            activities=activities,
            record_shapes=True,
            profile_memory=False,
        ) as prof_dec:
            for _ in range(prof_steps):
                out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
                past = out.past_key_values
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
            if device == "cuda":
                torch.cuda.synchronize()

        with profile(
            activities=activities,
            record_shapes=True,
            profile_memory=False,
        ) as prof_pre:
            _ = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=True)
            if device == "cuda":
                torch.cuda.synchronize()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    trace_path = OUT_DIR / f"{slug}_decode_trace.json"
    prof_dec.export_chrome_trace(str(trace_path))

    sort_cuda = "self_cuda_time_total" if device == "cuda" else "self_cpu_time_total"
    dec_cuda_table = prof_dec.key_averages().table(sort_by=sort_cuda, row_limit=25)
    dec_cpu_table = prof_dec.key_averages().table(sort_by="self_cpu_time_total", row_limit=25)
    pre_cuda_table = prof_pre.key_averages().table(sort_by=sort_cuda, row_limit=20)

    report_txt = (
        f"=== {slug} ({repo}) ===\n"
        f"model_type={getattr(model.config, 'model_type', '?')} | params={param_count} | "
        f"VRAM_load={vram_after_load_mb:.1f} MB | VRAM_peak={peak_vram_mb:.1f} MB\n"
        f"prefill({prefill_len} tok)={prefill_ms:.1f} ms ({prefill_len / (prefill_ms/1000):.1f} tok/s)\n"
        f"decode({decode_steps} tok)={decode_s*1000:.1f} ms ({decode_tok_s:.2f} tok/s, {decode_s*1000/decode_steps:.2f} ms/tok)\n\n"
        f"--- DECODE TOP OPS ({sort_cuda}) ---\n{dec_cuda_table}\n\n"
        f"--- DECODE TOP OPS (self_cpu_time_total) ---\n{dec_cpu_table}\n\n"
        f"--- PREFILL TOP OPS ({sort_cuda}) ---\n{pre_cuda_table}\n"
    )
    (OUT_DIR / f"{slug}_profile.txt").write_text(report_txt, encoding="utf-8")

    # Extract top ops programmatically
    def _top_ops(prof_obj, attr: str, n: int = 12):
        avgs = sorted(prof_obj.key_averages(), key=lambda e: getattr(e, attr, 0), reverse=True)
        total = sum(getattr(e, attr, 0) for e in avgs) or 1.0
        rows = []
        for e in avgs[:n]:
            val = getattr(e, attr, 0)
            rows.append(
                {
                    "op": e.key,
                    "calls": int(e.count),
                    "self_ms": round(val / 1000.0, 3),
                    "pct": round(100.0 * val / total, 2),
                    "cpu_ms": round(e.self_cpu_time_total / 1000.0, 3),
                }
            )
        return rows, round(total / 1000.0, 3)

    cuda_attr = "self_device_time_total" if hasattr(prof_dec.key_averages()[0], "self_device_time_total") else "self_cuda_time_total"
    dec_top_dev, dec_total_dev_ms = _top_ops(prof_dec, cuda_attr if device == "cuda" else "self_cpu_time_total")
    dec_top_cpu, dec_total_cpu_ms = _top_ops(prof_dec, "self_cpu_time_total")
    pre_top_dev, pre_total_dev_ms = _top_ops(prof_pre, cuda_attr if device == "cuda" else "self_cpu_time_total")

    # Inspect module class counts in the model
    cls_counts: dict[str, int] = {}
    for _, m in model.named_modules():
        cn = type(m).__name__
        cls_counts[cn] = cls_counts.get(cn, 0) + 1

    res = {
        "slug": slug,
        "repo": repo,
        "gguf_file": gguf_file,
        "model_type": getattr(model.config, "model_type", "?"),
        "params": param_count,
        "load_s": round(load_s, 2),
        "vram_load_mb": round(vram_after_load_mb, 1),
        "vram_peak_mb": round(peak_vram_mb, 1),
        "prefill_len": prefill_len,
        "prefill_ms": round(prefill_ms, 2),
        "prefill_tok_s": round(prefill_len / (prefill_ms / 1000.0), 1),
        "decode_steps": decode_steps,
        "decode_ms_per_tok": round(decode_s * 1000.0 / decode_steps, 2),
        "decode_tok_s": round(decode_tok_s, 2),
        "prof_decode_total_device_ms": dec_total_dev_ms,
        "prof_decode_total_cpu_ms": dec_total_cpu_ms,
        "prof_prefill_total_device_ms": pre_total_dev_ms,
        "decode_top_device_ops": dec_top_dev,
        "decode_top_cpu_ops": dec_top_cpu,
        "prefill_top_device_ops": pre_top_dev,
        "module_classes": {k: v for k, v in sorted(cls_counts.items(), key=lambda kv: -kv[1])[:15]},
    }

    print(
        f"RESULT {slug}: prefill={res['prefill_ms']}ms ({res['prefill_tok_s']} tok/s) | "
        f"decode={res['decode_tok_s']} tok/s ({res['decode_ms_per_tok']} ms/tok) | "
        f"peakVRAM={res['vram_peak_mb']}MB | prof_dev={dec_total_dev_ms}ms vs prof_cpu={dec_total_cpu_ms}ms",
        flush=True,
    )
    del model, tokenizer
    _clear_cuda()
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slugs", nargs="*", default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--decode-steps", type=int, default=48)
    parser.add_argument("--prefill-len", type=int, default=256)
    args = parser.parse_args()

    selected = [m for m in DEFAULT_MODELS if not args.slugs or m["slug"] in args.slugs]
    results = []
    for spec in selected:
        try:
            results.append(_profile_one(spec, device=args.device, decode_steps=args.decode_steps, prefill_len=args.prefill_len))
        except Exception as exc:
            print(f"FAILED {spec['slug']}: {exc}", flush=True)
            results.append({"slug": spec["slug"], "repo": spec["repo"], "error": str(exc)})
            _clear_cuda()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()
