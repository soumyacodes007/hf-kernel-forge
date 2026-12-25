"""Generate publication-grade dark-theme benchmark charts for HF Kernel Forge.

Reads verified JSON outputs from `benchmarks/` and saves crisp 200-DPI PNG charts to `charts/`:
  1. `01_qwen35_e2e_and_launches.png` — Qwen3.5-0.8B decode progression (6.72 -> 17.05 -> 85.94 -> 106.95 tok/s), prefill, & launch collapse
  2. `02_op_microbenchmarks.png` — Op-level Triton speedups across both `qwen35-gdn-triton` & `gguf-cuda-triton` v3 (1-warp int32 K-quants)
  3. `03_gguf_double_stack_vram_speed.png` — 4 GB RTX 3050 VRAM (7.53 GB / 4.53 GB -> 1.27 GB / 1.88 GB) & Decode Speed (3.98 -> 57.63 tok/s)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/mnt/c/Users/soumy/Desktop/hf-kernel-forge")
BENCH = ROOT / "benchmarks"
CHARTS = ROOT / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#e6edf3",
    "text.color": "#e6edf3",
    "xtick.color": "#c9d1d9",
    "ytick.color": "#c9d1d9",
    "grid.color": "#21262d",
    "font.family": "DejaVu Sans",
    "axes.titleweight": "bold",
})

C_BASE = "#6e7681"
C_BLUE = "#58a6ff"
C_GREEN = "#3fb950"
C_TEAL = "#2dd4bf"
C_ORANGE = "#f78166"
C_RED = "#f85149"
C_PURPLE = "#bc8cff"


def chart_1_qwen35_e2e() -> None:
    d = json.loads((BENCH / "qwen35_0_8b_results.json").read_text())
    cg = json.loads((BENCH / "cudagraph_results.json").read_text())["qwen35_0_8b_fp16"]
    b, o = d["baseline"], d["optimized"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=200)
    fig.suptitle(
        "Qwen/Qwen3.5-0.8B (FP16) on NVIDIA RTX 3050 4 GB (sm_86) — `qwen35-gdn-triton` Hub Kernel",
        fontsize=13, fontweight="bold", y=0.98,
    )

    # Panel 1: Decode progression (Vanilla -> Hub default -> Eager Triton -> CUDA Graph Sync -> Pipelined)
    ax = axes[0]
    labels = [
        "Vanilla\nPyTorch",
        "Hub Default\n(0 loaded)",
        "Triton\nEager",
        "Triton +\nCUDAGraph\n(sync)",
        "Triton +\nCUDAGraph\n(pipelined)",
    ]
    vals = [
        b["decode_64_tps"],
        7.46,
        cg["eager_triton_tps"],
        cg["cudagraph_sync_tps"],
        cg["cudagraph_async_tps"],
    ]
    colors = [C_BASE, C_ORANGE, C_BLUE, C_GREEN, C_TEAL]
    bars = ax.bar(labels, vals, color=colors, width=0.58, edgecolor="#30363d")
    ax.set_title("Decode Throughput (tok/s ↑)", fontsize=11, pad=10)
    ax.set_ylabel("Tokens / sec")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_ylim(0, max(vals) * 1.26)
    ax.tick_params(axis="x", labelsize=8)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.2, f"{v:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    sp_sync = cg["cudagraph_sync_tps"] / b["decode_64_tps"]
    sp_pipe = cg["cudagraph_async_tps"] / b["decode_64_tps"]
    ax.text(
        3.5,
        max(vals) * 1.15,
        f"{sp_sync:.1f}x - {sp_pipe:.1f}x faster\n64/64 exact token match",
        ha="center",
        fontsize=8.8,
        fontweight="bold",
        color=C_TEAL,
    )

    # Panel 2: Prefill tok/s (256 & 512)
    ax = axes[1]
    x = np.arange(2)
    w = 0.34
    b_vals = [b["prefill_256_tps"], b["prefill_512_tps"]]
    o_vals = [o["prefill_256_tps"], o["prefill_512_tps"]]
    b1 = ax.bar(x - w / 2, b_vals, w, label="Vanilla PyTorch", color=C_BASE)
    b2 = ax.bar(x + w / 2, o_vals, w, label="qwen35-gdn-triton", color=C_BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels(["Prefill 256 tok", "Prefill 512 tok"])
    ax.set_title("Prefill Throughput (tok/s ↑)", fontsize=11, pad=10)
    ax.set_ylabel("Tokens / sec")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_ylim(0, max(o_vals) * 1.28)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    for bar, v in zip(b1, b_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 35, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5)
    for bar, v, sp in zip(b2, o_vals, [d["speedups"]["prefill_256_x"], d["speedups"]["prefill_512_x"]]):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 35, f"{v:.0f}\n({sp:.2f}x)", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_BLUE)

    # Panel 3: torch.profiler CUDA Kernel Launches per Decode Token
    ax = axes[2]
    l_labels = ["Before\n(Vanilla PyTorch)", "After\n(Triton Eager)", "After\n(CUDA Graph)"]
    l_vals = [b["profiler"]["launches_per_token"], o["profiler"]["launches_per_token"], 1.0]
    bars = ax.bar(l_labels, l_vals, color=[C_ORANGE, C_PURPLE, C_TEAL], width=0.5)
    ax.set_title("Host Launches / Decode Token (↓)", fontsize=11, pad=10)
    ax.set_ylabel("Launch calls / decode token")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.set_ylim(0, max(l_vals) * 1.22)
    ax.text(0, l_vals[0] + 45, "1,907", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.text(1, l_vals[1] + 45, "367\n(-80.8%)", ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_PURPLE)
    ax.text(2, 70, "1 graph\nreplay", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=C_TEAL)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = CHARTS / "01_qwen35_e2e_and_launches.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


def chart_2_op_microbenchmarks() -> None:
    gdn_ops = json.loads((BENCH / "qwen35_op_microbench.json").read_text())
    gguf_ops = json.loads((BENCH / "gguf_cuda_results.json").read_text())["op_level"]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2), dpi=200)
    fig.suptitle(
        "Op-Level Triton CUDA Kernel Speedups vs. `transformers` PyTorch Reference (RTX 3050 sm_86)",
        fontsize=13, fontweight="bold", y=0.98,
    )

    # Left: qwen35-gdn-triton ops
    ax = axes[0]
    names = [r["op"].replace(" (T=1, ", "\n(T=1, ").replace(" (T=256, ", "\n(T=256, ").replace(" (C=6144", "\n(C=6144") for r in gdn_ops]
    sps = [r["speedup_x"] for r in gdn_ops]
    y = np.arange(len(names))
    bars = ax.barh(y, sps, color=C_BLUE, height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Speedup over PyTorch Reference (x ↑)")
    ax.set_title("Package 1: `qwen35-gdn-triton`", fontsize=11, pad=8)
    ax.axvline(1.0, color="#8b949e", linestyle=":", lw=1)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.set_xlim(0, max(sps) * 1.32)
    for bar, r in zip(bars, gdn_ops):
        ax.text(bar.get_width() + max(sps) * 0.02, bar.get_y() + bar.get_height() / 2, f"{r['speedup_x']:.2f}x  ({r['triton_us']:.0f} us)", va="center", fontsize=8.5, fontweight="bold", color="#e6edf3")

    # Right: gguf-cuda-triton v3 ops
    ax = axes[1]
    q_names = [f"{r['quant']} (type {r['ggml_type']})" for r in gguf_ops]
    gemv_sps = [r["gemv_speedup_x"] for r in gguf_ops]
    deq_sps = [r["dequant_speedup_x"] for r in gguf_ops]
    y = np.arange(len(q_names))
    h = 0.36
    b1 = ax.barh(y - h / 2, gemv_sps, h, label="Fused GEMV (`mul_mat_vec` v3)", color=C_GREEN)
    b2 = ax.barh(y + h / 2, deq_sps, h, label="Fused `dequantize`", color=C_PURPLE)
    ax.set_yticks(y)
    ax.set_yticklabels(q_names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Speedup over `transformers` PyTorch Dequant Fallback (x ↑)")
    ax.set_title("Package 2: `gguf-cuda-triton` v3 (4096 x 2048, M=1)", fontsize=11, pad=8)
    ax.axvline(1.0, color="#8b949e", linestyle=":", lw=1)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.set_xlim(0, max(gemv_sps + deq_sps) * 1.38)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    for bar, r in zip(b1, gguf_ops):
        ax.text(
            bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{r['gemv_speedup_x']:.1f}x ({r['triton_effective_gb_s']:.0f} GB/s)",
            va="center",
            fontsize=8.2,
            fontweight="bold",
            color=C_GREEN,
        )
    for bar, r in zip(b2, gguf_ops):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2, f"{r['dequant_speedup_x']:.1f}x", va="center", fontsize=8, color=C_PURPLE)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = CHARTS / "02_op_microbenchmarks.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


def chart_3_gguf_double_stack() -> None:
    d = json.loads((BENCH / "gguf_cuda_results.json").read_text())
    cg_all = json.loads((BENCH / "cudagraph_results.json").read_text())
    q35 = d["models"][0]
    cg2 = cg_all["qwen35_2b_q4km_double_stack"]
    van_fp32_gb = cg_all["qwen35_2b_default_dtype_vanilla_cuda"]["vram_mb"] / 1000.0

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0), dpi=200)
    fig.suptitle(
        "unsloth/Qwen3.5-2B-GGUF (Q4_K_M, 1.28 GB) on 4 GB NVIDIA RTX 3050 — Filling `transformers`'s CUDA GGUF Gap",
        fontsize=12.5, fontweight="bold", y=0.98,
    )

    # Panel 1: VRAM footprint
    ax = axes[0]
    v_labels = [
        "Vanilla Default\n(FP32 dequant\nno CUDA kernel)",
        "Vanilla FP16\n(full FP16\ndequant)",
        "gguf-cuda-triton\n(187 packed\nGgufLinear)",
        "Double Stack +\nCUDA Graph\n(peak)",
    ]
    v_vals = [
        van_fp32_gb,
        q35["vanilla_cuda"]["peak_vram_mb"] / 1000.0,
        q35["gguf_cuda_triton"]["vram_mb"] / 1000.0,
        cg2["peak_vram_mb"] / 1000.0,
    ]
    bars = ax.bar(v_labels, v_vals, color=[C_RED, C_ORANGE, C_BLUE, C_GREEN], width=0.54)
    ax.axhline(4.0, color=C_RED, linestyle="--", lw=1.6, label="4.0 GB RTX 3050 VRAM ceiling")
    ax.set_title("GPU Memory Footprint (GB ↓)", fontsize=11, pad=10)
    ax.set_ylabel("GPU Memory Allocated (GB)")
    ax.set_ylim(0, max(v_vals) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.tick_params(axis="x", labelsize=8.3)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    notes = ["5.9x blow-up\n(OOM / thrash)", "Spills >4 GB", "Packed uint8", "Fits cleanly\n(>2 GB free)"]
    y_pos = [5.6, 2.3, 0.62, 0.92]
    for bar, v, note, yp in zip(bars, v_vals, notes, y_pos):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.14, f"{v:.2f} GB", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        ax.text(bar.get_x() + bar.get_width() / 2, yp, note, ha="center", va="center", fontsize=7.6, color="#0d1117", fontweight="bold")

    # Panel 2: Decode throughput progression
    ax = axes[1]
    t_labels = [
        "Vanilla CUDA\n(FP16 dequant\n+ PyTorch GDN)",
        "gguf-cuda-triton\nOnly\n(Eager)",
        "Double Stack\ngguf + gdn\n(Eager)",
        "Double Stack +\nCUDAGraph\n(sync)",
        "Double Stack +\nCUDAGraph\n(pipelined)",
    ]
    van_t = q35["vanilla_cuda"]["decode_tps"]
    t_vals = [
        van_t,
        q35["gguf_cuda_triton"]["decode_tps"],
        q35["gguf_plus_gdn_triton"]["decode_tps"],
        cg2["cudagraph_sync_tps"],
        cg2["cudagraph_async_tps"],
    ]
    bars = ax.bar(t_labels, t_vals, color=[C_BASE, C_BLUE, C_PURPLE, C_GREEN, C_TEAL], width=0.56)
    ax.set_title("Decode Throughput on 4 GB GPU (tok/s ↑)", fontsize=11, pad=10)
    ax.set_ylabel("Tokens / sec")
    ax.set_ylim(0, max(t_vals) * 1.30)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.tick_params(axis="x", labelsize=8)
    for bar, v in zip(bars, t_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold")
    ax.text(
        3.5,
        max(t_vals) * 1.16,
        f"{cg2['cudagraph_sync_tps']/van_t:.1f}x - {cg2['cudagraph_async_tps']/van_t:.1f}x faster\n& 2.4x-5.9x less VRAM | 64/64 exact",
        ha="center",
        fontsize=8.8,
        fontweight="bold",
        color=C_TEAL,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    out = CHARTS / "03_gguf_double_stack_vram_speed.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    chart_1_qwen35_e2e()
    chart_2_op_microbenchmarks()
    chart_3_gguf_double_stack()


if __name__ == "__main__":
    main()
