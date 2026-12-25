# HF Kernel Forge — Universal Triton CUDA Kernels for Qwen3.5 & GGUF in `transformers`

Built end-to-end on an **NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM, Ampere `sm_86`)** following the Hugging Face *"Holiday project for the kernel-curious"* workflow: **profile first with `torch.profiler`, identify the real slow ops, write fused universal Triton kernels, package for Hugging Face `kernels`, verify bit-exact parity, and push all the way to hardware roofline.**

> **Published on Hugging Face Hub:** [rick00767/qwen35-gdn-triton](https://huggingface.co/rick00767/qwen35-gdn-triton) · [rick00767/gguf-cuda-triton](https://huggingface.co/rick00767/gguf-cuda-triton) *(Hub `universal = true` format; see [PUSH_INSTRUCTIONS.md](PUSH_INSTRUCTIONS.md) for `repo_type="kernel"` mirroring once kernel-repo access is enabled in HF account settings).*

---

## The Two Real CUDA Gaps We Uncovered & Closed

Hugging Face `transformers` (`5.27.1`) recently launched native packed **GGUF + Metal kernels** (`ggml-org/ggml-quantization`, `ggml-org/ggml-norm`, `ggml-org/ggml-gated-delta-net`) for Apple Silicon (`mps`). On consumer **NVIDIA CUDA** GPUs (like a 4 GB RTX 3050 running PyTorch `2.16+cu132`), profiling revealed two major gaps:

1. **Zero CUDA Hub kernels for `Qwen3_5GatedDeltaNet` + `RMSNormZeroCentered` on `sm_86` / `torch 2.16+cu132`:**
   - Passing `use_kernels=True` on `Qwen/Qwen3.5-0.8B` loads **`LOADED_KERNELS = []`**.
   - `torch.profiler` showed **`1,907` CUDA kernel launches per decode token**, causing a 0.8B model to crawl at **`6.72 tok/s`** (`148.7 ms/tok`).
2. **Zero CUDA builds in `ggml-org/ggml-quantization` (Metal-only):**
   - Loading `unsloth/Qwen3.5-2B-GGUF` (`Qwen3.5-2B-Q4_K_M.gguf`, a `1.28 GB` file) on CUDA with `transformers`'s default call forces full FP32 dequantization (**`7.53 GB`** — nearly 2× our 4 GB VRAM, OOMing bare-metal 4–6 GB GPUs!), and even forced to FP16 spills to **`4.53 GB` peak** at **`3.98 tok/s`**.

We built **two universal (`universal = true`, zero-ABI) Hugging Face `kernels` packages** that solve both gaps — and **compose together with `CUDAGraphDecoder`** to hit **81% of RTX 3050's HBM hardware bandwidth ceiling** inside standard `transformers`!

---

## Headline Results (NVIDIA RTX 3050 4 GB, `sm_86`, PyTorch `2.16.0+cu132`)

### 1. `qwen35-gdn-triton` on `Qwen/Qwen3.5-0.8B` (FP16)

| Configuration | Decode Speed (64 tok) | Latency | Speedup | Prefill (256 tok) | Launches / tok | Greedy Parity |
|---|---:|---:|---:|---:|---:|---|
| **Vanilla PyTorch** | `6.72 tok/s` | `148.72 ms/tok` | `1.00×` | `895 tok/s` (`286.0 ms`) | `1,907` | Reference |
| **Default Hub `use_kernels=True`** *(0 kernels loaded)* | `7.46 tok/s` | `133.97 ms/tok` | `1.11×` | `971 tok/s` (`263.6 ms`) | `1,907` | Reference |
| **`qwen35-gdn-triton` (Eager, 97 layers)** | `17.05 tok/s` | `58.65 ms/tok` | **2.54×** | **`1,678 tok/s` (`152.6 ms`, `1.87×`)** | `367` (`-80.8%`) | **64/64 exact** |
| **`qwen35-gdn-triton` + CUDA Graph (streaming sync)** | **`85.94 tok/s`** | **`11.64 ms/tok`** | **12.79×** | `1,678 tok/s` | **1 graph replay** | **64/64 exact** |
| **`qwen35-gdn-triton` + CUDA Graph (pipelined GPU)** | **`106.95 tok/s`** | **`9.35 ms/tok`** | **15.92×** *(81% HBM peak!)* | `1,678 tok/s` | **1 graph replay** | **64/64 exact** |

![Qwen3.5-0.8B E2E Speedup and Launch Collapse](charts/01_qwen35_e2e_and_launches.png)

### 2. Double-Stack (`gguf-cuda-triton` v3 + `qwen35-gdn-triton`) on `unsloth/Qwen3.5-2B-GGUF` (`Q4_K_M`, 1.28 GB)

| Configuration | Loaded VRAM | Peak VRAM | Decode Speed | Speedup | Greedy Parity |
|---|---:|---:|---:|---:|---|
| **Vanilla `transformers` Default (`dtype=None` → FP32)** | `7,527 MB` *(5.9× blow-up!)* | PCIe thrash / OOM | — | — | — |
| **Vanilla `transformers` CUDA (`dtype=float16`)** | `3,769 MB` | `4,531 MB` *(>4 GB spill)* | `3.98 tok/s` (`251.2 ms/tok`) | `1.00×` | Reference |
| **`gguf-cuda-triton` v3 only** (`187 GgufLinear + 1 GgufEmbedding`) | **`1,272 MB`** | **`1,840 MB`** | `6.17 tok/s` (`162.1 ms/tok`) | `1.55×` | Coherent Qwen3.5 |
| **Double Stack (`gguf` v3 + `gdn` Triton, Eager)** | **`1,272 MB`** | **`1,840 MB`** | `11.91 tok/s` (`84.0 ms/tok`) | **2.99×** | **48/48 exact** |
| **Double Stack + CUDA Graph (streaming sync)** | **`1,272 MB`** | **`1,880 MB`** | **`54.55 tok/s` (`18.3 ms/tok`)** | **13.71× faster & 2.4–5.9× less VRAM** | **64/64 exact** |
| **Double Stack + CUDA Graph (pipelined GPU)** | **`1,272 MB`** | **`1,880 MB`** | **`57.63 tok/s` (`17.4 ms/tok`)** | **14.48× faster** *(74 GB/s packed!)* | **64/64 exact** |

![GGUF Double Stack VRAM & Decode Speed](charts/03_gguf_double_stack_vram_speed.png)

### 3. Op-Level Speedups Across Both Packages (v3 1-Warp `int32` Coalesced K-Quants)

![Op-level Microbenchmarks](charts/02_op_microbenchmarks.png)

---

## Repository Layout

```text
hf-kernel-forge/
├── kernels/
│   ├── qwen35-gdn-triton/            # Hub-ready universal kernel package #1
│   │   ├── build.toml                # universal = true
│   │   ├── README.md                 # Hub kernel card
│   │   ├── torch-ext/qwen35_gdn_triton/
│   │   │   ├── _kernels.py           # Triton JIT kernels (mega-fused GDN+RMSNormGated, 64x64 SRAM tril inv, ...)
│   │   │   ├── ops.py                # Functional wrappers + lazy fused in_proj
│   │   │   ├── layers.py             # Stateless Hub nn.Module layers
│   │   │   └── cudagraph.py          # Reusable CUDAGraphDecoder (StaticCache + single-replay decode)
│   │   ├── build/torch-universal/    # metadata.json + byte-identical universal package
│   │   ├── benchmarks/benchmark.py   # `kernels.Benchmark` suite
│   │   └── tests/test_qwen35_gdn.py  # 30 parity tests (30/30 PASS)
│   └── gguf-cuda-triton/             # Hub-ready universal kernel package #2
│       ├── build.toml                # universal = true
│       ├── README.md                 # Hub kernel card
│       ├── torch-ext/gguf_cuda_triton/
│       │   └── _kernels.py           # v3 1-warp int32 coalesced Q4_K/Q5_K + Q6_K/Q8_0/Q4_0 GEMV + dequant/get_rows/MoE
│       ├── build/torch-universal/    # metadata.json + byte-identical universal package
│       ├── benchmarks/benchmark.py   # `kernels.Benchmark` suite
│       └── tests/test_gguf_cuda.py   # 31 parity tests (31/31 PASS)
├── scripts/
│   ├── profile_models.py             # Baseline torch.profiler harness
│   ├── bench_op_level_qwen35.py      # Op-level microbenchmarks
│   ├── bench_qwen35.py               # E2E Qwen3.5-0.8B + profiler before/after
│   ├── bench_gguf_cuda.py            # Op-level GGUF v3 + E2E Qwen3.5-2B-GGUF double-stack
│   ├── bench_cudagraph_decode.py     # CUDA Graph static-decode benchmark for both models
│   ├── verify_hub_compliance.py      # Rust Metadata, stateless layers, kernels.Benchmark checks
│   ├── generate_charts.py            # Dark-theme matplotlib benchmark charts
│   └── run_all_tests.sh              # 1-command full 61-test + compliance runner
├── benchmarks/                       # Verified JSON outputs
├── profiles/                         # torch.profiler tables & Chrome traces
├── charts/                           # 3 publication-grade PNG charts
├── REPORT.md                         # Full engineering write-up & optimization progression (v1 -> v3 + CUDA Graph)
└── PUSH_INSTRUCTIONS.md              # Exact `hf` & `git` commands (manual approval)
```

---

## Quick Verification

Run all **61 numerical parity tests** + **Hub compliance checks** in one command (WSL Ubuntu with CUDA):

```bash
bash scripts/run_all_tests.sh
```
