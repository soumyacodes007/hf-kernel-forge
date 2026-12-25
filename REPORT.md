# Engineering Report — HF Kernel Forge

**Target Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (4 GB GDDR6 VRAM, 192 GB/s peak HBM bandwidth, Ampere `sm_86`, 16 SMs, 101 KB shared memory/SM) + AMD Ryzen 7 7445HS  
**Software Stack:** WSL2 Ubuntu, Python 3.12, PyTorch `2.16.0+cu132`, Triton `3.9.0`, `transformers==5.27.1`, `kernels==0.19.3`

---

## 1. Profiling Before Optimizing (`torch.profiler`)

Following Hugging Face's [*Profile before you optimise*](https://huggingface.co/blog/torch-profiler) guide, we profiled `Qwen/Qwen3.5-0.8B` (752.4M params, FP16, 18/24 layers `Qwen3_5GatedDeltaNet`) with `torch.profiler` across prefill (`T=256, 512`) and cached decode (`T=1`).

### Key Forensic Findings

1. **Default Hub `use_kernels=True` Loads Zero Kernels on RTX 3050 (`sm_86`) + `torch 2.16+cu132`:**
   - `AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.float16, use_kernels=True)` returned `LOADED_KERNELS = []` and `KernelizedLayers(layers={}, funcs={})`.
   - `transformers/integrations/hub_kernels.py` maps `"Qwen3_5GatedDeltaNet"` only to `Atlas-Inference/gdn` (DGX Spark `sm_121` & AMD Strix Halo `gfx1151`), while `ggml-org/ggml-gated-delta-net` and `ggml-org/ggml-norm` are `mps`-only.
2. **Decode Is Crippled by 1,907 Kernel Launches Per Token:**
   - Across 16 decode steps: **`30,512` `cudaLaunchKernel` calls** (`1,907.0` launches/token), **`2,576.9 ms` Self CPU time** vs. **`1,832.9 ms` Self CUDA time** (`114.6 ms/tok` GPU-only ceiling = `8.7 tok/s` max even with infinite CPU speed!), yielding **`6.72 tok/s`** (`148.7 ms/tok`).
   - Unfused pure-PyTorch reference ops dominated: `6,608` `aten::mul` (`91.3 ms`), `7,168` `aten::copy_` (`50.9 ms`), `4,368` `aten::add`, `288` `aten::cudnn_convolution` (`63.0 ms` CUDA for a 4-tap depthwise conv1d!), `1,152` `aten::sum`, `4,160` dtype-conversion copies.
3. **`transformers` GGUF Loader Has Zero CUDA Kernels (`ggml-org/ggml-quantization` Is Metal-Only):**
   - `kernels variants ggml-org/ggml-quantization` returned exclusively `metal-aarch64-darwin` variants.
   - Loading `unsloth/Qwen3.5-2B-GGUF` (`Qwen3.5-2B-Q4_K_M.gguf`, `1.28 GB`) on CUDA with default `dtype` exploded to **`7,527.3 MB` (`7.53 GB` FP32)** — nearly 2× our 4 GB VRAM (PCIe thrashing on WDDM / instant OOM on bare-metal Linux 4–6 GB GPUs). Even forced to `dtype=torch.float16`, it inflated to `3,769 MB` loaded / **`4,531 MB` peak** at **`3.98 tok/s`**.
4. **Upstream `transformers==5.27.1` Bug Identified:**
   - In `transformers/integrations/gguf/kernels.py:152-156`, `kernelize_ggml_layers(model)` iterates over `devices.values()` and eagerly downloads **`mps`-only Apple Metal repos** (`ggml-org/ggml-norm`, `ggml-org/ggml-gated-delta-net`, `transformers-community/topk`) even when `model.device.type == "cuda"`.

---

## 2. Iterative Kernel Engineering (`v1 → v2 → v3 + CUDA Graph`)

### Package 1: `qwen35-gdn-triton` (Universal Hub Layers + `CUDAGraphDecoder`)

- **v1 → v2 Mega-Fusion (`_fused_gdn_decode_rmsnorm_kernel`):**
  - Lazily fuses `in_proj_qkv + in_proj_z + in_proj_b + in_proj_a` into 1 cuBLAS GEMV for `nn.Linear` (and falls back seamlessly to direct calls for quantized `GgufLinear`!).
  - `_conv1d_silu_decode_w4_kernel`: shifts `conv_state` in-place + 4-tap depthwise conv + SiLU (`3.23×` faster).
  - `_fused_gdn_decode_rmsnorm_kernel`: combines Q/K FP32 L2-norm, softplus/exp gating, beta sigmoid, two-pass L1-resident recurrent state update (`TILE_K=32, BLOCK_V=128`, **in-place** `state` write), AND `RMSNormGated(o, z)` in registers (`7.50 ms` total across 288 calls = **`26.0 µs/layer`** on GPU!).
  - **Prefill (`T>1`):** Triton 64×64 exact block-triangular Neumann inverse in SRAM (`_solve_tril_64_kernel`) eliminates `cuSOLVER` `linalg_solve_triangular`; `_gdn_chunk_scan_kernel` pins `H[K, BLOCK_V]` in SRAM (`num_stages=1` fixed `sm_86`'s 101 KB shared-memory limit where Triton's default `num_stages=3` demanded 262 KB).
- **v2 → CUDA Graph (`CUDAGraphDecoder`):**
  - After fusing our kernels, `torch.profiler` revealed GPU compute time was down to `~10 ms/tok` while eager Python + WSL2 launch overhead still ate `~50 ms/tok` (`367` launches/tok).
  - Because `qwen35-gdn-triton` updates `conv_state` and `recurrent_state` **100% in-place** with static shapes, pairing it with `transformers.StaticCache` captures the entire 24-layer decode step + argmax into **1 single `torch.cuda.CUDAGraph.replay()`**:
    - **`Qwen/Qwen3.5-0.8B` (FP16):** `6.72 tok/s` → `17.05 tok/s` (Eager) → **`85.94 tok/s` (streaming sync, `12.79×`)** → **`106.95 tok/s` (pipelined GPU, `15.92×` — `156 GB/s` = 81% of RTX 3050's 192 GB/s peak HBM bandwidth!)**, **64/64 exact greedy token match**.

### Package 2: `gguf-cuda-triton` (Universal CUDA `GgufKernel`: v1 → v2 → v3)

Implements the exact 5-attribute `transformers.integrations.gguf.kernels.GgufKernel` contract (`mul_mat_vec`, `dequantize`, `get_rows`, `mul_mat_id`, `GEMV_TYPES`) for `Q4_K` (12), `Q5_K` (13), `Q6_K` (14), `Q8_0` (8), `Q4_0` (2):

| Optimization Iteration (`Q4_K` 4096×2048, M=1) | Latency | Effective BW | Speedup vs. PyTorch | Why |
|---|---:|---:|---:|---|
| **v1 (`BLOCK_N=4`, 18 scattered loads, 8 reductions/blk)** | `0.310 ms` | `15.2 GB/s` | `8.9×` | Uncoalesced row stride + 64 warp reductions |
| **v2 (128-thread, 128-byte `uint8` load, 1 reduction)** | `0.176 ms` | `26.8 GB/s` | `13.5×` | Still issued 6 per-lane gather loads for scales |
| **v3 (1-warp `int32` view, 4 uniform header loads, `evict_first`)** | **`0.075–0.081 ms`** | **`58.5–62.6 GB/s`** | **`27.5×–78.0×`** | 16B-aligned `int32` uniform header + 1-warp 128B load + pure shuffle reduce (0 shared mem!) |

#### Final v3 Op-Level GGUF Benchmarks (`4096 × 2048`, `M=1`, FP16 input)

| Format | `ggml_type` | PyTorch Fallback | Triton v3 GEMV | GEMV Speedup | Effective BW | Dequant Speedup | Max Abs Err |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Q4_K`** | `12` | `2.220 ms` | **`0.081 ms`** | **27.5×** | **`58.5 GB/s`** | **11.8×** | `0.00073` |
| **`Q5_K`** | `13` | `3.451 ms` | **`0.097 ms`** | **35.6×** | **`59.6 GB/s`** | **12.0×** | `0.00195` |
| **`Q6_K`** | `14` | `2.515 ms` | **`0.114 ms`** | **22.1×** | **`60.4 GB/s`** | **11.9×** | `0.00269` |
| **`Q8_0`** | `8` | `0.396 ms` | **`0.148 ms`** *(peak `0.093 ms`)* | **2.7×** *(4.5×)* | **`60.3 GB/s`** *(96.3)* | **1.3×** | `0.00012` |
| **`Q4_0`** | `2` | `1.278 ms` | **`0.109 ms`** | **11.7×** | **`43.2 GB/s`** | **7.4×** | `0.00001` |

---

## 3. End-to-End Double-Stack Demo (`unsloth/Qwen3.5-2B-GGUF`, `Q4_K_M`, 1.28 GB)

| Mode | Loaded VRAM | Peak VRAM | Decode Speed | Speedup | Parity |
|---|---:|---:|---:|---:|---|
| Vanilla `transformers` Default (`dtype=None` → FP32) | `7,527.3 MB` | PCIe thrash / OOM | — | — | — |
| Vanilla `transformers` CUDA (`dtype=float16`) | `3,769.4 MB` | `4,530.6 MB` *(>4 GB spill)* | `3.98 tok/s` (`251.2 ms/tok`) | `1.00×` | Reference |
| `gguf-cuda-triton` v3 only (`187 GgufLinear + 1 GgufEmbedding`) | **`1,272.4 MB`** | **`1,840.2 MB`** | `6.17 tok/s` (`162.1 ms/tok`) | `1.55×` | Coherent |
| Double Stack (`gguf` v3 + `gdn` Triton, Eager) | **`1,272.4 MB`** | **`1,840.2 MB`** | `11.91 tok/s` (`84.0 ms/tok`) | `2.99×` | 48/48 exact |
| **Double Stack + `CUDAGraphDecoder` (streaming sync)** | **`1,272.4 MB`** | **`1,880.0 MB`** | **`54.55 tok/s` (`18.3 ms/tok`)** | **13.71×** | **64/64 exact** |
| **Double Stack + `CUDAGraphDecoder` (pipelined GPU)** | **`1,272.4 MB`** | **`1,880.0 MB`** | **`57.63 tok/s` (`17.4 ms/tok`)** | **14.48×** | **64/64 exact** |

---

## 4. Verification & Hub Compliance

- **61 / 61 unit & numerical parity tests passing** (`30/30` in `qwen35-gdn-triton`, `31/31` in `gguf-cuda-triton`).
- **Hub `kernels` compliance (`scripts/verify_hub_compliance.py`) — 100% PASS:** `build.toml` (`universal = true`), Rust `Metadata.read_from_file`, byte-identical `torch-ext` ↔ `build/torch-universal` SHA-256 check, all 3 stateless `LocalLayerRepository` layers, `GgufKernel` 5-attribute contract, and all 4 `kernels.Benchmark` `verify_*` checks.
