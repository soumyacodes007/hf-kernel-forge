---
license: apache-2.0
tags:
  - kernels
  - triton
  - cuda
  - gguf
  - quantization
  - llama-cpp
---

# `gguf-cuda-triton`

Universal, ABI-independent **Triton CUDA** implementation of Hugging Face `transformers`'s [`GgufKernel`](https://huggingface.co/docs/transformers) contract (`mul_mat_vec`, `dequantize`, `get_rows`, `mul_mat_id`, `GEMV_TYPES`).

## Why this kernel exists

Hugging Face `transformers` (`5.27+`) introduced native packed GGUF inference (`GgufLinear`, `GgufEmbedding`, `GgufExperts`), backed by `ggml-org/ggml-quantization`.
However, `ggml-org/ggml-quantization` currently ships **Apple Silicon Metal (`metal-aarch64-darwin`) builds only — zero CUDA builds**.

On NVIDIA GPUs (especially 4–8 GB consumer laptops like an **RTX 3050 4 GB**):
- `get_gguf_kernel()` fails on CUDA and forces **full FP16/FP32 dequantization at load time** (`Dequantizing the whole model, because no GGUF matmul kernel is published for this device`), inflating a `1.28 GB` `Qwen3.5-2B-Q4_K_M.gguf` checkpoint to **`3.77 GB` loaded / `4.53 GB` peak VRAM** (spilling past 4 GB VRAM!) and causing hard **CUDA OOM** on 3B–4B GGUFs.

`gguf-cuda-triton` fills that CUDA gap as a universal (`torch-universal`) Triton kernel package with zero C++/CUDA ABI compilation:
- Keeps all supported `GgufLinear` and `GgufEmbedding` tensors **packed as raw `uint8` GGUF blocks in VRAM** (~**3× less VRAM**).
- Runs **128-thread cache-line-coalesced single-reduction GEMV** kernels directly over quantized blocks during decode (`M <= 8`), plus fused Triton `dequantize` / `get_rows` for prefill & embeddings.
- Composes directly with `qwen35-gdn-triton` on hybrid `Qwen3.5` GGUFs!

## Supported Quantization Formats (`GEMV_TYPES`)

| Format | `ggml_type` | Block Geometry | Fused GEMV v3 (`4096×2048, M=1`, RTX 3050) | Speedup vs. PyTorch Fallback | Max Abs Error |
|---|---:|---|---:|---:|---:|
| **`Q4_K`** | `12` | 256 elems / 144 B | `0.081 ms` (`58.5 GB/s`) | **27.5×** | `0.00073` |
| **`Q5_K`** | `13` | 256 elems / 176 B | `0.097 ms` (`59.6 GB/s`) | **35.6×** | `0.00195` |
| **`Q6_K`** | `14` | 256 elems / 210 B | `0.114 ms` (`60.4 GB/s`) | **22.1×** | `0.00269` |
| **`Q8_0`** | `8` | 32 elems / 34 B | `0.148 ms` (`60.3 GB/s`) | **2.7×** | `0.00012` |
| **`Q4_0`** | `2` | 32 elems / 18 B | `0.109 ms` (`43.2 GB/s`) | **11.7×** | `0.00001` |

## Quick Usage

```python
from pathlib import Path
import torch
from kernels import get_local_kernel
from transformers import AutoModelForCausalLM
import transformers.integrations.gguf.kernels as gguf_kernels

# Register CUDA Triton GGUF kernel before loading any GGUF checkpoint
mod = get_local_kernel(Path("kernels/gguf-cuda-triton"))
gguf_kernels._gguf_kernel = gguf_kernels.GgufKernel(mod)

model = AutoModelForCausalLM.from_pretrained(
    "unsloth/Qwen3.5-2B-GGUF",
    gguf_file="Qwen3.5-2B-Q4_K_M.gguf",
    dtype=torch.float16,
    device_map={"": "cuda:0"},
).eval()
```

## Verification & Tests

Run all 31 bit-exact numerical parity tests across all 5 formats (`dequantize` FP16/FP32, `get_rows`, `mul_mat_vec` M=1/4/8, MoE `mul_mat_id`):

```bash
pytest -v tests/test_gguf_cuda.py
```
