---
license: apache-2.0
tags:
  - kernels
  - triton
  - cuda
  - qwen3_5
  - gated-delta-net
  - flash-linear-attention
  - rmsnorm
---

# `qwen35-gdn-triton`

Universal, ABI-independent **Triton CUDA** kernels for **Qwen3.5** (`Qwen3_5GatedDeltaNet`, `RMSNormZeroCentered`, `RMSNormGated`) packaged for the Hugging Face [`kernels`](https://huggingface.co/docs/kernels) library.

## Why this kernel exists

In `transformers` (`5.27+`), Qwen3.5 models (0.8B, 2B, 4B, 9B, 27B) use `Qwen3_5GatedDeltaNet` for 75% of their layers (18/24 layers on 0.8B/2B) alongside `RMSNormZeroCentered` and `RMSNormGated`.
Currently:
- `ggml-org/ggml-gated-delta-net` and `ggml-org/ggml-norm` ship **Apple Silicon Metal (`mps`) only**.
- `Atlas-Inference/gdn` targets only **DGX Spark (`sm_121`)** and **AMD Strix Halo (`gfx1151`)**.
- Compiled binary kernels on the Hub (`kernels-community/fla`, `mamba-ssm`) fail to resolve on newer PyTorch/CUDA toolchains (`torch 2.16+cu132`) or consumer Ampere GPUs (`RTX 3050`, `sm_86`), leaving `use_kernels=True` with `LOADED_KERNELS = []` and falling back to pure-PyTorch reference loops (~**1,907 CUDA kernel launches per decode token**!).

`qwen35-gdn-triton` is packaged as a **`universal = true`** (`torch-universal`) Triton kernel, so it works out of the box across PyTorch/CUDA versions and across **Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), Hopper (`sm_90`), and Blackwell (`sm_100+`)** with zero C++/CUDA ABI compilation.

## What's fused inside

| Hub Layer Name | Fused Triton Kernels | Key Optimizations |
|---|---|---|
| `Qwen3_5GatedDeltaNet` | `_conv1d_silu_decode_w4_kernel`, `_fused_gdn_decode_rmsnorm_kernel`, `_conv1d_silu_prefill_w4_kernel`, `_gdn_prefill_prep_kernel`, `_solve_tril_64_kernel`, `_gdn_chunk_scan_kernel` | **Decode (`T=1`):** lazy fused 4-way `in_proj` GEMV (`nn.Linear`) + 1-kernel in-place `conv_state` shift & SiLU + **1 mega-fused kernel** combining Q/K L2-norm, exponential decay/softplus gating, in-place recurrent state update, AND `RMSNormGated(o, z)` in registers! **Prefill (`T>1`):** 64×64 block-triangular Neumann inverse in SRAM (eliminating `cuSOLVER` `linalg_solve_triangular`) + SRAM-pinned chunk scan. Composes cleanly with `GgufLinear`! |
| `RMSNormZeroCentered` | `_rmsnorm_zero_centered_kernel` | Single-pass FP32 variance + `(1.0 + weight)` scaling |
| `RMSNormGated` | `_rmsnorm_gated_kernel` | Single-pass FP32 RMSNorm + SiLU gate multiplication |

## Quick Usage

```python
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM
from kernels import LocalLayerRepository, Mode, kernelize, use_kernel_mapping

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", dtype=torch.float16).cuda().eval()

# For local checkout (or swap LocalLayerRepository -> LayerRepository(repo_id="...", revision="main") once on Hub)
repo = Path("kernels/qwen35-gdn-triton")
mapping = {
    "Qwen3_5GatedDeltaNet": {"cuda": {Mode.INFERENCE: LocalLayerRepository(repo_path=repo, layer_name="Qwen3_5GatedDeltaNet")}},
    "RMSNormZeroCentered":  {"cuda": {Mode.INFERENCE: LocalLayerRepository(repo_path=repo, layer_name="RMSNormZeroCentered")}},
    "RMSNormGated":         {"cuda": {Mode.INFERENCE: LocalLayerRepository(repo_path=repo, layer_name="RMSNormGated")}},
}

with use_kernel_mapping(mapping, inherit_mapping=False):
    kernelize(model, mode=Mode.INFERENCE, device="cuda")

# Optional: unlock 85-107 tok/s on RTX 3050 via single-replay CUDA Graph decode!
from kernels import get_local_kernel
gdn = get_local_kernel(repo)
decoder = gdn.CUDAGraphDecoder(model, max_cache_len=512)
tokens = decoder.generate(prompt_ids, max_new_tokens=64)
```

## Verification & Tests

Run all 30 numerical parity tests (FP16/BF16/FP32, grouped-value heads `HK != HV`, arbitrary sequence lengths `T=17, 64, 130, 256`, cached state continuity, and `CUDAGraphDecoder` exports):

```bash
pytest -v tests/test_qwen35_gdn.py
```
