# Push Instructions (Manual — User Approval Required)

Nothing in this project has been pushed to Hugging Face Hub or GitHub.
Review the benchmarks, tests, and kernel code first. When you are ready to publish:

## 1. Push Both Universal Kernels to the Hugging Face Hub

Each kernel package under `kernels/` follows the Hugging Face `kernels` universal format (`build.toml` + `torch-ext/` + `build/torch-universal/` + `benchmarks/benchmark.py` + `tests/` + `README.md`).

Replace `<YOUR_HF_USERNAME>` with your Hugging Face handle (e.g., `somewherelostt`):

```bash
# 1. Log in if not already authenticated
hf auth whoami

# 2. Create & upload `qwen35-gdn-triton` (Qwen3.5 GatedDeltaNet + RMSNormZeroCentered + RMSNormGated)
hf repo create <YOUR_HF_USERNAME>/qwen35-gdn-triton --type model --exist-ok
hf upload <YOUR_HF_USERNAME>/qwen35-gdn-triton kernels/qwen35-gdn-triton . \
  --exclude "**/__pycache__/**" --exclude "**/.pytest_cache/**"

# 3. Create & upload `gguf-cuda-triton` (CUDA Triton GgufKernel for Q4_K, Q5_K, Q6_K, Q8_0, Q4_0)
hf repo create <YOUR_HF_USERNAME>/gguf-cuda-triton --type model --exist-ok
hf upload <YOUR_HF_USERNAME>/gguf-cuda-triton kernels/gguf-cuda-triton . \
  --exclude "**/__pycache__/**" --exclude "**/.pytest_cache/**"
```

Once uploaded, anyone with an NVIDIA GPU can load either kernel directly from the Hub via:

```python
from kernels import get_kernel, LayerRepository, Mode, kernelize, use_kernel_mapping

# Qwen3.5 fused GatedDeltaNet + RMSNorm layers directly from Hub:
mapping = {
    "Qwen3_5GatedDeltaNet": {
        "cuda": {Mode.INFERENCE: LayerRepository(repo_id="<YOUR_HF_USERNAME>/qwen35-gdn-triton", layer_name="Qwen3_5GatedDeltaNet", revision="main")}
    },
    "RMSNormZeroCentered": {
        "cuda": {Mode.INFERENCE: LayerRepository(repo_id="<YOUR_HF_USERNAME>/qwen35-gdn-triton", layer_name="RMSNormZeroCentered", revision="main")}
    },
    "RMSNormGated": {
        "cuda": {Mode.INFERENCE: LayerRepository(repo_id="<YOUR_HF_USERNAME>/qwen35-gdn-triton", layer_name="RMSNormGated", revision="main")}
    },
}
with use_kernel_mapping(mapping, inherit_mapping=False):
    kernelize(model, mode=Mode.INFERENCE, device="cuda")

# CUDA Triton GGUF kernel directly from Hub:
import transformers.integrations.gguf.kernels as gguf_kernels
mod = get_kernel("<YOUR_HF_USERNAME>/gguf-cuda-triton", revision="main")
gguf_kernels._gguf_kernel = gguf_kernels.GgufKernel(mod)
```

## 2. Optional: Push Project Repo to GitHub

```bash
cd C:\Users\soumy\Desktop\hf-kernel-forge
git init
git add -A
git commit -m "feat: universal Triton CUDA kernels for Qwen3.5 GatedDeltaNet and GGUF in transformers"
gh repo create hf-kernel-forge --public --source=. --push
```
