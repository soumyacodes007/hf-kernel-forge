# Push Instructions — Hugging Face `kernel` Repo Type

Both kernel packages are already published on GitHub (`soumyacodes007/hf-kernel-forge`) and on Hugging Face Hub (`rick00767/qwen35-gdn-triton`, `rick00767/gguf-cuda-triton`) as standard public Hub repos.

`kernels>=0.19` resolves Hub kernels via Hugging Face's dedicated `repo_type="kernel"` (`hf.co/kernels/...`), which currently requires requesting access in your Hugging Face user/org settings (`403 Forbidden: Kernel repository creation is restricted`).

Once your account has `kernel` repository creation access enabled, mirror both packages to `hf.co/kernels/rick00767/...` with:

```bash
hf repo create rick00767/qwen35-gdn-triton --type kernel --exist-ok
hf upload rick00767/qwen35-gdn-triton kernels/qwen35-gdn-triton . --repo-type kernel \
  --exclude "**/__pycache__/**" --exclude "**/.pytest_cache/**"

hf repo create rick00767/gguf-cuda-triton --type kernel --exist-ok
hf upload rick00767/gguf-cuda-triton kernels/gguf-cuda-triton . --repo-type kernel \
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
