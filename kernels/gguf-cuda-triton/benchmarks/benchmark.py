"""Official `kernels benchmark` suite for `gguf-cuda-triton`."""

from __future__ import annotations

import torch
from kernels.benchmark import Benchmark
from transformers.integrations.gguf.dequant import GGML_BLOCK, dequantize as ref_dequantize


class GgufCudaBenchmark(Benchmark):
    seed = 42

    def setup(self) -> None:
        self.N = 4096
        self.K = 2048
        self.x = torch.randn(1, self.K, device=self.device, dtype=torch.float16)

        block_elems, block_bytes = GGML_BLOCK[12]  # Q4_K
        nb = self.K // block_elems
        raw = torch.randint(0, 256, (self.N, nb, block_bytes), dtype=torch.uint8, device=self.device)
        raw[:, :, 0:2] = (torch.randn(self.N, nb, 1, dtype=torch.float16, device=self.device) * 0.05).view(torch.uint8)
        raw[:, :, 2:4] = (torch.randn(self.N, nb, 1, dtype=torch.float16, device=self.device) * 0.02).view(torch.uint8)
        self.w_q4k = raw.reshape(self.N, nb * block_bytes).contiguous()
        self.out = None

    def benchmark_q4k_gemv(self) -> None:
        self.out = self.kernel.mul_mat_vec(self.w_q4k, self.x, 12, self.N)

    def verify_q4k_gemv(self) -> torch.Tensor:
        w = ref_dequantize(self.w_q4k, 12, torch.float32).reshape(self.N, self.K)
        return self.x.float() @ w.T

    def benchmark_q4k_dequant(self) -> None:
        self.out = self.kernel.dequantize(self.w_q4k, 12, self.N, self.K, torch.float16)

    def verify_q4k_dequant(self) -> torch.Tensor:
        return ref_dequantize(self.w_q4k, 12, torch.float16).reshape(self.N, self.K)
