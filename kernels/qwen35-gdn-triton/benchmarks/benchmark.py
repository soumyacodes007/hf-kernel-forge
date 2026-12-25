"""Official `kernels benchmark` suite for `qwen35-gdn-triton`."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from kernels.benchmark import Benchmark


class Qwen35GdnBenchmark(Benchmark):
    seed = 42

    def setup(self) -> None:
        self.B = 1
        self.hk = 16
        self.hv = 16
        self.K = 128
        self.V = 128
        self.key_dim = self.hk * self.K
        self.val_dim = self.hv * self.V

        self.qkv = torch.randn(self.B, 2 * self.key_dim + self.val_dim, device=self.device, dtype=torch.float16) * 0.5
        self.a = torch.randn(self.B, self.hv, device=self.device, dtype=torch.float16)
        self.b = torch.randn(self.B, self.hv, device=self.device, dtype=torch.float16)
        self.A_log = torch.randn(self.hv, device=self.device, dtype=torch.float32) * 0.3
        self.dt_bias = torch.randn(self.hv, device=self.device, dtype=torch.float32) * 0.2
        self.state = torch.randn(self.B, self.hv, self.K, self.V, device=self.device, dtype=torch.float32) * 0.1
        self.state_init = self.state.clone()

        self.x_norm = torch.randn(1, 256, 1024, device=self.device, dtype=torch.float16)
        self.w_norm = torch.randn(1024, device=self.device, dtype=torch.float16) * 0.1
        self.out = None

    def benchmark_gdn_decode(self) -> None:
        s = self.state_init.clone()
        self.out = self.kernel.fused_gdn_decode(
            self.qkv, self.a, self.b, self.A_log, self.dt_bias, s,
            num_k_heads=self.hk, num_v_heads=self.hv, head_k_dim=self.K, head_v_dim=self.V,
        )

    def verify_gdn_decode(self) -> torch.Tensor:
        from transformers.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule

        q, k, v = torch.split(self.qkv.unsqueeze(1), [self.key_dim, self.key_dim, self.val_dim], dim=-1)
        q = q.reshape(self.B, 1, self.hk, self.K)
        k = k.reshape(self.B, 1, self.hk, self.K)
        v = v.reshape(self.B, 1, self.hv, self.V)
        beta = self.b.unsqueeze(1).sigmoid()
        g = -self.A_log.float().exp() * F.softplus(self.a.unsqueeze(1).float() + self.dt_bias)
        ref_out, _ = torch_recurrent_gated_delta_rule(
            q, k, v, g=g, beta=beta, initial_state=self.state_init.clone(),
            output_final_state=True, use_qk_l2norm_in_kernel=True,
        )
        return ref_out.squeeze(1)

    def benchmark_rmsnorm_zero_centered(self) -> None:
        self.out = self.kernel.fused_rmsnorm_zero_centered(self.x_norm, self.w_norm, 1e-6)

    def verify_rmsnorm_zero_centered(self) -> torch.Tensor:
        x = self.x_norm.float()
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + self.w_norm.float())
        return y.type_as(self.x_norm)
