"""Op-level microbenchmarks for `qwen35-gdn-triton` vs `transformers` PyTorch reference."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from kernels import get_local_kernel
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5RMSNorm,
    Qwen3_5RMSNormGated,
    causal_conv1d_fn,
    causal_conv1d_update,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)

ROOT = Path("/mnt/c/Users/soumy/Desktop/hf-kernel-forge")
KERNEL_REPO = ROOT / "kernels" / "qwen35-gdn-triton"
OUT_FILE = ROOT / "benchmarks" / "qwen35_op_microbench.json"


def _bench_us(fn, warmup: int = 10, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e6 / iters


def main() -> None:
    mod = get_local_kernel(KERNEL_REPO)
    results = []

    with torch.inference_mode():
        # 1. RMSNormZeroCentered (decode T=1 & prefill T=256)
        for label, shape in [("RMSNormZeroCentered (T=1, D=1024)", (1, 1, 1024)), ("RMSNormZeroCentered (T=256, D=1024)", (1, 256, 1024))]:
            x = torch.randn(shape, device="cuda", dtype=torch.float16)
            layer = Qwen3_5RMSNorm(1024, eps=1e-6).cuda().half()
            ref_us = _bench_us(lambda: layer(x), iters=200)
            opt_us = _bench_us(lambda: mod.fused_rmsnorm_zero_centered(x, layer.weight, layer.eps), iters=200)
            results.append({"op": label, "pytorch_us": round(ref_us, 1), "triton_us": round(opt_us, 1), "speedup_x": round(ref_us / opt_us, 2)})

        # 2. RMSNormGated (decode 16 heads x 128)
        x_g = torch.randn(16, 128, device="cuda", dtype=torch.float16)
        g_g = torch.randn(16, 128, device="cuda", dtype=torch.float16)
        g_layer = Qwen3_5RMSNormGated(128, eps=1e-6).cuda().half()
        ref_us = _bench_us(lambda: g_layer(x_g, g_g), iters=200)
        opt_us = _bench_us(lambda: mod.fused_rmsnorm_gated(x_g, g_g, g_layer.weight, g_layer.variance_epsilon), iters=200)
        results.append({"op": "RMSNormGated (T=1, 16x128)", "pytorch_us": round(ref_us, 1), "triton_us": round(opt_us, 1), "speedup_x": round(ref_us / opt_us, 2)})

        # 3. Causal Conv1D + SiLU Decode (C=6144, W=4)
        x_c = torch.randn(1, 6144, 1, device="cuda", dtype=torch.float16)
        x_c2 = x_c.squeeze(-1).contiguous()
        st = torch.randn(1, 6144, 4, device="cuda", dtype=torch.float16)
        wc = torch.randn(6144, 4, device="cuda", dtype=torch.float16) * 0.2
        ref_us = _bench_us(lambda: causal_conv1d_update(x_c, st, wc, activation="silu"), iters=200)
        opt_us = _bench_us(lambda: mod.fused_conv1d_silu_decode(x_c2, st, wc, apply_silu=True), iters=200)
        results.append({"op": "CausalConv1D+SiLU Decode (C=6144, W=4)", "pytorch_us": round(ref_us, 1), "triton_us": round(opt_us, 1), "speedup_x": round(ref_us / opt_us, 2)})

        # 4. Causal Conv1D + SiLU Prefill (T=256, C=6144, W=4)
        x_cp = torch.randn(1, 6144, 256, device="cuda", dtype=torch.float16)
        ref_us = _bench_us(lambda: causal_conv1d_fn(x_cp, wc, activation="silu").transpose(1, 2), iters=100)
        opt_us = _bench_us(lambda: mod.fused_conv1d_silu_prefill(x_cp, wc, seq_len=256, apply_silu=True), iters=100)
        results.append({"op": "CausalConv1D+SiLU Prefill (T=256, C=6144)", "pytorch_us": round(ref_us, 1), "triton_us": round(opt_us, 1), "speedup_x": round(ref_us / opt_us, 2)})

        # 5. Gated Delta Rule Decode (T=1, 16x128x128)
        B, hk, hv, K, V = 1, 16, 16, 128, 128
        key_dim, val_dim = hk * K, hv * V
        qkv = torch.randn(B, 2 * key_dim + val_dim, device="cuda", dtype=torch.float16) * 0.5
        a = torch.randn(B, hv, device="cuda", dtype=torch.float16)
        b = torch.randn(B, hv, device="cuda", dtype=torch.float16)
        A_log = torch.randn(hv, device="cuda", dtype=torch.float32) * 0.3
        dt_bias = torch.randn(hv, device="cuda", dtype=torch.float32) * 0.2
        state = torch.randn(B, hv, K, V, device="cuda", dtype=torch.float32) * 0.1

        def ref_gdn_decode():
            q, k, v = torch.split(qkv.unsqueeze(1), [key_dim, key_dim, val_dim], dim=-1)
            q, k, v = q.reshape(B, 1, hk, K), k.reshape(B, 1, hk, K), v.reshape(B, 1, hv, V)
            beta = b.unsqueeze(1).sigmoid()
            g = -A_log.float().exp() * F.softplus(a.unsqueeze(1).float() + dt_bias)
            return torch_recurrent_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=state, output_final_state=True, use_qk_l2norm_in_kernel=True)

        ref_us = _bench_us(ref_gdn_decode, iters=100)
        opt_us = _bench_us(
            lambda: mod.fused_gdn_decode(qkv, a, b, A_log, dt_bias, state, num_k_heads=hk, num_v_heads=hv, head_k_dim=K, head_v_dim=V),
            iters=200,
        )
        results.append({"op": "GatedDeltaRule Decode (T=1, 16x128x128)", "pytorch_us": round(ref_us, 1), "triton_us": round(opt_us, 1), "speedup_x": round(ref_us / opt_us, 2)})

        # 6. Gated Delta Rule Chunk Prefill (T=256, 16x128x128)
        T = 256
        qkv_p = torch.randn(B, T, 2 * key_dim + val_dim, device="cuda", dtype=torch.float16) * 0.5
        a_p = torch.randn(B, T, hv, device="cuda", dtype=torch.float16)
        b_p = torch.randn(B, T, hv, device="cuda", dtype=torch.float16)

        def ref_gdn_prefill():
            q, k, v = torch.split(qkv_p, [key_dim, key_dim, val_dim], dim=-1)
            q, k, v = q.reshape(B, T, hk, K), k.reshape(B, T, hk, K), v.reshape(B, T, hv, V)
            beta = b_p.sigmoid()
            g = -A_log.float().exp() * F.softplus(a_p.float() + dt_bias)
            return torch_chunk_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=None, output_final_state=True, use_qk_l2norm_in_kernel=True)

        ref_us = _bench_us(ref_gdn_prefill, warmup=5, iters=30)
        opt_us = _bench_us(
            lambda: mod.fused_gdn_chunk_prefill(qkv_p, a_p, b_p, A_log, dt_bias, initial_state=None, output_final_state=True, num_k_heads=hk, num_v_heads=hv, head_k_dim=K, head_v_dim=V),
            warmup=5,
            iters=50,
        )
        results.append({"op": "GatedDeltaRule Prefill (T=256, 16x128x128)", "pytorch_us": round(ref_us, 1), "triton_us": round(opt_us, 1), "speedup_x": round(ref_us / opt_us, 2)})

    print("\n=== Op-level Microbenchmarks (`qwen35-gdn-triton`) ===")
    for r in results:
        print(f"  {r['op']:44s}: {r['pytorch_us']:8.1f} us -> {r['triton_us']:7.1f} us  ({r['speedup_x']:5.2f}x)")

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {OUT_FILE}")


if __name__ == "__main__":
    main()
