"""Unit and integration parity tests for `qwen35_gdn_triton`."""

from __future__ import annotations

from pathlib import Path
import pytest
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

REPO_PATH = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def gdn_mod():
    assert torch.cuda.is_available(), "CUDA GPU required"
    return get_local_kernel(REPO_PATH)


@pytest.mark.parametrize("shape", [(1, 1, 1024), (2, 37, 1024), (1, 256, 2048)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_rmsnorm_zero_centered(gdn_mod, shape, dtype):
    torch.manual_seed(0)
    x = torch.randn(shape, device="cuda", dtype=dtype)
    layer = Qwen3_5RMSNorm(shape[-1], eps=1e-6).to(device="cuda", dtype=dtype)
    layer.weight.data.normal_(0.0, 0.2)

    ref = layer(x)
    out = gdn_mod.fused_rmsnorm_zero_centered(x, layer.weight, layer.eps)
    atol = 1e-2 if dtype != torch.float32 else 1e-5
    torch.testing.assert_close(out, ref, atol=atol, rtol=1e-2)


@pytest.mark.parametrize("rows,dim", [(16, 128), (256, 128), (64, 64)])
def test_rmsnorm_gated(gdn_mod, rows, dim):
    torch.manual_seed(1)
    x = torch.randn(rows, dim, device="cuda", dtype=torch.float16)
    g = torch.randn(rows, dim, device="cuda", dtype=torch.float16)
    layer = Qwen3_5RMSNormGated(dim, eps=1e-6).to(device="cuda", dtype=torch.float16)
    layer.weight.data.normal_(1.0, 0.1)

    ref = layer(x, g)
    out = gdn_mod.fused_rmsnorm_gated(x, g, layer.weight, layer.variance_epsilon)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


def test_conv1d_silu_decode(gdn_mod):
    torch.manual_seed(2)
    B, C, W = 2, 6144, 4
    x = torch.randn(B, C, 1, device="cuda", dtype=torch.float16)
    state_ref = torch.randn(B, C, W, device="cuda", dtype=torch.float16)
    state_opt = state_ref.clone()
    weight = torch.randn(C, W, device="cuda", dtype=torch.float16) * 0.2

    ref = causal_conv1d_update(x, state_ref, weight, bias=None, activation="silu").squeeze(-1)
    out = gdn_mod.fused_conv1d_silu_decode(x.squeeze(-1), state_opt, weight, bias=None, apply_silu=True)

    torch.testing.assert_close(state_opt, state_ref, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("seq_len,prefix", [(1, 0), (17, 3), (64, 0), (256, 3)])
def test_conv1d_silu_prefill(gdn_mod, seq_len, prefix):
    torch.manual_seed(3 + seq_len)
    B, C, W = 2, 1024, 4
    x_bct = torch.randn(B, C, seq_len + prefix, device="cuda", dtype=torch.float16)
    weight = torch.randn(C, W, device="cuda", dtype=torch.float16) * 0.2

    ref = causal_conv1d_fn(x_bct, weight, bias=None, activation="silu")[:, :, -seq_len:].transpose(1, 2)
    out = gdn_mod.fused_conv1d_silu_prefill(x_bct, weight, seq_len=seq_len, bias=None, apply_silu=True)
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("hk,hv", [(16, 16), (8, 16)])
def test_gdn_decode_parity(gdn_mod, hk, hv):
    torch.manual_seed(10 + hk + hv)
    B, K, V = 2, 128, 128
    key_dim = hk * K
    val_dim = hv * V
    qkv = torch.randn(B, 2 * key_dim + val_dim, device="cuda", dtype=torch.float16) * 0.5
    a = torch.randn(B, hv, device="cuda", dtype=torch.float16)
    b = torch.randn(B, hv, device="cuda", dtype=torch.float16)
    A_log = torch.randn(hv, device="cuda", dtype=torch.float32) * 0.5
    dt_bias = torch.randn(hv, device="cuda", dtype=torch.float32) * 0.3
    state_ref = torch.randn(B, hv, K, V, device="cuda", dtype=torch.float32) * 0.2
    state_opt = state_ref.clone()

    q, k, v = torch.split(qkv.unsqueeze(1), [key_dim, key_dim, val_dim], dim=-1)
    q = q.reshape(B, 1, hk, K)
    k = k.reshape(B, 1, hk, K)
    v = v.reshape(B, 1, hv, V)
    beta = b.unsqueeze(1).sigmoid()
    g = -A_log.float().exp() * F.softplus(a.unsqueeze(1).float() + dt_bias)

    ref_out, ref_state = torch_recurrent_gated_delta_rule(
        q, k, v, g=g, beta=beta, initial_state=state_ref, output_final_state=True, use_qk_l2norm_in_kernel=True
    )
    opt_out = gdn_mod.fused_gdn_decode(
        qkv, a, b, A_log, dt_bias, state_opt,
        num_k_heads=hk, num_v_heads=hv, head_k_dim=K, head_v_dim=V,
    )

    torch.testing.assert_close(opt_out, ref_out.squeeze(1), atol=5e-3, rtol=1e-2)
    torch.testing.assert_close(state_opt, ref_state, atol=5e-3, rtol=1e-2)


@pytest.mark.parametrize("hk,hv", [(16, 16), (8, 16)])
def test_gdn_decode_rmsnorm_mega_fused_parity(gdn_mod, hk, hv):
    torch.manual_seed(15 + hk + hv)
    B, K, V = 2, 128, 128
    key_dim, val_dim = hk * K, hv * V
    qkv = torch.randn(B, 2 * key_dim + val_dim, device="cuda", dtype=torch.float16) * 0.5
    z = torch.randn(B, val_dim, device="cuda", dtype=torch.float16) * 0.5
    a = torch.randn(B, hv, device="cuda", dtype=torch.float16)
    b = torch.randn(B, hv, device="cuda", dtype=torch.float16)
    A_log = torch.randn(hv, device="cuda", dtype=torch.float32) * 0.5
    dt_bias = torch.randn(hv, device="cuda", dtype=torch.float32) * 0.3
    norm_layer = Qwen3_5RMSNormGated(V, eps=1e-6).cuda().half()
    norm_layer.weight.data.normal_(1.0, 0.1)
    state_ref = torch.randn(B, hv, K, V, device="cuda", dtype=torch.float32) * 0.2
    state_opt = state_ref.clone()

    q, k, v = torch.split(qkv.unsqueeze(1), [key_dim, key_dim, val_dim], dim=-1)
    q, k, v = q.reshape(B, 1, hk, K), k.reshape(B, 1, hk, K), v.reshape(B, 1, hv, V)
    beta = b.unsqueeze(1).sigmoid()
    g = -A_log.float().exp() * F.softplus(a.unsqueeze(1).float() + dt_bias)

    ref_core, ref_state = torch_recurrent_gated_delta_rule(
        q, k, v, g=g, beta=beta, initial_state=state_ref, output_final_state=True, use_qk_l2norm_in_kernel=True
    )
    ref_normed = norm_layer(ref_core.reshape(-1, V), z.reshape(-1, V)).reshape(B, hv, V)

    opt_normed = gdn_mod.fused_gdn_decode_rmsnorm(
        qkv, z, a, b, A_log, dt_bias, norm_layer.weight, state_opt,
        num_k_heads=hk, num_v_heads=hv, head_k_dim=K, head_v_dim=V, eps=1e-6,
    )

    torch.testing.assert_close(opt_normed, ref_normed, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(state_opt, ref_state, atol=5e-3, rtol=1e-2)


@pytest.mark.parametrize("T", [17, 64, 130, 256])
@pytest.mark.parametrize("has_init", [False, True])
def test_gdn_chunk_prefill_parity(gdn_mod, T, has_init):
    torch.manual_seed(20 + T)
    B, hk, hv, K, V = 1, 8, 16, 128, 128
    key_dim, val_dim = hk * K, hv * V
    qkv = torch.randn(B, T, 2 * key_dim + val_dim, device="cuda", dtype=torch.float16) * 0.5
    a = torch.randn(B, T, hv, device="cuda", dtype=torch.float16)
    b = torch.randn(B, T, hv, device="cuda", dtype=torch.float16)
    A_log = torch.randn(hv, device="cuda", dtype=torch.float32) * 0.3
    dt_bias = torch.randn(hv, device="cuda", dtype=torch.float32) * 0.2
    init_s = torch.randn(B, hv, K, V, device="cuda", dtype=torch.float32) * 0.1 if has_init else None

    q, k, v = torch.split(qkv, [key_dim, key_dim, val_dim], dim=-1)
    q, k, v = q.reshape(B, T, hk, K), k.reshape(B, T, hk, K), v.reshape(B, T, hv, V)
    beta = b.sigmoid()
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias)

    ref_out, ref_state = torch_chunk_gated_delta_rule(
        q, k, v, g=g, beta=beta, initial_state=init_s, output_final_state=True, use_qk_l2norm_in_kernel=True
    )
    opt_out, opt_state = gdn_mod.fused_gdn_chunk_prefill(
        qkv, a, b, A_log, dt_bias,
        initial_state=init_s, output_final_state=True,
        num_k_heads=hk, num_v_heads=hv, head_k_dim=K, head_v_dim=V,
    )

    torch.testing.assert_close(opt_out, ref_out, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(opt_state, ref_state, atol=1e-2, rtol=1e-2)


def test_cudagraph_decoder_exports(gdn_mod):
    assert hasattr(gdn_mod, "CUDAGraphDecoder")
    assert callable(getattr(gdn_mod.CUDAGraphDecoder, "generate", None))
