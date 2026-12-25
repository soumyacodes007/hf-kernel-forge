"""Fused Triton CUDA kernels for Qwen3.5 GatedDeltaNet, RMSNormZeroCentered, and RMSNormGated.

Designed as a universal (ABI-independent) Hugging Face `kernels` package targeting all
NVIDIA CUDA architectures (Ampere sm_80/sm_86, Ada sm_89, Hopper sm_90, Blackwell sm_100+).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


# ==============================================================================
# 1. Fused RMSNormZeroCentered: y = x * rsqrt(mean(x^2) + eps) * (1.0 + weight)
# ==============================================================================


@triton.jit
def _rmsnorm_zero_centered_kernel(
    X_ptr,
    W_ptr,
    Y_ptr,
    stride_x_row,
    stride_y_row,
    N: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x = tl.load(X_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    mean_sq = tl.sum(x * x, axis=0) / N
    inv_rms = tl.rsqrt(mean_sq + eps)
    y = x * inv_rms * (1.0 + w)

    tl.store(Y_ptr + row * stride_y_row + cols, y, mask=mask)


def fused_rmsnorm_zero_centered(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    orig_shape = x.shape
    N = orig_shape[-1]
    x_2d = x.reshape(-1, N)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    M = x_2d.shape[0]
    y = torch.empty_like(x_2d)

    BLOCK_SIZE = triton.next_power_of_2(N)
    num_warps = 4 if BLOCK_SIZE <= 2048 else 8
    _rmsnorm_zero_centered_kernel[(M,)](
        x_2d,
        weight,
        y,
        x_2d.stride(0),
        y.stride(0),
        N=N,
        eps=eps,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )
    return y.reshape(orig_shape)


# ==============================================================================
# 2. Fused RMSNormGated: y = (RMSNorm(x) * weight) * silu(gate)
# ==============================================================================


@triton.jit
def _rmsnorm_gated_kernel(
    X_ptr,
    G_ptr,
    W_ptr,
    Y_ptr,
    stride_x_row,
    stride_g_row,
    stride_y_row,
    N: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    x = tl.load(X_ptr + row * stride_x_row + cols, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G_ptr + row * stride_g_row + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    mean_sq = tl.sum(x * x, axis=0) / N
    inv_rms = tl.rsqrt(mean_sq + eps)
    silu_g = g * tl.sigmoid(g)
    y = (x * inv_rms * w) * silu_g

    tl.store(Y_ptr + row * stride_y_row + cols, y, mask=mask)


def fused_rmsnorm_gated(
    hidden_states: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    orig_shape = hidden_states.shape
    N = orig_shape[-1]
    x_2d = hidden_states.reshape(-1, N)
    g_2d = gate.reshape(-1, N)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    if not g_2d.is_contiguous():
        g_2d = g_2d.contiguous()
    M = x_2d.shape[0]
    y = torch.empty_like(x_2d)

    BLOCK_SIZE = triton.next_power_of_2(N)
    num_warps = 2 if BLOCK_SIZE <= 256 else 4
    _rmsnorm_gated_kernel[(M,)](
        x_2d,
        g_2d,
        weight,
        y,
        x_2d.stride(0),
        g_2d.stride(0),
        y.stride(0),
        N=N,
        eps=eps,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )
    return y.reshape(orig_shape)


# ==============================================================================
# 3. Fused Causal Conv1D + SiLU Decode Update (T=1, in-place conv_state shift)
# ==============================================================================


@triton.jit
def _conv1d_silu_decode_w4_kernel(
    X_ptr,
    State_ptr,
    W_ptr,
    B_ptr,
    Out_ptr,
    stride_x_b,
    stride_x_c,
    stride_s_b,
    stride_s_c,
    stride_s_w,
    stride_w_c,
    stride_w_k,
    stride_o_b,
    stride_o_c,
    C,
    HAS_BIAS: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    b = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = offs_c < C

    x_new = tl.load(X_ptr + b * stride_x_b + offs_c * stride_x_c, mask=mask, other=0.0).to(tl.float32)

    s_base = State_ptr + b * stride_s_b + offs_c * stride_s_c
    # conv_state holds [t-4, t-3, t-2, t-1] -> shift to [t-3, t-2, t-1, t]
    s1 = tl.load(s_base + 1 * stride_s_w, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(s_base + 2 * stride_s_w, mask=mask, other=0.0).to(tl.float32)
    s3 = tl.load(s_base + 3 * stride_s_w, mask=mask, other=0.0).to(tl.float32)

    tl.store(s_base + 0 * stride_s_w, s1, mask=mask)
    tl.store(s_base + 1 * stride_s_w, s2, mask=mask)
    tl.store(s_base + 2 * stride_s_w, s3, mask=mask)
    tl.store(s_base + 3 * stride_s_w, x_new, mask=mask)

    w_base = W_ptr + offs_c * stride_w_c
    w0 = tl.load(w_base + 0 * stride_w_k, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_base + 1 * stride_w_k, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_base + 2 * stride_w_k, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(w_base + 3 * stride_w_k, mask=mask, other=0.0).to(tl.float32)

    acc = s1 * w0 + s2 * w1 + s3 * w2 + x_new * w3
    if HAS_BIAS:
        acc += tl.load(B_ptr + offs_c, mask=mask, other=0.0).to(tl.float32)
    if APPLY_SILU:
        acc = acc * tl.sigmoid(acc)

    tl.store(Out_ptr + b * stride_o_b + offs_c * stride_o_c, acc, mask=mask)


def fused_conv1d_silu_decode(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    apply_silu: bool = True,
) -> torch.Tensor:
    """Single-token causal depthwise conv1d + optional SiLU with in-place state shift.

    Args:
        x: `[B, C]` (contiguous or strided slice from fused projection)
        conv_state: `[B, C, W]` updated in-place
        weight: `[C, W]`
    Returns:
        out: `[B, C]` contiguous tensor of `x.dtype`
    """
    B, C = x.shape
    W = weight.shape[-1]
    assert W == 4 and conv_state.shape[-1] == 4, f"Expected kernel_size=4, got {W} / {conv_state.shape[-1]}"
    out = torch.empty((B, C), dtype=x.dtype, device=x.device)
    BLOCK_C = 256
    grid = (B, triton.cdiv(C, BLOCK_C))
    _conv1d_silu_decode_w4_kernel[grid](
        x,
        conv_state,
        weight,
        bias if bias is not None else x,
        out,
        x.stride(0),
        x.stride(1),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        weight.stride(0),
        weight.stride(1),
        out.stride(0),
        out.stride(1),
        C=C,
        HAS_BIAS=bias is not None,
        APPLY_SILU=apply_silu,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    return out


# ==============================================================================
# 4. Fused Causal Conv1D + SiLU Prefill (arbitrary T, W=4, writes [B, T, C])
# ==============================================================================


@triton.jit
def _conv1d_silu_prefill_w4_kernel(
    X_ptr,       # [B, C, T_in]
    W_ptr,       # [C, 4]
    B_ptr,       # [C]
    Out_ptr,     # [B, T_out, C] (already transposed to [B, T, C]!)
    stride_x_b,
    stride_x_c,
    stride_x_t,
    stride_w_c,
    stride_w_k,
    stride_o_b,
    stride_o_t,
    stride_o_c,
    C,
    T_in,
    T_out,
    T_offset,    # T_in - T_out (drops prepended cache prefix in-kernel!)
    HAS_BIAS: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_t = tl.program_id(1)
    pid_c = tl.program_id(2)

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_t_out = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    mask_c = offs_c < C
    mask_t = offs_t_out < T_out

    w_base = W_ptr + offs_c * stride_w_c
    w0 = tl.load(w_base + 0 * stride_w_k, mask=mask_c, other=0.0).to(tl.float32)
    w1 = tl.load(w_base + 1 * stride_w_k, mask=mask_c, other=0.0).to(tl.float32)
    w2 = tl.load(w_base + 2 * stride_w_k, mask=mask_c, other=0.0).to(tl.float32)
    w3 = tl.load(w_base + 3 * stride_w_k, mask=mask_c, other=0.0).to(tl.float32)
    if HAS_BIAS:
        bias_c = tl.load(B_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
    else:
        bias_c = tl.zeros([BLOCK_C], dtype=tl.float32)

    t_in = offs_t_out + T_offset  # [BLOCK_T]
    x_base = X_ptr + pid_b * stride_x_b + offs_c[None, :] * stride_x_c

    m0 = mask_t[:, None] & mask_c[None, :] & ((t_in - 3)[:, None] >= 0)
    m1 = mask_t[:, None] & mask_c[None, :] & ((t_in - 2)[:, None] >= 0)
    m2 = mask_t[:, None] & mask_c[None, :] & ((t_in - 1)[:, None] >= 0)
    m3 = mask_t[:, None] & mask_c[None, :] & (t_in[:, None] < T_in)

    x0 = tl.load(x_base + (t_in - 3)[:, None] * stride_x_t, mask=m0, other=0.0).to(tl.float32)
    x1 = tl.load(x_base + (t_in - 2)[:, None] * stride_x_t, mask=m1, other=0.0).to(tl.float32)
    x2 = tl.load(x_base + (t_in - 1)[:, None] * stride_x_t, mask=m2, other=0.0).to(tl.float32)
    x3 = tl.load(x_base + t_in[:, None] * stride_x_t, mask=m3, other=0.0).to(tl.float32)

    acc = (
        x0 * w0[None, :]
        + x1 * w1[None, :]
        + x2 * w2[None, :]
        + x3 * w3[None, :]
        + bias_c[None, :]
    )
    if APPLY_SILU:
        acc = acc * tl.sigmoid(acc)

    o_ptr = Out_ptr + pid_b * stride_o_b + offs_t_out[:, None] * stride_o_t + offs_c[None, :] * stride_o_c
    tl.store(o_ptr, acc, mask=mask_t[:, None] & mask_c[None, :])


def fused_conv1d_silu_prefill(
    x_bct: torch.Tensor,
    weight: torch.Tensor,
    seq_len: int,
    bias: torch.Tensor | None = None,
    apply_silu: bool = True,
) -> torch.Tensor:
    """Causal depthwise conv1d (W=4) + SiLU + transpose directly to `[B, seq_len, C]`.

    Args:
        x_bct: `[B, C, T_in]` where `T_in >= seq_len` (may include prepended cache prefix)
        weight: `[C, 4]`
        seq_len: number of trailing output tokens to keep
    Returns:
        out: `[B, seq_len, C]`
    """
    B, C, T_in = x_bct.shape
    T_offset = T_in - seq_len
    out = torch.empty((B, seq_len, C), dtype=x_bct.dtype, device=x_bct.device)
    BLOCK_C = 64
    BLOCK_T = 32
    grid = (B, triton.cdiv(seq_len, BLOCK_T), triton.cdiv(C, BLOCK_C))
    _conv1d_silu_prefill_w4_kernel[grid](
        x_bct,
        weight,
        bias if bias is not None else x_bct,
        out,
        x_bct.stride(0),
        x_bct.stride(1),
        x_bct.stride(2),
        weight.stride(0),
        weight.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        C=C,
        T_in=T_in,
        T_out=seq_len,
        T_offset=T_offset,
        HAS_BIAS=bias is not None,
        APPLY_SILU=apply_silu,
        BLOCK_C=BLOCK_C,
        BLOCK_T=BLOCK_T,
        num_warps=4,
    )
    return out


# ==============================================================================
# 5. Fused Gated Delta Rule Decode Kernel (T=1)
#    Fuses: Q/K L2-norm + Q scaling + g = -exp(A_log)*softplus(a + dt_bias)
#           + beta = sigmoid(b) + S *= exp(g) + kv = S^T k
#           + delta = (v - kv)*beta + S += k * delta + o = S^T q
#    All in ONE single Triton kernel, updating recurrent_state IN-PLACE!
# ==============================================================================


@triton.jit
def _fused_gdn_decode_kernel(
    QKV_ptr,        # [B, 2*key_dim + value_dim]
    A_ptr,          # [B, HV]
    B_ptr,          # [B, HV]
    A_log_ptr,      # [HV]
    DT_bias_ptr,    # [HV]
    State_ptr,      # [B, HV, K, V] fp32, updated IN-PLACE
    Out_ptr,        # [B, HV, V]
    stride_qkv_b,
    stride_a_b,
    stride_b_b,
    stride_s_b,
    stride_s_h,
    stride_s_k,
    stride_s_v,
    stride_o_b,
    stride_o_h,
    stride_o_v,
    HV: tl.constexpr,
    HK: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    KEY_DIM: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_v = tl.program_id(1)

    b = pid_bh // HV
    hv = pid_bh % HV
    groups = HV // HK
    hk = hv // groups

    offs_k = tl.arange(0, BLOCK_K)
    offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    mask_k = offs_k < K
    mask_v = offs_v < V

    qkv_base = QKV_ptr + b * stride_qkv_b
    q_raw = tl.load(qkv_base + hk * K + offs_k, mask=mask_k, other=0.0).to(tl.float32)
    k_raw = tl.load(qkv_base + KEY_DIM + hk * K + offs_k, mask=mask_k, other=0.0).to(tl.float32)
    v = tl.load(qkv_base + 2 * KEY_DIM + hv * V + offs_v, mask=mask_v, other=0.0).to(tl.float32)

    # L2-normalize Q and K in FP32 (matches FLA / modeling_qwen3_5.py eps=1e-6)
    q_inv = tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) + 1e-6)
    k_inv = tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) + 1e-6)
    q = q_raw * (q_inv * SCALE)
    k = k_raw * k_inv

    # Gating: beta = sigmoid(b), g = -exp(A_log) * softplus(a + dt_bias)
    a_val = tl.load(A_ptr + b * stride_a_b + hv).to(tl.float32)
    b_val = tl.load(B_ptr + b * stride_b_b + hv).to(tl.float32)
    a_log = tl.load(A_log_ptr + hv).to(tl.float32)
    dt_b = tl.load(DT_bias_ptr + hv).to(tl.float32)

    x_sp = a_val + dt_b
    # Numerically stable softplus matching F.softplus(x, beta=1, threshold=20)
    sp = tl.where(x_sp > 20.0, x_sp, tl.log(1.0 + tl.exp(x_sp)))
    g = -tl.exp(a_log) * sp
    decay = tl.exp(g)
    beta = tl.sigmoid(b_val)

    # Load [BLOCK_K, BLOCK_V] tile of recurrent state S
    s_ptrs = (
        State_ptr
        + b * stride_s_b
        + hv * stride_s_h
        + offs_k[:, None] * stride_s_k
        + offs_v[None, :] * stride_s_v
    )
    mask_kv = mask_k[:, None] & mask_v[None, :]
    S = tl.load(s_ptrs, mask=mask_kv, other=0.0).to(tl.float32)

    # 1. Decay state
    S = S * decay
    # 2. Read memory: kv_mem = S^T @ k
    kv_mem = tl.sum(S * k[:, None], axis=0)
    # 3. Delta update: S += k[:, None] * ((v - kv_mem) * beta)[None, :]
    delta = (v - kv_mem) * beta
    S = S + k[:, None] * delta[None, :]
    # 4. Store updated state in-place
    tl.store(s_ptrs, S, mask=mask_kv)
    # 5. Output query read: o = S^T @ q
    o = tl.sum(S * q[:, None], axis=0)

    o_ptrs = Out_ptr + b * stride_o_b + hv * stride_o_h + offs_v * stride_o_v
    tl.store(o_ptrs, o, mask=mask_v)


def fused_gdn_decode(
    qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
) -> torch.Tensor:
    """Fused single-token Gated Delta Rule step.

    Args:
        qkv: `[B, 2*key_dim + value_dim]` (post-conv1d + SiLU)
        a: `[B, HV]`
        b: `[B, HV]`
        A_log: `[HV]`
        dt_bias: `[HV]`
        state: `[B, HV, K, V]` FP32 tensor (updated IN-PLACE)
    Returns:
        out: `[B, HV, V]` of `qkv.dtype`
    """
    B = qkv.shape[0]
    key_dim = num_k_heads * head_k_dim
    out = torch.empty((B, num_v_heads, head_v_dim), dtype=qkv.dtype, device=qkv.device)

    BLOCK_K = triton.next_power_of_2(head_k_dim)
    # BLOCK_V=32 -> 4 CTAs/head = 64 CTAs on 16-head models (optimal SM saturation on RTX 3050+)
    BLOCK_V = 32 if head_v_dim >= 32 else triton.next_power_of_2(head_v_dim)
    grid = (B * num_v_heads, triton.cdiv(head_v_dim, BLOCK_V))

    _fused_gdn_decode_kernel[grid](
        qkv,
        a,
        b,
        A_log,
        dt_bias,
        state,
        out,
        qkv.stride(0),
        a.stride(0),
        b.stride(0),
        state.stride(0),
        state.stride(1),
        state.stride(2),
        state.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        HV=num_v_heads,
        HK=num_k_heads,
        K=head_k_dim,
        V=head_v_dim,
        KEY_DIM=key_dim,
        SCALE=head_k_dim ** -0.5,
        BLOCK_K=BLOCK_K,
        BLOCK_V=BLOCK_V,
        num_warps=4,
    )
    return out


# ==============================================================================
# 5b. Mega-Fused Gated Delta Rule Decode + RMSNormGated (T=1, 1 SINGLE KERNEL!)
#     Eliminates the separate RMSNormGated launch & HBM roundtrip on every layer.
# ==============================================================================


@triton.jit
def _fused_gdn_decode_rmsnorm_kernel(
    QKV_ptr,        # [B, 2*key_dim + value_dim]
    Z_ptr,          # [B, value_dim]
    A_ptr,          # [B, HV]
    B_ptr,          # [B, HV]
    A_log_ptr,      # [HV]
    DT_bias_ptr,    # [HV]
    NormW_ptr,      # [V]
    State_ptr,      # [B, HV, K, V] fp32, updated IN-PLACE
    Out_ptr,        # [B, HV, V]
    stride_qkv_b,
    stride_z_b,
    stride_a_b,
    stride_b_b,
    stride_s_b,
    stride_s_h,
    stride_s_k,
    stride_s_v,
    stride_o_b,
    stride_o_h,
    stride_o_v,
    HV: tl.constexpr,
    HK: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    KEY_DIM: tl.constexpr,
    SCALE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TILE_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    b = pid_bh // HV
    hv = pid_bh % HV
    hk = hv // (HV // HK)

    offs_k_full = tl.arange(0, BLOCK_K)
    mask_k_full = offs_k_full < K
    offs_v = tl.arange(0, BLOCK_V)
    mask_v = offs_v < V

    qkv_base = QKV_ptr + b * stride_qkv_b
    q_raw = tl.load(qkv_base + hk * K + offs_k_full, mask=mask_k_full, other=0.0).to(tl.float32)
    k_raw = tl.load(qkv_base + KEY_DIM + hk * K + offs_k_full, mask=mask_k_full, other=0.0).to(tl.float32)

    # Full-head L2 norm in FP32
    q_inv = tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) + 1e-6) * SCALE
    k_inv = tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) + 1e-6)

    # Gating scalars
    a_val = tl.load(A_ptr + b * stride_a_b + hv).to(tl.float32)
    b_val = tl.load(B_ptr + b * stride_b_b + hv).to(tl.float32)
    a_log = tl.load(A_log_ptr + hv).to(tl.float32)
    dt_b = tl.load(DT_bias_ptr + hv).to(tl.float32)
    x_sp = a_val + dt_b
    sp = tl.where(x_sp > 20.0, x_sp, tl.log(1.0 + tl.exp(x_sp)))
    decay = tl.exp(-tl.exp(a_log) * sp)
    beta = tl.sigmoid(b_val)

    v = tl.load(qkv_base + 2 * KEY_DIM + hv * V + offs_v, mask=mask_v, other=0.0).to(tl.float32)
    s_head = State_ptr + b * stride_s_b + hv * stride_s_h

    # Pass 1: kv_mem = sum_k (S[k, v] * decay * k[k]) over TILE_K tiles (64 KB fits in L1!)
    kv_mem = tl.zeros([BLOCK_V], dtype=tl.float32)
    for k0 in tl.static_range(0, K, TILE_K):
        ok = k0 + tl.arange(0, TILE_K)
        mk = ok < K
        k_tile = tl.load(qkv_base + KEY_DIM + hk * K + ok, mask=mk, other=0.0).to(tl.float32) * k_inv
        s_tile = tl.load(
            s_head + ok[:, None] * stride_s_k + offs_v[None, :] * stride_s_v,
            mask=mk[:, None] & mask_v[None, :],
            other=0.0,
        ).to(tl.float32)
        kv_mem += tl.sum((s_tile * decay) * k_tile[:, None], axis=0)

    delta = (v - kv_mem) * beta

    # Pass 2: update S in-place & accumulate o = sum_k (S_new[k, v] * q[k])
    o = tl.zeros([BLOCK_V], dtype=tl.float32)
    for k0 in tl.static_range(0, K, TILE_K):
        ok = k0 + tl.arange(0, TILE_K)
        mk = ok < K
        k_tile = tl.load(qkv_base + KEY_DIM + hk * K + ok, mask=mk, other=0.0).to(tl.float32) * k_inv
        q_tile = tl.load(qkv_base + hk * K + ok, mask=mk, other=0.0).to(tl.float32) * q_inv
        s_ptrs = s_head + ok[:, None] * stride_s_k + offs_v[None, :] * stride_s_v
        m_kv = mk[:, None] & mask_v[None, :]
        s_tile = tl.load(s_ptrs, mask=m_kv, other=0.0).to(tl.float32)
        s_new = s_tile * decay + k_tile[:, None] * delta[None, :]
        tl.store(s_ptrs, s_new, mask=m_kv)
        o += tl.sum(s_new * q_tile[:, None], axis=0)

    # Fused RMSNormGated directly in registers (zero HBM roundtrip!)
    z = tl.load(Z_ptr + b * stride_z_b + hv * V + offs_v, mask=mask_v, other=0.0).to(tl.float32)
    nw = tl.load(NormW_ptr + offs_v, mask=mask_v, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(o * o, axis=0) / V + EPS)
    out = (o * inv_rms * nw) * (z * tl.sigmoid(z))

    tl.store(Out_ptr + b * stride_o_b + hv * stride_o_h + offs_v * stride_o_v, out, mask=mask_v)


def fused_gdn_decode_rmsnorm(
    qkv: torch.Tensor,
    z: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    state: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Mega-fused single-token Gated Delta Rule + RMSNormGated kernel.

    Returns `[B, num_v_heads, head_v_dim]` contiguous tensor ready for `out_proj`.
    """
    B = qkv.shape[0]
    key_dim = num_k_heads * head_k_dim
    out = torch.empty((B, num_v_heads, head_v_dim), dtype=qkv.dtype, device=qkv.device)
    BLOCK_K = triton.next_power_of_2(head_k_dim)
    BLOCK_V = triton.next_power_of_2(head_v_dim)
    TILE_K = 32 if head_k_dim >= 32 else BLOCK_K

    _fused_gdn_decode_rmsnorm_kernel[(B * num_v_heads,)](
        qkv,
        z,
        a,
        b,
        A_log,
        dt_bias,
        norm_weight,
        state,
        out,
        qkv.stride(0),
        z.stride(0),
        a.stride(0),
        b.stride(0),
        state.stride(0),
        state.stride(1),
        state.stride(2),
        state.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        HV=num_v_heads,
        HK=num_k_heads,
        K=head_k_dim,
        V=head_v_dim,
        KEY_DIM=key_dim,
        SCALE=head_k_dim ** -0.5,
        EPS=eps,
        BLOCK_K=BLOCK_K,
        TILE_K=TILE_K,
        BLOCK_V=BLOCK_V,
        num_warps=4,
        num_stages=1,
    )
    return out


# ==============================================================================
# 6. Fused Gated Delta Rule Prefill (Chunked, chunk_size=64)
#    Stage A: _prefill_prep_kernel -> L2-norm Q, K; compute g, beta, g_cumsum,
#             k_beta, v_beta, decayed_k_beta in ONE fused pass!
#    Stage B: _solve_tril_64_kernel -> Invert unit lower-triangular (I + A_ut)
#             entirely in Triton SRAM/registers (eliminates linalg_solve_triangular!)
#    Stage C: _chunk_recurrence_kernel -> Scan all chunks keeping H[K, BLOCK_V]
#             pinned in registers (ZERO intermediate HBM state traffic!)
# ==============================================================================


@triton.jit
def _gdn_prefill_prep_kernel(
    QKV_ptr,        # [B, T, 2*key_dim + value_dim]
    A_ptr,          # [B, T, HV]
    B_ptr,          # [B, T, HV]
    A_log_ptr,      # [HV]
    DT_bias_ptr,    # [HV]
    Q_out_ptr,      # [B, HV, NC, BT, K] fp32 (normalized, scaled)
    K_out_ptr,      # [B, HV, NC, BT, K] fp32 (normalized)
    KB_out_ptr,     # [B, HV, NC, BT, K] fp32 (k * beta)
    VB_out_ptr,     # [B, HV, NC, BT, V] fp32 (v * beta)
    GC_out_ptr,     # [B, HV, NC, BT]    fp32 (cumsum of g within chunk)
    stride_qkv_b,
    stride_qkv_t,
    stride_a_b,
    stride_a_t,
    stride_b_b,
    stride_b_t,
    T,
    NC,
    HV: tl.constexpr,
    HK: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    KEY_DIM: tl.constexpr,
    SCALE: tl.constexpr,
    BT: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_c = tl.program_id(1)

    b = pid_bh // HV
    hv = pid_bh % HV
    hk = hv // (HV // HK)

    offs_t = tl.arange(0, BT)
    t_abs = pid_c * BT + offs_t
    mask_t = t_abs < T

    offs_k = tl.arange(0, BLOCK_K)
    offs_v = tl.arange(0, BLOCK_V)
    mask_k = offs_k < K
    mask_v = offs_v < V

    # Load a, b for this chunk -> compute g, beta, g_cumsum
    a_log = tl.load(A_log_ptr + hv).to(tl.float32)
    dt_b = tl.load(DT_bias_ptr + hv).to(tl.float32)
    a_val = tl.load(A_ptr + b * stride_a_b + t_abs * stride_a_t + hv, mask=mask_t, other=0.0).to(tl.float32)
    b_val = tl.load(B_ptr + b * stride_b_b + t_abs * stride_b_t + hv, mask=mask_t, other=0.0).to(tl.float32)

    x_sp = a_val + dt_b
    sp = tl.where(x_sp > 20.0, x_sp, tl.log(1.0 + tl.exp(x_sp)))
    g = tl.where(mask_t, -tl.exp(a_log) * sp, 0.0)
    beta = tl.where(mask_t, tl.sigmoid(b_val), 0.0)
    g_cum = tl.cumsum(g, axis=0)

    gc_base = (pid_bh * NC + pid_c) * BT
    tl.store(GC_out_ptr + gc_base + offs_t, g_cum)

    # Load Q, K, V [BT, K/V]
    qkv_row = QKV_ptr + b * stride_qkv_b + t_abs[:, None] * stride_qkv_t
    m_tk = mask_t[:, None] & mask_k[None, :]
    m_tv = mask_t[:, None] & mask_v[None, :]

    q_raw = tl.load(qkv_row + hk * K + offs_k[None, :], mask=m_tk, other=0.0).to(tl.float32)
    k_raw = tl.load(qkv_row + KEY_DIM + hk * K + offs_k[None, :], mask=m_tk, other=0.0).to(tl.float32)
    v_raw = tl.load(qkv_row + 2 * KEY_DIM + hv * V + offs_v[None, :], mask=m_tv, other=0.0).to(tl.float32)

    q_inv = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1) + 1e-6)
    k_inv = tl.rsqrt(tl.sum(k_raw * k_raw, axis=1) + 1e-6)
    q = tl.where(mask_t[:, None], q_raw * (q_inv[:, None] * SCALE), 0.0)
    k = tl.where(mask_t[:, None], k_raw * k_inv[:, None], 0.0)
    kb = k * beta[:, None]
    vb = v_raw * beta[:, None]

    base_k = (pid_bh * NC + pid_c) * BT * K
    base_v = (pid_bh * NC + pid_c) * BT * V
    idx_k = offs_t[:, None] * K + offs_k[None, :]
    idx_v = offs_t[:, None] * V + offs_v[None, :]

    tl.store(Q_out_ptr + base_k + idx_k, q, mask=mask_k[None, :])
    tl.store(K_out_ptr + base_k + idx_k, k, mask=mask_k[None, :])
    tl.store(KB_out_ptr + base_k + idx_k, kb, mask=mask_k[None, :])
    tl.store(VB_out_ptr + base_v + idx_v, vb, mask=mask_v[None, :])


@triton.jit
def _solve_tril_64_kernel(
    A_ptr,       # [N, 64, 64] strictly lower-triangular (diagonal ignored; treated as I + A_strict_tril)
    Inv_ptr,     # [N, 64, 64] output (I + A_strict_tril)^{-1}
    BT: tl.constexpr,
):
    """Invert a 64x64 unit lower-triangular matrix via 4x16 block inversion in SRAM.

    Zero calls to cuSOLVER / aten::linalg_solve_triangular.
    For unit lower-triangular L = I + A_tril, each 16x16 diagonal block L_ii is inverted
    by exact 15-step forward substitution, then combined with 4x4 block Schur merges.
    """
    pid = tl.program_id(0)
    base = pid * BT * BT
    o_i = tl.arange(0, 16)

    # Helper: invert a 16x16 diagonal block starting at offset (d, d)
    # Block 0: [0:16, 0:16]
    m_strict = o_i[:, None] > o_i[None, :]
    a00 = tl.load(A_ptr + base + o_i[:, None] * BT + o_i[None, :]).to(tl.float32)
    a00 = tl.where(m_strict, -a00, 0.0)
    # Compute (I + L00)^{-1} = I + sum_{k=1}^{15} (-L00)^k via repeated squaring (4 matmuls!)
    # Wait: for 16x16 strictly lower-triangular N, N^16 = 0!
    # (I - N)^{-1} = (I + N)(I + N^2)(I + N^4)(I + N^8) -> EXACT in 4 tiny 16x16 matmuls!!
    eye16 = tl.where(o_i[:, None] == o_i[None, :], 1.0, 0.0)

    # Block 0 (0..16)
    p = a00
    inv00 = eye16 + p
    p2 = tl.dot(p, p, allow_tf32=False)
    inv00 = inv00 + tl.dot(inv00, p2, allow_tf32=False)
    p4 = tl.dot(p2, p2, allow_tf32=False)
    inv00 = inv00 + tl.dot(inv00, p4, allow_tf32=False)
    p8 = tl.dot(p4, p4, allow_tf32=False)
    inv00 = inv00 + tl.dot(inv00, p8, allow_tf32=False)

    # Block 1 (16..32)
    a11 = tl.load(A_ptr + base + (16 + o_i)[:, None] * BT + (16 + o_i)[None, :]).to(tl.float32)
    a11 = tl.where(m_strict, -a11, 0.0)
    p = a11
    inv11 = eye16 + p
    p2 = tl.dot(p, p, allow_tf32=False)
    inv11 = inv11 + tl.dot(inv11, p2, allow_tf32=False)
    p4 = tl.dot(p2, p2, allow_tf32=False)
    inv11 = inv11 + tl.dot(inv11, p4, allow_tf32=False)
    p8 = tl.dot(p4, p4, allow_tf32=False)
    inv11 = inv11 + tl.dot(inv11, p8, allow_tf32=False)

    # Block 2 (32..48)
    a22 = tl.load(A_ptr + base + (32 + o_i)[:, None] * BT + (32 + o_i)[None, :]).to(tl.float32)
    a22 = tl.where(m_strict, -a22, 0.0)
    p = a22
    inv22 = eye16 + p
    p2 = tl.dot(p, p, allow_tf32=False)
    inv22 = inv22 + tl.dot(inv22, p2, allow_tf32=False)
    p4 = tl.dot(p2, p2, allow_tf32=False)
    inv22 = inv22 + tl.dot(inv22, p4, allow_tf32=False)
    p8 = tl.dot(p4, p4, allow_tf32=False)
    inv22 = inv22 + tl.dot(inv22, p8, allow_tf32=False)

    # Block 3 (48..64)
    a33 = tl.load(A_ptr + base + (48 + o_i)[:, None] * BT + (48 + o_i)[None, :]).to(tl.float32)
    a33 = tl.where(m_strict, -a33, 0.0)
    p = a33
    inv33 = eye16 + p
    p2 = tl.dot(p, p, allow_tf32=False)
    inv33 = inv33 + tl.dot(inv33, p2, allow_tf32=False)
    p4 = tl.dot(p2, p2, allow_tf32=False)
    inv33 = inv33 + tl.dot(inv33, p4, allow_tf32=False)
    p8 = tl.dot(p4, p4, allow_tf32=False)
    inv33 = inv33 + tl.dot(inv33, p8, allow_tf32=False)

    # Off-diagonal 16x16 blocks of L
    l10 = tl.load(A_ptr + base + (16 + o_i)[:, None] * BT + o_i[None, :]).to(tl.float32)
    l20 = tl.load(A_ptr + base + (32 + o_i)[:, None] * BT + o_i[None, :]).to(tl.float32)
    l21 = tl.load(A_ptr + base + (32 + o_i)[:, None] * BT + (16 + o_i)[None, :]).to(tl.float32)
    l30 = tl.load(A_ptr + base + (48 + o_i)[:, None] * BT + o_i[None, :]).to(tl.float32)
    l31 = tl.load(A_ptr + base + (48 + o_i)[:, None] * BT + (16 + o_i)[None, :]).to(tl.float32)
    l32 = tl.load(A_ptr + base + (48 + o_i)[:, None] * BT + (32 + o_i)[None, :]).to(tl.float32)

    # Block lower-triangular inverse equations:
    # inv10 = -inv11 @ l10 @ inv00
    inv10 = -tl.dot(tl.dot(inv11, l10, allow_tf32=False), inv00, allow_tf32=False)
    # inv21 = -inv22 @ l21 @ inv11
    inv21 = -tl.dot(tl.dot(inv22, l21, allow_tf32=False), inv11, allow_tf32=False)
    # inv20 = -inv22 @ (l20 @ inv00 + l21 @ inv10)
    inv20 = -tl.dot(
        inv22,
        tl.dot(l20, inv00, allow_tf32=False) + tl.dot(l21, inv10, allow_tf32=False),
        allow_tf32=False,
    )
    # inv32 = -inv33 @ l32 @ inv22
    inv32 = -tl.dot(tl.dot(inv33, l32, allow_tf32=False), inv22, allow_tf32=False)
    # inv31 = -inv33 @ (l31 @ inv11 + l32 @ inv21)
    inv31 = -tl.dot(
        inv33,
        tl.dot(l31, inv11, allow_tf32=False) + tl.dot(l32, inv21, allow_tf32=False),
        allow_tf32=False,
    )
    # inv30 = -inv33 @ (l30 @ inv00 + l31 @ inv10 + l32 @ inv20)
    inv30 = -tl.dot(
        inv33,
        tl.dot(l30, inv00, allow_tf32=False)
        + tl.dot(l31, inv10, allow_tf32=False)
        + tl.dot(l32, inv20, allow_tf32=False),
        allow_tf32=False,
    )

    zero16 = tl.zeros([16, 16], dtype=tl.float32)

    # Store all 16 blocks of the 64x64 inverse
    tl.store(Inv_ptr + base + o_i[:, None] * BT + o_i[None, :], inv00)
    tl.store(Inv_ptr + base + o_i[:, None] * BT + (16 + o_i)[None, :], zero16)
    tl.store(Inv_ptr + base + o_i[:, None] * BT + (32 + o_i)[None, :], zero16)
    tl.store(Inv_ptr + base + o_i[:, None] * BT + (48 + o_i)[None, :], zero16)

    tl.store(Inv_ptr + base + (16 + o_i)[:, None] * BT + o_i[None, :], inv10)
    tl.store(Inv_ptr + base + (16 + o_i)[:, None] * BT + (16 + o_i)[None, :], inv11)
    tl.store(Inv_ptr + base + (16 + o_i)[:, None] * BT + (32 + o_i)[None, :], zero16)
    tl.store(Inv_ptr + base + (16 + o_i)[:, None] * BT + (48 + o_i)[None, :], zero16)

    tl.store(Inv_ptr + base + (32 + o_i)[:, None] * BT + o_i[None, :], inv20)
    tl.store(Inv_ptr + base + (32 + o_i)[:, None] * BT + (16 + o_i)[None, :], inv21)
    tl.store(Inv_ptr + base + (32 + o_i)[:, None] * BT + (32 + o_i)[None, :], inv22)
    tl.store(Inv_ptr + base + (32 + o_i)[:, None] * BT + (48 + o_i)[None, :], zero16)

    tl.store(Inv_ptr + base + (48 + o_i)[:, None] * BT + o_i[None, :], inv30)
    tl.store(Inv_ptr + base + (48 + o_i)[:, None] * BT + (16 + o_i)[None, :], inv31)
    tl.store(Inv_ptr + base + (48 + o_i)[:, None] * BT + (32 + o_i)[None, :], inv32)
    tl.store(Inv_ptr + base + (48 + o_i)[:, None] * BT + (48 + o_i)[None, :], inv33)


@triton.jit
def _gdn_chunk_scan_kernel(
    Q_ptr,          # [BH, NC, BT, K] fp32 (already multiplied by exp(g_cum))
    K_ptr,          # [BH, NC, BT, K] fp32 (already multiplied by exp(g_last - g_cum))
    W_ptr,          # [BH, NC, BT, K] fp32 (k_cumdecay = inv @ decayed_k_beta)
    U_ptr,          # [BH, NC, BT, V] fp32 (new_values = inv @ v_beta)
    Intra_ptr,      # [BH, NC, BT, BT] fp32 ((Q_raw @ K_raw^T) * pairwise_decay)
    G_last_ptr,     # [BH, NC] fp32 (exp(g_cum[..., -1]))
    Init_S_ptr,     # [BH, K, V] fp32 (optional initial state)
    Final_S_ptr,    # [BH, K, V] fp32 (optional final state)
    Out_ptr,        # [B, T, HV, V] output_dtype
    stride_o_b,
    stride_o_t,
    stride_o_h,
    stride_o_v,
    T,
    NC,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
    HAS_INIT: tl.constexpr,
    STORE_FINAL: tl.constexpr,
):
    """Recurrent scan across all chunks keeping recurrent state H[K, BLOCK_V] pinned in SRAM!"""
    pid_bh = tl.program_id(0)
    pid_v = tl.program_id(1)

    b = pid_bh // HV
    hv = pid_bh % HV

    offs_t = tl.arange(0, BT)
    offs_k = tl.arange(0, BLOCK_K)
    offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
    mask_k = offs_k < K
    mask_v = offs_v < V
    mask_kv = mask_k[:, None] & mask_v[None, :]

    if HAS_INIT:
        h = tl.load(
            Init_S_ptr + pid_bh * K * V + offs_k[:, None] * V + offs_v[None, :],
            mask=mask_kv,
            other=0.0,
        ).to(tl.float32)
    else:
        h = tl.zeros([BLOCK_K, BLOCK_V], dtype=tl.float32)

    for c in range(0, NC):
        chunk_idx = pid_bh * NC + c
        base_tk = chunk_idx * BT * K
        base_tv = chunk_idx * BT * V
        base_tt = chunk_idx * BT * BT

        w_c = tl.load(W_ptr + base_tk + offs_t[:, None] * K + offs_k[None, :], mask=mask_k[None, :], other=0.0).to(tl.float32)
        u_c = tl.load(U_ptr + base_tv + offs_t[:, None] * V + offs_v[None, :], mask=mask_v[None, :], other=0.0).to(tl.float32)
        # v_new = u_c - w_c @ h
        v_new = u_c - tl.dot(w_c, h, allow_tf32=False)

        q_c = tl.load(Q_ptr + base_tk + offs_t[:, None] * K + offs_k[None, :], mask=mask_k[None, :], other=0.0).to(tl.float32)
        intra_c = tl.load(Intra_ptr + base_tt + offs_t[:, None] * BT + offs_t[None, :]).to(tl.float32)
        # out_c = q_c @ h + intra_c @ v_new
        out_c = tl.dot(q_c, h, allow_tf32=False) + tl.dot(intra_c, v_new, allow_tf32=False)

        # Store valid tokens directly in [B, T, HV, V] layout (zero transpose!)
        t_abs = c * BT + offs_t
        mask_out = (t_abs < T)[:, None] & mask_v[None, :]
        o_ptrs = (
            Out_ptr
            + b * stride_o_b
            + t_abs[:, None] * stride_o_t
            + hv * stride_o_h
            + offs_v[None, :] * stride_o_v
        )
        tl.store(o_ptrs, out_c, mask=mask_out)

        k_c = tl.load(K_ptr + base_tk + offs_t[:, None] * K + offs_k[None, :], mask=mask_k[None, :], other=0.0).to(tl.float32)
        g_decay = tl.load(G_last_ptr + chunk_idx).to(tl.float32)
        # Update pinned recurrent state: h = h * exp(g_last) + k_c^T @ v_new
        h = h * g_decay + tl.dot(tl.trans(k_c), v_new, allow_tf32=False)

    if STORE_FINAL:
        tl.store(
            Final_S_ptr + pid_bh * K * V + offs_k[:, None] * V + offs_v[None, :],
            h,
            mask=mask_kv,
        )


def fused_gdn_chunk_prefill(
    qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state: torch.Tensor | None,
    output_final_state: bool,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused Triton chunked Gated Delta Rule prefill (chunk_size=64).

    Args:
        qkv: `[B, T, 2*key_dim + value_dim]` (post-conv1d + SiLU)
        a: `[B, T, HV]`
        b: `[B, T, HV]`
        A_log: `[HV]`
        dt_bias: `[HV]`
        initial_state: optional `[B, HV, K, V]`
    Returns:
        (out `[B, T, HV, V]`, final_state `[B, HV, K, V]` or None)
    """
    B, T, _ = qkv.shape
    BT = chunk_size
    assert BT == 64
    NC = (T + BT - 1) // BT
    BH = B * num_v_heads
    K, V = head_k_dim, head_v_dim
    key_dim = num_k_heads * K
    device = qkv.device

    q_buf = torch.empty((BH, NC, BT, K), dtype=torch.float32, device=device)
    k_buf = torch.empty((BH, NC, BT, K), dtype=torch.float32, device=device)
    kb_buf = torch.empty((BH, NC, BT, K), dtype=torch.float32, device=device)
    vb_buf = torch.empty((BH, NC, BT, V), dtype=torch.float32, device=device)
    gc_buf = torch.empty((BH, NC, BT), dtype=torch.float32, device=device)

    BLOCK_K = triton.next_power_of_2(K)
    BLOCK_V = triton.next_power_of_2(V)

    _gdn_prefill_prep_kernel[(BH, NC)](
        qkv,
        a,
        b,
        A_log,
        dt_bias,
        q_buf,
        k_buf,
        kb_buf,
        vb_buf,
        gc_buf,
        qkv.stride(0),
        qkv.stride(1),
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        T=T,
        NC=NC,
        HV=num_v_heads,
        HK=num_k_heads,
        K=K,
        V=V,
        KEY_DIM=key_dim,
        SCALE=K ** -0.5,
        BT=BT,
        BLOCK_K=BLOCK_K,
        BLOCK_V=BLOCK_V,
        num_warps=4,
    )

    # Flatten (BH, NC) -> N for batched GEMMs and 64x64 Triton triangular inverse
    N = BH * NC
    q_n = q_buf.view(N, BT, K)
    k_n = k_buf.view(N, BT, K)
    kb_n = kb_buf.view(N, BT, K)
    vb_n = vb_buf.view(N, BT, V)
    gc_n = gc_buf.view(N, BT)

    # Pairwise causal decay mask [N, 64, 64]
    strict_upper = torch.ones((BT, BT), dtype=torch.bool, device=device).triu(1)
    pdecay = (gc_n.unsqueeze(2) - gc_n.unsqueeze(1)).masked_fill(strict_upper, float("-inf")).exp()

    # Batched GEMMs via cuBLAS
    k_t = k_n.transpose(1, 2)
    ut_a = torch.bmm(kb_n, k_t) * pdecay
    intra = torch.bmm(q_n, k_t) * pdecay

    # Triton 64x64 unit lower-triangular inverse (eliminates slow cuSOLVER solve_triangular!)
    inv = torch.empty_like(ut_a)
    _solve_tril_64_kernel[(N,)](ut_a, inv, BT=BT, num_warps=4)

    gc_exp = gc_n.exp()
    decayed_kb = kb_n * gc_exp.unsqueeze(-1)
    u_n = torch.bmm(inv, vb_n)
    w_n = torch.bmm(inv, decayed_kb)

    q_decayed = (q_n * gc_exp.unsqueeze(-1)).contiguous()
    k_decayed = (k_n * (gc_n[:, -1:] - gc_n).exp().unsqueeze(-1)).contiguous()
    g_last = gc_n[:, -1].exp().contiguous()

    out = torch.empty((B, T, num_v_heads, V), dtype=qkv.dtype, device=device)
    init_s = initial_state.contiguous().to(torch.float32) if initial_state is not None else out
    final_s = (
        torch.empty((B, num_v_heads, K, V), dtype=torch.float32, device=device)
        if output_final_state
        else out
    )

    BLOCK_V_SCAN = 32 if V >= 32 else BLOCK_V
    _gdn_chunk_scan_kernel[(BH, triton.cdiv(V, BLOCK_V_SCAN))](
        q_decayed,
        k_decayed,
        w_n,
        u_n,
        intra,
        g_last,
        init_s,
        final_s,
        out,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        T=T,
        NC=NC,
        HV=num_v_heads,
        K=K,
        V=V,
        BT=BT,
        BLOCK_K=BLOCK_K,
        BLOCK_V=BLOCK_V_SCAN,
        HAS_INIT=initial_state is not None,
        STORE_FINAL=output_final_state,
        num_warps=4,
        num_stages=1,
    )

    return out, (final_s if output_final_state else None)
