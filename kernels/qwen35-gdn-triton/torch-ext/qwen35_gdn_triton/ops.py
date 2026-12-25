"""High-level functional ops and fused projection helper for `qwen35_gdn_triton`."""

from __future__ import annotations

import weakref
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._kernels import (
    fused_conv1d_silu_decode,
    fused_conv1d_silu_prefill,
    fused_gdn_chunk_prefill,
    fused_gdn_decode,
    fused_gdn_decode_rmsnorm,
    fused_rmsnorm_gated,
    fused_rmsnorm_zero_centered,
)

# Cache fused input-projection weights keyed weakly by module id + weight data_ptr.
# Never mutates the nn.Module (preserving Hub `kernels` stateless-layer guarantees)
# and automatically falls back cleanly when projections are quantized (e.g. GgufLinear).
_FUSED_IN_PROJ_CACHE: dict[int, tuple[tuple[int, int, int, int], torch.Tensor]] = {}


def _get_fused_in_proj_weight(module: nn.Module) -> torch.Tensor | None:
    p_qkv = module.in_proj_qkv
    p_z = module.in_proj_z
    p_b = module.in_proj_b
    p_a = module.in_proj_a
    if (
        type(p_qkv) is not nn.Linear
        or type(p_z) is not nn.Linear
        or type(p_b) is not nn.Linear
        or type(p_a) is not nn.Linear
    ):
        return None
    if (
        p_qkv.bias is not None
        or p_z.bias is not None
        or p_b.bias is not None
        or p_a.bias is not None
    ):
        return None

    ptrs = (
        p_qkv.weight.data_ptr(),
        p_z.weight.data_ptr(),
        p_b.weight.data_ptr(),
        p_a.weight.data_ptr(),
    )
    key = id(module)
    cached = _FUSED_IN_PROJ_CACHE.get(key)
    if cached is not None and cached[0] == ptrs:
        return cached[1]

    fused = torch.cat([p_qkv.weight, p_z.weight, p_b.weight, p_a.weight], dim=0).contiguous()
    _FUSED_IN_PROJ_CACHE[key] = (ptrs, fused)
    weakref.finalize(module, _FUSED_IN_PROJ_CACHE.pop, key, None)
    return fused


def clear_fused_weight_cache() -> None:
    _FUSED_IN_PROJ_CACHE.clear()


def gdn_forward(
    module: nn.Module,
    hidden_states: torch.Tensor,
    cache=None,
    attention_mask: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor:
    """Drop-in fused CUDA Triton forward for `Qwen3_5GatedDeltaNet`."""
    if attention_mask is not None:
        hidden_states = (hidden_states * attention_mask[:, :, None]).to(hidden_states.dtype)

    batch_size, seq_len, _ = hidden_states.shape
    conv_dim = module.conv_dim
    value_dim = module.value_dim
    num_v_heads = module.num_v_heads
    num_k_heads = module.num_k_heads
    head_k_dim = module.head_k_dim
    head_v_dim = module.head_v_dim
    apply_silu = module.activation == "silu"

    # 1. Input projections: 1 fused GEMV/GEMM for standard nn.Linear, or direct calls for GgufLinear
    fused_w = _get_fused_in_proj_weight(module)
    if fused_w is not None:
        proj = F.linear(hidden_states, fused_w)
        mixed_qkv, z, b, a = torch.split(proj, [conv_dim, value_dim, num_v_heads, num_v_heads], dim=-1)
    else:
        mixed_qkv = module.in_proj_qkv(hidden_states)
        z = module.in_proj_z(hidden_states)
        b = module.in_proj_b(hidden_states)
        a = module.in_proj_a(hidden_states)

    conv_weight = module.conv1d.weight.squeeze(1)
    conv_bias = module.conv1d.bias

    recurrent_state = (
        cache.get_recurrent_state(module.layer_idx, state_idx=0) if cache is not None else None
    )
    conv_state = (
        cache.get_conv_state(module.layer_idx, state_idx=0) if cache is not None else None
    )
    recording_past = cache.is_recording_past(module.layer_idx) if cache is not None else False

    # ------------------------------------------------------------------
    # FAST PATH: Single-token cached decode (T == 1)
    # Only 2 Triton kernels: conv1d+silu -> mega-fused GDN decode + RMSNormGated!
    # ------------------------------------------------------------------
    if (
        seq_len == 1
        and recurrent_state is not None
        and conv_state is not None
        and not recording_past
        and module.conv_kernel_size == 4
    ):
        cache.increase_count(module.layer_idx, 0)
        qkv_step = fused_conv1d_silu_decode(
            mixed_qkv.squeeze(1),
            conv_state,
            conv_weight,
            bias=conv_bias,
            apply_silu=apply_silu,
        )
        # Ensure FP32 recurrent state (updated in-place!)
        if recurrent_state.dtype != torch.float32:
            recurrent_state = recurrent_state.to(torch.float32)
        normed = fused_gdn_decode_rmsnorm(
            qkv_step,
            z.squeeze(1),
            a.squeeze(1),
            b.squeeze(1),
            module.A_log,
            module.dt_bias,
            module.norm.weight,
            recurrent_state,
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            eps=module.norm.variance_epsilon,
        )
        cache.update_recurrent_state(recurrent_state, module.layer_idx)
        return module.out_proj(normed.reshape(batch_size, 1, value_dim))

    # ------------------------------------------------------------------
    # PREFILL / MULTI-TOKEN PATH (T >= 1)
    # ------------------------------------------------------------------
    mixed_qkv_bct = mixed_qkv.transpose(1, 2)
    if cache is not None:
        mixed_qkv_bct = cache.update_conv_state(
            mixed_qkv_bct,
            module.layer_idx,
            state_idx=0,
            conv_kernel_size=module.conv_kernel_size,
        )

    if module.conv_kernel_size == 4:
        qkv_btc = fused_conv1d_silu_prefill(
            mixed_qkv_bct,
            conv_weight,
            seq_len=seq_len,
            bias=conv_bias,
            apply_silu=apply_silu,
        )
    else:
        padding = module.conv_kernel_size - 1
        out_c = F.conv1d(
            mixed_qkv_bct.to(conv_weight.dtype),
            weight=conv_weight.unsqueeze(1),
            bias=conv_bias,
            padding=padding,
            groups=conv_dim,
        )[:, :, : mixed_qkv_bct.shape[-1]]
        if apply_silu:
            out_c = F.silu(out_c)
        qkv_btc = out_c[:, :, -seq_len:].transpose(1, 2).to(hidden_states.dtype).contiguous()

    num_intermediate = (
        min(cache.get_recurrent_states_to_keep(module.layer_idx), seq_len)
        if cache is not None
        else 0
    )

    if num_intermediate == 0:
        if seq_len == 1 and recurrent_state is not None:
            if recurrent_state.dtype != torch.float32:
                recurrent_state = recurrent_state.to(torch.float32)
            state_in = recurrent_state.clone()
            core_out = fused_gdn_decode(
                qkv_btc.squeeze(1),
                a.squeeze(1),
                b.squeeze(1),
                module.A_log,
                module.dt_bias,
                state_in,
                num_k_heads=num_k_heads,
                num_v_heads=num_v_heads,
                head_k_dim=head_k_dim,
                head_v_dim=head_v_dim,
            ).unsqueeze(1)
            last_state = state_in if cache is not None else None
        else:
            core_out, last_state = fused_gdn_chunk_prefill(
                qkv_btc,
                a,
                b,
                module.A_log,
                module.dt_bias,
                initial_state=recurrent_state,
                output_final_state=cache is not None,
                num_k_heads=num_k_heads,
                num_v_heads=num_v_heads,
                head_k_dim=head_k_dim,
                head_v_dim=head_v_dim,
                chunk_size=64,
            )
    else:
        eff_len = seq_len - num_intermediate
        all_outs = []
        inter_states = []
        state_cur = recurrent_state
        if eff_len > 0:
            c_out, state_cur = fused_gdn_chunk_prefill(
                qkv_btc[:, :eff_len],
                a[:, :eff_len],
                b[:, :eff_len],
                module.A_log,
                module.dt_bias,
                initial_state=state_cur,
                output_final_state=True,
                num_k_heads=num_k_heads,
                num_v_heads=num_v_heads,
                head_k_dim=head_k_dim,
                head_v_dim=head_v_dim,
                chunk_size=64,
            )
            all_outs.append(c_out)
            inter_states.append(state_cur.clone())
        if state_cur is None:
            state_cur = torch.zeros(
                (batch_size, num_v_heads, head_k_dim, head_v_dim),
                dtype=torch.float32,
                device=hidden_states.device,
            )
        else:
            state_cur = state_cur.to(torch.float32).clone()
        for i in range(eff_len, seq_len):
            s_out = fused_gdn_decode(
                qkv_btc[:, i],
                a[:, i],
                b[:, i],
                module.A_log,
                module.dt_bias,
                state_cur,
                num_k_heads=num_k_heads,
                num_v_heads=num_v_heads,
                head_k_dim=head_k_dim,
                head_v_dim=head_v_dim,
            ).unsqueeze(1)
            all_outs.append(s_out)
            inter_states.append(state_cur.clone())
        core_out = torch.cat(all_outs, dim=1)
        last_state = inter_states

    if cache is not None:
        cache.update_recurrent_state(last_state, module.layer_idx)

    normed = fused_rmsnorm_gated(
        core_out.reshape(-1, head_v_dim),
        z.reshape(-1, head_v_dim),
        module.norm.weight,
        eps=module.norm.variance_epsilon,
    )
    return module.out_proj(normed.reshape(batch_size, seq_len, value_dim))


__all__ = [
    "clear_fused_weight_cache",
    "fused_conv1d_silu_decode",
    "fused_conv1d_silu_prefill",
    "fused_gdn_chunk_prefill",
    "fused_gdn_decode",
    "fused_gdn_decode_rmsnorm",
    "fused_rmsnorm_gated",
    "fused_rmsnorm_zero_centered",
    "gdn_forward",
]
