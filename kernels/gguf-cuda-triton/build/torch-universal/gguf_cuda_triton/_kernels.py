"""Fused Triton CUDA kernels for GGUF quantized inference in Hugging Face `transformers`.

Implements the exact `GgufKernel` contract (`mul_mat_vec`, `dequantize`, `get_rows`,
`mul_mat_id`, `GEMV_TYPES`) for NVIDIA CUDA GPUs using universal Triton kernels:
  - Q4_0 (ggml_type = 2):  32 elems / 18 bytes
  - Q8_0 (ggml_type = 8):  32 elems / 34 bytes
  - Q4_K (ggml_type = 12): 256 elems / 144 bytes
  - Q5_K (ggml_type = 13): 256 elems / 176 bytes
  - Q6_K (ggml_type = 14): 256 elems / 210 bytes

v2 Architecture:
  128-thread (4-warp) cache-line-coalesced GEMV kernels:
    - Each CTA owns 1 output row and issues a single contiguous 128-byte load per super-block
      (100% L2/DRAM cache-line utilization), accumulating per-thread in FP32 registers and
      performing ONLY ONE reduction at the end of the K loop.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

GGML_Q4_0 = 2
GGML_Q8_0 = 8
GGML_Q4_K = 12
GGML_Q5_K = 13
GGML_Q6_K = 14

GEMV_TYPES: frozenset[int] = frozenset({
    GGML_Q4_0,
    GGML_Q8_0,
    GGML_Q4_K,
    GGML_Q5_K,
    GGML_Q6_K,
})

_BLOCK_SPECS = {
    GGML_Q4_0: (32, 18),
    GGML_Q8_0: (32, 34),
    GGML_Q4_K: (256, 144),
    GGML_Q5_K: (256, 176),
    GGML_Q6_K: (256, 210),
}


@triton.jit
def _load_f16_from_u8(ptr):
    """Safely load a little-endian FP16 scalar from an arbitrary uint8 byte offset."""
    lo = tl.load(ptr).to(tl.uint16)
    hi = tl.load(ptr + 1).to(tl.uint16)
    return (lo | (hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _load_f16_from_u8_vec(ptr, mask):
    """Safely load little-endian FP16 vector from arbitrary uint8 byte offsets."""
    lo = tl.load(ptr, mask=mask, other=0).to(tl.uint16)
    hi = tl.load(ptr + 1, mask=mask, other=0).to(tl.uint16)
    return (lo | (hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)


# ==============================================================================
# 1. Q4_K (type 12): 256 elements / 144 bytes (36 int32s, 16-byte aligned!)
#    v3 Architecture: 1-warp (32-thread) int32-coalesced GEMV!
#      - 4 uniform scalar int32 loads decode d, dmin, and all 12 scale bytes in registers
#      - 1 single 32-thread int32 load fetches all 128 bytes of qs in 1 cache-line transaction
#      - Pure intra-warp shuffle reduction (zero shared memory, max occupancy!)
# ==============================================================================


@triton.jit
def _q4k_gemv_kernel(
    W_u32_ptr,   # [N, NUM_BLOCKS * 36] int32 view of uint8 blocks
    X_ptr,       # [M, K] fp16/bf16/fp32
    Y_ptr,       # [M, N] fp32
    stride_w_n,  # in int32 elements (NUM_BLOCKS * 36)
    stride_x_m,
    stride_y_m,
    NUM_BLOCKS,  # K // 256
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_32 = tl.arange(0, 32)
    chunk = offs_32 >> 3               # 0, 1, 2, 3 (8 threads per 32-byte chunk)
    byte_off = (offs_32 & 7) * 4       # 0, 4, 8, 12, 16, 20, 24, 28
    is_hi_chunk = chunk >= 2
    shift16 = (chunk & 1) * 16         # 0 for chunk 0/2, 16 for chunk 1/3

    x_lo_base = chunk * 64 + byte_off
    x_hi_base = x_lo_base + 32

    w_row = W_u32_ptr + pid_n.to(tl.int64) * stride_w_n
    x_row = X_ptr + pid_m.to(tl.int64) * stride_x_m
    acc = tl.zeros([32], dtype=tl.float32)

    for blk in range(0, NUM_BLOCKS):
        b_u32 = w_row + blk * 36
        # 4 uniform scalar loads (16 bytes total: d, dmin, scales[0..11])
        h0 = tl.load(b_u32 + 0, eviction_policy="evict_first")
        h1 = tl.load(b_u32 + 1, eviction_policy="evict_first")
        h2 = tl.load(b_u32 + 2, eviction_policy="evict_first")
        h3 = tl.load(b_u32 + 3, eviction_policy="evict_first")

        d = (h0 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        dmin = ((h0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)

        # Decode chunk's 2 scales and 2 mins purely in registers (zero per-lane memory loads!)
        s_lo = (h1 >> shift16) & 0xFF
        s_hi = (h1 >> (shift16 + 8)) & 0xFF
        m_lo = (h2 >> shift16) & 0xFF
        m_hi = (h2 >> (shift16 + 8)) & 0xFF
        u_lo = (h3 >> shift16) & 0xFF
        u_hi = (h3 >> (shift16 + 8)) & 0xFF

        sc_lo = tl.where(is_hi_chunk, (u_lo & 15) | ((s_lo >> 6) << 4), s_lo & 63).to(tl.float32)
        mn_lo = tl.where(is_hi_chunk, (u_lo >> 4) | ((m_lo >> 6) << 4), m_lo & 63).to(tl.float32)
        sc_hi = tl.where(is_hi_chunk, (u_hi & 15) | ((s_hi >> 6) << 4), s_hi & 63).to(tl.float32)
        mn_hi = tl.where(is_hi_chunk, (u_hi >> 4) | ((m_hi >> 6) << 4), m_hi & 63).to(tl.float32)

        d_sc_lo = d * sc_lo
        dm_mn_lo = dmin * mn_lo
        d_sc_hi = d * sc_hi
        dm_mn_hi = dmin * mn_hi

        # Single 1-warp coalesced 128-byte load (32 threads x 4 bytes = 256 4-bit weights!)
        word = tl.load(b_u32 + 4 + offs_32, eviction_policy="evict_first")
        xb = x_row + blk * 256

        # Unpack all 4 bytes (8 weights) per thread with pure register shifts
        for j in tl.static_range(4):
            byte_j = (word >> (j * 8)) & 0xFF
            q_lo = (byte_j & 15).to(tl.float32)
            q_hi = (byte_j >> 4).to(tl.float32)
            xl = tl.load(xb + x_lo_base + j).to(tl.float32)
            xh = tl.load(xb + x_hi_base + j).to(tl.float32)
            acc += (d_sc_lo * q_lo - dm_mn_lo) * xl + (d_sc_hi * q_hi - dm_mn_hi) * xh

    tl.store(Y_ptr + pid_m.to(tl.int64) * stride_y_m + pid_n, tl.sum(acc, axis=0))


@triton.jit
def _q4k_dequant_kernel(
    W_ptr,
    Idx_ptr,
    Out_ptr,
    stride_w_r,
    stride_o_r,
    NUM_BLOCKS,
    HAS_INDICES: tl.constexpr,
):
    out_row = tl.program_id(0)
    blk = tl.program_id(1)
    src_row = tl.load(Idx_ptr + out_row).to(tl.int64) if HAS_INDICES else out_row.to(tl.int64)

    offs_128 = tl.arange(0, 128)
    chunk = offs_128 // 32
    lane = offs_128 & 31
    is_hi_chunk = chunk >= 2
    idx_base = (chunk & 1) * 2

    b_ptr = W_ptr + src_row * stride_w_r + blk * 144
    d = _load_f16_from_u8(b_ptr + 0)
    dmin = _load_f16_from_u8(b_ptr + 2)
    qs = tl.load(b_ptr + 16 + offs_128).to(tl.int32)

    s_lo = tl.load(b_ptr + 4 + idx_base).to(tl.int32)
    s_hi = tl.load(b_ptr + 5 + idx_base).to(tl.int32)
    m_lo = tl.load(b_ptr + 8 + idx_base).to(tl.int32)
    m_hi = tl.load(b_ptr + 9 + idx_base).to(tl.int32)
    u_lo = tl.load(b_ptr + 12 + idx_base).to(tl.int32)
    u_hi = tl.load(b_ptr + 13 + idx_base).to(tl.int32)

    sc_lo = tl.where(is_hi_chunk, (u_lo & 15) | ((s_lo >> 6) << 4), s_lo & 63).to(tl.float32)
    mn_lo = tl.where(is_hi_chunk, (u_lo >> 4) | ((m_lo >> 6) << 4), m_lo & 63).to(tl.float32)
    sc_hi = tl.where(is_hi_chunk, (u_hi & 15) | ((s_hi >> 6) << 4), s_hi & 63).to(tl.float32)
    mn_hi = tl.where(is_hi_chunk, (u_hi >> 4) | ((m_hi >> 6) << 4), m_hi & 63).to(tl.float32)

    o_base = Out_ptr + out_row.to(tl.int64) * stride_o_r + blk * 256
    o_lo = chunk * 64 + lane
    tl.store(o_base + o_lo, (d * sc_lo) * (qs & 15).to(tl.float32) - (dmin * mn_lo))
    tl.store(o_base + o_lo + 32, (d * sc_hi) * (qs >> 4).to(tl.float32) - (dmin * mn_hi))


# ==============================================================================
# 2. Q5_K (type 13): 256 elements / 176 bytes (44 int32s, 16-byte aligned!)
#    v3 Architecture: 1-warp (32-thread) int32-coalesced GEMV!
# ==============================================================================


@triton.jit
def _q5k_gemv_kernel(
    W_u32_ptr,   # [N, NUM_BLOCKS * 44] int32 view of uint8 blocks
    X_ptr,
    Y_ptr,
    stride_w_n,
    stride_x_m,
    stride_y_m,
    NUM_BLOCKS,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_32 = tl.arange(0, 32)
    chunk = offs_32 >> 3
    lane_w = offs_32 & 7
    byte_off = lane_w * 4
    is_hi_chunk = chunk >= 2
    shift16 = (chunk & 1) * 16
    bit_lo = chunk * 2
    bit_hi = bit_lo + 1

    x_lo_base = chunk * 64 + byte_off
    x_hi_base = x_lo_base + 32

    w_row = W_u32_ptr + pid_n.to(tl.int64) * stride_w_n
    x_row = X_ptr + pid_m.to(tl.int64) * stride_x_m
    acc = tl.zeros([32], dtype=tl.float32)

    for blk in range(0, NUM_BLOCKS):
        b_u32 = w_row + blk * 44
        h0 = tl.load(b_u32 + 0, eviction_policy="evict_first")
        h1 = tl.load(b_u32 + 1, eviction_policy="evict_first")
        h2 = tl.load(b_u32 + 2, eviction_policy="evict_first")
        h3 = tl.load(b_u32 + 3, eviction_policy="evict_first")

        d = (h0 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        dmin = ((h0 >> 16) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)

        s_lo = (h1 >> shift16) & 0xFF
        s_hi = (h1 >> (shift16 + 8)) & 0xFF
        m_lo = (h2 >> shift16) & 0xFF
        m_hi = (h2 >> (shift16 + 8)) & 0xFF
        u_lo = (h3 >> shift16) & 0xFF
        u_hi = (h3 >> (shift16 + 8)) & 0xFF

        sc_lo = tl.where(is_hi_chunk, (u_lo & 15) | ((s_lo >> 6) << 4), s_lo & 63).to(tl.float32)
        mn_lo = tl.where(is_hi_chunk, (u_lo >> 4) | ((m_lo >> 6) << 4), m_lo & 63).to(tl.float32)
        sc_hi = tl.where(is_hi_chunk, (u_hi & 15) | ((s_hi >> 6) << 4), s_hi & 63).to(tl.float32)
        mn_hi = tl.where(is_hi_chunk, (u_hi >> 4) | ((m_hi >> 6) << 4), m_hi & 63).to(tl.float32)

        d_sc_lo, dm_mn_lo = d * sc_lo, dmin * mn_lo
        d_sc_hi, dm_mn_hi = d * sc_hi, dmin * mn_hi

        qh_word = tl.load(b_u32 + 4 + lane_w, eviction_policy="evict_first")
        qs_word = tl.load(b_u32 + 12 + offs_32, eviction_policy="evict_first")
        xb = x_row + blk * 256

        for j in tl.static_range(4):
            qs_j = (qs_word >> (j * 8)) & 0xFF
            qh_j = (qh_word >> (j * 8)) & 0xFF
            q_lo = ((qs_j & 15) | (((qh_j >> bit_lo) & 1) << 4)).to(tl.float32)
            q_hi = ((qs_j >> 4) | (((qh_j >> bit_hi) & 1) << 4)).to(tl.float32)
            xl = tl.load(xb + x_lo_base + j).to(tl.float32)
            xh = tl.load(xb + x_hi_base + j).to(tl.float32)
            acc += (d_sc_lo * q_lo - dm_mn_lo) * xl + (d_sc_hi * q_hi - dm_mn_hi) * xh

    tl.store(Y_ptr + pid_m.to(tl.int64) * stride_y_m + pid_n, tl.sum(acc, axis=0))


@triton.jit
def _q5k_dequant_kernel(
    W_ptr,
    Idx_ptr,
    Out_ptr,
    stride_w_r,
    stride_o_r,
    NUM_BLOCKS,
    HAS_INDICES: tl.constexpr,
):
    out_row = tl.program_id(0)
    blk = tl.program_id(1)
    src_row = tl.load(Idx_ptr + out_row).to(tl.int64) if HAS_INDICES else out_row.to(tl.int64)

    offs_128 = tl.arange(0, 128)
    chunk = offs_128 // 32
    lane = offs_128 & 31
    is_hi_chunk = chunk >= 2
    idx_base = (chunk & 1) * 2
    bit_lo = chunk * 2
    bit_hi = bit_lo + 1

    b_ptr = W_ptr + src_row * stride_w_r + blk * 176
    d = _load_f16_from_u8(b_ptr + 0)
    dmin = _load_f16_from_u8(b_ptr + 2)
    qh = tl.load(b_ptr + 16 + lane).to(tl.int32)
    qs = tl.load(b_ptr + 48 + offs_128).to(tl.int32)

    s_lo = tl.load(b_ptr + 4 + idx_base).to(tl.int32)
    s_hi = tl.load(b_ptr + 5 + idx_base).to(tl.int32)
    m_lo = tl.load(b_ptr + 8 + idx_base).to(tl.int32)
    m_hi = tl.load(b_ptr + 9 + idx_base).to(tl.int32)
    u_lo = tl.load(b_ptr + 12 + idx_base).to(tl.int32)
    u_hi = tl.load(b_ptr + 13 + idx_base).to(tl.int32)

    sc_lo = tl.where(is_hi_chunk, (u_lo & 15) | ((s_lo >> 6) << 4), s_lo & 63).to(tl.float32)
    mn_lo = tl.where(is_hi_chunk, (u_lo >> 4) | ((m_lo >> 6) << 4), m_lo & 63).to(tl.float32)
    sc_hi = tl.where(is_hi_chunk, (u_hi & 15) | ((s_hi >> 6) << 4), s_hi & 63).to(tl.float32)
    mn_hi = tl.where(is_hi_chunk, (u_hi >> 4) | ((m_hi >> 6) << 4), m_hi & 63).to(tl.float32)

    q_lo = ((qs & 15) | (((qh >> bit_lo) & 1) << 4)).to(tl.float32)
    q_hi = ((qs >> 4) | (((qh >> bit_hi) & 1) << 4)).to(tl.float32)

    o_base = Out_ptr + out_row.to(tl.int64) * stride_o_r + blk * 256
    o_lo = chunk * 64 + lane
    tl.store(o_base + o_lo, (d * sc_lo) * q_lo - (dmin * mn_lo))
    tl.store(o_base + o_lo + 32, (d * sc_hi) * q_hi - (dmin * mn_hi))


# ==============================================================================
# 3. Q6_K (type 14): 256 elements / 210 bytes — 128-thread coalesced GEMV
# ==============================================================================


@triton.jit
def _q6k_gemv_kernel(
    W_ptr,
    X_ptr,
    Y_ptr,
    stride_w_n,
    stride_x_m,
    stride_y_m,
    NUM_BLOCKS,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_128 = tl.arange(0, 128)
    half = offs_128 >> 6              # 0 for [0..63], 1 for [64..127]
    pos_in_half = offs_128 & 63       # 0..63
    grp_in_half = pos_in_half >> 5    # 0 for [0..31], 1 for [32..63]
    lane = pos_in_half & 31           # 0..31
    sub = lane >> 4                   # 0 or 1

    # Low nibble of ql[half*64 + pos_in_half] -> elem [half*128 + pos_in_half] (groups 0, 1)
    # High nibble of ql[half*64 + pos_in_half] -> elem [half*128 + 64 + pos_in_half] (groups 2, 3)
    qh_off = 128 + half * 32 + lane
    qh_shift_lo = grp_in_half * 2          # 0 or 2
    qh_shift_hi = 4 + grp_in_half * 2      # 4 or 6
    sc_off_lo = 192 + half * 8 + grp_in_half * 2 + sub
    sc_off_hi = sc_off_lo + 4
    x_off_lo = half * 128 + pos_in_half
    x_off_hi = x_off_lo + 64

    w_row = W_ptr + pid_n.to(tl.int64) * stride_w_n
    x_row = X_ptr + pid_m.to(tl.int64) * stride_x_m
    acc = tl.zeros([128], dtype=tl.float32)

    for blk in range(0, NUM_BLOCKS):
        b_ptr = w_row + blk * 210
        d = _load_f16_from_u8(b_ptr + 208)

        # Single coalesced 128-byte load for ql!
        ql = tl.load(b_ptr + offs_128).to(tl.int32)
        qh = tl.load(b_ptr + qh_off).to(tl.int32)
        sc_lo = tl.load(b_ptr + sc_off_lo).to(tl.int8).to(tl.float32)
        sc_hi = tl.load(b_ptr + sc_off_hi).to(tl.int8).to(tl.float32)

        q_lo = (((ql & 15) | (((qh >> qh_shift_lo) & 3) << 4)) - 32).to(tl.float32)
        q_hi = (((ql >> 4) | (((qh >> qh_shift_hi) & 3) << 4)) - 32).to(tl.float32)

        x_base = x_row + blk * 256
        x_lo = tl.load(x_base + x_off_lo).to(tl.float32)
        x_hi = tl.load(x_base + x_off_hi).to(tl.float32)

        acc += d * (sc_lo * q_lo * x_lo + sc_hi * q_hi * x_hi)

    tl.store(Y_ptr + pid_m.to(tl.int64) * stride_y_m + pid_n, tl.sum(acc, axis=0))


@triton.jit
def _q6k_dequant_kernel(
    W_ptr,
    Idx_ptr,
    Out_ptr,
    stride_w_r,
    stride_o_r,
    NUM_BLOCKS,
    HAS_INDICES: tl.constexpr,
):
    out_row = tl.program_id(0)
    blk = tl.program_id(1)
    src_row = tl.load(Idx_ptr + out_row).to(tl.int64) if HAS_INDICES else out_row.to(tl.int64)

    offs_128 = tl.arange(0, 128)
    half = offs_128 >> 6
    pos_in_half = offs_128 & 63
    grp_in_half = pos_in_half >> 5
    lane = pos_in_half & 31
    sub = lane >> 4

    b_ptr = W_ptr + src_row * stride_w_r + blk * 210
    d = _load_f16_from_u8(b_ptr + 208)
    ql = tl.load(b_ptr + offs_128).to(tl.int32)
    qh = tl.load(b_ptr + 128 + half * 32 + lane).to(tl.int32)
    sc_lo = tl.load(b_ptr + 192 + half * 8 + grp_in_half * 2 + sub).to(tl.int8).to(tl.float32)
    sc_hi = tl.load(b_ptr + 192 + half * 8 + 4 + grp_in_half * 2 + sub).to(tl.int8).to(tl.float32)

    q_lo = (((ql & 15) | (((qh >> (grp_in_half * 2)) & 3) << 4)) - 32).to(tl.float32)
    q_hi = (((ql >> 4) | (((qh >> (4 + grp_in_half * 2)) & 3) << 4)) - 32).to(tl.float32)

    o_base = Out_ptr + out_row.to(tl.int64) * stride_o_r + blk * 256
    o_lo = half * 128 + pos_in_half
    tl.store(o_base + o_lo, (d * sc_lo) * q_lo)
    tl.store(o_base + o_lo + 64, (d * sc_hi) * q_hi)


# ==============================================================================
# 4. Q8_0 (type 8): 32 elements / 34 bytes — 128-thread (4 blocks/iter) GEMV
# ==============================================================================


@triton.jit
def _q80_gemv_kernel(
    W_ptr,
    X_ptr,
    Y_ptr,
    stride_w_n,
    stride_x_m,
    stride_y_m,
    NUM_BLOCKS,  # K // 32
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_128 = tl.arange(0, 128)
    sub_blk = offs_128 >> 5       # 0, 1, 2, 3
    lane = offs_128 & 31          # 0..31

    w_row = W_ptr + pid_n.to(tl.int64) * stride_w_n
    x_row = X_ptr + pid_m.to(tl.int64) * stride_x_m
    acc = tl.zeros([128], dtype=tl.float32)

    for blk0 in range(0, NUM_BLOCKS, 4):
        blk = blk0 + sub_blk
        mask = blk < NUM_BLOCKS
        b_ptr = w_row + blk * 34
        d = _load_f16_from_u8_vec(b_ptr, mask)
        qs = tl.load(b_ptr + 2 + lane, mask=mask, other=0).to(tl.int8).to(tl.float32)
        x_v = tl.load(x_row + blk * 32 + lane, mask=mask, other=0.0).to(tl.float32)
        acc += d * qs * x_v

    tl.store(Y_ptr + pid_m.to(tl.int64) * stride_y_m + pid_n, tl.sum(acc, axis=0))


@triton.jit
def _q80_dequant_kernel(
    W_ptr,
    Idx_ptr,
    Out_ptr,
    stride_w_r,
    stride_o_r,
    NUM_BLOCKS,
    HAS_INDICES: tl.constexpr,
):
    out_row = tl.program_id(0)
    blk_grp = tl.program_id(1)  # 4 blocks = 128 elems per CTA
    src_row = tl.load(Idx_ptr + out_row).to(tl.int64) if HAS_INDICES else out_row.to(tl.int64)

    offs_128 = tl.arange(0, 128)
    blk = blk_grp * 4 + (offs_128 >> 5)
    lane = offs_128 & 31
    mask = blk < NUM_BLOCKS
    b_ptr = W_ptr + src_row * stride_w_r + blk * 34
    d = _load_f16_from_u8_vec(b_ptr, mask)
    qs = tl.load(b_ptr + 2 + lane, mask=mask, other=0).to(tl.int8).to(tl.float32)
    tl.store(Out_ptr + out_row.to(tl.int64) * stride_o_r + blk * 32 + lane, d * qs, mask=mask)


# ==============================================================================
# 5. Q4_0 (type 2): 32 elements / 18 bytes — 128-thread (8 blocks/iter) GEMV
# ==============================================================================


@triton.jit
def _q40_gemv_kernel(
    W_ptr,
    X_ptr,
    Y_ptr,
    stride_w_n,
    stride_x_m,
    stride_y_m,
    NUM_BLOCKS,  # K // 32
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    offs_128 = tl.arange(0, 128)
    sub_blk = offs_128 >> 4       # 0..7 (8 blocks of 16 bytes = 256 elems per iter!)
    lane = offs_128 & 15          # 0..15

    w_row = W_ptr + pid_n.to(tl.int64) * stride_w_n
    x_row = X_ptr + pid_m.to(tl.int64) * stride_x_m
    acc = tl.zeros([128], dtype=tl.float32)

    for blk0 in range(0, NUM_BLOCKS, 8):
        blk = blk0 + sub_blk
        mask = blk < NUM_BLOCKS
        b_ptr = w_row + blk * 18
        d = _load_f16_from_u8_vec(b_ptr, mask)
        qs = tl.load(b_ptr + 2 + lane, mask=mask, other=0).to(tl.int32)
        q_lo = ((qs & 15) - 8).to(tl.float32)
        q_hi = ((qs >> 4) - 8).to(tl.float32)
        x_lo = tl.load(x_row + blk * 32 + lane, mask=mask, other=0.0).to(tl.float32)
        x_hi = tl.load(x_row + blk * 32 + 16 + lane, mask=mask, other=0.0).to(tl.float32)
        acc += d * (q_lo * x_lo + q_hi * x_hi)

    tl.store(Y_ptr + pid_m.to(tl.int64) * stride_y_m + pid_n, tl.sum(acc, axis=0))


@triton.jit
def _q40_dequant_kernel(
    W_ptr,
    Idx_ptr,
    Out_ptr,
    stride_w_r,
    stride_o_r,
    NUM_BLOCKS,
    HAS_INDICES: tl.constexpr,
):
    out_row = tl.program_id(0)
    blk_grp = tl.program_id(1)  # 8 blocks = 256 elems per CTA
    src_row = tl.load(Idx_ptr + out_row).to(tl.int64) if HAS_INDICES else out_row.to(tl.int64)

    offs_128 = tl.arange(0, 128)
    blk = blk_grp * 8 + (offs_128 >> 4)
    lane = offs_128 & 15
    mask = blk < NUM_BLOCKS
    b_ptr = W_ptr + src_row * stride_w_r + blk * 18
    d = _load_f16_from_u8_vec(b_ptr, mask)
    qs = tl.load(b_ptr + 2 + lane, mask=mask, other=0).to(tl.int32)
    o_base = Out_ptr + out_row.to(tl.int64) * stride_o_r + blk * 32
    tl.store(o_base + lane, d * ((qs & 15) - 8).to(tl.float32), mask=mask)
    tl.store(o_base + 16 + lane, d * ((qs >> 4) - 8).to(tl.float32), mask=mask)


# ==============================================================================
# Public GgufKernel API matching `transformers.integrations.gguf.kernels.GgufKernel`
# ==============================================================================


def mul_mat_vec(
    weight: torch.Tensor,
    x: torch.Tensor,
    ggml_type: int,
    out_features: int,
) -> torch.Tensor:
    """Fused dequantize + GEMV: `(N, row_bytes) uint8 @ (M, K) -> (M, N) fp32`."""
    if ggml_type not in _BLOCK_SPECS:
        raise NotImplementedError(f"gguf_cuda_triton does not support ggml_type={ggml_type}")
    if not x.is_contiguous():
        x = x.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()

    M, K = x.shape
    N = out_features
    block_elems, _ = _BLOCK_SPECS[ggml_type]
    num_blocks = K // block_elems
    y = torch.empty((M, N), dtype=torch.float32, device=weight.device)
    grid = (N, M)

    if ggml_type == GGML_Q4_K:
        w_u32 = weight.view(torch.int32)
        _q4k_gemv_kernel[grid](
            w_u32, x, y, w_u32.stride(0), x.stride(0), y.stride(0),
            NUM_BLOCKS=num_blocks, num_warps=1,
        )
    elif ggml_type == GGML_Q5_K:
        w_u32 = weight.view(torch.int32)
        _q5k_gemv_kernel[grid](
            w_u32, x, y, w_u32.stride(0), x.stride(0), y.stride(0),
            NUM_BLOCKS=num_blocks, num_warps=1,
        )
    elif ggml_type == GGML_Q6_K:
        _q6k_gemv_kernel[grid](
            weight, x, y, weight.stride(0), x.stride(0), y.stride(0),
            NUM_BLOCKS=num_blocks, num_warps=4,
        )
    elif ggml_type == GGML_Q8_0:
        _q80_gemv_kernel[grid](
            weight, x, y, weight.stride(0), x.stride(0), y.stride(0),
            NUM_BLOCKS=num_blocks, num_warps=4,
        )
    elif ggml_type == GGML_Q4_0:
        _q40_gemv_kernel[grid](
            weight, x, y, weight.stride(0), x.stride(0), y.stride(0),
            NUM_BLOCKS=num_blocks, num_warps=4,
        )
    return y


def _dequant_impl(
    weight: torch.Tensor,
    ggml_type: int,
    rows: int,
    cols: int,
    dtype: torch.dtype,
    indices: torch.Tensor | None = None,
) -> torch.Tensor:
    if ggml_type not in _BLOCK_SPECS:
        from transformers.integrations.gguf.dequant import dequantize as ref_dequant

        w = weight.index_select(0, indices) if indices is not None else weight
        return ref_dequant(w, ggml_type, dtype).reshape(rows, cols)

    if not weight.is_contiguous():
        weight = weight.contiguous()
    if indices is not None and not indices.is_contiguous():
        indices = indices.contiguous()

    block_elems, _ = _BLOCK_SPECS[ggml_type]
    num_blocks = cols // block_elems
    out = torch.empty((rows, cols), dtype=dtype, device=weight.device)
    idx_ptr = indices if indices is not None else weight
    has_idx = indices is not None

    if ggml_type == GGML_Q4_K:
        _q4k_dequant_kernel[(rows, num_blocks)](
            weight, idx_ptr, out, weight.stride(0), out.stride(0),
            NUM_BLOCKS=num_blocks, HAS_INDICES=has_idx, num_warps=4,
        )
    elif ggml_type == GGML_Q5_K:
        _q5k_dequant_kernel[(rows, num_blocks)](
            weight, idx_ptr, out, weight.stride(0), out.stride(0),
            NUM_BLOCKS=num_blocks, HAS_INDICES=has_idx, num_warps=4,
        )
    elif ggml_type == GGML_Q6_K:
        _q6k_dequant_kernel[(rows, num_blocks)](
            weight, idx_ptr, out, weight.stride(0), out.stride(0),
            NUM_BLOCKS=num_blocks, HAS_INDICES=has_idx, num_warps=4,
        )
    elif ggml_type == GGML_Q8_0:
        _q80_dequant_kernel[(rows, triton.cdiv(num_blocks, 4))](
            weight, idx_ptr, out, weight.stride(0), out.stride(0),
            NUM_BLOCKS=num_blocks, HAS_INDICES=has_idx, num_warps=4,
        )
    elif ggml_type == GGML_Q4_0:
        _q40_dequant_kernel[(rows, triton.cdiv(num_blocks, 8))](
            weight, idx_ptr, out, weight.stride(0), out.stride(0),
            NUM_BLOCKS=num_blocks, HAS_INDICES=has_idx, num_warps=4,
        )
    return out


def dequantize(
    weight: torch.Tensor,
    ggml_type: int,
    rows: int,
    cols: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    return _dequant_impl(weight, ggml_type, rows, cols, dtype, indices=None)


def get_rows(
    weight: torch.Tensor,
    indices: torch.Tensor,
    ggml_type: int,
    cols: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    flat_idx = indices.reshape(-1)
    return _dequant_impl(weight, ggml_type, flat_idx.numel(), cols, dtype, indices=flat_idx)


def mul_mat_id(
    blocks: torch.Tensor,
    x: torch.Tensor,
    ids: torch.Tensor,
    ggml_type: int,
    out_features: int,
) -> torch.Tensor:
    """MoE indexed quantized matmul: `(E, N, row_bytes) @ (M, K) with ids (M, top_k) -> (M, top_k, N)`."""
    num_tokens, top_k = ids.shape
    out = torch.empty((num_tokens, top_k, out_features), dtype=torch.float32, device=x.device)
    flat_x = x.reshape(num_tokens, -1)
    unique_experts = ids.unique().tolist()
    for expert_id in unique_experts:
        tok_idx, slot_idx = torch.where(ids == expert_id)
        if tok_idx.numel() == 0:
            continue
        x_sel = flat_x.index_select(0, tok_idx)
        y_sel = mul_mat_vec(blocks[expert_id], x_sel, ggml_type, out_features)
        out[tok_idx, slot_idx] = y_sel
    return out


__all__ = [
    "GEMV_TYPES",
    "GGML_Q4_0",
    "GGML_Q4_K",
    "GGML_Q5_K",
    "GGML_Q6_K",
    "GGML_Q8_0",
    "dequantize",
    "get_rows",
    "mul_mat_id",
    "mul_mat_vec",
]
