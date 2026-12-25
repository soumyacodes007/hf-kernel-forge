"""Unit and numerical-parity tests for `gguf_cuda_triton` against `transformers` reference."""

from __future__ import annotations

from pathlib import Path
import pytest
import torch
from kernels import get_local_kernel
from transformers.integrations.gguf.dequant import GGML_BLOCK, dequantize as ref_dequantize

REPO_PATH = Path(__file__).resolve().parent.parent


def _make_random_gguf_blocks(rows: int, cols: int, ggml_type: int, device: str = "cuda") -> torch.Tensor:
    block_elems, block_bytes = GGML_BLOCK[ggml_type]
    assert cols % block_elems == 0
    num_blocks = cols // block_elems
    raw = torch.randint(0, 256, (rows, num_blocks, block_bytes), dtype=torch.uint8, device=device)

    # Set valid, moderate FP16 scales so outputs don't contain NaN/Inf from random IEEE754 exponents
    scales = (torch.randn(rows, num_blocks, 1, dtype=torch.float16, device=device) * 0.05).view(torch.uint8)
    dmins = (torch.randn(rows, num_blocks, 1, dtype=torch.float16, device=device) * 0.02).view(torch.uint8)

    if ggml_type in (2, 8):  # Q4_0, Q8_0 -> d at [0:2]
        raw[:, :, 0:2] = scales
    elif ggml_type in (12, 13):  # Q4_K, Q5_K -> d at [0:2], dmin at [2:4]
        raw[:, :, 0:2] = scales
        raw[:, :, 2:4] = dmins
    elif ggml_type == 14:  # Q6_K -> d at [208:210]
        raw[:, :, 208:210] = scales

    return raw.reshape(rows, num_blocks * block_bytes).contiguous()


@pytest.fixture(scope="module")
def gguf_mod():
    assert torch.cuda.is_available(), "CUDA GPU required"
    return get_local_kernel(REPO_PATH)


@pytest.mark.parametrize("ggml_type", [2, 8, 12, 13, 14])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_dequantize_exact_parity(gguf_mod, ggml_type, dtype):
    torch.manual_seed(42 + ggml_type)
    rows, cols = 64, 512
    w = _make_random_gguf_blocks(rows, cols, ggml_type)

    ref = ref_dequantize(w, ggml_type, dtype).reshape(rows, cols)
    out = gguf_mod.dequantize(w, ggml_type, rows, cols, dtype)

    assert out.shape == (rows, cols)
    assert out.dtype == dtype
    atol = 1e-2 if dtype == torch.float16 else 1e-4
    torch.testing.assert_close(out, ref, atol=atol, rtol=1e-2)


@pytest.mark.parametrize("ggml_type", [2, 8, 12, 13, 14])
def test_get_rows_parity(gguf_mod, ggml_type):
    torch.manual_seed(100 + ggml_type)
    vocab, cols = 128, 512
    w = _make_random_gguf_blocks(vocab, cols, ggml_type)
    idx = torch.tensor([0, 7, 127, 42, 7, 19], dtype=torch.int64, device="cuda")

    ref = ref_dequantize(w.index_select(0, idx), ggml_type, torch.float16).reshape(idx.numel(), cols)
    out = gguf_mod.get_rows(w, idx, ggml_type, cols, torch.float16)

    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("ggml_type", [2, 8, 12, 13, 14])
@pytest.mark.parametrize("M", [1, 4, 8])
def test_mul_mat_vec_parity(gguf_mod, ggml_type, M):
    torch.manual_seed(200 + ggml_type + M)
    N, K = 131, 1024  # intentionally non-multiple-of-4 N to test edge masking
    w = _make_random_gguf_blocks(N, K, ggml_type)
    x = torch.randn(M, K, dtype=torch.float16, device="cuda")

    w_fp32 = ref_dequantize(w, ggml_type, torch.float32).reshape(N, K)
    ref = x.float() @ w_fp32.T
    out = gguf_mod.mul_mat_vec(w, x, ggml_type, N)

    assert out.shape == (M, N)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


def test_mul_mat_id_parity(gguf_mod):
    torch.manual_seed(303)
    E, N, K = 4, 64, 512
    ggml_type = 12  # Q4_K
    blocks = torch.stack([_make_random_gguf_blocks(N, K, ggml_type) for _ in range(E)], dim=0)
    x = torch.randn(3, K, dtype=torch.float16, device="cuda")
    ids = torch.tensor([[0, 2], [1, 3], [2, 0]], dtype=torch.int32, device="cuda")

    out = gguf_mod.mul_mat_id(blocks, x, ids, ggml_type, N)
    assert out.shape == (3, 2, N)

    for t in range(3):
        for s in range(2):
            e = ids[t, s].item()
            w_fp32 = ref_dequantize(blocks[e], ggml_type, torch.float32).reshape(N, K)
            ref_vec = x[t].float() @ w_fp32.T
            torch.testing.assert_close(out[t, s], ref_vec, atol=1e-2, rtol=1e-2)
