"""Universal Triton CUDA `GgufKernel` package for Hugging Face `transformers`."""

from ._kernels import (
    GEMV_TYPES,
    GGML_Q4_0,
    GGML_Q4_K,
    GGML_Q5_K,
    GGML_Q6_K,
    GGML_Q8_0,
    dequantize,
    get_rows,
    mul_mat_id,
    mul_mat_vec,
)


def install_into_transformers() -> None:
    """Register this CUDA Triton kernel as `transformers`'s active `GgufKernel`."""
    import transformers.integrations.gguf.kernels as gguf_kernels

    gguf_kernels._gguf_kernel = gguf_kernels.GgufKernel(
        _ModuleAdapter()
    )


class _ModuleAdapter:
    mul_mat_vec = staticmethod(mul_mat_vec)
    dequantize = staticmethod(dequantize)
    get_rows = staticmethod(get_rows)
    mul_mat_id = staticmethod(mul_mat_id)
    GEMV_TYPES = GEMV_TYPES


__all__ = [
    "GEMV_TYPES",
    "GGML_Q4_0",
    "GGML_Q4_K",
    "GGML_Q5_K",
    "GGML_Q6_K",
    "GGML_Q8_0",
    "dequantize",
    "get_rows",
    "install_into_transformers",
    "mul_mat_id",
    "mul_mat_vec",
]
