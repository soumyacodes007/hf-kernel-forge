#!/usr/bin/env bash
set -euo pipefail

VENV="${VENV:-/home/soumy/.venvs/hf-kernel-forge}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TRITON_DEFAULT_FP_FUSION=1

echo "=== 1. Running qwen35-gdn-triton numerical parity tests (30 tests) ==="
"$VENV/bin/pytest" -v "$ROOT/kernels/qwen35-gdn-triton/tests/test_qwen35_gdn.py"

echo "=== 2. Running gguf-cuda-triton numerical parity tests (31 tests) ==="
"$VENV/bin/pytest" -v "$ROOT/kernels/gguf-cuda-triton/tests/test_gguf_cuda.py"

echo "=== 3. Running Hugging Face Hub compliance & kernels.Benchmark checks ==="
"$VENV/bin/python" -u "$ROOT/scripts/verify_hub_compliance.py"

echo "ALL 61 UNIT TESTS AND HUB COMPLIANCE CHECKS PASSED!"
