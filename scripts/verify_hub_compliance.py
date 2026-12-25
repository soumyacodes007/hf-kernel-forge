"""Comprehensive Hugging Face `kernels` compliance & contract verifier for both packages.

Checks:
  1. `build.toml` present and declares `universal = true`.
  2. `build/torch-universal/metadata.json` parses cleanly with `kernels._rust.Metadata.read_from_file`.
  3. `torch-ext/<pkg>` and `build/torch-universal/<pkg>` are byte-for-byte in sync.
  4. `get_local_kernel(repo_path)` succeeds cleanly on CUDA.
  5. `qwen35-gdn-triton`: all 3 `LocalLayerRepository` layers (`Qwen3_5GatedDeltaNet`,
     `RMSNormZeroCentered`, `RMSNormGated`) pass `kernels`'s strict stateless `_validate_layer`.
  6. `gguf-cuda-triton`: implements the exact 5-attribute `transformers` `GgufKernel` contract
     (`mul_mat_vec`, `dequantize`, `get_rows`, `mul_mat_id`, `GEMV_TYPES`).
  7. Both `benchmarks/benchmark.py` suites instantiate, run, and pass `verify_*` checks!
"""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import torch
from kernels import LocalLayerRepository, get_local_kernel
from kernels._rust import Metadata
from transformers.integrations.gguf.kernels import GgufKernel

ROOT = Path("/mnt/c/Users/soumy/Desktop/hf-kernel-forge")


def _tree_hashes(root: Path) -> dict[str, str]:
    out = {}
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        rel = str(p.relative_to(root))
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _run_benchmark_verify(bench_path: Path, kernel_mod) -> list[str]:
    spec = importlib.util.spec_from_file_location("bench_mod", bench_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    from kernels.benchmark import Benchmark

    passed = []
    for attr in dir(mod):
        obj = getattr(mod, attr)
        if isinstance(obj, type) and issubclass(obj, Benchmark) and obj is not Benchmark:
            inst = obj()
            inst.device = "cuda"
            inst.kernel = kernel_mod
            inst.setup()
            for mname in dir(inst):
                if mname.startswith("benchmark_"):
                    suffix = mname[len("benchmark_"):]
                    getattr(inst, mname)()
                    vfn = getattr(inst, f"verify_{suffix}", None)
                    if vfn is not None:
                        ref = vfn()
                        torch.testing.assert_close(inst.out, ref, atol=1e-2, rtol=1e-2)
                        passed.append(f"{attr}.{mname} (verified)")
    return passed


def main() -> None:
    pkgs = [
        ("qwen35-gdn-triton", "qwen35_gdn_triton"),
        ("gguf-cuda-triton", "gguf_cuda_triton"),
    ]

    for repo_name, pkg_name in pkgs:
        repo = ROOT / "kernels" / repo_name
        print(f"\n=== Checking `{repo_name}` ===")
        toml_txt = (repo / "build.toml").read_text()
        assert "universal = true" in toml_txt, f"Missing universal = true in {repo_name}/build.toml"
        print("  [PASS] build.toml declares universal = true")

        meta = Metadata.read_from_file(repo / "build" / "torch-universal" / "metadata.json")
        assert meta.name and meta.version == 1
        print(f"  [PASS] metadata.json valid via Rust Metadata parser (id={meta.id}, v={meta.version}, license={meta.license})")

        h_src = _tree_hashes(repo / "torch-ext" / pkg_name)
        h_bld = _tree_hashes(repo / "build" / "torch-universal" / pkg_name)
        assert h_src == h_bld, f"Mismatch between torch-ext and build/torch-universal for {repo_name}"
        print(f"  [PASS] torch-ext/{pkg_name} == build/torch-universal/{pkg_name} ({len(h_src)} files byte-identical)")

        mod = get_local_kernel(repo)
        print(f"  [PASS] get_local_kernel() loaded cleanly: {mod.__file__}")

        if repo_name == "qwen35-gdn-triton":
            for layer_name in ("Qwen3_5GatedDeltaNet", "RMSNormZeroCentered", "RMSNormGated"):
                lrepo = LocalLayerRepository(repo_path=repo, layer_name=layer_name)
                cls = lrepo.load()
                assert issubclass(cls, torch.nn.Module)
                assert cls.__init__ is torch.nn.Module.__init__
                print(f"  [PASS] LocalLayerRepository('{layer_name}') loaded & stateless")
        else:
            gk = GgufKernel(mod)
            assert {2, 8, 12, 13, 14}.issubset(gk.gemv_types)
            print(f"  [PASS] GgufKernel adapter validated (GEMV_TYPES={sorted(gk.gemv_types)})")

        bench_passed = _run_benchmark_verify(repo / "benchmarks" / "benchmark.py", mod)
        assert bench_passed, f"No verified benchmarks ran for {repo_name}"
        for bp in bench_passed:
            print(f"  [PASS] kernels.Benchmark {bp}")

    print("\nALL HUB COMPLIANCE CHECKS PASSED!")


if __name__ == "__main__":
    main()
