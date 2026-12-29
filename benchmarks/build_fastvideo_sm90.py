from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import torch
from torch.utils.cpp_extension import load


FASTVIDEO_COMMIT = "59bc24d5e2b18149eb507d0e030b5468937a7a3f"
KITTENS_COMMIT = "6c27e28c8115d1839d9eeeb530913c184a75fc87"


def revision(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fastvideo-root", type=Path, required=True)
    parser.add_argument("--build-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.fastvideo_root.resolve(strict=True)
    kittens = root / "fastvideo-kernel/include/tk"
    if revision(root) != FASTVIDEO_COMMIT or revision(kittens) != KITTENS_COMMIT:
        raise RuntimeError("FastVideo and ThunderKittens must match the audited commits")
    if os.environ.get("TORCH_CUDA_ARCH_LIST") != "9.0a":
        raise RuntimeError("explicit TORCH_CUDA_ARCH_LIST=9.0a is required; no generic SM90 stub")
    source = root / "fastvideo-kernel/csrc/attention/block_sparse_h100.cu"
    source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_sha256 != "ddc254edccd0e4f9c4b94a14cc2627407aab80e5764dad9df57b4060ceba5c9e":
        raise RuntimeError("Hopper CUDA source differs from the pinned audited file")
    subprocess.run(["git", "-C", str(kittens), "diff", "--quiet", "HEAD", "--", "include", "prototype"], check=True)
    binding = Path(__file__).with_name("fastvideo_sm90_binding.cpp")
    args.build_directory.mkdir(parents=True, exist_ok=True)
    library = load(
        name="anemoi_fastvideo_sm90_59bc24d",
        sources=[str(source), str(binding)],
        extra_include_paths=[str(kittens / "include"), str(kittens / "prototype")],
        extra_cflags=["-O3", "-std=c++20"],
        extra_cuda_cflags=[
            "-O3", "-std=c++20", "--use_fast_math", "--expt-extended-lambda",
            "--expt-relaxed-constexpr", "-DTORCH_COMPILE", "-DKITTENS_HOPPER",
            "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__",
        ],
        extra_ldflags=["-lcuda"],
        build_directory=str(args.build_directory.resolve()),
        is_python_module=False,
        verbose=True,
    )
    receipt = {
        "fastvideo_commit": revision(root), "kittens_commit": revision(kittens),
        "torch_version": torch.__version__, "torch_file": torch.__file__,
        "cuda_home": os.environ.get("CUDA_HOME"), "architecture": "sm_90a",
        "source": str(source), "source_sha256": source_sha256,
        "binding_sha256": hashlib.sha256(binding.read_bytes()).hexdigest(),
        "library": library, "library_sha256": hashlib.sha256(Path(library).read_bytes()).hexdigest(),
        "scope": "isolated direct native operator, unmodified upstream Hopper CUDA source; no Python auto-dispatch/fallback",
        "dependency_note": "source-built against existing isolated Torch2.9.1, not the package wheel's Torch2.12.0 requirement",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
