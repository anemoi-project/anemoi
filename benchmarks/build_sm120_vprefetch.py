"""Build only the isolated FP16 SM120 experiment; never overwrite installed ops."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import torch
from torch.utils.cpp_extension import load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("TORCH_CUDA_ARCH_LIST") != "12.0a":
        raise RuntimeError("explicit TORCH_CUDA_ARCH_LIST=12.0a required")
    root = Path(__file__).resolve().parents[1]
    cuda = root / "csrc/attention/cuda"
    sources = [root / "benchmarks" / name for name in
               ("sm120_vprefetch_kernel.cu", "sm120_vprefetch_binding.cpp")]
    args.build_directory.mkdir(parents=True, exist_ok=True)
    staged = args.build_directory.resolve() / "source"
    if staged.exists():
        raise FileExistsError("choose a fresh build directory; source snapshots are immutable")
    shutil.copytree(cuda, staged / "csrc/attention/cuda")
    experiment_patch = root / "benchmarks/experiments/sm120_vprefetch.patch"
    subprocess.run(["patch", "-s", "-p1", "--directory", str(staged), "--input", str(experiment_patch)], check=True)
    cuda = staged / "csrc/attention/cuda"
    library = load(
        name="anemoi_sm120_vprefetch_experiment", sources=[str(path) for path in sources],
        extra_include_paths=[str(cuda / "sm120"), str(cuda), str(cuda / "common")],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=["-O3", "-std=c++17", "--use_fast_math", "-lineinfo", "-Xptxas=-v",
                          "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
                          "-Xcompiler", "-include,cassert"],
        build_directory=str(args.build_directory.resolve()), is_python_module=False, verbose=True,
    )
    headers = [path for path in (cuda / "sm120").rglob("*") if path.suffix in (".cuh", ".inl")]
    receipt = {
        "scope": "isolated V-prefetch hypothesis; no promotion or speedup implied by compilation",
        "library": library, "library_sha256": hashlib.sha256(Path(library).read_bytes()).hexdigest(),
        "torch_version": torch.__version__, "torch_file": torch.__file__,
        "cuda_home": os.environ.get("CUDA_HOME"), "architecture": "sm_120a",
        "git_commit": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        "patch_sha256": hashlib.sha256(experiment_patch.read_bytes()).hexdigest(),
        "source_snapshot": str(staged),
        "source_hashes": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        "patched_header_hashes": {str(path.relative_to(staged)): hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in headers},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({key: value for key, value in receipt.items() if key != "source_hashes"}, indent=2))


if __name__ == "__main__":
    main()
