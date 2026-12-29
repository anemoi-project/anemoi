"""Build an immutable DraftAttn-owned SM90a WGMMA/TMA experiment."""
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

ROOT = Path(__file__).resolve().parents[1]
KITTENS_COMMIT = "6c27e28c8115d1839d9eeeb530913c184a75fc87"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kittens-root", type=Path, required=True)
    parser.add_argument("--build-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--keep-intermediates",action="store_true",help="retain PTX for compiler-lifetime diagnostics")
    args = parser.parse_args()
    tk = args.kittens_root.resolve(strict=True)
    revision = subprocess.check_output(["git", "-C", str(tk), "rev-parse", "HEAD"], text=True).strip()
    if revision != KITTENS_COMMIT:
        raise RuntimeError("unreviewed ThunderKittens version")
    subprocess.run(["git", "-C", str(tk), "diff", "--quiet", "HEAD", "--", "include"], check=True)
    if os.environ.get("TORCH_CUDA_ARCH_LIST") != "9.0a":
        raise RuntimeError("explicit TORCH_CUDA_ARCH_LIST=9.0a required")
    if args.output.exists():
        raise FileExistsError(args.output)
    source = ROOT / "csrc/attention/cuda/sm90/hopper_native_bf16.cu"
    source_hash = digest(source)
    args.build_directory.mkdir(parents=True, exist_ok=False)
    snapshot = args.build_directory / source.name
    shutil.copy2(source, snapshot)
    flags = ["-O3", "-std=c++20", "--use_fast_math", "--expt-extended-lambda",
             "--expt-relaxed-constexpr", "-DKITTENS_HOPPER", "-lineinfo", "-Xptxas=-v",
             "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
             "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__"]
    if args.keep_intermediates:
        intermediates=args.build_directory.resolve()/"intermediates"
        intermediates.mkdir()
        flags += ["--keep","--keep-dir",str(intermediates)]
    library = load(name="draftattn_hopper_native_" + source_hash[:12],
                   sources=[str(snapshot)], extra_include_paths=[str(tk / "include")],
                   extra_cflags=["-O3", "-std=c++20"], extra_cuda_cflags=flags,
                   extra_ldflags=["-lcuda"], build_directory=str(args.build_directory.resolve()),
                   is_python_module=False, verbose=True)
    receipt = {"kernel_source": str(source), "kernel_source_sha256": source_hash,
               "snapshot_source": str(snapshot.resolve()), "library": library,
               "library_sha256": digest(library), "architecture": "sm_90a",
               "kittens_root": str(tk), "kittens_commit": revision,
               "torch": torch.__version__, "torch_file": torch.__file__, "torch_cuda": torch.version.cuda,
               "cuda_home": os.environ.get("CUDA_HOME"), "cuda_flags": flags,
               "anemoi_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
               "builder_sha256": digest(__file__),
               "scope": "DraftAttn implicit-Prefix BF16 WGMMA/TMA forward; no external attention call or fallback"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
