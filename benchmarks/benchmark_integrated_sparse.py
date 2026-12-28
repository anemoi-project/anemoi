from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import subprocess

import torch

from benchmark_fp16_preparation import measure


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--prefix", type=int, default=129)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--input-dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--input-std", type=float, default=1.0)
    parser.add_argument("--profile-iteration", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.input_std) or args.input_std <= 0:
        raise ValueError("input-std must be finite and positive")
    from anemoi.layers.attention.mpa.executor import execute_ragged_attention

    torch.manual_seed(43)
    dtype = torch.float16 if args.input_dtype == "fp16" else torch.bfloat16
    tokens = args.frames * 24 * 42 + args.prefix
    inputs = [torch.randn(1, tokens, args.heads, 128, device="cuda", dtype=dtype) * args.input_std
              for _ in range(3)]
    options = dict(
        prefix_tokens=args.prefix, video_shape=(args.frames, 24, 42), layer=0,
        query_block_size=64, sparsity_ratio=0.95,
        nvfp4_ratio=0.0, int8_ratio=0.0, fp16_ratio=1.0,
        prefix_kv_precision="fp16", prefix_query_precision="fp16", maxpool_weight=0.2,
    )
    capability = torch.cuda.get_device_capability()
    groups = {"E0c": ("legacy", "legacy"), "E2": ("cudnn", "legacy")}
    if capability == (9, 0):
        groups = {"E0c": ("legacy", "legacy"), "E1": ("legacy", "native"),
                  "E2": ("cudnn", "legacy"), "E3": ("cudnn", "native")}
    elif capability == (12, 0):
        groups["E4_prep"] = ("legacy", "legacy")

    def select(group, backend, preparation):
        os.environ.update(
            ANEMOI_SPARSE_BACKEND=backend, ANEMOI_FP16_PREPARATION=preparation,
            ANEMOI_SM120_FP16_PREPARATION="fused_max" if group == "E4_prep" else "legacy",
        )

    def execute():
        return execute_ragged_attention(*inputs, **options)

    reference = None
    comparisons = {}
    for group, (backend, preparation) in groups.items():
        select(group, backend, preparation)
        output = execute()
        if reference is None:
            reference = output
        else:
            difference = output.float() - reference.float()
            comparisons[group] = {
                "max_abs": difference.abs().max().item(),
                "relative_l2": (difference.norm() / reference.float().norm().clamp_min(1.0e-12)).item(),
                "bitwise_equal_to_e0c": torch.equal(output, reference),
            }
            del difference
        del output
    del reference
    torch.cuda.synchronize()
    timings = {}
    for group, (backend, preparation) in groups.items():
        select(group, backend, preparation)
        timings[group] = measure(execute, args.repeats)
    if args.profile_iteration:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for group, (backend, preparation) in groups.items():
            select(group, backend, preparation)
            torch.cuda.nvtx.range_push(group)
            output = execute()
            torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        del output
    binary_dir = ROOT / "anemoi/layers/attention/mpa"
    binaries = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in binary_dir.glob("*.so")}
    receipt = {
        "scope": "complete attention including original spatial pack/pooling/router, metadata, Prefix and assembly; no H3 model",
        "timing_quality": "exploratory; external GPU occupancy is recorded separately, not a formal speedup claim",
        "gpu": torch.cuda.get_device_name(), "capability": list(capability),
        "source_root": str(ROOT), "torch_version": torch.__version__, "binaries": binaries,
        "source_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "shape": {"frames": args.frames, "height": 24, "width": 42, "heads": args.heads,
                  "dimension": 128, "prefix": args.prefix, "input_dtype": args.input_dtype,
                  "video_mainloop_operands": "FP16", "synthetic_input_std": args.input_std},
        "comparisons": comparisons, "timing": timings,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"comparisons": comparisons,
                      "median_cuda_ms": {name: result["median_cuda_ms"] for name, result in timings.items()},
                      "peak_allocated_bytes": {name: result["peak_allocated_bytes"] for name, result in timings.items()}}, indent=2))


if __name__ == "__main__":
    main()
