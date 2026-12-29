from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=107)
    parser.add_argument("--heads", type=int, default=56)
    parser.add_argument("--prefix", type=int, default=1415)
    parser.add_argument("--group", choices=("E0c", "E1", "E2", "E3", "E4_prep"), required=True)
    args = parser.parse_args()
    backend, preparation = {
        "E0c": ("legacy", "legacy"), "E1": ("legacy", "native"),
        "E2": ("cudnn", "legacy"), "E3": ("cudnn", "native"),
        "E4_prep": ("legacy", "legacy"),
    }[args.group]
    os.environ.update(ANEMOI_SPARSE_BACKEND=backend, ANEMOI_FP16_PREPARATION=preparation)
    os.environ["ANEMOI_SM120_FP16_PREPARATION"] = "fused_max" if args.group == "E4_prep" else "legacy"
    from anemoi.layers.attention.mpa.executor import execute_ragged_attention

    torch.manual_seed(43)
    tokens = args.frames * 24 * 42 + args.prefix
    inputs = [torch.randn(1, tokens, args.heads, 128, device="cuda", dtype=torch.float16)
              for _ in range(3)]

    def execute():
        return execute_ragged_attention(
            *inputs, prefix_tokens=args.prefix, video_shape=(args.frames, 24, 42), layer=0,
            query_block_size=64, sparsity_ratio=0.95,
            nvfp4_ratio=0.0, int8_ratio=0.0, fp16_ratio=1.0,
            prefix_kv_precision="fp16", prefix_query_precision="fp16", maxpool_weight=0.2,
        )

    for _ in range(2):
        output = execute()
        del output
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    ) as profile:
        output = execute()
        torch.cuda.synchronize()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    trace_path = args.output.with_suffix(".trace.json")
    profile.export_chrome_trace(str(trace_path))
    with trace_path.open("rb") as source, gzip.open(str(trace_path) + ".gz", "wb") as target:
        shutil.copyfileobj(source, target)
    trace_path.unlink()
    kernels = {}
    memory_activities = {}
    for event in profile.events():
        if event.device_type != torch.autograd.DeviceType.CUDA:
            continue
        activities = memory_activities if event.name.lower().startswith(("memcpy", "memset")) else kernels
        entry = activities.setdefault(event.name, {"calls": 0, "total_cuda_us": 0.0})
        entry["calls"] += 1
        entry["total_cuda_us"] += event.device_time_total
    ordered_kernels = sorted(kernels.items(), key=lambda item: item[1]["total_cuda_us"], reverse=True)
    receipt = {
        "scope": "single complete synthetic attention call after two warmups; profiler overhead included",
        "group": args.group, "gpu": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "source_commit": subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "shape": {"frames": args.frames, "heads": args.heads, "prefix": args.prefix,
                  "dtype": "FP16", "synthetic_input_std": 1.0},
        "cuda_kernel_count": sum(entry["calls"] for entry in kernels.values()),
        "cuda_memory_activity_count": sum(entry["calls"] for entry in memory_activities.values()),
        "sum_cuda_kernel_us": sum(entry["total_cuda_us"] for entry in kernels.values()),
        "sum_cuda_memory_us": sum(entry["total_cuda_us"] for entry in memory_activities.values()),
        "memory_activities": [{"name": name, **entry} for name, entry in memory_activities.items()],
        "kernels": [{"name": name, **entry} for name, entry in ordered_kernels],
    }
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({key: value for key, value in receipt.items() if key != "kernels"}, indent=2))
    for name, entry in ordered_kernels[:12]:
        print(f"{entry['total_cuda_us'] / 1000:.3f} ms {entry['calls']:3d} calls {name[:200]}")


if __name__ == "__main__":
    main()
