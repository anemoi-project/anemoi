"""Paired replay of real, server-local frozen H3 Sparse operands (not generation)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sparse_benchmark_utils import (alternating, file_hash, inventory, kernel_profiles,
    legacy_explicit_call, one_call, provenance, sampled_reference, sm90_port_calls)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix", type=int, default=1415)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--profile-repeats", type=int, default=3)
    parser.add_argument("--nsys", action="store_true")
    parser.add_argument("--tune-sm90", action="store_true")
    parser.add_argument("--sm90-port", action="store_true")
    parser.add_argument("--heads", type=int, help="bounded rank-local first-head subset; default all captured heads")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    from anemoi.layers.attention.mpa.backends.native_sparse import ExplicitBlockMetadata, cudnn_sparse_attention
    torch.backends.cuda.matmul.allow_tf32 = False
    record = {"occupancy_before": inventory(), "snapshot": str(args.snapshot),
              "snapshot_sha256": file_hash(args.snapshot),
              "scope": "same-session alternating frozen real video-query backend calls; not Attention E2E or generation"}
    payload = torch.load(args.snapshot, map_location="cpu", weights_only=True, mmap=True)
    original_heads = payload["query"].size(1)
    if args.heads is not None and not 1 <= args.heads <= original_heads:
        parser.error("--heads must be within the captured head count")
    heads = args.heads or original_heads
    q, k, v, ids, counts = [payload[n][:, :heads].contiguous().cuda() for n in (
        "query", "key", "value", "indices", "counts")]
    valid = payload["valid_key_counts"].cuda()
    record["head_subset"] = {"captured_heads": original_heads, "selected_first_heads": heads,
                             "full_production_tp1": heads == original_heads}
    assert q.dtype == k.dtype == v.dtype == torch.float16
    metadata = ExplicitBlockMetadata(ids, counts)
    scale = payload["softmax_scale"]
    record.update(provenance(ROOT))
    record.update({"origin": payload["provenance"], "dtype": str(q.dtype), "query_shape": list(q.shape),
                   "key_shape": list(k.shape), "scale": scale, "script_sha256": file_hash(__file__)})
    row_counts = payload["counts"][0, :heads].float()
    record["routing"] = {"min_mean_max": [row_counts.min().item(), row_counts.mean().item(), row_counts.max().item()],
                         "p50_p90_p99": row_counts.flatten().quantile(torch.tensor([.5, .9, .99])).tolist(),
                         "per_head_mean": row_counts.mean(-1).tolist(), "per_head_max": row_counts.max(-1).values.tolist(),
                         "zero_video_rows": int((row_counts == (args.prefix + 63) // 64).sum()),
                         "all_kv_rows": int((row_counts == k.size(2) // 64).sum())}
    calls = {"E0c": legacy_explicit_call(q, k, v, metadata, valid, scale, (args.prefix + 63) // 64),
             "cudnn": lambda: cudnn_sparse_attention(q, k, v, metadata, valid,
                 softmax_scale=scale, allow_empty=payload["allow_empty"])}
    if args.tune_sm90:
        from sm90_cudnn_experiments import variants
        calls.update(variants(q, k, v, metadata, valid, scale, payload["allow_empty"]))
    if args.sm90_port:
        calls.update(sm90_port_calls(q, k, v, metadata, valid, scale, (args.prefix + 63) // 64))
    record["first_call_in_process"] = {}
    record["sampled_fp32_reference"] = {}
    # Preserve cold wall costs, including JIT; never count them as pure GPU mainloop.
    for name, call in calls.items():
        (out, lse), timing = one_call(call)
        record["first_call_in_process"][name] = timing
        record["sampled_fp32_reference"][name] = sampled_reference(q, k, v, metadata, valid, scale, out, lse)
        del out, lse
        print(json.dumps({"stage": "first_call_and_reference", "backend": name, **timing}), flush=True)
    for call in calls.values():
        for _ in range(2):
            result = call()
            del result
    record["warm_alternating"] = alternating(calls, args.repeats)
    record["kernel_only"] = kernel_profiles(calls, args.profile_repeats)
    if args.nsys:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for name, call in calls.items():
            torch.cuda.nvtx.range_push(name)
            result = call()
            torch.cuda.nvtx.range_pop()
            del result
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    record["occupancy_after"] = inventory()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"warm_alternating": record["warm_alternating"], "kernel_only_ms": {
        n: x["median_gpu_compute_ms"] for n, x in record["kernel_only"].items()}}, indent=2), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
