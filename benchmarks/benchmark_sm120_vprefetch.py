"""Validate and measure a separate V-prefetch op against the installed SM120 op."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from benchmark_fp16_preparation import measure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def restore_empty(output, counts):
    return torch.where(counts.repeat_interleave(64, dim=-1)[..., None] > 0, output, 0)


def small_references(baseline, candidate):
    records = []
    for prefix in (0, 1, 64, 65, 129, 1415):
        prefix_blocks = (prefix + 63) // 64
        blocks, heads, rows = prefix_blocks + 3, 2, 3
        q = torch.randn(1, heads, rows * 64, 128, device="cuda", dtype=torch.float16) * .15
        k = torch.randn(1, heads, blocks * 64, 128, device="cuda", dtype=torch.float16) * .15
        v = torch.randn_like(k)
        lengths = [64] * prefix_blocks + [63, 60, 64]
        if prefix_blocks:
            lengths[prefix_blocks - 1] = prefix - (prefix_blocks - 1) * 64
        for block, count in enumerate(lengths):
            v[:, :, block * 64:block * 64 + count] += block * 2
            k[:, :, block * 64 + count:(block + 1) * 64] = 1024
            v[:, :, block * 64 + count:(block + 1) * 64] = 1024
        ids = torch.full((1, heads, rows, blocks), -999999, device="cuda", dtype=torch.int32)
        counts = torch.empty((1, heads, rows), device="cuda", dtype=torch.int32)
        valid = torch.tensor([lengths], device="cuda", dtype=torch.int32)
        mask = torch.zeros(1, heads, rows * 64, blocks * 64, device="cuda", dtype=torch.bool)
        for head in range(heads):
            for row in range(rows):
                chosen = list(range(prefix_blocks)) + [prefix_blocks + (head + row + i) % 3
                                                       for i in range((head + row) % 3)]
                counts[0, head, row] = len(chosen)
                ids[0, head, row, :len(chosen)] = torch.tensor(chosen, device="cuda", dtype=torch.int32)
                for block in chosen:
                    mask[0, head, row * 64:(row + 1) * 64, block * 64:block * 64 + lengths[block]] = True
        scale = .071
        args = q, k, v, ids, counts, valid, scale
        logits = (q.float() @ k.float().transpose(-1, -2)) * scale
        expected = logits.masked_fill(~mask, -torch.inf).softmax(-1).nan_to_num() @ v.float()
        original = restore_empty(baseline(*args)[0], counts)
        actual = restore_empty(candidate(*args)[0], counts)
        record = {"prefix": prefix, "bitwise_equal": torch.equal(actual, original),
                  "fp32_reference_pass": torch.allclose(actual.float(), expected, atol=.08, rtol=.01),
                  "max_abs_fp32": (actual.float() - expected).abs().max().item(),
                  "padding": "finite1024; valid63/60/64", "unused_indices": -999999,
                  "empty_output": "restored to zero by the original assembly contract",
                  "lse": "neither legacy nor candidate exports LSE"}
        records.append(record)
        if not record["bitwise_equal"] or not record["fp32_reference_pass"]:
            raise AssertionError(record)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--prefix", type=int, default=129)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--profile-iteration", action="store_true")
    args = parser.parse_args()
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("SM120 only")
    manifest = json.loads(args.build_manifest.read_text())
    library = Path(manifest["library"])
    if hashlib.sha256(library.read_bytes()).hexdigest() != manifest["library_sha256"]:
        raise RuntimeError("experimental library hash changed")
    torch.ops.load_library(str(library))
    candidate = torch.ops.anemoi_sm120_vprefetch.forward
    from anemoi.layers.attention.mpa.backends import sm120_q64
    from anemoi.layers.attention.mpa.executor import execute_ragged_attention
    baseline = sm120_q64._load_ops()
    torch.manual_seed(43)
    torch.backends.cuda.matmul.allow_tf32 = False
    small = small_references(baseline, candidate)
    os.environ.update(ANEMOI_SPARSE_BACKEND="legacy", ANEMOI_FP16_PREPARATION="legacy",
                      ANEMOI_SM120_FP16_PREPARATION="fused_max")
    inputs = [torch.randn(1, args.prefix + args.frames * 1008, args.heads, 128,
                          device="cuda", dtype=torch.float16) for _ in range(3)]
    options = dict(prefix_tokens=args.prefix, video_shape=(args.frames, 24, 42), layer=0,
                   query_block_size=64, sparsity_ratio=.95, nvfp4_ratio=0., int8_ratio=0.,
                   fp16_ratio=1., prefix_kv_precision="fp16", prefix_query_precision="fp16", maxpool_weight=.2)
    captured = {}

    def freeze(*operands):
        captured["args"] = operands
        return baseline(*operands)

    with patch.object(sm120_q64, "_load_ops", return_value=freeze):
        original = execute_ragged_attention(*inputs, **options)
    with patch.object(sm120_q64, "_load_ops", return_value=candidate):
        actual = execute_ragged_attention(*inputs, **options)
    bitwise = torch.equal(actual, original)
    if not bitwise:
        raise AssertionError(f"complete-attention output changed: max={float((actual-original).abs().max())}")
    del actual, original
    frozen = captured.pop("args")
    call_comparison = torch.equal(candidate(*frozen)[0], baseline(*frozen)[0])
    if not call_comparison:
        raise AssertionError("frozen raw mainloop output changed")
    calls = {"baseline_frozen": lambda: baseline(*frozen), "prefetch_frozen": lambda: candidate(*frozen)}
    timing = {name: measure(call, args.repeats) for name, call in calls.items()}
    # Keep only the original input, so retained packed operands do not inflate E2E memory.
    del frozen, calls
    torch.cuda.empty_cache()
    for name, operation in (("baseline_attention", baseline), ("prefetch_attention", candidate)):
        with patch.object(sm120_q64, "_load_ops", return_value=operation):
            timing[name] = measure(lambda: execute_ragged_attention(*inputs, **options), args.repeats)
    if args.profile_iteration:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for name, operation in (("baseline", baseline), ("prefetch", candidate)):
            with patch.object(sm120_q64, "_load_ops", return_value=operation):
                torch.cuda.nvtx.range_push(name)
                output = execute_ragged_attention(*inputs, **options)
                torch.cuda.nvtx.range_pop()
                del output
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    receipt = {
        "scope": "synthetic complete attention and frozen backend-call timings; no H3 generation",
        "timing_note": "CUDA event backend-call times; actual mainloop kernel spans require Nsight",
        "gpu": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
        "library_sha256": manifest["library_sha256"], "small_references": small,
        "shape": {"frames": args.frames, "heads": args.heads, "prefix": args.prefix, "dtype": "FP16"},
        "complete_output_bitwise_equal": bitwise, "frozen_output_bitwise_equal": call_comparison,
        "candidate_resources": list(torch.ops.anemoi_sm120_vprefetch.metadata()),
        "resource_order": ["registers_per_thread", "static_smem_bytes", "dynamic_smem_bytes", "estimated_resident_ctas"],
        "timing": timing,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"small_reference_cases": len(small), "output_bitwise_equal": bitwise,
                      "candidate_resources": receipt["candidate_resources"],
                      "median_cuda_ms": {k: v["median_cuda_ms"] for k, v in timing.items()}}, indent=2))


if __name__ == "__main__":
    main()
