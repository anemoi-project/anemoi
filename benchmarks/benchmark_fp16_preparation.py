from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def measure(operation, repeats: int) -> dict:
    for _ in range(2):
        result = operation()
        del result
    torch.cuda.synchronize()
    starting_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    elapsed = []
    wall = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        started = time.perf_counter()
        start.record()
        result = operation()
        end.record()
        end.synchronize()
        elapsed.append(start.elapsed_time(end))
        wall.append((time.perf_counter() - started) * 1000)
        del result
    return {
        "cuda_ms": elapsed,
        "median_cuda_ms": statistics.median(elapsed),
        "wall_ms": wall,
        "median_wall_ms": statistics.median(wall),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "incremental_peak_allocated_bytes": torch.cuda.max_memory_allocated() - starting_bytes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--prefix", type=int, default=129)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--reference", choices=("quantized", "sm120"), default="quantized")
    parser.add_argument("--input-dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--preserve-reference-mean", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    torch.ops.load_library(str(binary))
    from anemoi.layers.attention.mpa.layout import materialize_ragged_2d_layout

    layout = materialize_ragged_2d_layout(
        "cuda:0", frames=args.frames, height=24, width=42, logical_block=64,
    )
    torch.manual_seed(43)
    tokens = args.frames * 24 * 42 + args.prefix
    dtype = torch.float16 if args.input_dtype == "fp16" else torch.bfloat16
    inputs = [torch.randn(1, tokens, args.heads, 128, device="cuda", dtype=dtype).permute(0, 2, 1, 3)
              for _ in range(3)]
    operation = torch.ops.mixed_attention.prepare_h3_sm89_int8_operands

    def prepare(quantize):
        result = operation(
            *inputs, layout.indices, layout.slot_valid, layout.counts,
            args.prefix, 64, False, True, quantize,
        )
        if not quantize and args.preserve_reference_mean:
            from anemoi.layers.attention.mpa.executor import _pool_query

            counts = layout.counts.view(1, -1)
            prefix_capacity = ((args.prefix + 63) // 64) * 64
            result = (_pool_query(result[2], counts),
                      _pool_query(result[3][:, :, prefix_capacity:], counts), *result[2:])
        return result

    def reference_prepare():
        if args.reference == "quantized":
            return prepare(True)
        from anemoi.layers.attention.mpa.executor import _pool_query

        query, key, value = torch.ops.mixed_attention.pack_h3_k64_qkv_fp16(
            *inputs, layout.indices, layout.slot_valid, args.prefix,
        )
        counts = layout.counts.view(1, -1)
        video_key = key[:, :, ((args.prefix + 63) // 64) * 64:]
        descriptors = [query, video_key]
        means = [_pool_query(tensor, counts) for tensor in descriptors]
        maxima = [_pool_query(tensor, counts, maximum=True) for tensor in descriptors]
        return (*means, query, key, value, *[query.new_empty(0) for _ in range(7)], *maxima)

    legacy, fp16_only = reference_prepare(), prepare(False)
    named_fields = {0: "q_mean", 1: "k_mean", 2: "packed_q", 3: "packed_k",
                    4: "packed_v", 12: "q_max", 13: "k_max"}
    equivalence = {
        name: {"bitwise_equal": torch.equal(legacy[index], fp16_only[index]),
               "max_abs": (legacy[index].float() - fp16_only[index].float()).abs().max().item()}
        for index, name in named_fields.items()
    }
    quantized_payload_bytes = sum(tensor.nbytes for tensor in legacy[5:12])
    fp16_unused_payload_bytes = sum(tensor.nbytes for tensor in fp16_only[5:12])
    probability = torch.ops.mixed_attention.sm89_h3_draft_probability
    route_operation = torch.ops.mixed_attention.sm89_h3_route_precision
    if args.reference == "sm120":
        from anemoi.layers.attention.mpa.backends.sm120_q64 import (
            sm120_h3_draft_probability, sm120_h3_route_precision,
        )

        probability = sm120_h3_draft_probability
        route_operation = sm120_h3_route_precision
    old_probability = probability(legacy[0], legacy[1], legacy[12], legacy[13], 0.2)
    new_probability = probability(fp16_only[0], fp16_only[1], fp16_only[12], fp16_only[13], 0.2)
    video_blocks = layout.counts.numel()
    budget = round(video_blocks * video_blocks * 0.05)
    old_route = route_operation(old_probability, budget, 0, 0, None, None, 0)
    new_route = route_operation(new_probability, budget, 0, 0, None, None, 0)
    route_bitwise_equal = all(torch.equal(first, second) for first, second in zip(old_route, new_route))
    probability_bitwise_equal = torch.equal(old_probability, new_probability)
    del legacy, fp16_only, old_probability, new_probability, old_route, new_route
    torch.cuda.synchronize()
    results = {"legacy": measure(reference_prepare, args.repeats),
               "fp16_only": measure(lambda: prepare(False), args.repeats)}
    receipt = {
        "scope": "operand preparation only; exploratory timing under recorded external occupancy",
        "gpu": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "torch_version": torch.__version__,
        "reference": args.reference,
        "preserve_reference_mean": args.preserve_reference_mean,
        "binary": str(binary),
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "shape": {"frames": args.frames, "height": 24, "width": 42,
                  "heads": args.heads, "dimension": 128, "prefix": args.prefix,
                  "input_dtype": args.input_dtype, "prepared_dtype": "FP16",
                  "input_layout": "strided BHSD view of contiguous BSHD", "video_blocks": video_blocks},
        "fp16_field_equivalence": equivalence,
        "probability_bitwise_equal": probability_bitwise_equal,
        "route_ids_and_counts_bitwise_equal": route_bitwise_equal,
        "legacy_unused_payload_bytes": quantized_payload_bytes,
        "fp16_only_unused_payload_bytes": fp16_unused_payload_bytes,
        "timing": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({
        "all_fp16_fields_bitwise_equal": all(field["bitwise_equal"] for field in equivalence.values()),
        "probability_bitwise_equal": probability_bitwise_equal,
        "route_bitwise_equal": route_bitwise_equal,
        "unused_payload_bytes": [quantized_payload_bytes, fp16_unused_payload_bytes],
        "median_cuda_ms": {name: result["median_cuda_ms"] for name, result in results.items()},
    }, indent=2))
    if not (all(field["bitwise_equal"] for field in equivalence.values())
            and probability_bitwise_equal and route_bitwise_equal and fp16_unused_payload_bytes == 0):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
