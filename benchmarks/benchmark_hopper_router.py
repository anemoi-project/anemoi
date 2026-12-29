"""Real H3 Router-only pairing, including zero-fill, compaction and allocations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sparse_benchmark_utils import inventory, file_hash, alternating, kernel_profiles


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=31)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    from anemoi.layers.attention.mpa.backends.hopper_router import load_hopper_router
    from anemoi.layers.attention.mpa.backends.hopper_peripherals import prepare_hopper_bf16_operands
    from anemoi.layers.attention.mpa.backends.sm89_k64 import sm89_h3_draft_probability, sm89_h3_route_precision
    from anemoi.layers.attention.mpa.layout import materialize_ragged_2d_layout
    from anemoi.layers.attention.mpa.executor import _route_counts
    from anemoi.layers.attention.mpa.backends.native_sparse import lower_explicit_metadata
    before = inventory()
    assert torch.cuda.get_device_capability() == (9, 0)
    payload = torch.load(args.snapshot, map_location="cpu", mmap=True, weights_only=True)
    inputs = [payload[name].cuda().transpose(1, 2) for name in ("raw_query_bshd", "raw_key_bshd", "raw_value_bshd")]
    frames, height, width = payload["video_shape"]
    layout = materialize_ragged_2d_layout(inputs[0].device, frames=frames, height=height,
                                         width=width, logical_block=64)
    prepared = prepare_hopper_bf16_operands(*inputs, layout.indices, layout.slot_valid, layout.counts,
        prefix_tokens=payload["prefix_tokens"], query_block_size=64, has_maxpool=True)
    probability = sm89_h3_draft_probability(prepared[0], prepared[1], prepared[12], prepared[13], maxpool_weight=.2)
    del prepared, inputs
    n16, n8, n4 = _route_counts(probability.size(-1) ** 2, sparsity_ratio=.95,
                               nvfp4_ratio=0., fp8_ratio=0., fp16_ratio=1.)
    assert n8 == n4 == 0
    a, ai, ac = layout.anchors, layout.anchor_ids, layout.anchor_count
    ops = load_hopper_router(str(args.manifest.resolve()))
    calls = dict(original=lambda: sm89_h3_route_precision(probability, n16, n8, a, ai, ac),
                 retained_scatter=lambda: ops.route(probability, n16, n8, 0, a, ai, ac, False),
                 retained_scatter_warp_pack=lambda: ops.route(probability, n16, n8, 0, a, ai, ac, True))
    old = calls["original"]()
    equality = {}
    for name, call in calls.items():
        new = call()
        equal = [torch.equal(x, y) for x, y in zip(old, new)]
        assert all(equal), (name, equal)
        equality[name] = equal
        del new
    pb = (payload["prefix_tokens"] + 63) // 64
    metadata = lower_explicit_metadata(old[0], old[3], pb)
    ids, counts = metadata.indices.cpu(), metadata.counts.cpu()
    active = torch.arange(ids.size(-1))[None, None, None, :] < counts[..., None]
    assert torch.equal(counts, payload["counts"])
    assert torch.equal(ids[active], payload["indices"][active])
    del old, metadata, ids, counts, active
    for call in calls.values():
        for _ in range(3):
            result = call()
            del result
    record = dict(scope="real H3 frozen DraftMap Router-only, not complete Attention",
                  snapshot=str(args.snapshot), snapshot_sha256=file_hash(args.snapshot),
                  probability_shape=list(probability.shape), keep_per_head=n16,
                  result_tuple_bitwise_equal=equality, matches_captured_route=True,
                  timings=alternating(calls, args.repeats), profiles=kernel_profiles(calls, 3),
                  build=json.loads(args.manifest.read_text()), occupancy_before=before,
                  occupancy_after=inventory(), script_sha256=file_hash(__file__))
    with args.output.open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    print(json.dumps({k: v["median_event_span_ms"] for k, v in record["timings"].items()}))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
