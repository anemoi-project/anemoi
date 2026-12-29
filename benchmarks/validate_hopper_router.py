"""Exact stable global Top-K/anchor gates, Graph and stream lifetime checks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sparse_benchmark_utils import inventory, file_hash


def reference(probability, high, middle, anchors):
    p = probability.cpu()
    ids = torch.zeros_like(p, dtype=torch.int32)
    counts = [torch.zeros(p.shape[:-1], dtype=torch.int32) for _ in range(3)]
    columns = p.size(-1)
    for b in range(p.size(0)):
        for h in range(p.size(1)):
            order = torch.argsort(p[b, h].flatten(), descending=True, stable=True).tolist()
            codes = torch.zeros(columns * columns, dtype=torch.uint8)
            codes[order[:high]] = 3
            codes[order[high:high + middle]] = 2
            if anchors is not None:
                anchor_ids = set(anchors.flatten().nonzero().flatten().cpu().tolist())
                missing = sum(int(codes[i]) == 0 for i in anchor_ids)
                for i in anchor_ids:
                    if codes[i] == 0:
                        codes[i] = 2 if middle else 3
                for i in reversed(order[high if middle else 0:high + middle]):
                    if missing and i not in anchor_ids:
                        codes[i] = 0
                        missing -= 1
            codes = codes.reshape(columns, columns)
            for row in range(columns):
                selected = []
                for phase_index, code in enumerate((1, 2, 3)):
                    active = (codes[row] == code).nonzero().flatten()
                    counts[phase_index][b, h, row] = active.numel()
                    selected.extend(active.tolist())
                ids[b, h, row, :len(selected)] = torch.tensor(selected, dtype=torch.int32)
    return (ids, *counts)


def require_equal(expected, actual):
    equal = [torch.equal(a.cpu(), b.cpu()) for a, b in zip(expected, actual)]
    if not all(equal):
        raise AssertionError(f"Router changed IDs/Counts or unused zeros: {equal}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warp-pack", action="store_true")
    parser.add_argument("--candidate-only", action="store_true",
                        help="FP32-independent exact CPU route oracle without loading the historical extension")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    from anemoi.layers.attention.mpa.backends.hopper_router import load_hopper_router
    from anemoi.layers.attention.mpa.backends.sm89_k64 import sm89_h3_route_precision
    before = inventory()
    ops = load_hopper_router(str(args.manifest.resolve()))
    torch.manual_seed(741)
    records = []
    for columns in (1, 2, 17, 65):
        size = columns * columns
        for pattern in ("ties", "random", "concentrated"):
            probability = torch.rand((2, 3, columns, columns), device="cuda", dtype=torch.float16)
            if pattern == "ties":
                probability.zero_()
            elif pattern == "concentrated":
                probability[:, :, 0] += 4
            for keep in sorted({1, max(1, size // 20), size}):
                for mixed in (False, True):
                    high = keep // 2 if mixed else keep
                    middle = keep - high
                    for with_anchors in (False, True):
                        if with_anchors and not middle:
                            continue
                        anchor_ids = torch.arange(min(middle, columns, 3), device="cuda", dtype=torch.int32)
                        anchor_ids *= columns + 1
                        anchors = torch.zeros((columns, columns), device="cuda", dtype=torch.bool)
                        anchors.flatten()[anchor_ids.long()] = True
                        a, ai, ac = (anchors, anchor_ids, anchor_ids.numel()) if with_anchors else (None, None, 0)
                        expected = reference(probability, high, middle, a)
                        if not args.candidate_only:
                            old = sm89_h3_route_precision(probability, high, middle, a, ai, ac)
                            require_equal(expected, old)
                        new = ops.route(probability, high, middle, 0, a, ai, ac, args.warp_pack)
                        require_equal(expected, new)
                        records.append(dict(columns=columns, pattern=pattern, keep=keep, high=high,
                                            middle=middle, anchors=with_anchors, bitwise_equal=True))
    # Replay updates must not retain stale nonzero precision codes in rejected slots.
    probability = torch.rand((1, 2, 65, 65), device="cuda", dtype=torch.float16)
    call = lambda: ops.route(probability, 101, 0, 0, None, None, 0, args.warp_pack)
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = call()
    for iteration in range(5):
        probability.uniform_()
        probability[:, :, iteration] += 3
        graph.replay()
        require_equal(reference(probability, 101, 0, None), captured)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    inputs = [torch.rand_like(probability), torch.rand_like(probability)]
    outputs = []
    for stream, p in zip(streams, inputs):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            outputs.append(ops.route(p, 101, 0, 0, None, None, 0, args.warp_pack))
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    for p, output in zip(inputs, outputs):
        require_equal(reference(p, 101, 0, None), output)
    record = dict(scope="Router exact FP16 probability ranking, not Attention arithmetic",
                  cases=records, case_count=len(records), historical_extension_compared=not args.candidate_only,
                  warp_pack=args.warp_pack, graph_dynamic_replays=5,
                  independent_streams=2, build=json.loads(args.manifest.read_text()),
                  script_sha256=file_hash(__file__), occupancy_before=before, occupancy_after=inventory())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    print(json.dumps(dict(cases=len(records), graph_replays=5, streams=2, result="PASS")))


if __name__ == "__main__":
    with torch.inference_mode():
        main()
