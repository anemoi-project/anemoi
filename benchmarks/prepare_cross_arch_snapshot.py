"""Compact immutable real-H3 artifact without redundant prepacked operands."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sparse_benchmark_utils import file_hash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-source-sha256", required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".json").exists():
        raise FileExistsError(args.output)
    digest = file_hash(args.source)
    if digest != args.expected_source_sha256:
        raise RuntimeError("source snapshot differs from its audited identity")
    payload = torch.load(args.source, map_location="cpu", mmap=True, weights_only=True)
    if not payload["raw_to_executed_packing_bitwise_equal"]:
        raise ValueError("unverified raw-to-executed packing")
    compact = {k: v for k, v in payload.items() if k not in ("query", "key", "value")}
    compact["source_snapshot_sha256"] = digest
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(compact, stream)
    record = dict(source=str(args.source), source_sha256=digest, snapshot=str(args.output),
                  snapshot_sha256=file_hash(args.output), bytes=args.output.stat().st_size,
                  excluded_keys=["query", "key", "value"],
                  note="actual raw BF16 QKV, exact captured explicit route and Ragged layout retained; no mathematical change",
                  script_sha256=file_hash(__file__))
    with args.output.with_suffix(".json").open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
