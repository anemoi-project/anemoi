"""Prefix/ragged/empty-row FP32 gate for isolated Hopper tuning candidates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sm90_cudnn_experiments import variants
from validate_native_sparse import load_adapter, validate_case


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    native = load_adapter()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(43)
    results = []
    for name in ("full_tile_tma", "split2", "split4"):
        def call(q, k, v, m, valid, *, softmax_scale, allow_empty, name=name):
            return variants(q, k, v, m, valid, softmax_scale, allow_empty)[name]()
        adapter = SimpleNamespace(lower_explicit_metadata=native.lower_explicit_metadata, cudnn_sparse_attention=call)
        for prefix in (0, 1, 64, 65, 129, 1415):
            case = validate_case(adapter, prefix, torch.float16)
            case["variant"] = name
            results.append(case)
            print(json.dumps(case), flush=True)
    args.output.write_text(json.dumps({"scope": "experimental SM90 options, small FP32 mathematical references",
                                       "cases": results}, indent=2) + "\n")
    if not all(c["output_pass"] and c["lse_pass"] for c in results):
        raise SystemExit(1)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
