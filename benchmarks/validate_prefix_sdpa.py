"""Check an explicitly selected Dense Prefix backend, including replay and streams."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from anemoi.layers.attention.mpa.executor import _dense_prefix_sdpa


def reference(q, k, v):
    q, k, v = [x.transpose(1, 2).float() for x in (q, k, v)]
    return (q @ k.transpose(-1, -2) * (q.size(-1) ** -.5)).softmax(-1) @ v


def check(actual, expected, dtype):
    passed = torch.allclose(actual.float(), expected, atol=.005 if dtype == torch.float16 else .02, rtol=.02)
    return {"max_abs": (actual.float() - expected).abs().max().item(), "pass": passed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    os.environ["ANEMOI_PREFIX_SDPA_BACKEND"] = "cudnn"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(43)
    cases = []
    for dtype in (torch.float16, torch.bfloat16):
        for prefix in (1, 64, 65, 129, 1415):
            inputs = [torch.randn(1, prefix if i == 0 else prefix + 1008, 2, 128,
                                  device="cuda", dtype=dtype) * .2 for i in range(3)]
            expected = reference(*inputs)
            cases.append({"dtype": str(dtype), "prefix": prefix,
                          **check(_dense_prefix_sdpa(*inputs), expected, dtype)})
        q, k, v = inputs = [torch.randn(1, 129 if i == 0 else 1137, 2, 128,
                                     device="cuda", dtype=dtype) * .2 for i in range(3)]
        warm_stream = torch.cuda.Stream()
        warm_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm_stream):
            for _ in range(3):
                _dense_prefix_sdpa(*inputs)
        torch.cuda.current_stream().wait_stream(warm_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = _dense_prefix_sdpa(*inputs)
        v.add_(1)
        graph.replay()
        cases.append({"dtype": str(dtype), "kind": "graph_replay_changed_value",
                      **check(output, reference(*inputs), dtype)})
        streams = [torch.cuda.Stream() for _ in range(2)]
        results = []
        for i, stream in enumerate(streams):
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                results.append(_dense_prefix_sdpa(q, k, v + i))
        for stream in streams:
            torch.cuda.current_stream().wait_stream(stream)
        for i, result in enumerate(results):
            cases.append({"dtype": str(dtype), "kind": f"stream{i}",
                          **check(result, reference(q, k, v + i), dtype)})
    torch.cuda.synchronize()
    args.output.write_text(json.dumps({"backend": "exclusive cuDNN SDPA, original dtype",
                                       "cases": cases}, indent=2) + "\n")
    print(json.dumps({"cases": len(cases), "pass": all(c["pass"] for c in cases)}), flush=True)
    if not all(c["pass"] for c in cases):
        raise SystemExit(1)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
