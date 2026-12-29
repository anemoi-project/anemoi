from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from validate_native_sparse import load_adapter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("cudnn", "fastvideo_hopper"), default="cudnn")
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    args = parser.parse_args()
    if args.backend == "fastvideo_hopper" and args.dtype != "bf16":
        parser.error("FastVideo Hopper requires the separate BF16 arm")
    adapter = load_adapter()
    torch.manual_seed(43)
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    query = torch.randn(1, 2, 128, 128, device="cuda", dtype=dtype) * 0.1
    key = torch.randn(1, 2, 384, 128, device="cuda", dtype=dtype) * 0.1
    value = torch.randn_like(key)
    for block in range(6):
        value[:, :, block * 64:(block + 1) * 64] += block * 2
    valid = torch.tensor([[64, 1, 63, 60, 64, 63]], device="cuda", dtype=torch.int32)
    logical_ids = torch.arange(4, device="cuda", dtype=torch.int32).expand(1, 2, 2, 4).contiguous()
    counts = torch.ones(1, 2, 2, device="cuda", dtype=torch.int32)
    workspace = adapter.lower_explicit_metadata(logical_ids, counts, 2)
    operation = adapter.cudnn_sparse_attention if args.backend == "cudnn" else adapter.fastvideo_hopper_sparse_attention

    def execute(ids, row_counts, owner):
        metadata = adapter.lower_explicit_metadata(ids, row_counts, 2, workspace=owner)
        return operation(query, key, value, metadata, valid, softmax_scale=128 ** -0.5)

    for _ in range(3):
        execute(logical_ids, counts, workspace)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_output, captured_lse = execute(logical_ids, counts, workspace)
    graph.replay()
    torch.cuda.synchronize()
    initial = captured_output.clone()
    logical_ids.copy_((logical_ids + 2) % 4)
    counts.fill_(2)
    graph.replay()
    torch.cuda.synchronize()
    changed = captured_output.clone()
    changed_lse = captured_lse.clone()
    expected, expected_lse = execute(logical_ids, counts, workspace)
    dynamic_pass = torch.allclose(changed, expected, atol=0.002, rtol=0.002)
    lse_pass = torch.allclose(changed_lse, expected_lse, atol=0.003, rtol=0.001)
    changed_result = not torch.allclose(initial, changed, atol=0.01, rtol=0.01)

    other_ids = (logical_ids + 1) % 4
    other_counts = torch.ones_like(counts)
    first_owner = adapter.lower_explicit_metadata(logical_ids, counts, 2)
    second_owner = adapter.lower_explicit_metadata(other_ids, other_counts, 2)
    stream_first = torch.cuda.Stream()
    stream_second = torch.cuda.Stream()
    stream_first.wait_stream(torch.cuda.current_stream())
    stream_second.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream_first):
        first_output, first_lse = execute(logical_ids, counts, first_owner)
    with torch.cuda.stream(stream_second):
        second_output, second_lse = execute(other_ids, other_counts, second_owner)
    torch.cuda.current_stream().wait_stream(stream_first)
    torch.cuda.current_stream().wait_stream(stream_second)
    first_expected, first_expected_lse = execute(logical_ids, counts, first_owner)
    second_expected, second_expected_lse = execute(other_ids, other_counts, second_owner)
    stream_pass = all(torch.allclose(actual, reference, atol=0.003, rtol=0.002)
                      for actual, reference in (
                          (first_output, first_expected), (first_lse, first_expected_lse),
                          (second_output, second_expected), (second_lse, second_expected_lse),
                      ))
    receipt = {
        "scope": "CUDA Graph replay observes in-place metadata changes; two stream/workspace owners",
        "backend": args.backend, "dtype": args.dtype,
        "fastvideo_build": json.loads(Path(os.environ["ANEMOI_FASTVIDEO_SM90_MANIFEST"]).read_text())
                          if args.backend == "fastvideo_hopper" else None,
        "gpu": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "graph_dynamic_output_pass": dynamic_pass,
        "graph_dynamic_lse_pass": lse_pass,
        "metadata_change_changes_result": changed_result,
        "two_stream_output_and_lse_pass": stream_pass,
        "distinct_workspace_pointers": first_owner.indices.data_ptr() != second_owner.indices.data_ptr(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    if not all(value for value in receipt.values() if isinstance(value, bool)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
