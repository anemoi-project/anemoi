from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

import torch


def load_adapter():
    path = Path(__file__).resolve().parents[1] / "anemoi/layers/attention/mpa/backends/native_sparse.py"
    spec = importlib.util.spec_from_file_location("native_sparse_validation_adapter", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def validate_case(adapter, prefix_tokens: int, dtype: torch.dtype, backend: str = "cudnn") -> dict:
    heads, video_blocks, dimension = 2, 3, 128
    prefix_blocks = (prefix_tokens + 63) // 64
    key_blocks = prefix_blocks + video_blocks
    query = torch.randn(1, heads, video_blocks * 64, dimension, device="cuda", dtype=dtype) * 0.15
    key = torch.randn(1, heads, key_blocks * 64, dimension, device="cuda", dtype=dtype) * 0.15
    value = torch.randn_like(key)
    lengths = [64] * prefix_blocks + [63, 60, 64]
    if prefix_blocks:
        lengths[prefix_blocks - 1] = prefix_tokens - (prefix_blocks - 1) * 64
    for block, count in enumerate(lengths):
        key[:, :, block * 64 + count:(block + 1) * 64] = 1024
        value[:, :, block * 64 + count:(block + 1) * 64] = 1024
    valid_counts = torch.tensor([lengths], device="cuda", dtype=torch.int32)
    logical_ids = torch.empty(1, heads, video_blocks, video_blocks, device="cuda", dtype=torch.int32)
    selected_counts = torch.empty(1, heads, video_blocks, device="cuda", dtype=torch.int32)
    mask = torch.zeros(1, heads, video_blocks * 64, key_blocks * 64, device="cuda", dtype=torch.bool)
    expected_selections = []
    for head in range(heads):
        for row in range(video_blocks):
            order = [(head + row + offset) % video_blocks for offset in range(video_blocks)]
            count = (head + row) % video_blocks
            logical_ids[0, head, row] = torch.tensor(order, device="cuda", dtype=torch.int32)
            selected_counts[0, head, row] = count
            selection = list(range(prefix_blocks)) + [prefix_blocks + block for block in order[:count]]
            expected_selections.append(selection)
            for block in selection:
                mask[0, head, row * 64:(row + 1) * 64, block * 64:block * 64 + lengths[block]] = True
    metadata = adapter.lower_explicit_metadata(logical_ids, selected_counts, prefix_blocks)
    metadata.indices.fill_(-999999)
    metadata = adapter.lower_explicit_metadata(logical_ids, selected_counts, prefix_blocks, workspace=metadata)
    for row, selection in enumerate(expected_selections):
        actual = metadata.indices.reshape(-1, key_blocks)[row, :len(selection)].cpu().tolist()
        if actual != selection:
            raise AssertionError(f"metadata row {row}: {actual} != {selection}")
    scale = 0.071 if backend == "cudnn" else dimension ** -0.5
    logits = torch.matmul(query.float(), key.float().transpose(-1, -2)) * scale
    logits.masked_fill_(~mask, -torch.inf)
    expected_lse = torch.logsumexp(logits, dim=-1)
    expected = torch.matmul(torch.softmax(logits, dim=-1).nan_to_num(), value.float())
    started = time.perf_counter()
    operation = adapter.cudnn_sparse_attention if backend == "cudnn" else adapter.fastvideo_hopper_sparse_attention
    output, lse = operation(
        query, key, value, metadata, valid_counts, softmax_scale=scale,
        allow_empty=prefix_blocks == 0,
    )
    torch.cuda.synchronize()
    atol, rtol = (0.003, 0.01) if dtype == torch.float16 else (0.02, 0.03)
    output_ok = torch.allclose(output.float(), expected, atol=atol, rtol=rtol)
    lse_ok = torch.allclose(lse, expected_lse, atol=0.003, rtol=0.001)
    return {
        "prefix": prefix_tokens,
        "dtype": str(dtype),
        "output_pass": output_ok,
        "lse_pass": lse_ok,
        "max_abs": (output.float() - expected).abs().max().item(),
        "relative_l2": ((output.float() - expected).norm() / expected.norm().clamp_min(1.0e-12)).item(),
        "elapsed_including_first_jit_seconds": time.perf_counter() - started,
        "metadata_bytes": metadata.indices.nbytes + metadata.counts.nbytes,
        "unused_metadata": "poisoned with -999999",
        "padding": "finite 1024 poison, valid lengths 63/60/64",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--backend", choices=("cudnn", "fastvideo_hopper"), default="cudnn")
    args = parser.parse_args()
    if args.backend == "fastvideo_hopper" and args.dtype != "bf16":
        parser.error("FastVideo Hopper requires the separate BF16 arm")
    torch.manual_seed(43)
    torch.backends.cuda.matmul.allow_tf32 = False
    adapter = load_adapter()
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    cases = []
    for prefix in (0, 1, 64, 65, 129, 1415):
        try:
            case = validate_case(adapter, prefix, dtype, args.backend)
        except Exception as error:
            case = {"prefix": prefix, "error": str(error), "traceback": traceback.format_exc(limit=7)}
        cases.append(case)
        print(json.dumps({key: value for key, value in case.items() if key != "traceback"}), flush=True)
        if "error" in case and "CUDA" in case["error"]:
            break
    import cudnn.block_sparse_attention.api as api

    source = Path(api.__file__)
    receipt = {
        "torch_version": torch.__version__,
        "torch_file": torch.__file__,
        "gpu": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "backend": args.backend,
        "fastvideo_build": json.loads(Path(os.environ["ANEMOI_FASTVIDEO_SM90_MANIFEST"]).read_text())
                          if args.backend == "fastvideo_hopper" else None,
        "versions": {name: importlib.metadata.version(name) for name in (
            "nvidia-cudnn-frontend", "nvidia-cutlass-dsl", "apache-tvm-ffi", "triton",
        )},
        "api_source": str(source),
        "api_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "reference": "FP32 QK/masked softmax/PV, natural logsumexp, TF32 disabled",
        "scope": "small GPU correctness; includes JIT, not a performance measurement",
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    if len(cases) != 6 or not all(case.get("output_pass") and case.get("lse_pass") for case in cases):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
