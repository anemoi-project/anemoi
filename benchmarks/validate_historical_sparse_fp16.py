from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch


def error_metrics(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    difference = actual.float() - expected
    return {
        "max_abs": difference.abs().max().item(),
        "relative_l2": (
            difference.norm() / expected.norm().clamp_min(1.0e-12)
        ).item(),
        "finite": bool(torch.isfinite(actual).all().item()),
        "pass": bool(torch.allclose(actual.float(), expected, atol=0.15, rtol=0.01)),
    }


def run_case(prefix_tokens: int, device: torch.device) -> dict:
    heads = 2
    video_blocks = 3
    block_size = 64
    dimension = 128
    prefix_blocks = (prefix_tokens + block_size - 1) // block_size
    key_blocks = prefix_blocks + video_blocks
    generator = torch.Generator(device=device).manual_seed(43 + prefix_tokens)
    query = torch.randn(
        (1, heads, video_blocks * block_size, dimension),
        generator=generator, device=device, dtype=torch.float16,
    ) * 0.1
    key = torch.randn(
        (1, heads, key_blocks * block_size, dimension),
        generator=generator, device=device, dtype=torch.float16,
    ) * 0.1
    value = torch.empty_like(key)
    for block in range(key_blocks):
        block_value = 1.0 + block * 3 if block < prefix_blocks else -2.0 - block
        value[:, :, block * block_size:(block + 1) * block_size] = block_value
    valid_lengths = [64] * prefix_blocks + [63, 60, 64]
    if prefix_blocks:
        valid_lengths[prefix_blocks - 1] = prefix_tokens - (prefix_blocks - 1) * 64
    for block, count in enumerate(valid_lengths):
        key[:, :, block * 64 + count:(block + 1) * 64] = 1024
        value[:, :, block * 64 + count:(block + 1) * 64] = 1024
    valid_counts = torch.tensor([valid_lengths], device=device, dtype=torch.int32)
    logical_ids = torch.empty(
        (1, heads, video_blocks, video_blocks), device=device, dtype=torch.int32,
    )
    counts = torch.empty((1, heads, video_blocks), device=device, dtype=torch.int32)
    explicit_ids = torch.zeros(
        (1, heads, video_blocks, key_blocks), device=device, dtype=torch.int32,
    )
    expected_mask = torch.zeros(
        (1, heads, video_blocks * 64, key_blocks * 64),
        device=device, dtype=torch.bool,
    )
    for head in range(heads):
        for row in range(video_blocks):
            order = [(head + row + offset) % video_blocks for offset in range(video_blocks)]
            count = (head + row) % video_blocks
            logical_ids[0, head, row] = torch.tensor(order, device=device, dtype=torch.int32)
            counts[0, head, row] = count
            selection = list(range(prefix_blocks)) + [
                prefix_blocks + block for block in order[:count]
            ]
            explicit_ids[0, head, row, :len(selection)] = torch.tensor(
                selection, device=device, dtype=torch.int32,
            )
            for block in selection:
                expected_mask[
                    0, head, row * 64:(row + 1) * 64,
                    block * 64:block * 64 + valid_lengths[block],
                ] = True
    scale = dimension ** -0.5
    logits = torch.matmul(query.float(), key.float().transpose(-2, -1)) * scale
    logits.masked_fill_(~expected_mask, -torch.inf)
    weights = torch.softmax(logits, dim=-1).nan_to_num()
    expected = torch.matmul(weights, value.float())
    zeros = torch.zeros_like(counts)
    native_ids, _, _, native_counts = torch.ops.mixed_attention.sm89_h3_materialize_route(
        logical_ids, zeros, zeros, counts, 64, prefix_blocks, 2, False, True,
    )
    operation = torch.ops.mixed_attention.k64_fp16_attention_forward.default
    supports_prefix_stages = "prefix_stages" in str(operation._schema)
    native_arguments = (query, key, value, native_ids, native_counts, valid_counts, scale)
    if supports_prefix_stages:
        native_arguments += (prefix_blocks,)
    historical, historical_lse = operation(*native_arguments)
    corrected, corrected_lse = torch.ops.mixed_attention.k64_fp16_attention_forward(
        query, key, value, explicit_ids, counts + prefix_blocks, valid_counts, scale,
    )
    empty_rows = (counts + prefix_blocks == 0).repeat_interleave(64, dim=2).unsqueeze(-1)
    raw_empty_nonfinite = int((~torch.isfinite(historical) & empty_rows).sum().item())
    historical = historical.masked_fill(empty_rows, 0)
    corrected = corrected.masked_fill(empty_rows, 0)
    torch.cuda.synchronize(device)
    return {
        "prefix_tokens": prefix_tokens,
        "prefix_blocks": prefix_blocks,
        "supports_prefix_stages": supports_prefix_stages,
        "empty_row_contract": "raw output undefined; zero completion mirrors production output assembly",
        "raw_empty_nonfinite_elements": raw_empty_nonfinite,
        "ragged_video_lengths": [63, 60, 64],
        "historical": error_metrics(historical, expected),
        "explicit_metadata_candidate": error_metrics(corrected, expected),
        "historical_lse_numel": historical_lse.numel(),
        "corrected_lse_numel": corrected_lse.numel(),
        "lse_status": "unavailable" if historical_lse.numel() == 0 else "not checked",
        "first_row_native_ids": native_ids[0, 0, 0, :prefix_blocks + 1].cpu().tolist(),
        "first_row_native_count": int(native_counts[0, 0, 0].item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda", 0)
    binary = args.binary.resolve(strict=True)
    torch.ops.load_library(str(binary))
    started = time.time()
    cases = [run_case(prefix, device) for prefix in (0, 1, 64, 65, 129, 1415)]
    receipt = {
        "scope": "small GPU correctness; not a performance run or historical generation audit",
        "binary": str(binary),
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "loaded_libraries": sorted(torch.ops.loaded_libraries),
        "torch_version": torch.__version__,
        "torch_file": torch.__file__,
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
        "elapsed_seconds": time.time() - started,
        "reference": "explicit FP32 QK, masked stable softmax, FP32 PV; zero output for empty rows",
        "tolerance": {"atol": 0.15, "rtol": 0.01},
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({
        "binary_sha256": receipt["binary_sha256"],
        "historical_passes": sum(case["historical"]["pass"] for case in cases),
        "explicit_candidate_passes": sum(case["explicit_metadata_candidate"]["pass"] for case in cases),
        "cases": [{"prefix": case["prefix_tokens"],
                   "historical_max_abs": case["historical"]["max_abs"],
                   "explicit_max_abs": case["explicit_metadata_candidate"]["max_abs"]}
                  for case in cases],
    }, indent=2))
    if not all(case["explicit_metadata_candidate"]["pass"] for case in cases):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
