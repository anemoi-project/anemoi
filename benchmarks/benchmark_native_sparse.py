from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

from benchmark_fp16_preparation import measure
from validate_native_sparse import load_adapter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--legacy-binary", type=Path)
    parser.add_argument("--blocks", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--prefix", type=int, default=129)
    parser.add_argument("--density", type=float, default=0.05)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--profile-iteration", action="store_true")
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--fastvideo", action="store_true")
    args = parser.parse_args()
    if not 0 < args.density <= 1 or args.prefix <= 0:
        raise ValueError("this benchmark requires positive density and a nonempty Prefix")
    if args.legacy_binary and args.dtype != "fp16":
        raise ValueError("the legacy FP16 binary is not a BF16 reference")
    if args.fastvideo and args.dtype != "bf16":
        raise ValueError("FastVideo Hopper requires an independent BF16 arm")
    torch.manual_seed(43)
    adapter = load_adapter()
    prefix_blocks = (args.prefix + 63) // 64
    key_blocks = args.blocks + prefix_blocks
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    query = torch.randn(1, args.heads, args.blocks * 64, 128, device="cuda", dtype=dtype)
    key = torch.randn(1, args.heads, key_blocks * 64, 128, device="cuda", dtype=dtype)
    value = torch.randn_like(key)
    lengths = [64] * prefix_blocks + [63] * args.blocks
    lengths[prefix_blocks - 1] = args.prefix - (prefix_blocks - 1) * 64
    valid_counts = torch.tensor([lengths], device="cuda", dtype=torch.int32)
    probabilities = torch.rand(1, args.heads, args.blocks * args.blocks, device="cuda")
    budget = round(args.blocks * args.blocks * args.density)
    pairs = torch.topk(probabilities, budget, dim=-1).indices
    selection = torch.zeros_like(probabilities, dtype=torch.bool)
    selection.scatter_(-1, pairs, True)
    selection = selection.reshape(1, args.heads, args.blocks, args.blocks)
    counts = selection.sum(-1, dtype=torch.int32)
    logical_ids = torch.argsort(selection.to(torch.int32), dim=-1, descending=True, stable=True).to(torch.int32)
    del probabilities, pairs, selection
    metadata = adapter.lower_explicit_metadata(logical_ids, counts, prefix_blocks)
    scale = 128 ** -0.5

    def native_call():
        return adapter.cudnn_sparse_attention(
            query, key, value, metadata, valid_counts, softmax_scale=scale,
        )

    native_output, _ = native_call()
    comparisons = {}
    calls = {"cudnn_native_backend_call": native_call}
    if args.fastvideo:
        def fastvideo_call():
            return adapter.fastvideo_hopper_sparse_attention(
                query, key, value, metadata, valid_counts, softmax_scale=scale,
            )

        fastvideo_output, fastvideo_lse = fastvideo_call()
        _, cudnn_lse = native_call()
        comparisons["fastvideo_vs_cudnn_bf16"] = {
            "max_abs": (fastvideo_output.float() - native_output.float()).abs().max().item(),
            "relative_l2": ((fastvideo_output.float() - native_output.float()).norm()
                            / native_output.float().norm()).item(),
            "lse_max_abs": (fastvideo_lse - cudnn_lse).abs().max().item(),
        }
        calls["fastvideo_hopper_bf16"] = fastvideo_call
        del fastvideo_output, fastvideo_lse, cudnn_lse
    if args.legacy_binary:
        binary = args.legacy_binary.resolve(strict=True)
        torch.ops.load_library(str(binary))
        if "prefix_stages" not in str(torch.ops.mixed_attention.k64_fp16_attention_forward.default._schema):
            raise RuntimeError("E0 is not a valid baseline; supply the verified E0c binary")
        zeros = torch.zeros_like(counts)
        implicit_ids, _, _, implicit_counts = torch.ops.mixed_attention.sm89_h3_materialize_route(
            logical_ids, zeros, zeros, counts, 64, prefix_blocks, 2, False, True,
        )

        def legacy_call():
            return torch.ops.mixed_attention.k64_fp16_attention_forward(
                query, key, value, implicit_ids, implicit_counts, valid_counts, scale, prefix_blocks,
            )

        legacy_output, _ = legacy_call()
        comparisons = {
            "legacy_binary": str(binary),
            "legacy_binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            "relative_l2": ((legacy_output.float() - native_output.float()).norm()
                            / native_output.float().norm()).item(),
            "max_abs": (legacy_output.float() - native_output.float()).abs().max().item(),
            "comparison": "E0c versus native; independent small FP32 oracle is a prerequisite",
        }
        calls["e0c_mainloop_no_lse"] = legacy_call
        del legacy_output
    if args.dense:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        token_valid = torch.arange(64, device="cuda")[None, :] < valid_counts[0, :, None]
        compact_key = key[:, :, token_valid.flatten()].contiguous()
        compact_value = value[:, :, token_valid.flatten()].contiguous()

        def dense_call():
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                return torch.nn.functional.scaled_dot_product_attention(
                    query, compact_key, compact_value, scale=scale,
                )

        calls["torch_flash_dense_compact_kv"] = dense_call
    del native_output
    timings = {name: measure(operation, args.repeats) for name, operation in calls.items()}
    timings["explicit_metadata_reuse"] = measure(
        lambda: adapter.lower_explicit_metadata(logical_ids, counts, prefix_blocks, workspace=metadata),
        args.repeats,
    )
    if args.profile_iteration:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for name, operation in calls.items():
            torch.cuda.nvtx.range_push(name)
            result = operation()
            torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        del result
    receipt = {
        "scope": "fixed padded operands and frozen synthetic global pair budget; not attention/generation E2E",
        "timing_boundary": "native backend call includes internal scheduling; mainloop-only requires profiler kernel breakdown",
        "lse_modes": {"cudnn": "natural LSE always returned by this API", "e0c": "LSE unavailable",
                      "fastvideo_hopper": "native -sqrt(D)*ln(Z) converted to natural LSE; always computed"},
        "gpu": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "shape": {"heads": args.heads, "dimension": 128, "video_blocks": args.blocks,
                  "prefix": args.prefix, "key_blocks": key_blocks, "video_valid_tokens_per_block": 63},
        "density": args.density,
        "global_video_pair_budget_per_head": budget,
        "selected_counts_range": [counts.min().item(), counts.max().item()],
        "metadata_bytes": metadata.indices.nbytes + metadata.counts.nbytes,
        "precision": f"{args.dtype.upper()} throughout; no quantized operands or implicit casts",
        "fastvideo_build": json.loads(Path(os.environ["ANEMOI_FASTVIDEO_SM90_MANIFEST"]).read_text())
                          if args.fastvideo else None,
        "comparisons": comparisons,
        "timing": timings,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"shape": receipt["shape"], "comparisons": comparisons,
                      "median_cuda_ms": {name: result["median_cuda_ms"] for name, result in timings.items()}}, indent=2))


if __name__ == "__main__":
    main()
