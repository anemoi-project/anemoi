from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def mathematical_reference(query, key, value, prefix, layout, route):
    tokens, heads = query.size(1), query.size(2)
    indices = layout.indices.reshape(-1, 64).cpu().tolist()
    lengths = layout.counts.cpu().tolist()
    ids, counts = route
    ids, counts = ids.cpu().tolist()[0], counts.cpu().tolist()[0]
    mask = torch.zeros(1, heads, tokens, tokens, device=query.device, dtype=torch.bool)
    mask[:, :, :prefix, :] = True
    mask[:, :, prefix:, :prefix] = True
    for head in range(heads):
        for row, count in enumerate(lengths):
            query_tokens = torch.tensor(indices[row][:count], device=query.device) + prefix
            selected = ids[head][row][:counts[head][row]]
            for block in selected:
                key_tokens = torch.tensor(indices[block][:lengths[block]], device=query.device) + prefix
                mask[0, head, query_tokens[:, None], key_tokens[None, :]] = True
    logits = torch.matmul(query.float().transpose(1, 2), key.float().permute(0, 2, 3, 1)) * 128 ** -0.5
    logits.masked_fill_(~mask, -torch.inf)
    expected = torch.matmul(torch.softmax(logits, -1).nan_to_num(), value.float().transpose(1, 2))
    return expected.transpose(1, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prefix-sdpa", choices=("default", "flash", "cudnn"), default="default")
    parser.add_argument("--sm90-port", action="store_true")
    args = parser.parse_args()
    os.environ["ANEMOI_PREFIX_SDPA_BACKEND"] = args.prefix_sdpa
    from anemoi.layers.attention.mpa import executor
    from anemoi.layers.attention.mpa.layout import materialize_ragged_2d_layout

    torch.manual_seed(43)
    torch.backends.cuda.matmul.allow_tf32 = False
    capability = torch.cuda.get_device_capability()
    router_name = "_route_sm120_probability" if capability == (12, 0) else "_route_sm89_probability"
    original_router = getattr(executor, router_name)
    groups = {"E0c": ("legacy", "legacy"), "E2": ("cudnn", "legacy")}
    if capability == (9, 0):
        groups.update({"E1": ("legacy", "native"), "E3": ("cudnn", "native")})
        if args.sm90_port:
            groups.update({"SM90_alias": ("sm90", "native"), "SM90_split_kv": ("sm90", "native")})
    elif capability == (12, 0):
        groups["E4_prep"] = ("legacy", "legacy")
    cases = []
    for prefix in (0, 1, 64, 65, 129, 1415):
        inputs = [torch.randn(1, prefix + 1008, 2, 128, device="cuda", dtype=torch.float16) * 0.1
                  for _ in range(3)]
        for block in range((prefix + 63) // 64):
            inputs[2][:, block * 64:min(prefix, (block + 1) * 64)] += block * 3
        layout = materialize_ragged_2d_layout("cuda:0", frames=1, height=24, width=42, logical_block=64)
        captured = {}

        def capture_route(*arguments, **keywords):
            route = original_router(*arguments, **keywords)
            captured["route"] = (route.block_ids.clone(), route.fp16_counts.clone())
            return route

        reference_route, reference_output = None, None
        for group, (backend, preparation) in groups.items():
            with patch.dict(os.environ, {
                "ANEMOI_SPARSE_BACKEND": backend, "ANEMOI_FP16_PREPARATION": preparation,
                "ANEMOI_SM90_LAYOUT": "split_kv" if group == "SM90_split_kv" else "alias",
                "ANEMOI_SM120_FP16_PREPARATION": "fused_max" if group == "E4_prep" else "legacy",
            }), \
                 patch.object(executor, router_name, side_effect=capture_route):
                output = executor.execute_ragged_attention(
                    *inputs, prefix_tokens=prefix, video_shape=(1, 24, 42), layer=0,
                    query_block_size=64, sparsity_ratio=0.95,
                    nvfp4_ratio=0.0, int8_ratio=0.0, fp16_ratio=1.0,
                    prefix_kv_precision="fp16", prefix_query_precision="fp16", maxpool_weight=0.2,
                )
            if reference_route is None:
                reference_route = captured["route"]
                reference_output = mathematical_reference(*inputs, prefix, layout, reference_route)
            route_equal = all(torch.equal(first, second) for first, second in zip(reference_route, captured["route"]))
            difference = output.float() - reference_output
            case = {
                "prefix": prefix, "group": group,
                "route_ids_and_counts_bitwise_equal": route_equal,
                "output_pass": bool(torch.allclose(output.float(), reference_output, atol=0.08, rtol=0.01)),
                "max_abs": difference.abs().max().item(),
                "relative_l2": (difference.norm() / reference_output.norm().clamp_min(1.0e-12)).item(),
            }
            cases.append(case)
            print(json.dumps(case), flush=True)
    receipt = {
        "scope": "actual complete executor, spatial packing, original router, Prefix and assembly; small synthetic QKV",
        "gpu": torch.cuda.get_device_name(), "capability": list(capability),
        "source_root": str(ROOT), "torch_version": torch.__version__,
        "prefix_sdpa_backend": args.prefix_sdpa,
        "reference": "FP32 masked QK/softmax/PV over actual original-router selections and original spatial token order",
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    if not all(case["output_pass"] and case["route_ids_and_counts_bitwise_equal"] for case in cases):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
