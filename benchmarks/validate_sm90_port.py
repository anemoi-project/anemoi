"""FP32/legacy, dynamic graph and stream gates for the original-kernel SM90 port."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sparse_benchmark_utils import inventory, provenance


def fixture(prefix, dimension, scale, *, batch=1, video_blocks=3):
    heads, pb = 2, (prefix + 63) // 64
    kb = pb + video_blocks
    q = torch.randn(batch, heads, video_blocks * 64, dimension, device="cuda", dtype=torch.float16) * .15
    k = torch.randn(batch, heads, kb * 64, dimension, device="cuda", dtype=torch.float16) * .15
    v = torch.randn_like(k)
    lengths = [64] * pb + [63, 60, 64, 63][:video_blocks]
    if pb:
        lengths[pb - 1] = prefix - (pb - 1) * 64
    for block, length in enumerate(lengths):
        v[:, :, block * 64:(block + 1) * 64] += block * 3 if block < pb else -block * 2
        k[:, :, block * 64 + length:(block + 1) * 64] = 1024
        v[:, :, block * 64 + length:(block + 1) * 64] = 1024
    valid = torch.tensor([lengths] * batch, device="cuda", dtype=torch.int32)
    ids = torch.full((batch, heads, video_blocks, kb), -999999, device="cuda", dtype=torch.int32)
    counts = torch.empty((batch, heads, video_blocks), device="cuda", dtype=torch.int32)
    for b in range(batch):
        for h in range(heads):
            for row in range(video_blocks):
                n = (b + h + row) % (video_blocks + 1)
                order = [(b + h + row + i) % video_blocks + pb for i in range(n)]
                ids[b, h, row, :n] = torch.tensor(order, device="cuda", dtype=torch.int32)
                counts[b, h, row] = pb + n
    return q, k, v, ids, counts, valid, scale, pb


def reference(arguments):
    q, k, v, ids, counts, valid, scale, pb = arguments
    mask = torch.zeros(q.shape[:3] + (k.size(2),), device=q.device, dtype=torch.bool)
    for b in range(q.size(0)):
        for h in range(q.size(1)):
            for row in range(q.size(2) // 64):
                n = int(counts[b, h, row]) - pb
                selected = list(range(pb)) + ids[b, h, row, :n].cpu().tolist()
                for block in selected:
                    mask[b, h, row * 64:(row + 1) * 64,
                         block * 64:block * 64 + int(valid[b, block])] = True
    logits = q.float() @ k.float().transpose(-2, -1) * scale
    logits.masked_fill_(~mask, -torch.inf)
    return logits.softmax(-1).nan_to_num() @ v.float()


def normalized(output, counts):
    # Original raw kernel leaves empty rows unwritten. Production assembly owns
    # their zero completion. This check applies the SAME contract to both arms.
    return output.masked_fill((counts == 0).repeat_interleave(64, dim=2).unsqueeze(-1), 0)


def check(arguments):
    expected = reference(arguments)
    legacy, legacy_lse = torch.ops.mixed_attention.k64_fp16_attention_forward(*arguments)
    legacy = normalized(legacy, arguments[4])
    results = {}
    for name, separate in (("alias", False), ("split_kv", True)):
        output, lse = torch.ops.anemoi_sm90.fp16_forward(*arguments, separate)
        output = normalized(output, arguments[4])
        results[name] = {
            "fp32_pass": torch.allclose(output.float(), expected, atol=.08, rtol=.01),
            "max_abs": (output.float() - expected).abs().max().item(),
            "legacy_bitwise_equal": torch.equal(output, legacy),
            "lse_unavailable": lse.numel() == legacy_lse.numel() == 0,
        }
    return results


def graph_and_streams(separate):
    arguments = fixture(65, 128, .071, video_blocks=4)
    q, k, v, ids, counts, valid, scale, pb = arguments
    operation = torch.ops.anemoi_sm90.fp16_forward
    call = lambda args=arguments: operation(*args, separate)[0]
    for _ in range(3):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = call()
    graph.replay()
    torch.cuda.synchronize()
    initial = captured.clone()
    # Large route change, persistent storage, no capture-time Python decisions.
    ids[..., :4].copy_((torch.arange(4, device="cuda", dtype=torch.int32) + 2) % 4 + pb)
    counts.fill_(pb + 4)
    graph.replay()
    torch.cuda.synchronize()
    changed = captured.clone()
    graph_pass = torch.allclose(changed.float(), reference(arguments), atol=.08, rtol=.01)
    graph_matches_eager = torch.equal(changed, call())
    distinct_result = not torch.equal(initial, changed)

    other = fixture(129, 128, .071, batch=2)
    first_stream, second_stream = torch.cuda.Stream(), torch.cuda.Stream()
    first_stream.wait_stream(torch.cuda.current_stream())
    second_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(first_stream):
        first = operation(*arguments, separate)[0]
    with torch.cuda.stream(second_stream):
        second = operation(*other, separate)[0]
    torch.cuda.current_stream().wait_stream(first_stream)
    torch.cuda.current_stream().wait_stream(second_stream)
    stream_pass = torch.equal(first, call()) and torch.equal(second, operation(*other, separate)[0])
    return {"graph_fp32_pass": graph_pass, "graph_matches_eager": graph_matches_eager,
            "dynamic_metadata_changes_output": distinct_result, "two_stream_bitwise_pass": stream_pass}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    from anemoi.layers.attention.mpa.build_identity import import_native_extension
    before = inventory()
    assert torch.cuda.get_device_capability() == (9, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(43)
    import_native_extension("attention")
    import_native_extension("sm90_fp16")
    cases = []
    for d in (64, 128):
        for prefix in (0, 1, 64, 65, 129, 1415):
            for scale in (d ** -.5, .071):
                for video_blocks in (3, 4):
                    result = {"prefix": prefix, "dimension": d, "scale": scale,
                              "video_blocks": video_blocks,
                              **check(fixture(prefix, d, scale, batch=2, video_blocks=video_blocks))}
                    cases.append(result)
    graphs = {name: graph_and_streams(separate) for name, separate in (("alias", False), ("split_kv", True))}
    record = {"scope": "original Anemoi FP16 SM90 port: mathematical output gate, not performance",
              "cases": cases, "graph_and_streams": graphs, "occupancy_before": before,
              "occupancy_after": inventory(), **provenance(ROOT),
              "padding": "finite 1024 poison in invalid KV slots; unused LUT -999999",
              "lse": "unavailable, intentionally identical to original raw-kernel API",
              "empty_rows": "raw output undefined; same zero completion as original output assembly"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    passed = all(value for case in cases for name in ("alias", "split_kv")
                 for key, value in case[name].items() if key != "max_abs")
    passed = passed and all(value for result in graphs.values() for value in result.values())
    print(json.dumps({"cases": len(cases), "graphs": graphs, "pass": passed}), flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
