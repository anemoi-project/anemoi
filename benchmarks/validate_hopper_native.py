"""Mathematical BF16, graph/stream and implicit-Prefix gates for native Hopper."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sparse_benchmark_utils import inventory, file_hash
from validate_sm90_port import fixture


def oracle(arguments):
    q,k,v,ids,counts,valid,scale,prefix = arguments
    mask = torch.zeros(q.shape[:3] + (k.size(2),), device=q.device, dtype=torch.bool)
    for b in range(q.size(0)):
        for h in range(q.size(1)):
            for row in range(q.size(2)//64):
                n = int(counts[b,h,row])-prefix
                selected = list(range(prefix)) + ids[b,h,row,:n].cpu().tolist()
                for block in selected:
                    mask[b,h,row*64:(row+1)*64,block*64:block*64+int(valid[b,block])] = True
    logits = q.float() @ k.float().transpose(-2,-1) * scale
    logits.masked_fill_(~mask,-torch.inf)
    return logits.softmax(-1).nan_to_num() @ v.float(), logits.logsumexp(-1)


def bf16_fixture(*args, **kwargs):
    # Test-data construction only. Real workload conversion has a separate
    # representability/provenance gate and must be labeled in its benchmark.
    values = fixture(*args, **kwargs)
    return tuple(x.bfloat16() for x in values[:3]) + values[3:]


def errors(output,lse,expected,expected_lse):
    difference = output.float()-expected
    finite = torch.isfinite(expected_lse)
    return {"output_pass":torch.allclose(output.float(),expected,atol=.03,rtol=.02),
            "lse_pass":torch.allclose(lse,expected_lse,atol=.01,rtol=.001),
            "max_abs":difference.abs().max().item(),
            "relative_l2":(difference.norm()/expected.norm().clamp_min(1e-12)).item(),
            "lse_max_abs":(lse[finite]-expected_lse[finite]).abs().max().item() if finite.any() else 0.0}


def graph_and_streams(operation,stages,order):
    arguments = bf16_fixture(65,128,.071,video_blocks=4)
    for _ in range(3): operation(*arguments,stages,order)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output,lse = operation(*arguments,stages,order)
    graph.replay()
    torch.cuda.synchronize()
    old = output.clone()
    ids,counts,prefix = arguments[3],arguments[4],arguments[-1]
    ids[...,:4].copy_((torch.arange(4,device="cuda",dtype=torch.int32)+1)%4+prefix)
    counts.fill_(prefix+4)
    graph.replay()
    torch.cuda.synchronize()
    changed,changed_lse = output.clone(),lse.clone()
    graph_error = errors(changed,changed_lse,*oracle(arguments))
    dynamic = not torch.equal(old,changed)
    eager,eager_lse = operation(*arguments,stages,order)
    exact = torch.equal(changed,eager) and torch.equal(changed_lse,eager_lse)
    other = bf16_fixture(129,128,.071,batch=2)
    streams = [torch.cuda.Stream(),torch.cuda.Stream()]
    results = []
    for stream,args in zip(streams,(arguments,other)):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream): results.append(operation(*args,stages,order))
    for stream in streams: torch.cuda.current_stream().wait_stream(stream)
    stream_pass = all(torch.equal(a,b) for actual,args in zip(results,(arguments,other))
                      for a,b in zip(actual,operation(*args,stages,order)))
    return {"graph_output_pass":graph_error["output_pass"],"graph_lse_pass":graph_error["lse_pass"],
            "dynamic_metadata_changes_output":dynamic,"graph_eager_bitwise_equal":exact,
            "two_stream_output_lse_bitwise_equal":stream_pass}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    from anemoi.layers.attention.mpa.backends.hopper_native import load_hopper_native
    before = inventory()
    assert torch.cuda.get_device_capability() == (9,0)
    torch.manual_seed(43)
    torch.backends.cuda.matmul.allow_tf32 = False
    operation = load_hopper_native(str(args.manifest.resolve()))
    cases = []
    prefixes = (0,) if args.smoke else (0,1,64,65,129,1415)
    for d in ((128,) if args.smoke else (64,128)):
        for prefix in prefixes:
            for vb in ((3,) if args.smoke else (3,4)):
                values = bf16_fixture(prefix,d,.071,batch=1 if args.smoke else 2,video_blocks=vb)
                expected,expected_lse = oracle(values)
                for stages in (1,2,3):
                    for order in (0,1):
                        output,lse = operation(*values,stages,order)
                        result = {"dimension":d,"prefix":prefix,"video_blocks":vb,"stages":stages,"order":order,
                                  **errors(output,lse,expected,expected_lse)}
                        print(json.dumps(result),flush=True)
                        cases.append(result)
                        if not result["output_pass"] or not result["lse_pass"]:
                            raise AssertionError(result)
    graphs = {} if args.smoke else {f"stages{s}_order{o}":graph_and_streams(operation,s,o)
                                  for s in (1,2,3) for o in (0,1)}
    record = {"scope":"native BF16 WGMMA/TMA mathematical and lifetime gate, not performance",
              "build":json.loads(args.manifest.read_text()),"script_sha256":file_hash(__file__),
              "gpu":torch.cuda.get_device_name(),"cases":cases,"graph_and_streams":graphs,
              "reference":"FP32 QK, exact implicit-Prefix selection, valid-length masked softmax, FP32 PV and natural LSE",
              "occupancy_before":before,"occupancy_after":inventory()}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(record,indent=2)+"\n")
    if not all(x for r in graphs.values() for x in r.values()): raise SystemExit(1)
    print(json.dumps({"cases":len(cases),"graphs":graphs,"pass":True}),flush=True)


if __name__ == "__main__":
    with torch.inference_mode(): main()
