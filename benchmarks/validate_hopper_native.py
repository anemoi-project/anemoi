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
    if q.size(1) != k.size(1):
        k = k.repeat_interleave(q.size(1)//k.size(1),dim=1)
        v = v.repeat_interleave(q.size(1)//v.size(1),dim=1)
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


def long_window_fixture(dimension,count):
    blocks=99
    q=torch.randn(1,2,128,dimension,device="cuda",dtype=torch.bfloat16)*.15
    k=torch.randn(1,2,blocks*64,dimension,device="cuda",dtype=torch.bfloat16)*.15
    v=torch.randn_like(k)
    ids=torch.full((1,2,2,blocks),-999999,device="cuda",dtype=torch.int32)
    for h in range(2):
        for row in range(2):ids[0,h,row]=torch.randperm(blocks,device="cuda",dtype=torch.int32)
    counts=torch.full((1,2,2),count,device="cuda",dtype=torch.int32)
    valid=torch.tensor([[0,1,63,64]*24+[1,63,64]],device="cuda",dtype=torch.int32)
    return q,k,v,ids,counts,valid,.071,0


def graph_and_streams(operation,stages,order,long_windows=False):
    arguments = long_window_fixture(128,65) if long_windows else bf16_fixture(65,128,.071,video_blocks=4)
    for _ in range(3): operation(*arguments,stages,order)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output,lse = operation(*arguments,stages,order)
    graph.replay()
    torch.cuda.synchronize()
    old = output.clone()
    ids,counts,prefix = arguments[3],arguments[4],arguments[-1]
    if long_windows:
        ids.copy_((ids+13)%99)
        counts.copy_(torch.tensor([[[31,32],[63,97]]],device="cuda",dtype=torch.int32))
    else:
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
    parser.add_argument("--overlap-only",action="store_true")
    parser.add_argument("--inline-cta-target",type=int,choices=(3,4),default=3)
    parser.add_argument("--index-prefetch",action="store_true")
    parser.add_argument("--overlap-variant",type=int,choices=tuple(range(10)),default=0)
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    from anemoi.layers.attention.mpa.backends.hopper_native import load_hopper_native
    before = inventory()
    assert torch.cuda.get_device_capability() == (9,0)
    torch.manual_seed(43)
    torch.backends.cuda.matmul.allow_tf32 = False
    native = load_hopper_native(str(args.manifest.resolve()))
    if args.overlap_only and args.inline_cta_target!=3:parser.error("overlap uses a separate producer")
    if args.index_prefetch and ((args.overlap_only and args.overlap_variant<4) or args.inline_cta_target!=3):parser.error("index prefetch requires inline target3 or uniform overlap")
    if args.overlap_variant and not args.overlap_only:parser.error("overlap variant needs --overlap-only")
    operation = (lambda *a:native(*a,True,3,args.index_prefetch,args.overlap_variant)) if args.overlap_only else (lambda *a:native(*a,False,3,True)) if args.index_prefetch else (
        (lambda *a:native(*a,False,4)) if args.inline_cta_target==4 else native)
    stage_choices=((2,) if args.overlap_variant>=2 else (2,3)) if args.overlap_only else (1,2,3)
    producer_choices=((1,) if args.overlap_variant==7 else ((0,) if args.overlap_variant>=2 else (1,))) if args.overlap_only else ((0,) if args.inline_cta_target==4 or args.index_prefetch else (0,1,4))
    cases, resources = [], {}
    prefixes = (0,) if args.smoke else (0,1,64,65,129,1415)
    for d in ((128,) if args.smoke else (64,128)):
        for prefix in prefixes:
            for vb in ((3,) if args.smoke else (3,4)):
                values = bf16_fixture(prefix,d,.071,batch=1 if args.smoke else 2,video_blocks=vb)
                expected,expected_lse = oracle(values)
                for stages in stage_choices:
                    for order in (0,1):
                        for pw in producer_choices:
                            output,lse = operation(*values,stages,order,pw)
                            result = {"dimension":d,"prefix":prefix,"video_blocks":vb,"stages":stages,"order":order,"producer_warps":pw,
                                      **errors(output,lse,expected,expected_lse)}
                            print(json.dumps(result),flush=True)
                            cases.append(result)
                            if not result["output_pass"] or not result["lse_pass"]:
                                raise AssertionError(result)
                            key=f"D{d}_stages{stages}_producer{pw}"
                            if key not in resources:
                                info=torch.ops.draftattn_hopper_native.resources(values[0],stages,pw,args.overlap_only,args.inline_cta_target,args.index_prefetch,args.overlap_variant)
                                resources[key]=dict(zip(("registers_per_thread","static_shared_bytes","dynamic_shared_bytes",
                                                       "local_bytes_per_thread","threads_per_cta","estimated_resident_ctas"),info))
    edges=[]
    if not args.smoke:
        for d in (64,128):
            for scale in (.01,.3):
                values=list(bf16_fixture(65,d,scale,batch=2,video_blocks=4))
                # GQA, distinct batch extents, and a nonempty route whose every
                # selected block has zero valid Keys must all preserve semantics.
                values[1],values[2]=values[1][:,:1].contiguous(),values[2][:,:1].contiguous()
                values[5][0].zero_()
                values[5][1,::2]=1
                values[5][1,1::2]=0
                expected,expected_lse=oracle(values)
                for s in stage_choices:
                    for pw in producer_choices:
                        result={"dimension":d,"scale":scale,"stages":s,"producer_warps":pw,
                                **errors(*operation(*values,s,0,pw),expected,expected_lse)}
                        edges.append(result)
                        if not result["output_pass"] or not result["lse_pass"]:raise AssertionError(result)
    window_cases=[]
    if (args.index_prefetch or args.overlap_only) and not args.smoke:
        for d in (64,128):
            for count in (31,32,33,63,64,65,95,96,97):
                values=long_window_fixture(d,count)
                expected=oracle(values)
                for s in stage_choices:
                    result={"dimension":d,"count":count,"stages":s,**errors(*operation(*values,s,0,producer_choices[0]),*expected)}
                    window_cases.append(result)
                    if not result["output_pass"] or not result["lse_pass"]:raise AssertionError(result)
    graphs = {} if args.smoke else {f"stages{s}_order{o}_producer{pw}":graph_and_streams(
                                  lambda *a,pw=pw:operation(*a,pw),s,o,args.index_prefetch or args.overlap_only)
                                  for s in stage_choices for o in (0,1) for pw in producer_choices}
    record = {"scope":"native BF16 WGMMA/TMA mathematical and lifetime gate, not performance",
              "build":json.loads(args.manifest.read_text()),"script_sha256":file_hash(__file__),
              "gpu":torch.cuda.get_device_name(),"cases":cases,"edge_cases":edges,"graph_and_streams":graphs,
              "overlap":args.overlap_only,"overlap_variant":args.overlap_variant,"index_prefetch":args.index_prefetch,"window_boundary_cases":window_cases,
              "inline_cta_target":args.inline_cta_target,"compiled_resources":resources,"resource_note":"CUDA function attributes and occupancy model; not measured hardware counters",
              "reference":"FP32 QK, exact implicit-Prefix selection, valid-length masked softmax, FP32 PV and natural LSE",
              "occupancy_before":before,"occupancy_after":inventory()}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(record,indent=2)+"\n")
    if not all(x for r in graphs.values() for x in r.values()): raise SystemExit(1)
    print(json.dumps({"cases":len(cases),"graphs":graphs,"pass":True}),flush=True)


if __name__ == "__main__":
    with torch.inference_mode(): main()
