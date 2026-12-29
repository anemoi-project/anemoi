"""FP32 dense mathematical gate for the explicitly pinned FA4 SM90 Prefix."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sparse_benchmark_utils import inventory,file_hash
from anemoi.layers.attention.mpa.backends.fa4_hopper_prefix import (
    fa4_hopper_dense_prefix,load_prefix_fa4,prefix_fa4_provenance)


def oracle(q,k,v):
    scores=q.transpose(1,2).float()@k.transpose(1,2).float().transpose(-1,-2)*(q.size(-1)**-.5)
    return scores.softmax(-1)@v.transpose(1,2).float()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--fa4-root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    os.environ["ANEMOI_FA4_PREFIX_ROOT"]=str(args.fa4_root.resolve(strict=True))
    before=inventory()
    load_prefix_fa4(os.environ["ANEMOI_FA4_PREFIX_ROOT"])
    torch.manual_seed(43)
    torch.backends.cuda.matmul.allow_tf32=False
    cases=[]
    for d in (64,128):
        for prefix in (1,64,65,129,1415):
            full=[torch.randn(2,prefix+399,2,d,device="cuda",dtype=torch.bfloat16) for _ in range(3)]
            inputs=(full[0][:,:prefix],full[1],full[2])
            actual=fa4_hopper_dense_prefix(*inputs);expected=oracle(*inputs)
            delta=actual.float()-expected
            result=dict(dimension=d,prefix=prefix,relative_l2=(delta.norm()/expected.norm()).item(),
                max_abs=delta.abs().max().item(),output_pass=torch.allclose(actual.float(),expected,atol=.04,rtol=.02))
            cases.append(result)
            if not result["output_pass"]:raise AssertionError(result)
    for _ in range(2):warm=fa4_hopper_dense_prefix(*inputs)
    torch.cuda.synchronize();graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):captured=fa4_hopper_dense_prefix(*inputs)
    for t in full:t.mul_(.7)
    graph.replay();eager=fa4_hopper_dense_prefix(*inputs)
    graph_equal=torch.equal(captured,eager)
    current=torch.cuda.current_stream();streams=[torch.cuda.Stream() for _ in range(2)]
    outputs=[]
    for stream in streams:
        stream.wait_stream(current)
        with torch.cuda.stream(stream):outputs.append(fa4_hopper_dense_prefix(*inputs))
    for stream in streams:current.wait_stream(stream)
    streams_equal=all(torch.equal(a,eager) for a in outputs)
    if not graph_equal or not streams_equal:raise AssertionError("FA4 Prefix graph/stream mismatch")
    record=dict(scope="Dense Prefix mathematical/lifetime gate; not Attention performance",source=prefix_fa4_provenance(),
        cases=cases,graph_bitwise=graph_equal,two_stream_bitwise=streams_equal,script_sha256=file_hash(__file__),
        occupancy_before=before,occupancy_after=inventory(),pass_gate=True)
    with args.output.open("x") as stream:json.dump(record,stream,indent=2);stream.write("\n")
    print(json.dumps(dict(cases=len(cases),graph=graph_equal,streams=streams_equal,pass_gate=True)))


if __name__=="__main__":
    with torch.inference_mode():main()
