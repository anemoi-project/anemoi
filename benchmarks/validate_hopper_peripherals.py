"""Gate BF16 fused packing and assembly against layout truth and original pools."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sparse_benchmark_utils import inventory,file_hash
from anemoi.layers.attention.mpa.backends.hopper_peripherals import load_hopper_peripherals
from anemoi.layers.attention.mpa.layout import materialize_ragged_2d_layout


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--legacy-binary",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--vector-fused",action="store_true")
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    before=inventory()
    torch.manual_seed(43)
    assert torch.cuda.get_device_capability()==(9,0)
    torch.ops.load_library(str(args.legacy_binary.resolve()))
    operations=load_hopper_peripherals(str(args.manifest.resolve()))
    prepare=operations.prepare_vector if args.vector_fused else operations.prepare
    shape=(3,7,19)
    layout=materialize_ragged_2d_layout(torch.device("cuda"),frames=shape[0],height=shape[1],width=shape[2],logical_block=64,enable_anchors=False)
    cases=[]
    for d in (64,128):
        for prefix in (0,1,64,65,129,1415):
            q,k,v=[torch.randn(2,prefix+3*7*19,2,d,device="cuda",dtype=torch.bfloat16).permute(0,2,1,3) for _ in range(3)]
            for maxpool in (False,True):
                inputs=(q,k,v,layout.indices,layout.slot_valid,layout.counts,prefix)
                prepared=prepare(*inputs,maxpool)
                old=torch.ops.mixed_attention.prepare_h3_sm89_int8_operands(*inputs,64,False,maxpool,False)
                pool_equal=all(torch.equal(prepared[i],old[i]) for i in (0,1,12,13))
                pb=(prefix+63)//64
                expected=[]
                for i,x in enumerate((q,k,v)):
                    video=x[:,:,prefix:].index_select(2,layout.indices.reshape(-1)).masked_fill(~layout.slot_valid.reshape(1,1,-1,1),0)
                    if i:
                        p=torch.zeros((2,2,pb*64,d),device="cuda",dtype=torch.bfloat16)
                        p[:,:,:prefix].copy_(x[:,:,:prefix]);video=torch.cat((p,video),dim=2)
                    expected.append(video)
                packing_equal=all(torch.equal(a,b) for a,b in zip(prepared[2:5],expected))
                no_quantization=all(prepared[i].numel()==0 for i in (5,6,7,8,9,10,11))
                video_out=torch.randn_like(prepared[2])
                prefix_out=q[:,:,:prefix]
                counts=torch.arange(layout.counts.numel(),device="cuda",dtype=torch.int32).remainder(3).expand(2,2,-1).contiguous()
                zero_counts=torch.zeros_like(counts)
                assembled=operations.assemble(prefix_out,video_out,layout.inverse,zero_counts,counts,None,64)
                completed=video_out.masked_fill(counts.eq(0).repeat_interleave(64,dim=2).unsqueeze(-1),0)
                expected_output=torch.cat((prefix_out,completed.index_select(2,layout.inverse)),dim=2).transpose(1,2).contiguous()
                assembly_equal=torch.equal(assembled,expected_output)
                case={"dimension":d,"prefix":prefix,"maxpool":maxpool,"pools_bitwise":pool_equal,
                      "bf16_packing_exact":packing_equal,"no_lowbit_payload":no_quantization,"bf16_assembly_exact":assembly_equal}
                print(json.dumps(case),flush=True);cases.append(case)
                if not all((pool_equal,packing_equal,no_quantization,assembly_equal)):raise AssertionError(case)
    graph=torch.cuda.CUDAGraph()
    for _ in range(2):warm=prepare(*inputs,True)
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):captured=prepare(*inputs,True)
    q.mul_(.7);k.mul_(.8);v.mul_(.9)
    graph.replay();eager=prepare(*inputs,True)
    graph_equal=all(torch.equal(a,b) for a,b in zip(captured,eager))
    current=torch.cuda.current_stream();streams=[torch.cuda.Stream() for _ in range(2)]
    outputs=[]
    for stream in streams:
        stream.wait_stream(current)
        with torch.cuda.stream(stream):outputs.append(prepare(*inputs,True))
    for stream in streams:current.wait_stream(stream)
    stream_equal=all(torch.equal(a,b) for out in outputs for a,b in zip(out,eager))
    if not graph_equal or not stream_equal:raise AssertionError("preparation graph/stream mismatch")
    record={"scope":"peripheral mathematical gate, not complete Attention or performance", "cases":cases,"vector_fused":args.vector_fused,"graph_bitwise":graph_equal,"two_stream_bitwise":stream_equal,
            "manifest":json.loads(args.manifest.read_text()),"legacy_sha256":file_hash(args.legacy_binary),
            "occupancy_before":before,"occupancy_after":inventory()}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":
    with torch.inference_mode():main()
