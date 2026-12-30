"""Validate the default SM90 profile, complete graph replay and stream isolation."""
import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sparse_benchmark_utils import inventory,provenance
from validate_integrated_sparse import mathematical_reference


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--head-dimension",type=int,choices=(64,128),default=128)
    args=parser.parse_args()
    dimension=args.head_dimension
    if args.output.exists():raise FileExistsError(args.output)
    from anemoi.layers.attention.mpa import executor
    from anemoi.layers.attention.mpa.backends import native_sparse
    from anemoi.layers.attention.mpa.layout import materialize_ragged_2d_layout
    assert torch.cuda.get_device_capability()==(9,0)
    before=inventory()
    torch.manual_seed(43)
    calls=0
    route_holder={}
    original_sparse=native_sparse.cudnn_sparse_attention
    original_router=executor._route_sm89_probability
    def sparse(*a,**kw):
        nonlocal calls
        calls+=1
        return original_sparse(*a,**kw)
    def capture(*a,**kw):
        route=original_router(*a,**kw)
        route_holder["route"]=(route.block_ids.clone(),route.fp16_counts.clone())
        return route
    records=[]
    options=dict(video_shape=(1,24,42),layer=0,query_block_size=64,sparsity_ratio=.95,
                 nvfp4_ratio=0.,int8_ratio=0.,fp16_ratio=1.,prefix_kv_precision="fp16",prefix_query_precision="fp16")
    with patch.object(native_sparse,"cudnn_sparse_attention",sparse), \
         patch.object(executor,"_route_sm89_probability",capture):
        for prefix in (0,1,64,65,129,1415):
            inputs=[torch.randn(1,prefix+1008,2,dimension,device="cuda",dtype=torch.bfloat16)*.1 for _ in range(3)]
            for block in range((prefix+63)//64):
                inputs[2][:,block*64:min(prefix,(block+1)*64)]+=block*3
            layout=materialize_ragged_2d_layout("cuda:0",frames=1,height=24,width=42,logical_block=64)
            for weight in (0.,.2):
                kwargs=dict(options,prefix_tokens=prefix,maxpool_weight=weight)
                with patch.dict(os.environ,{"ANEMOI_SPARSE_BACKEND":"legacy","ANEMOI_FP16_PREPARATION":"native"}):
                    executor.execute_ragged_attention(*inputs,**kwargs)
                legacy_route=route_holder["route"]
                expected=mathematical_reference(*inputs,prefix,layout,legacy_route)
                with patch.dict(os.environ,{"ANEMOI_SPARSE_BACKEND":"auto"}):
                    actual=executor.execute_ragged_attention(*inputs,**kwargs)
                final_route=route_holder["route"]
                item=dict(dimension=dimension,prefix=prefix,maxpool_weight=weight,
                          exact_ids_counts=all(torch.equal(a,b) for a,b in zip(legacy_route,final_route)),
                          fp32_pass=torch.allclose(actual.float(),expected,atol=.08,rtol=.02),
                          max_abs=(actual.float()-expected).abs().max().item())
                records.append(item)
                if not item["exact_ids_counts"] or not item["fp32_pass"]:raise AssertionError(item)
                print(json.dumps(item),flush=True)
        kwargs=dict(options,prefix_tokens=65,maxpool_weight=.2)
        inputs=[torch.randn(1,1073,2,dimension,device="cuda",dtype=torch.bfloat16)*.1 for _ in range(3)]
        def run(tensors=inputs):return executor.execute_ragged_attention(*tensors,**kwargs)
        with patch.dict(os.environ,{"ANEMOI_SPARSE_BACKEND":"auto"}):
            for _ in range(3):run()
            torch.cuda.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured=run()
            old_ids,old_counts=[x.clone() for x in route_holder["route"]]
            inputs[0].normal_(std=.2);inputs[1].normal_(std=.2);inputs[2].add_(1.)
            graph.replay();torch.cuda.synchronize()
            graph_route=tuple(x.clone() for x in route_holder["route"])
            graph_output=captured.clone()
            expected=run()
            graph_check=dict(output_equal=torch.equal(graph_output,expected),
                             route_equal=all(torch.equal(a,b) for a,b in zip(graph_route,route_holder["route"])),
                             route_changed=not all(torch.equal(a,b) for a,b in zip((old_ids,old_counts),graph_route)))
            if not all(graph_check.values()):raise AssertionError(graph_check)
            other=[x.clone() for x in inputs];other[2].add_(2.)
            stream1,stream2=torch.cuda.Stream(),torch.cuda.Stream()
            stream1.wait_stream(torch.cuda.current_stream());stream2.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream1):first=run(inputs)
            with torch.cuda.stream(stream2):second=run(other)
            torch.cuda.current_stream().wait_stream(stream1);torch.cuda.current_stream().wait_stream(stream2)
            stream_check=dict(first_equal=torch.equal(first,run(inputs)),second_equal=torch.equal(second,run(other)),
                              outputs_distinct=not torch.equal(first,second))
            if not all(stream_check.values()):raise AssertionError(stream_check)
    result=dict(scope="default optimized complete Attention, exact Router, FP32, dynamic full-pipeline CUDA Graph and streams; not model generation",
                head_dimension=dimension,cases=records,graph=graph_check,streams=stream_check,actual_cudnn_python_calls=calls,
                no_owned_native_library_loaded=not any("draftattn_hopper_native" in str(x) for x in torch.ops.loaded_libraries),
                provenance=provenance(ROOT),occupancy_before=before,occupancy_after=inventory())
    if not calls or not result["no_owned_native_library_loaded"]:raise AssertionError("wrong sparse backend")
    with args.output.open("x") as out:json.dump(result,out,indent=2);out.write("\n")
    print(json.dumps(dict(cases=len(records),graph=graph_check,streams=stream_check,cudnn_calls=calls)),flush=True)


if __name__=="__main__":
    with torch.inference_mode():main()
