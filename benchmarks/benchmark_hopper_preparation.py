"""Isolate preparation on real raw BF16 operands, without Prefix contention."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sparse_benchmark_utils import inventory,file_hash,alternating,kernel_profiles


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--snapshot",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--repeats",type=int,default=31)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    from anemoi.layers.attention.mpa.backends.hopper_peripherals import load_hopper_peripherals
    from anemoi.layers.attention.mpa.layout import materialize_ragged_2d_layout
    before=inventory()
    assert torch.cuda.get_device_capability()==(9,0)
    payload=torch.load(args.snapshot,map_location="cpu",mmap=True,weights_only=True)
    inputs=[payload[n].cuda().transpose(1,2) for n in ("raw_query_bshd","raw_key_bshd","raw_value_bshd")]
    assert all(t.dtype==torch.bfloat16 for t in inputs)
    shape=payload["video_shape"]
    layout=materialize_ragged_2d_layout(inputs[0].device,frames=shape[0],height=shape[1],width=shape[2],logical_block=64)
    arguments=(*inputs,layout.indices,layout.slot_valid,layout.counts,int(payload["prefix_tokens"]),True)
    ops=load_hopper_peripherals(str(args.manifest.resolve()))
    calls={"original":lambda:ops.prepare(*arguments),"vector_fused":lambda:ops.prepare_vector(*arguments)}
    old,new=calls["original"](),calls["vector_fused"]()
    equal=[torch.equal(a,b) for a,b in zip(old,new)]
    if not all(equal):raise AssertionError(f"production preparation mismatch: {equal}")
    del old,new
    for op in calls.values():
        for _ in range(3):result=op();del result
    timings=alternating(calls,args.repeats)
    profiles=kernel_profiles(calls,3)
    memory={}
    for name,op in calls.items():
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        baseline=torch.cuda.memory_allocated()
        result=op();torch.cuda.synchronize()
        memory[name]=dict(allocated_result_bytes=torch.cuda.memory_allocated()-baseline,
            peak_increment_bytes=torch.cuda.max_memory_allocated()-baseline)
        del result
    record=dict(scope="preparation only, real raw BF16, no concurrent Dense Prefix; not Attention E2E",
        snapshot=str(args.snapshot),snapshot_sha256=file_hash(args.snapshot),
        build=json.loads(args.manifest.read_text()),script_sha256=file_hash(__file__),
        shapes=[list(t.shape) for t in inputs],strides=[list(t.stride()) for t in inputs],
        original_tuple_bitwise_equal=equal,timings=timings,gpu_profiles=profiles,memory=memory,
        occupancy_before=before,occupancy_after=inventory())
    with args.output.open("x") as stream:json.dump(record,stream,indent=2);stream.write("\n")
    print(json.dumps(dict(event_ms={k:v["median_event_span_ms"] for k,v in timings.items()},
        compute_ms={k:v["median_gpu_compute_ms"] for k,v in profiles.items()},memory=memory)))


if __name__=="__main__":
    with torch.inference_mode():main()
