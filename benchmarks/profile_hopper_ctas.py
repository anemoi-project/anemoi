"""Opt-in GPU-globaltimer CTA intervals; never hardware utilization counters.

Runs a separate compiled diagnostic specialization, checks unchanged output/LSE,
and measures its perturbation against the uninstrumented variant in alternating
calls. Raw intervals remain beside the remote evidence, not in chat or reports.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sparse_benchmark_utils import inventory,implicit_prefix_indices,alternating,file_hash,sampled_reference,one_call


def summarize_intervals(timing,counts,heads,rows):
    a=timing.numpy()
    if not np.array_equal(a[:,3],counts.reshape(-1).numpy()):
        raise AssertionError("diagnostic changed/lost logical row Counts")
    if not np.all((a[:,0]>0)&(a[:,1]>a[:,0])&(a[:,2]>=0)):
        raise AssertionError("missing or invalid CTA interval")
    begin=int(a[:,0].min());end=int(a[:,1].max());span=end-begin
    duration=(a[:,1]-a[:,0])/1000.
    sms=np.unique(a[:,2])
    last_exits=np.array([a[a[:,2]==sm,1].max() for sm in sms])
    quantiles=(0,.1,.5,.9,.99,1)
    active={}
    for fraction in (.9,.95,.99,.995):
        point=begin+span*fraction
        active[str(fraction)]=int(np.unique(a[(a[:,0]<=point)&(a[:,1]>=point),2]).size)
    return {
        "observed_ctas":len(a),"observed_sms":len(sms),"interval_envelope_ms":span/1e6,
        "cta_elapsed_us_quantiles":dict(zip(map(str,quantiles),np.quantile(duration,quantiles).tolist())),
        "elapsed_us_per_selected_block_quantiles":dict(zip(map(str,quantiles),np.quantile(duration/np.maximum(a[:,3],1),quantiles).tolist())),
        "counts_elapsed_pearson":float(np.corrcoef(a[:,3],duration)[0,1]) if np.std(a[:,3]) and np.std(duration) else None,
        "last_sm_exit_after_median_sm_exit_ms":float((end-np.median(last_exits))/1e6),
        "last_sm_exit_after_median_fraction":float((end-np.median(last_exits))/span),
        "sms_with_a_timestamped_cta_at_envelope_fraction":active,
        "per_head_mean_elapsed_us":duration.reshape(heads,rows).mean(1).tolist(),
        "scope":"CTA entry-to-thread0-completion elapsed intervals, including waits; resident CTA intervals do not measure executing warps or SM/Tensor Core utilization",
    }


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--snapshot",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--prefix-tokens",type=int,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--repeats",type=int,default=15)
    parser.add_argument("--trace-repeats",type=int,default=3)
    args=parser.parse_args()
    raw_path=args.output.with_suffix(".cta.pt")
    if args.output.exists() or raw_path.exists():raise FileExistsError(args.output)
    from anemoi.layers.attention.mpa.backends.hopper_native import load_hopper_native
    from anemoi.layers.attention.mpa.backends.native_sparse import ExplicitBlockMetadata
    before=inventory()
    assert torch.cuda.get_device_capability()==(9,0)
    payload=torch.load(args.snapshot,map_location="cpu",mmap=True,weights_only=True)
    q,k,v=[payload[n].cuda().bfloat16() for n in ("query","key","value")]
    assert q.size(0)==1,"this diagnostic summary currently handles one captured batch"
    counts=payload["counts"].cuda();valid=payload["valid_key_counts"].cuda()
    explicit=ExplicitBlockMetadata(payload["indices"].cuda(),counts)
    if args.prefix_tokens<0:raise ValueError("negative Prefix length")
    if "prefix_tokens" in payload and int(payload["prefix_tokens"])!=args.prefix_tokens:
        raise ValueError("explicit Prefix length differs from captured metadata")
    prefix=(args.prefix_tokens+63)//64
    ids=implicit_prefix_indices(explicit,prefix)
    native=load_hopper_native(str(args.manifest.resolve()))
    heads,rows=counts.shape[1:]
    workspaces={order:torch.empty((counts.numel(),4),device="cuda",dtype=torch.int64) for order in (0,1)}
    def execute(order,trace=False):
        return native(q,k,v,ids,counts,valid,float(payload["softmax_scale"]),prefix,2,order,0,True,3,True,4,
                      workspaces[order] if trace else None)
    references={}
    for order in (0,1):
        expected=execute(order);actual=execute(order,True)
        if not all(torch.equal(a,b) for a,b in zip(expected,actual)):
            raise AssertionError("CTA timestamps changed output or natural LSE")
        references[str(order)]=sampled_reference(q,k,v,explicit,valid,float(payload["softmax_scale"]),*actual)
        del expected,actual
    calls={f"order{order}_{'traced' if trace else 'plain'}":(lambda order=order,trace=trace:execute(order,trace))
           for order in (0,1) for trace in (False,True)}
    for op in calls.values():
        for _ in range(2):result=op();del result
    timings=alternating(calls,args.repeats)
    intervals={};raw={};capture_timings={};cpu_counts=counts.cpu()
    for repeat in range(args.trace_repeats):
        for order in ((0,1) if repeat%2==0 else (1,0)):
            result,call_timing=one_call(lambda:execute(order,True));del result
            timing=workspaces[order].cpu()
            key=f"order{order}_repeat{repeat}"
            raw[key]=timing;capture_timings[key]=call_timing
    # NumPy summaries can keep the GPU idle long enough to change clocks.
    # Complete the short capture burst before any CPU statistical analysis.
    for key,timing in raw.items():intervals[key]=summarize_intervals(timing,cpu_counts,heads,rows)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    torch.save(raw,raw_path)
    record={"scope":"separate instrumented scheduling diagnostic, not a new performance winner or hardware-counter profile",
            "snapshot":str(args.snapshot),"snapshot_sha256":file_hash(args.snapshot),
            "prefix_tokens":args.prefix_tokens,"replay_dtype":"BF16",
            "build":json.loads(args.manifest.read_text()),"script_sha256":file_hash(__file__),
            "occupancy_before":before,"occupancy_after":inventory(),
            "timings":timings,"sampled_fp32_reference":references,"intervals":intervals,
            "capture_call_timings":capture_timings,
            "raw_intervals":str(raw_path),"raw_intervals_sha256":file_hash(raw_path),
            "diagnostic_to_plain_median_span_ratio":{str(order):timings[f"order{order}_traced"]["median_event_span_ms"]/
                timings[f"order{order}_plain"]["median_event_span_ms"] for order in (0,1)}}
    with args.output.open("x") as stream:json.dump(record,stream,indent=2);stream.write("\n")
    print(json.dumps({"event_ms":{k:v["median_event_span_ms"] for k,v in timings.items()},
        "perturbation":record["diagnostic_to_plain_median_span_ratio"],
        "tail_fractions":{k:v["last_sm_exit_after_median_fraction"] for k,v in intervals.items()}},indent=2))


if __name__=="__main__":
    with torch.inference_mode():main()
