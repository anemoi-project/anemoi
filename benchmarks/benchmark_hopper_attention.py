"""Real raw H3 BF16 inputs: complete Attention comparison with exact route gate."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend,sdpa_kernel

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sparse_benchmark_utils import inventory,provenance,file_hash,one_call,alternating,kernel_profiles


def sampled_raw_reference(inputs,payload,output):
    q,k,v=inputs
    prefix=payload["prefix_tokens"];pb=(prefix+63)//64
    layout=payload["layout_indices"].reshape(-1,64).to(q.device)
    lengths=payload["layout_counts"]
    counts=payload["counts"][0]
    explicit=payload["indices"][0].to(q.device)
    valid=payload["valid_key_counts"][0].to(q.device)
    records=[]
    for h in sorted({0,q.size(2)//2,q.size(2)-1}):
        for row in sorted({0,layout.size(0)//2,layout.size(0)-1,int(counts[h].argmax())}):
            n=int(counts[h,row]);blocks=explicit[h,row,:n].long()
            offsets=torch.arange(64,device=q.device)[None,:]
            positions=torch.where(blocks[:,None]<pb,blocks[:,None]*64+offsets,
                layout[(blocks-pb).clamp_min(0)[:,None],offsets]+prefix)
            positions=positions[offsets<valid[blocks,None]]
            qt=layout[row,torch.tensor([0,min(31,int(lengths[row])-1)],device=q.device)]+prefix
            logits=q[0,qt,h].float()@k[0,positions,h].float().T*(q.size(-1)**-.5)
            expected=logits.softmax(-1).nan_to_num()@v[0,positions,h].float()
            actual=output[0,qt,h].float();diff=actual-expected
            record={"head":h,"query_block":row,"selected_blocks":n,"max_abs":diff.abs().max().item(),
                    "relative_l2":(diff.norm()/expected.norm().clamp_min(1e-12)).item(),
                    "pass":torch.allclose(actual,expected,atol=.08,rtol=.02)}
            records.append(record)
        if prefix:
            qt=torch.tensor([0,prefix-1],device=q.device)
            logits=q[0,qt,h].float()@k[0,:,h].float().T*(q.size(-1)**-.5)
            expected=logits.softmax(-1)@v[0,:,h].float()
            actual=output[0,qt,h].float()
            records.append({"head":h,"dense_prefix_queries":True,"max_abs":(actual-expected).abs().max().item(),
                            "pass":torch.allclose(actual,expected,atol=.08,rtol=.02)})
    if not all(r["pass"] for r in records):raise AssertionError(records)
    return records


def sampled_dense_reference(inputs,output):
    """All original Keys, no Sparse mask, bounded FP32 query/head samples."""
    q,k,v=inputs
    rows=torch.tensor(sorted({0,q.size(1)//2,q.size(1)-1}),device=q.device)
    records=[]
    for head in sorted({0,q.size(2)//2,q.size(2)-1}):
        logits=q[0,rows,head].float()@k[0,:,head].float().T*(q.size(-1)**-.5)
        expected=logits.softmax(-1)@v[0,:,head].float()
        actual=output[0,rows,head].float()
        records.append(dict(head=head,max_abs=(actual-expected).abs().max().item(),
            relative_l2=((actual-expected).norm()/expected.norm().clamp_min(1e-12)).item(),
            fp32_pass=torch.allclose(actual,expected,atol=.08,rtol=.02)))
    if not all(r["fp32_pass"] for r in records):raise AssertionError(records)
    return records


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--snapshot",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--repeats",type=int,default=9)
    parser.add_argument("--profile-repeats",type=int,default=1)
    parser.add_argument("--phase-repeats",type=int,default=0,help="separate interleaved component-event pass; under --nsys bounds capture to this pass")
    parser.add_argument("--nsys",action="store_true")
    parser.add_argument("--fa4-prefix-root",type=Path)
    parser.add_argument("--candidates",nargs="+",help="explicit subset of complete-Attention candidates; Dense controls are retained")
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    fa4_prefix_source=None
    fa4_fwd=None
    if args.fa4_prefix_root:
        os.environ["ANEMOI_FA4_PREFIX_ROOT"]=str(args.fa4_prefix_root.resolve(strict=True))
        from anemoi.layers.attention.mpa.backends.fa4_hopper_prefix import load_prefix_fa4,prefix_fa4_provenance
        fa4_fwd=load_prefix_fa4(os.environ["ANEMOI_FA4_PREFIX_ROOT"])
        fa4_prefix_source=prefix_fa4_provenance()
    from anemoi.layers.attention.mpa import executor
    from anemoi.layers.attention.mpa.backends.native_sparse import lower_explicit_metadata
    torch.backends.cuda.matmul.allow_tf32=False
    before=inventory()
    assert torch.cuda.get_device_capability()==(9,0)
    payload=torch.load(args.snapshot,map_location="cpu",mmap=True,weights_only=True)
    assert payload["raw_to_executed_packing_bitwise_equal"]
    assert payload["raw_input_dtype"]=="torch.bfloat16"
    inputs=[payload[name].cuda() for name in ("raw_query_bshd","raw_key_bshd","raw_value_bshd")]
    prefix=payload["prefix_tokens"];pb=(prefix+63)//64
    options=dict(prefix_tokens=prefix,video_shape=tuple(payload["video_shape"]),layer=0,query_block_size=64,
                 sparsity_ratio=.95,nvfp4_ratio=0.,int8_ratio=0.,fp16_ratio=1.,prefix_kv_precision="fp16",
                 prefix_query_precision="fp16",maxpool_weight=.2)
    base=dict(backend="hopper_native",mainloop="owned",producer_warps=0,stages=1,
              overlap=False,inline_cta_target=3,index_prefetch=False,overlap_variant=0,prefix_backend="flash",preparation="original",prefix_schedule="original",router="original")
    def candidate(**overrides):return {**base,**overrides}
    groups={"B0_bf16_input_fp16_inner":candidate(backend="legacy"),
            "C1_bf16_inline_stage1":candidate(),
            "C1_bf16_producer1_stage2":candidate(producer_warps=1,stages=2),
            "C1_bf16_overlap_stage2":candidate(producer_warps=1,stages=2,overlap=True),
            "cuDNN_bf16_same_peripherals":candidate(mainloop="cudnn"),
            "C1_bf16_inline_cta4_stage1":candidate(inline_cta_target=4),
            "C1_bf16_inline_stage1_cudnn_prefix":candidate(prefix_backend="cudnn"),
            "C1_bf16_index_prefetch_stage1":candidate(index_prefetch=True),
            "C1_bf16_early_rescale_stage2":candidate(producer_warps=1,stages=2,overlap=True,overlap_variant=1),
            "C1_bf16_inline_overlap_k1v2":candidate(stages=2,overlap=True,overlap_variant=2),
            "C1_bf16_inline_overlap_completion_sync":candidate(stages=2,overlap=True,overlap_variant=3),
            "C1_bf16_uniform_overlap":candidate(stages=2,overlap=True,overlap_variant=4),
            "C1_bf16_uniform_overlap_prefetch":candidate(stages=2,overlap=True,overlap_variant=4,index_prefetch=True),
            "C1_bf16_uniform_overlap_completion_prefetch":candidate(stages=2,overlap=True,overlap_variant=5,index_prefetch=True),
            "C1_bf16_uniform_overlap_unit_rescale_prefetch":candidate(stages=2,overlap=True,overlap_variant=6,index_prefetch=True),
            "C1_bf16_uniform_overlap_producer1_prefetch":candidate(stages=2,producer_warps=1,overlap=True,overlap_variant=7,index_prefetch=True)}
    for label,variant in (("reverse",8),("video_first",9),("stagger_issues",10)):
        groups[f"C1_bf16_uniform_overlap_{label}_prefetch"]=candidate(stages=2,overlap=True,overlap_variant=variant,index_prefetch=True)
    for source in ("C1_bf16_uniform_overlap_prefetch","cuDNN_bf16_same_peripherals"):
        groups[source+"_vector_prepare"]={**groups[source],"preparation":"vector_fused"}
    for source in ("C1_bf16_uniform_overlap_prefetch","cuDNN_bf16_same_peripherals",
                   "C1_bf16_uniform_overlap_prefetch_vector_prepare","cuDNN_bf16_same_peripherals_vector_prepare"):
        groups[source+"_defer_prefix"]={**groups[source],"prefix_schedule":"after_prepare"}
    if args.fa4_prefix_root:
        for source in ("C1_bf16_uniform_overlap_prefetch","cuDNN_bf16_same_peripherals",
                       "C1_bf16_uniform_overlap_prefetch_vector_prepare","cuDNN_bf16_same_peripherals_vector_prepare",
                       "C1_bf16_uniform_overlap_prefetch_vector_prepare_defer_prefix","cuDNN_bf16_same_peripherals_vector_prepare_defer_prefix"):
            groups[source+"_fa4_prefix"]={**groups[source],"prefix_backend":"fa4"}
    for source in tuple(groups):
        if groups[source]["backend"]=="hopper_native":
            groups[source+"_retained_scatter_router"]={**groups[source],"router":"retained_scatter"}
            groups[source+"_warp_pack_router"]={**groups[source],"router":"retained_scatter_warp_pack"}
    # Same pipeline and binary as each control; only the experimental Ragged
    # score-mask implementation changes. Never select it through a default.
    for source in tuple(groups):
        if groups[source]["mainloop"]=="owned" and groups[source]["overlap_variant"]==4:
            groups[source+"_mask_limit"]={**groups[source],"overlap_variant":11}
    groups["Final_cuDNN"]=candidate(backend="hopper_cudnn",mainloop="cudnn")
    if args.candidates:
        unknown=set(args.candidates)-groups.keys()
        if unknown:parser.error(f"unknown candidates: {sorted(unknown)}")
        groups={name:groups[name] for name in args.candidates}
    def run(group):
        config=groups[group]
        if config["backend"]=="hopper_cudnn":
            # Exercise installed profile defaults, independent of environment
            # mutations made by the explicit historical candidates below.
            with patch.dict(os.environ,{"ANEMOI_SPARSE_BACKEND":"auto"}):
                for key in ("ANEMOI_FP16_PREPARATION","ANEMOI_HOPPER_PREPARATION","ANEMOI_HOPPER_ROUTER",
                            "ANEMOI_PREFIX_SDPA_BACKEND","ANEMOI_HOPPER_PREFIX_SCHEDULE"):
                    os.environ.pop(key,None)
                return executor.execute_ragged_attention(*inputs,**options)
        os.environ.update(ANEMOI_SPARSE_BACKEND=config["backend"],ANEMOI_FP16_PREPARATION="native",
                          ANEMOI_HOPPER_PREPARATION=config["preparation"],ANEMOI_HOPPER_MAINLOOP=config["mainloop"],ANEMOI_HOPPER_PRODUCER_WARPS=str(config["producer_warps"]),
                          ANEMOI_HOPPER_STAGES=str(config["stages"]),ANEMOI_HOPPER_ORDER="0",
                          ANEMOI_HOPPER_OVERLAP="1" if config["overlap"] else "0",
                          ANEMOI_HOPPER_INLINE_CTA_TARGET=str(config["inline_cta_target"]),
                          ANEMOI_HOPPER_INDEX_PREFETCH="1" if config["index_prefetch"] else "0",
                          ANEMOI_HOPPER_OVERLAP_VARIANT=str(config["overlap_variant"]),
                          ANEMOI_PREFIX_SDPA_BACKEND=config["prefix_backend"],ANEMOI_HOPPER_PREFIX_SCHEDULE=config["prefix_schedule"],
                          ANEMOI_HOPPER_ROUTER=config["router"])
        return executor.execute_ragged_attention(*inputs,**options)
    calls={name:(lambda name=name:run(name)) for name in groups}
    record={"scope":"complete Attention from actual raw H3 BF16 inputs to BSHD output; not generation",
            "snapshot":str(args.snapshot),"snapshot_sha256":file_hash(args.snapshot),"origin":payload["provenance"],
            "shape":list(inputs[0].shape),"input_dtype":"BF16","options":options,
            "occupancy_before":before,"provenance":provenance(ROOT),"first_call":{},"sampled_fp32_reference":{},
            "route_matches_capture":{},"backend_rejections":{}}
    record["fa4_prefix_source"]=fa4_prefix_source
    record["candidate_configuration"]=groups
    route_fn=executor._route_sm89_probability
    captured={}
    def route_gate(*a,**kw):
        route=route_fn(*a,**kw)
        metadata=lower_explicit_metadata(route.block_ids,route.fp16_counts,pb)
        counts=metadata.counts.cpu();ids=metadata.indices.cpu()
        active=torch.arange(ids.size(-1))[None,None,None,:]<counts[...,None]
        captured["equal"]=torch.equal(counts,payload["counts"]) and torch.equal(ids[active],payload["indices"][active])
        return route
    for name,call in calls.items():
        with patch.object(executor,"_route_sm89_probability",side_effect=route_gate):
            (out),timing=one_call(call)
        assert captured["equal"],f"{name} changed original recorded router selections"
        record["route_matches_capture"][name]=True
        record["first_call"][name]=timing
        record["sampled_fp32_reference"][name]=sampled_raw_reference(inputs,payload,out)
        del out
        print(json.dumps({"stage":"reference_pass","candidate":name,**timing}),flush=True)
    # Full Dense uses all original Keys, without sparse metadata or padding.
    # Both established optimized Torch backends are measured; report both.
    dense_calls={}
    for name,backend in (("Dense_BF16_torch_flash",SDPBackend.FLASH_ATTENTION),
                         ("Dense_BF16_torch_cudnn",SDPBackend.CUDNN_ATTENTION)):
        def dense(backend=backend):
            with sdpa_kernel(backend):
                return F.scaled_dot_product_attention(*(x.transpose(1,2) for x in inputs)).transpose(1,2).contiguous()
        dense_calls[name]=dense
    if fa4_fwd is not None:
        def dense_fa4():
            return fa4_fwd(*inputs,softmax_scale=inputs[0].size(-1)**-.5,
                           _arch=90,num_splits=1,return_lse=False)[0].contiguous()
        dense_calls["Dense_BF16_fa4_sm90"]=dense_fa4
    record["dense_sampled_fp32_reference"]={}
    for name,dense in dense_calls.items():
        try:out,timing=one_call(dense)
        except Exception as exc:
            record["backend_rejections"][name]=str(exc)
            continue
        record["dense_sampled_fp32_reference"][name]=sampled_dense_reference(inputs,out)
        del out
        calls[name]=dense;record["first_call"][name]=timing
    for call in calls.values():
        for _ in range(2):out=call();del out
    record["timings"]=alternating(calls,args.repeats)
    # Nsight Systems and torch.profiler cannot both own a CUPTI subscriber.
    record["profiles"]=kernel_profiles(calls,args.profile_repeats) if args.profile_repeats and not args.nsys else {}
    record["torch_profile_note"]="disabled under Nsight Systems to avoid competing CUPTI subscribers" if args.nsys else "separate Torch profiling pass"
    dense_times={k:v["median_event_span_ms"] for k,v in record["timings"].items() if k.startswith("Dense_")}
    best_dense=min(dense_times,key=dense_times.get)
    record["dense_denominator"]=best_dense
    record["bf16_same_card_attention_speedups"]={k:dense_times[best_dense]/v["median_event_span_ms"]
        for k,v in record["timings"].items() if k in groups and groups[k]["backend"] in ("hopper_native","hopper_cudnn")}
    record["dtype_note"]="B0 consumes BF16 model inputs but packs/executes FP16 internally. C1/cuDNN BF16 groups keep BF16 operands. Do not call their ratio pure same-arithmetic kernel optimization."
    # Keep completed normal measurements even if an optional profiling pass
    # fails. A partial record is explicitly distinguished from final success.
    if args.phase_repeats:
        with args.output.with_suffix(".timings.json").open("x") as saved:
            json.dump({**record,"status":"TIMINGS_COMPLETE_COMPONENT_PROFILE_PENDING"},saved,indent=2)
            saved.write("\n")
    if args.phase_repeats:
        from attention_phase_profile import profile_attention_components
        if args.nsys:
            torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStart()
        record["component_event_profile"]=profile_attention_components(
            {name:call for name,call in calls.items() if name in groups},args.phase_repeats)
        if args.nsys:
            torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStop()
    elif args.nsys:
        torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStart()
        for name,call in calls.items():
            torch.cuda.nvtx.range_push(name);out=call();torch.cuda.nvtx.range_pop();del out
        torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStop()
    record["occupancy_after"]=inventory()
    if os.environ.get("ANEMOI_HOPPER_NATIVE_MANIFEST"):
        record["native_manifest"]=json.loads(Path(os.environ["ANEMOI_HOPPER_NATIVE_MANIFEST"]).read_text())
    from anemoi.layers.attention.mpa.hopper_runtime import artifact_path
    record["peripheral_manifest"]=json.loads(Path(artifact_path("peripheral")).read_text())
    if any(g["router"]!="original" or g["backend"]=="hopper_cudnn" for g in groups.values()):
        record["router_manifest"]=json.loads(Path(artifact_path("router")).read_text())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps({"median_ms":{k:v["median_event_span_ms"] for k,v in record["timings"].items()},
                      "speedups":record["bf16_same_card_attention_speedups"]},indent=2),flush=True)


if __name__=="__main__":
    with torch.inference_mode():main()
