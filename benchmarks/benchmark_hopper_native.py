"""Real-input BF16 Hopper screening; includes required dynamic ABI conversions."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import traceback

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sparse_benchmark_utils import (inventory,file_hash,implicit_prefix_indices,
    one_call,alternating,kernel_profiles,sampled_reference)
from hopper_benchmark_backends import materialize_explicit,fa4_calls


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--snapshot",type=Path,required=True)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--heads",type=int)
    parser.add_argument("--prefix",type=int,default=1415)
    parser.add_argument("--repeats",type=int,default=9)
    parser.add_argument("--profile-repeats",type=int,default=3)
    parser.add_argument("--external",action="store_true")
    parser.add_argument("--audit-cudnn-specializations",action="store_true",help="isolated source-feature ablations, no installed-source changes")
    parser.add_argument("--audit-cudnn-lean-components",type=Path,help="immutable source-copy directory; separate lean Mask and conditional O-rescale")
    parser.add_argument("--fa4-root",type=Path)
    parser.add_argument("--fa4-block-mask",action="store_true",help="add isolated SM90 block-valid mask candidates")
    parser.add_argument("--fa4-register-budget",action="store_true",help="add blockmask candidates with legal full-WG MMA224/producer24 budgets")
    parser.add_argument("--legacy-binary",type=Path)
    parser.add_argument("--port-binary",type=Path)
    parser.add_argument("--nsys",action="store_true")
    parser.add_argument("--candidates",nargs="+",help="explicit subset of verified candidate names")
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    from anemoi.layers.attention.mpa.backends.hopper_native import load_hopper_native
    from anemoi.layers.attention.mpa.backends.native_sparse import ExplicitBlockMetadata,cudnn_sparse_attention,fastvideo_hopper_sparse_attention
    before=inventory()
    assert torch.cuda.get_device_capability()==(9,0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.reset_peak_memory_stats()
    payload=torch.load(args.snapshot,map_location="cpu",weights_only=True,mmap=True)
    total_heads=payload["query"].size(1)
    heads=args.heads or total_heads
    if not 1<=heads<=total_heads:parser.error("invalid head subset")
    tensors,representable=[],{}
    for name in ("query","key","value"):
        original=payload[name][:,:heads].contiguous().cuda()
        operand=original.bfloat16()
        representable[name]=torch.equal(original,operand.to(original.dtype))
        tensors.append(operand)
        del original
    q,k,v=tensors
    explicit=payload["indices"][:,:heads].contiguous().cuda()
    counts=payload["counts"][:,:heads].contiguous().cuda()
    valid=payload["valid_key_counts"].cuda()
    scale=payload["softmax_scale"]
    prefix=(args.prefix+63)//64
    reference_metadata=ExplicitBlockMetadata(explicit,counts)
    ids=implicit_prefix_indices(reference_metadata,prefix)
    native=load_hopper_native(str(args.manifest.resolve()))
    record={"scope":"frozen real capture replay, BF16 inputs/output; dynamic required ABI preparation included; not full Attention E2E or generation",
            "source_root":str(ROOT),"snapshot":str(args.snapshot),"snapshot_sha256":file_hash(args.snapshot),
            "origin":payload["provenance"],"query_shape":list(q.shape),"key_shape":list(k.shape),
            "captured_heads":total_heads,"selected_first_heads":heads,"full_production_tp1":heads==total_heads,
            "capture_operand_dtype":str(payload["query"].dtype),"replay_operand_dtype":"BF16",
            "capture_values_exactly_representable_in_bf16":representable,
            "bf16_provenance_note":"Explicit new BF16 replay group. Lossless round-trip, when true, proves value representability; it does not prove the unrecorded original model input dtype.",
            "scale":scale,"prefix_blocks":prefix,"build":json.loads(args.manifest.read_text()),
            "script_sha256":file_hash(__file__),"occupancy_before":before,
            "counts_min_mean_max":[counts.min().item(),counts.float().mean().item(),counts.max().item()],
            "candidate_rejections":{},"first_call":{},"sampled_fp32_reference":{}}
    calls={f"C1_stages{s}_order{o}_producer{pw}":(lambda s=s,o=o,pw=pw:native(q,k,v,ids,counts,valid,scale,prefix,s,o,pw))
           for s in (1,2,3) for o in (0,1) for pw in (0,1,4)}
    calls.update({f"C1_overlap_stages{s}_order{o}":(lambda s=s,o=o:native(q,k,v,ids,counts,valid,scale,prefix,s,o,1,True))
                  for s in (2,3) for o in (0,1)})
    calls.update({f"C1_inline_cta4_stages{s}_order{o}":(lambda s=s,o=o:native(q,k,v,ids,counts,valid,scale,prefix,s,o,0,False,4))
                  for s in (1,2,3) for o in (0,1)})
    calls.update({f"C1_index_prefetch_stages{s}_order{o}":(lambda s=s,o=o:native(q,k,v,ids,counts,valid,scale,prefix,s,o,0,False,3,True))
                  for s in (1,2,3) for o in (0,1)})
    calls.update({f"C1_early_rescale_stages{s}_order{o}":(lambda s=s,o=o:native(q,k,v,ids,counts,valid,scale,prefix,s,o,1,True,3,False,1))
                  for s in (2,3) for o in (0,1)})
    calls.update({f"C1_inline_overlap_k1v2_order{o}":(lambda o=o:native(q,k,v,ids,counts,valid,scale,prefix,2,o,0,True,3,False,2))
                  for o in (0,1)})
    calls.update({f"C1_inline_overlap_completion_sync_order{o}":(lambda o=o:native(q,k,v,ids,counts,valid,scale,prefix,2,o,0,True,3,False,3))
                  for o in (0,1)})
    calls.update({f"C1_uniform_overlap_order{o}":(lambda o=o:native(q,k,v,ids,counts,valid,scale,prefix,2,o,0,True,3,False,4))
                  for o in (0,1)})
    calls.update({f"C1_uniform_overlap_prefetch_order{o}":(lambda o=o:native(q,k,v,ids,counts,valid,scale,prefix,2,o,0,True,3,True,4))
                  for o in (0,1)})
    calls.update({f"C1_uniform_overlap_completion_prefetch_order{o}":(lambda o=o:native(q,k,v,ids,counts,valid,scale,prefix,2,o,0,True,3,True,5))
                  for o in (0,1)})
    calls.update({f"C1_uniform_overlap_unit_rescale_prefetch_order{o}":(lambda o=o:native(q,k,v,ids,counts,valid,scale,prefix,2,o,0,True,3,True,6))
                  for o in (0,1)})
    calls.update({f"C1_uniform_overlap_producer1_prefetch_order{o}":(lambda o=o:native(q,k,v,ids,counts,valid,scale,prefix,2,o,1,True,3,True,7))
                  for o in (0,1)})
    for label,variant in (("reverse",8),("video_first",9),("stagger_issues",10),("mask_limit",11)):
        calls[f"C1_uniform_overlap_{label}_prefetch_order0"]=(
            lambda variant=variant:native(q,k,v,ids,counts,valid,scale,prefix,2,0,0,True,3,True,variant))
    record["compiled_resources"]={f"stages{s}_producer{pw}":torch.ops.draftattn_hopper_native.resources(q,s,pw)
                                  for s in (1,2,3) for pw in (0,1,4)}
    record["resource_fields"]=["registers_per_thread","static_shared_bytes","dynamic_shared_bytes",
                               "local_bytes_per_thread","threads_per_cta","estimated_resident_ctas"]
    record["compiled_resources"].update({f"overlap_stages{s}":torch.ops.draftattn_hopper_native.resources(q,s,1,True) for s in (2,3)})
    record["compiled_resources"].update({f"inline_cta4_stages{s}":torch.ops.draftattn_hopper_native.resources(q,s,0,False,4) for s in (1,2,3)})
    record["compiled_resources"].update({f"index_prefetch_stages{s}":torch.ops.draftattn_hopper_native.resources(q,s,0,False,3,True) for s in (1,2,3)})
    record["compiled_resources"].update({f"early_rescale_stages{s}":torch.ops.draftattn_hopper_native.resources(q,s,1,True,3,False,1) for s in (2,3)})
    record["compiled_resources"]["inline_overlap_k1v2"]=torch.ops.draftattn_hopper_native.resources(q,2,0,True,3,False,2)
    record["compiled_resources"]["inline_overlap_completion_sync"]=torch.ops.draftattn_hopper_native.resources(q,2,0,True,3,False,3)
    record["compiled_resources"]["uniform_overlap"]=torch.ops.draftattn_hopper_native.resources(q,2,0,True,3,False,4)
    record["compiled_resources"]["uniform_overlap_prefetch"]=torch.ops.draftattn_hopper_native.resources(q,2,0,True,3,True,4)
    record["compiled_resources"]["uniform_overlap_completion_prefetch"]=torch.ops.draftattn_hopper_native.resources(q,2,0,True,3,True,5)
    record["compiled_resources"]["uniform_overlap_unit_rescale_prefetch"]=torch.ops.draftattn_hopper_native.resources(q,2,0,True,3,True,6)
    record["compiled_resources"]["uniform_overlap_producer1_prefetch"]=torch.ops.draftattn_hopper_native.resources(q,2,1,True,3,True,7)
    for label,variant in (("reverse",8),("video_first",9),("stagger_issues",10),("mask_limit",11)):
        record["compiled_resources"][f"uniform_overlap_{label}_prefetch"]=torch.ops.draftattn_hopper_native.resources(q,2,0,True,3,True,variant)
    if args.legacy_binary:
        torch.ops.load_library(str(args.legacy_binary.resolve()))
        record["legacy_binary"]={"path":str(args.legacy_binary),"sha256":file_hash(args.legacy_binary)}
        def legacy():
            fp16=[x.half() for x in tensors]
            out,lse=torch.ops.mixed_attention.k64_fp16_attention_forward(*fp16,ids,counts,valid,scale,prefix)
            return out.bfloat16(),lse
        calls["B0_bf16_io_fp16_inner_including_casts"]=legacy
    if args.port_binary:
        torch.ops.load_library(str(args.port_binary.resolve()))
        record["port_binary"]={"path":str(args.port_binary),"sha256":file_hash(args.port_binary)}
        def port():
            fp16=[x.half() for x in tensors]
            out,lse=torch.ops.anemoi_sm90.fp16_forward(*fp16,ids,counts,valid,scale,prefix,True)
            return out.bfloat16(),lse
        calls["B1_bf16_io_fp16_inner_including_casts"]=port
    if args.external:
        workspace=torch.empty_like(ids)
        metadata=ExplicitBlockMetadata(workspace,counts)
        def external(operation):
            materialize_explicit(ids,counts,prefix,workspace)
            return operation(q,k,v,metadata,valid,softmax_scale=scale,allow_empty=bool(payload["allow_empty"]))
        calls["cuDNN_bf16_with_dynamic_abi"]=lambda:external(cudnn_sparse_attention)
        calls["B4_fastvideo_bf16_with_dynamic_abi"]=lambda:external(fastvideo_hopper_sparse_attention)
    if args.audit_cudnn_specializations:
        from sm90_cudnn_experiments import specialization_variants,AUDIT_SPECIALIZATIONS
        audit_workspace=torch.empty_like(ids)
        audit_metadata=ExplicitBlockMetadata(audit_workspace,counts)
        variants=specialization_variants(q,k,v,audit_metadata,valid,scale,bool(payload["allow_empty"]))
        def audit_call(operation):
            materialize_explicit(ids,counts,prefix,audit_workspace)
            return operation()
        calls.update({name:(lambda operation=operation:audit_call(operation)) for name,operation in variants.items()})
        record["cudnn_source_feature_flags"]=AUDIT_SPECIALIZATIONS
    if args.audit_cudnn_lean_components:
        from sm90_cudnn_lean_audit import variants as lean_variants
        lean_workspace=torch.empty_like(ids)
        lean_metadata=ExplicitBlockMetadata(lean_workspace,counts)
        lean_calls,lean_source=lean_variants(q,k,v,lean_metadata,valid,scale,bool(payload["allow_empty"]),args.audit_cudnn_lean_components)
        def lean_call(operation):
            materialize_explicit(ids,counts,prefix,lean_workspace)
            return operation()
        calls.update({name:(lambda operation=operation:lean_call(operation)) for name,operation in lean_calls.items()})
        record["cudnn_lean_component_source"]=lean_source
    if args.fa4_root:
        try:
            fa4_root=args.fa4_root.resolve(strict=True)
            revision=subprocess.check_output(["git","-C",str(fa4_root),"rev-parse","HEAD"],text=True).strip()
            if revision!="928cdea0aaa96ea99a366109cc64d4207a69b84d":raise RuntimeError("unreviewed FA4 source")
            diff=subprocess.check_output(["git","-C",str(fa4_root),"diff","HEAD","--"])
            record["fa4_source"]={"root":str(fa4_root),"commit":revision,"local_diff_sha256":hashlib.sha256(diff).hexdigest(),
                "python_dependency_paths":[p for p in sys.path if "fa4_deps" in p],
                "source_sha256":{name:file_hash(fa4_root/"flash_attn/cute"/name) for name in
                    ("interface.py","config.py","flash_fwd_sm90.py","block_sparse_utils.py","block_sparsity.py","mask.py")},
                "quack_kernels_version":importlib.metadata.version("quack-kernels")}
            calls.update(fa4_calls(fa4_root,q,k,v,ids,counts,valid,scale,prefix))
            if args.fa4_block_mask:
                calls.update(fa4_calls(fa4_root,q,k,v,ids,counts,valid,scale,prefix,block_mask=True))
            if args.fa4_register_budget:
                calls.update(fa4_calls(fa4_root,q,k,v,ids,counts,valid,scale,prefix,block_mask=True,sm90_registers=(224,24)))
        except Exception as e:
            rejection={"error":str(e),"traceback":traceback.format_exc(limit=5)}
            names=["C2_fa4_sm90_overlap","C2_fa4_sm90_serial"]
            if args.fa4_block_mask:names.extend(("C2_fa4_sm90_blockmask_overlap","C2_fa4_sm90_blockmask_serial"))
            if args.fa4_register_budget:names.extend(("C2_fa4_sm90_blockmask_reg224_overlap","C2_fa4_sm90_blockmask_reg224_serial"))
            for name in names:
                if name not in calls:record["candidate_rejections"][name]=rejection
            print(json.dumps({"stage":"FA4_initialization_rejected",**rejection}),flush=True)
    if args.candidates:
        unknown=set(args.candidates)-calls.keys()-record["candidate_rejections"].keys()
        if unknown:parser.error(f"unknown candidates: {sorted(unknown)}")
        calls={name:calls[name] for name in args.candidates if name in calls}
    if not calls:raise RuntimeError(f"no admitted candidates: {record['candidate_rejections']}")
    record["requested_candidates"]=args.candidates or list(calls)
    record["admitted_candidates"]=list(calls)
    for name,call in list(calls.items()):
        try:
            (out,lse),timing=one_call(call)
            record["first_call"][name]=timing
            record["sampled_fp32_reference"][name]=sampled_reference(q,k,v,reference_metadata,valid,scale,out,lse)
            del out,lse
            print(json.dumps({"stage":"reference_pass","candidate":name,**timing}),flush=True)
        except Exception as e:
            if name.startswith("C1_"):raise
            record["candidate_rejections"][name]={"error":str(e),"traceback":traceback.format_exc(limit=5)}
            del calls[name]
    for call in calls.values():
        for _ in range(2):result=call();del result
    record["alternating_backend_spans"]=alternating(calls,args.repeats)
    record["gpu_kernel_profiles"]=kernel_profiles(calls,args.profile_repeats) if args.profile_repeats and not args.nsys else {}
    record["torch_profile_note"]="disabled under Nsight Systems to avoid competing CUPTI subscribers" if args.nsys else "separate Torch profiling pass"
    if args.nsys:
        torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStart()
        for name,call in calls.items():
            torch.cuda.nvtx.range_push(name);result=call();torch.cuda.nvtx.range_pop();del result
        torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStop()
    record["peak_allocated_bytes"]=torch.cuda.max_memory_allocated()
    record["peak_reserved_bytes"]=torch.cuda.max_memory_reserved()
    record["occupancy_after"]=inventory()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps({"event_ms":{n:x["median_event_span_ms"] for n,x in record["alternating_backend_spans"].items()},
                      "gpu_compute_ms":{n:x["median_gpu_compute_ms"] for n,x in record["gpu_kernel_profiles"].items()},
                      "rejections":record["candidate_rejections"]},indent=2),flush=True)


if __name__=="__main__":
    with torch.inference_mode():main()
