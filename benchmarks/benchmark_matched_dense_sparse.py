"""Matched same-card Dense/Sparse audit with hash-verified operands.

Reports video-query kernel scope separately from complete Attention E2E. This is
synthetic or captured actual Attention, never a generation speedup measurement.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sparse_benchmark_utils import (alternating, file_hash, inventory, kernel_profiles,
    legacy_explicit_call, one_call, provenance, sampled_reference, sm90_port_calls)


def deterministic_inputs(shape):
    """Bounded CPU chunks, exact dyadic FP16 values; verify hashes across machines."""
    tensors, hashes = [], []
    for seed in (43001, 43002, 43003):
        rng = np.random.Generator(np.random.PCG64(seed))
        result = torch.empty(shape, device="cuda", dtype=torch.float16)
        flat = result.view(-1)
        digest = hashlib.sha256()
        for start in range(0, flat.numel(), 8 * 1024**2):
            size = min(8 * 1024**2, flat.numel() - start)
            chunk = rng.integers(-128, 128, size=size, dtype=np.int16).astype(np.float16)
            chunk *= np.float16(1 / 64)
            digest.update(chunk.tobytes())
            flat[start:start + size].copy_(torch.from_numpy(chunk))
        tensors.append(result)
        hashes.append(digest.hexdigest())
    return tensors, hashes


@contextmanager
def select(group):
    capability = torch.cuda.get_device_capability()
    legacy_peripherals = group in ("E0c", "native_legacy_peripherals")
    with patch.dict(os.environ, {
        "ANEMOI_SPARSE_BACKEND": "sm90" if group.startswith("sm90_") else "cudnn" if group.startswith("native") else "legacy",
        "ANEMOI_SM90_LAYOUT": "split_kv" if group == "sm90_split_kv" else "alias",
        "ANEMOI_FP16_PREPARATION": "legacy" if legacy_peripherals else "native",
        "ANEMOI_SM120_FP16_PREPARATION": "legacy" if legacy_peripherals else "fused_max",
        "ANEMOI_PREFIX_SDPA_BACKEND": "cudnn" if group.endswith("prefix_cudnn") else "default",
    }):
        if capability not in ((9, 0), (12, 0)):
            raise RuntimeError("requires validated SM90/SM120 source and binary")
        yield


def dense_calls(query, key, value, scale):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    result = {}
    for name, backend in (("torch_flash", SDPBackend.FLASH_ATTENTION), ("torch_cudnn", SDPBackend.CUDNN_ATTENTION)):
        def call(backend=backend):
            with sdpa_kernel(backend):
                return torch.nn.functional.scaled_dot_product_attention(query, key, value, scale=scale)
        result[name] = call
    return result


def validate_dense(output, query, key, value, scale):
    cases = []
    for head in sorted({0, query.size(1) - 1}):
        indices = torch.tensor([0, query.size(2) // 2, query.size(2) - 1], device=query.device)
        logits = query[0, head, indices].float() @ key[0, head].float().T * scale
        reference = logits.softmax(-1) @ value[0, head].float()
        actual = output[0, head, indices].float()
        cases.append({"head": head, "max_abs": (actual - reference).abs().max().item(),
                      "pass": torch.allclose(actual, reference, atol=.01, rtol=.02)})
    if not all(c["pass"] for c in cases):
        raise AssertionError(json.dumps(cases))
    return cases


def route_digest(route):
    ids = route.block_ids.cpu().numpy()
    counts = route.fp16_counts.cpu().numpy()
    digest = hashlib.sha256(counts.tobytes())
    for row, count in zip(ids.reshape(-1, ids.shape[-1]), counts.flat):
        digest.update(row[:int(count)].tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--frames", type=int, default=107)
    parser.add_argument("--heads", type=int, default=56)
    parser.add_argument("--prefix", type=int, default=1415)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--profile-repeats", type=int, default=3)
    parser.add_argument("--nsys", action="store_true")
    parser.add_argument("--profile-attention", action="store_true")
    parser.add_argument("--skip-torch-profile", action="store_true",help="use with external CUPTI collection; never report missing CUDA events as zero time")
    parser.add_argument("--test-prefix-cudnn", action="store_true")
    parser.add_argument("--sm90-port", action="store_true")
    parser.add_argument("--snapshot",type=Path,help="hash-verified actual raw H3 snapshot; explicit BF16-to-FP16 audit arm")
    parser.add_argument("--expected-snapshot-sha256")
    parser.add_argument("--use-captured-frozen-route",action="store_true",help="frozen backend uses exact captured route; unmodified E2E keeps and reports device-local Router results separately")
    parser.add_argument("--skip-dense",action="store_true",help="Sparse-vs-Sparse audit only; no Dense speedup is inferred")
    parser.add_argument("--groups",nargs="+",choices=("E0c","retained","native","native_legacy_peripherals","native_prefix_cudnn","sm90_alias","sm90_split_kv"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    from anemoi.layers.attention.mpa import executor
    from anemoi.layers.attention.mpa.backends import native_sparse
    torch.backends.cuda.matmul.allow_tf32 = False
    shape = (1, args.frames * 24 * 42 + args.prefix, args.heads, 128)
    record = {"scope": "matched synthetic FP16 Attention, not H3 generation",
              "occupancy_before": inventory(), "shape": list(shape),
              "video_shape": [args.frames, 24, 42], "prefix": args.prefix,
              "dtype": "FP16 raw, prepared, Dense and Sparse; no casts",
              "input_recipe": "NumPy PCG64 seeds43001/2/3, int16[-128,128)/64, CPU chunks8Mi elements",
              "density": .05, "maxpool_weight": .2, "scale": 128 ** -.5,
              "script_sha256": file_hash(__file__)}
    payload=None
    if args.snapshot:
        digest=file_hash(args.snapshot)
        if not args.expected_snapshot_sha256 or digest!=args.expected_snapshot_sha256:
            raise ValueError("actual snapshot must match its explicit expected SHA256")
        payload=torch.load(args.snapshot,map_location="cpu",mmap=True,weights_only=True)
        if tuple(payload["video_shape"])!=(args.frames,24,42) or payload["prefix_tokens"]!=args.prefix:
            raise ValueError("snapshot geometry differs from requested experiment")
        inputs=[];hashes=[]
        for name in ("raw_query_bshd","raw_key_bshd","raw_value_bshd"):
            source=payload[name]
            if not 0<args.heads<=source.size(2):raise ValueError("invalid requested head subset")
            operand=source[:,:,:args.heads].to(torch.float16).contiguous()
            hashes.append(hashlib.sha256(memoryview(operand.view(torch.uint8).numpy())).hexdigest())
            inputs.append(operand.cuda())
            del operand
        record.update(scope="actual H3 raw capture, matched FP16 casting and original router; not generation",
            input_recipe="captured model BF16 -> explicit FP16 audit operands; BF16 arms are separate",
            dtype="original captured BF16 explicitly cast to FP16 before execution; all measured operands and arithmetic paths FP16",
            source_snapshot=str(args.snapshot),source_snapshot_sha256=digest,input_sha256=hashes,
            head_subset=list(range(args.heads)))
    else:
        inputs, record["input_sha256"] = deterministic_inputs(shape)
    record.update(provenance(ROOT))
    options = dict(prefix_tokens=args.prefix, video_shape=(args.frames, 24, 42), layer=0,
                   query_block_size=64, sparsity_ratio=.95,
                   nvfp4_ratio=0., int8_ratio=0., fp16_ratio=1.,
                   prefix_kv_precision="fp16", prefix_query_precision="fp16", maxpool_weight=.2)

    def execute(group):
        with select(group):
            return executor.execute_ragged_attention(*inputs, **options)

    captured = {}
    router_name = "_route_sm89_probability" if torch.cuda.get_device_capability() == (9, 0) else "_route_sm120_probability"
    router = getattr(executor, router_name)
    native = native_sparse.cudnn_sparse_attention

    def capture_route(*a, **kw):
        route = router(*a, **kw)
        captured["route"] = route
        return route

    def capture_operands(q, k, v, metadata, valid, **kw):
        captured["operands"] = q, k, v, metadata, valid, kw
        return native(q, k, v, metadata, valid, **kw)

    with patch.object(executor, router_name, capture_route), patch.object(native_sparse, "cudnn_sparse_attention", capture_operands):
        baseline, cold = one_call(lambda: execute("native"))
    record["first_native_complete_attention"] = cold
    frozen = captured["route"]
    backend_route=frozen
    record["frozen_route_sha256"] = route_digest(frozen)
    record["local_router_route_sha256"]=record["frozen_route_sha256"]
    q, k, v, metadata, valid, kw = captured["operands"]
    scale = kw["softmax_scale"]
    record["packed_shapes"] = {"query": list(q.shape), "key": list(k.shape)}
    record["metadata_bytes"] = metadata.indices.nbytes + metadata.counts.nbytes
    record["counts_min_mean_max"] = [metadata.counts.min().item(), metadata.counts.float().mean().item(), metadata.counts.max().item()]
    if payload is not None:
        counts=metadata.counts.cpu();ids=metadata.indices.cpu()
        active=torch.arange(ids.size(-1))[None,None,None,:]<counts[...,None]
        record["matches_original_captured_route"]=(torch.equal(counts,payload["counts"][:,:args.heads]) and
            torch.equal(ids[active],payload["indices"][:,:args.heads][active]))
        if not record["matches_original_captured_route"]:
            expected_counts=payload["counts"][:,:args.heads]
            expected_ids=payload["indices"][:,:args.heads]
            rows=counts.size(-1);capacity=ids.size(-1)
            set_differences=0;different_rows=0
            for head in range(args.heads):
                actual_set=np.zeros((rows,capacity),dtype=np.bool_)
                expected_set=np.zeros_like(actual_set)
                for index,target,n in ((ids,actual_set,counts),(expected_ids,expected_set,expected_counts)):
                    lengths=n[0,head].numpy()
                    rr,ss=np.nonzero(np.arange(capacity)[None,:]<lengths[:,None])
                    target[rr,index[0,head].numpy()[rr,ss]]=True
                delta=actual_set!=expected_set
                set_differences+=int(delta.sum());different_rows+=int(delta.any(axis=1).sum())
            record["device_router_difference"]=dict(
                differing_count_rows=int((counts!=expected_counts).sum()),
                differing_selection_rows=different_rows,symmetric_difference_block_pairs=set_differences,
                total_captured_block_pairs=int(expected_counts.sum()),
                note="unmodified device-local router differs; frozen backend and E2E routes must be labeled separately")
            diagnostic=args.output.with_suffix(".route_mismatch.json")
            diagnostic.parent.mkdir(parents=True,exist_ok=True)
            with diagnostic.open("x") as stream:json.dump(record,stream,indent=2)
            if not args.use_captured_frozen_route:
                raise AssertionError("device-local Router differs; diagnostic saved, strict paired admission rejected")
        if args.use_captured_frozen_route:
            pb=math.ceil(args.prefix/64)
            metadata=native_sparse.ExplicitBlockMetadata(
                payload["indices"][:,:args.heads].contiguous().cuda(),
                payload["counts"][:,:args.heads].contiguous().cuda())
            valid=payload["valid_key_counts"].contiguous().cuda()
            logical=torch.zeros_like(frozen.block_ids)
            video_counts=metadata.counts-pb
            slots=torch.arange(logical.size(-1),device=logical.device)[None,None,None,:]
            logical.copy_(torch.where(slots<video_counts[...,None],metadata.indices[...,pb:]-pb,0))
            backend_route=replace(frozen,block_ids=logical,fp16_counts=video_counts)
            record["frozen_route_sha256"]=route_digest(backend_route)
            record["frozen_route_origin"]="exact captured H200 route, independent of device-local recomputation"
            record["cross_device_e2e_route_comparability"]=record["matches_original_captured_route"]
        del counts,ids,active
    record["route_checks"] = {}

    # Include each backend's actual executor materialization, not the benchmark
    # helper's one-time explicit-to-implicit conversion or a CPU round trip.
    prefix_blocks=math.ceil(args.prefix/64)
    capability=torch.cuda.get_device_capability()
    def legacy_metadata():
        if capability==(9,0):
            ids,_,counts=executor.sm89_h3_materialize_route(
                backend_route.block_ids,backend_route.nvfp4_counts,backend_route.fp8_counts,backend_route.fp16_counts,
                query_block=64,prefix_blocks=prefix_blocks,prefix_int8=False)
        else:
            ids,_,_,counts=executor.sm120_h3_materialize_route(
                backend_route.block_ids,backend_route.nvfp4_counts,backend_route.fp8_counts,backend_route.fp16_counts,
                query_block_size=64,prefix_blocks=prefix_blocks,prefix_phase=2,
                prefix_first=True,has_fp16=True)
        return ids,counts

    def native_metadata():
        return native_sparse.lower_explicit_metadata(backend_route.block_ids,backend_route.fp16_counts,prefix_blocks)

    if capability==(9,0):
        from anemoi.layers.attention.mpa.backends.sm89_k64 import _load_k64_ops
        legacy_op=_load_k64_ops().fp16_attention
    else:
        from anemoi.layers.attention.mpa.backends.sm120_q64 import _load_ops
        legacy_op=_load_ops()

    def legacy_with_metadata():
        ids,counts=legacy_metadata()
        args=(q,k,v,ids,counts,valid,scale)
        return legacy_op(*args,prefix_blocks) if capability==(9,0) else legacy_op(*args)

    def native_with_metadata():
        return native(q,k,v,native_metadata(),valid,**kw)

    def check_route(*a, **kw):
        route = router(*a, **kw)
        if not (torch.equal(route.fp16_counts, frozen.fp16_counts) and torch.equal(route.block_ids, frozen.block_ids)):
            raise AssertionError("preparation changed frozen IDs/counts")
        return route

    groups = ["E0c", "retained", "native"]
    if args.test_prefix_cudnn:
        groups.append("native_prefix_cudnn")
    if args.sm90_port:
        groups.extend(("sm90_alias", "sm90_split_kv"))
    if args.groups:groups=args.groups
    for group in groups:
        with patch.object(executor, router_name, check_route):
            output = execute(group)
        record["route_checks"][group] = {
            "ids_counts_bitwise_equal": True,
            "output_max_abs_vs_native": (output.float() - baseline.float()).abs().max().item()}
        del output
    del baseline
    print(json.dumps({"stage": "inputs_routes_ready", "input_sha256": record["input_sha256"],
                      "route": record["frozen_route_sha256"]}), flush=True)

    # Dense reads every real KV, not the Sparse mask. Raw BSHD -> BHSD is a view.
    full_q, full_k, full_v = [x.transpose(1, 2) for x in inputs]
    video_dense = dense_calls(q, full_k, full_v, scale)
    full_dense = dense_calls(full_q, full_k, full_v, scale)
    if args.skip_dense:video_dense={};full_dense={}
    dense_failures, dense_validations = {}, {}
    for scope, calls, query in (("video", video_dense, q), ("attention", full_dense, full_q)):
        for name in list(calls):
            try:
                output, _ = one_call(calls[name])
                dense_validations[f"{scope}/{name}"] = validate_dense(output, query, full_k, full_v, scale)
                del output
            except (RuntimeError, torch.cuda.OutOfMemoryError) as error:
                dense_failures[f"{scope}/{name}"] = str(error)
                del calls[name]
                torch.cuda.empty_cache()
        if not calls and not args.skip_dense:
            raise RuntimeError(f"no validated efficient Dense implementation for {scope}")
    record["dense_rejections"] = dense_failures
    record["dense_sampled_fp32_reference"] = dense_validations
    raw = {"E0c": legacy_explicit_call(q, k, v, metadata, valid, scale, math.ceil(args.prefix / 64)),
           "native": lambda: native(q, k, v, metadata, valid, **kw)}
    if args.sm90_port:
        raw.update(sm90_port_calls(q, k, v, metadata, valid, scale, math.ceil(args.prefix / 64)))
    record["sparse_sampled_fp32_reference"] = {}
    for name, call in raw.items():
        output, lse = call()
        record["sparse_sampled_fp32_reference"][name] = sampled_reference(q, k, v, metadata, valid, scale, output, lse)
        del output, lse
    backend_calls = {**{f"dense/{n}": c for n, c in video_dense.items()}, **raw}
    attention_calls = {**{f"dense/{n}": c for n, c in full_dense.items()},
                       **{g: (lambda g=g: execute(g)) for g in groups}}
    for call in (*backend_calls.values(), *attention_calls.values()):
        for _ in range(2):
            result = call()
            del result
    record["backend_event_spans"] = alternating(backend_calls, args.repeats)
    record["attention_e2e"] = alternating(attention_calls, args.repeats)
    metadata_calls={"legacy_materialize":legacy_metadata,"cudnn_lower_explicit":native_metadata}
    prepared_calls={"E0c":legacy_with_metadata,"native":native_with_metadata}
    for name,call in prepared_calls.items():
        output,lse=call()
        record["sparse_sampled_fp32_reference"][name+"_with_dynamic_metadata"]=sampled_reference(q,k,v,metadata,valid,scale,output,lse)
        del output,lse
    record["metadata_preparation"]=alternating(metadata_calls,args.repeats)
    record["frozen_with_required_metadata"]=alternating(prepared_calls,args.repeats)
    record["kernel_only_video_queries"] = kernel_profiles(backend_calls, args.profile_repeats) if not args.skip_torch_profile else {}
    record["memory_by_scope"]={}
    for scope,calls in (("backend",raw),("attention",{g:attention_calls[g] for g in groups})):
        record["memory_by_scope"][scope]={}
        for name,call in calls.items():
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            baseline_bytes=torch.cuda.memory_allocated()
            result=call();torch.cuda.synchronize()
            record["memory_by_scope"][scope][name]=dict(
                incremental_peak_allocated_bytes=torch.cuda.max_memory_allocated()-baseline_bytes,
                live_result_bytes=torch.cuda.memory_allocated()-baseline_bytes)
            del result
    if args.profile_attention and not args.skip_torch_profile:
        record["attention_kernel_breakdown"] = kernel_profiles({g: attention_calls[g] for g in groups}, 1)
    record["boundaries"] = {
        "kernel_only_video_queries": "sum of actual GPU compute kernels in backend call, no packing/router/Prefix-query/assembly; Dense uses all valid KV",
        "backend_event_spans": "backend launch/scheduling span, not pure mainloop",
        "metadata_preparation":"actual executor materialization from the frozen original logical Router output, including allocation",
        "frozen_with_required_metadata":"actual per-call Metadata materialization plus backend; QKV and logical route already ready",
        "attention_e2e": "Dense entire original QKV attention; Sparse original packing/pooling/router/metadata/Prefix-query/assembly, synchronized current-stream event and host wall",
        "route_comparison": "all E2E arms bitwise checked against local original Router; frozen calls use route with recorded frozen_route_sha256, which may be the exact captured H200 route; E2E includes unmodified local recomputation",
        "quality": "small sampled FP32 references only, no generation claim",
    }
    if args.nsys:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        capture_calls={**{f"frozen/{n}":c for n,c in backend_calls.items()},
                       **{f"metadata/{n}":c for n,c in metadata_calls.items()},
                       **{f"prepared/{n}":c for n,c in prepared_calls.items()},
                       **{f"attention/{n}":attention_calls[n] for n in groups}}
        for name, call in capture_calls.items():
            torch.cuda.nvtx.range_push(name)
            result = call()
            torch.cuda.nvtx.range_pop()
            del result
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
    record["occupancy_after"] = inventory()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps({"attention_ms": {n: r["median_event_span_ms"] for n, r in record["attention_e2e"].items()},
                      "kernel_ms": {n: r["median_gpu_compute_ms"] for n, r in record["kernel_only_video_queries"].items()},
                      "dense_rejections": dense_failures}, indent=2), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
