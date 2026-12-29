"""Shared explicit/implicit ABI and bounded timing helpers for paired experiments."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics
import subprocess
import time

import torch


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory():
    gpu = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,utilization.gpu,memory.used,memory.free,clocks.sm,power.draw",
        "--format=csv,noheader"], text=True).strip()
    processes = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
        "--format=csv,noheader"], text=True).strip()
    return {"gpus": gpu, "compute_processes": processes}


def provenance(root):
    import cudnn.block_sparse_attention.api as api
    # The Python DSL implementation is JIT input. Hash its sources as well as
    # api.py; a package version alone cannot identify locally patched kernels.
    cudnn_root=Path(api.__file__).resolve().parent
    cudnn_sources={str(p.relative_to(cudnn_root)):file_hash(p)
                   for p in sorted(cudnn_root.rglob("*.py"))}
    return {
        "gpu": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
        "source_root": str(root),
        "commit": subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip(),
        "torch_version": torch.__version__,
        "versions": {p: importlib.metadata.version(p) for p in (
            "nvidia-cudnn-frontend", "nvidia-cutlass-dsl", "triton", "numpy")},
        "cudnn_api": {"path": api.__file__, "sha256": file_hash(api.__file__)},
        "cudnn_python_sources":cudnn_sources,
        "extensions": {str(p): file_hash(p) for p in (root / "anemoi/layers/attention/mpa").glob("*.so")},
        "source_files": {str(p.relative_to(root)): file_hash(p) for p in (
            root / "anemoi/layers/attention/mpa/executor.py",
            root / "anemoi/layers/attention/mpa/backends/native_sparse.py",
            Path(__file__),
        )},
    }


def implicit_prefix_indices(metadata, prefix_blocks):
    """Convert once outside timing; counts still INCLUDE implicit Prefix stages."""
    if prefix_blocks:
        expected = torch.arange(prefix_blocks, device=metadata.indices.device, dtype=torch.int32)
        if not torch.equal(metadata.indices[..., :prefix_blocks], expected.expand_as(metadata.indices[..., :prefix_blocks])):
            raise ValueError("explicit metadata must begin with every Prefix block, in order")
    ids = torch.full_like(metadata.indices, -999999)
    ids[..., :ids.size(-1) - prefix_blocks] = metadata.indices[..., prefix_blocks:]
    return ids


def sm90_port_calls(query, key, value, metadata, valid, scale, prefix_blocks):
    from anemoi.layers.attention.mpa.build_identity import import_native_extension
    import_native_extension("sm90_fp16")
    ids = implicit_prefix_indices(metadata, prefix_blocks)
    return {name: (lambda separate=separate: torch.ops.anemoi_sm90.fp16_forward(
        query, key, value, ids, metadata.counts, valid, scale, prefix_blocks, separate))
        for name, separate in (("sm90_alias", False), ("sm90_split_kv", True))}


def legacy_explicit_call(query, key, value, metadata, valid, scale, prefix_blocks):
    """Build once. SM90 normal ABI omits Prefix IDs; SM120 retains explicit IDs."""
    capability = torch.cuda.get_device_capability()
    if capability == (9, 0):
        from anemoi.layers.attention.mpa.backends.sm89_k64 import _load_k64_ops
        operation = _load_k64_ops().fp16_attention
        if "prefix_stages" not in str(operation._schema):
            raise RuntimeError("verified E0c Prefix ABI is required")
        ids = implicit_prefix_indices(metadata, prefix_blocks)
        return lambda: operation(query, key, value, ids, metadata.counts, valid, scale, prefix_blocks)
    if capability == (12, 0):
        from anemoi.layers.attention.mpa.backends.sm120_q64 import _load_ops
        operation = _load_ops()
        return lambda: operation(query, key, value, metadata.indices, metadata.counts, valid, scale)
    raise RuntimeError("legacy comparison is validated only on SM90/SM120")


def one_call(operation):
    torch.cuda.synchronize()
    begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    started = time.perf_counter()
    begin.record()
    output = operation()
    end.record()
    end.synchronize()
    return output, {"event_span_ms": begin.elapsed_time(end), "wall_ms": (time.perf_counter() - started) * 1000}


def alternating(calls, repeats):
    results = {name: [] for name in calls}
    names = list(calls)
    for repeat in range(repeats):
        order = names if repeat % 2 == 0 else names[::-1]
        for name in order:
            output, timing = one_call(calls[name])
            del output
            results[name].append(timing)
    return {name: {"samples": samples,
                   "median_event_span_ms": statistics.median(s["event_span_ms"] for s in samples),
                   "min_event_span_ms": min(s["event_span_ms"] for s in samples),
                   "max_event_span_ms": max(s["event_span_ms"] for s in samples),
                   "median_wall_ms": statistics.median(s["wall_ms"] for s in samples)}
            for name, samples in results.items()}


def kernel_profiles(calls, repeats=3):
    """Real GPU compute durations; do not label a CUDA-event backend span kernel-only."""
    profiles = {}
    for name, operation in calls.items():
        samples, kernels, memory = [], {}, {}
        for _ in range(repeats):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA]) as profile:
                output = operation()
                torch.cuda.synchronize()
            del output
            total = 0.0
            for event in profile.events():
                if event.device_type != torch.autograd.DeviceType.CUDA:
                    continue
                target = memory if event.name.lower().startswith(("memcpy", "memset")) else kernels
                entry = target.setdefault(event.name, {"calls": 0, "total_us": 0.0})
                entry["calls"] += 1
                entry["total_us"] += event.device_time_total
                if target is kernels:
                    total += event.device_time_total
            samples.append(total / 1000)
        # Another CUPTI client (e.g. nsys) can own collection and leave the
        # Torch profiler with no CUDA events. Zero is missing evidence, not a
        # zero-time kernel or a valid speedup denominator.
        available = bool(kernels) and all(sample > 0 for sample in samples)
        profiles[name] = {"gpu_compute_ms": samples, "median_gpu_compute_ms": statistics.median(samples) if available else None,
                          "available": available,
                          "unavailable_reason": None if available else "no CUDA compute events; possible CUPTI collector conflict; use separate Nsight capture",
                          "kernels": kernels, "memory_activities": memory,
                          "scope": "sum of compute kernels inside raw backend call, profiler overhead possible"}
    return profiles


def sampled_reference(query, key, value, metadata, valid, scale, output, lse=None):
    """FP32 masked oracle for bounded rows, including each head's longest row."""
    heads, rows = metadata.counts.shape[1:]
    counts_cpu = metadata.counts.cpu()[0]
    cases = []
    for head in sorted({0, heads // 2, heads - 1}):
        for row in sorted({0, rows // 2, rows - 1, int(counts_cpu[head].argmax())}):
            count = int(counts_cpu[head, row])
            blocks = metadata.indices[0, head, row, :count].long()
            positions = blocks[:, None] * 64 + torch.arange(64, device=query.device)[None]
            keep = torch.arange(64, device=query.device)[None] < valid[0, blocks, None]
            positions = positions[keep]
            tokens = torch.tensor([row * 64, row * 64 + 31], device=query.device)
            q = query[0, head, tokens].float()
            k, v = key[0, head, positions].float(), value[0, head, positions].float()
            logits = q @ k.T * scale
            expected = logits.softmax(-1).nan_to_num() @ v
            actual = output[0, head, tokens].float()
            error = (actual - expected).abs()
            record = {"head": head, "row": row, "count": count,
                      "max_abs": error.max().item(),
                      "relative_l2": ((actual - expected).norm() / expected.norm().clamp_min(1e-12)).item(),
                      "pass": torch.allclose(actual, expected, atol=.08, rtol=.02)}
            if lse is not None and lse.numel():
                expected_lse = logits.logsumexp(-1)
                record["lse_max_abs"] = (lse[0, head, tokens] - expected_lse).abs().max().item()
                record["lse_pass"] = torch.allclose(lse[0, head, tokens], expected_lse, atol=.01, rtol=.001)
            cases.append(record)
    if not all(c["pass"] and c.get("lse_pass", True) for c in cases):
        raise AssertionError(json.dumps(cases))
    return cases
