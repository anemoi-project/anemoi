"""Separate instrumented pass: stream-correct events for Attention components.

Prefix executes on its original separate stream. Component durations therefore
overlap and MUST NOT be added to derive end-to-end latency.
"""
from __future__ import annotations

from contextlib import ExitStack
from functools import wraps
import importlib
import statistics
import time
from unittest.mock import patch

import torch

from sparse_benchmark_utils import one_call


def profile_attention_components(calls, repeats):
    targets = (
        ("anemoi.layers.attention.mpa.executor", "_dense_prefix_sdpa", "dense_prefix"),
        ("anemoi.layers.attention.mpa.executor", "sm89_h3_draft_probability", "draft_map"),
        ("anemoi.layers.attention.mpa.executor", "_route_sm89_probability", "router"),
        ("anemoi.layers.attention.mpa.executor", "sm89_h3_materialize_route", "implicit_lut"),
        ("anemoi.layers.attention.mpa.executor", "prepare_h3_sm89_int8_operands", "pack_pool"),
        ("anemoi.layers.attention.mpa.executor", "native_k64_mixed_attention", "sparse_backend"),
        ("anemoi.layers.attention.mpa.executor", "assemble_h3_k64_output", "assembly"),
        ("anemoi.layers.attention.mpa.backends.hopper_peripherals", "prepare_hopper_bf16_operands", "pack_pool"),
        ("anemoi.layers.attention.mpa.backends.hopper_peripherals", "assemble_hopper_bf16_output", "assembly"),
        ("anemoi.layers.attention.mpa.backends.native_sparse", "lower_explicit_metadata", "explicit_metadata"),
        ("anemoi.layers.attention.mpa.backends.native_sparse", "cudnn_sparse_attention", "sparse_backend"),
        ("anemoi.layers.attention.mpa.backends.hopper_native", "hopper_native_attention", "sparse_backend"),
    )
    pending = []

    def instrument(function, phase):
        @wraps(function)
        def measured(*args, **kwargs):
            # Record on the function's actual current stream, including Prefix.
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            begin = time.perf_counter()
            torch.cuda.nvtx.range_push("attention.phase." + phase)
            try:
                return function(*args, **kwargs)
            finally:
                torch.cuda.nvtx.range_pop()
                end.record()
                pending.append((phase, start, end, (time.perf_counter() - begin) * 1000))
        return measured

    results = {name: [] for name in calls}
    with ExitStack() as stack:
        for module_name, attribute, phase in targets:
            module = importlib.import_module(module_name)
            function = getattr(module, attribute)
            stack.enter_context(patch.object(module, attribute, instrument(function, phase)))
        names = list(calls)
        for repeat in range(repeats):
            for name in names if repeat % 2 == 0 else names[::-1]:
                pending.clear()
                torch.cuda.nvtx.range_push(name)
                try:
                    output, timing = one_call(calls[name])
                finally:
                    torch.cuda.nvtx.range_pop()
                del output
                phases = {}
                for phase, start, end, host_ms in pending:
                    entry = phases.setdefault(phase, {"event_ms": 0., "host_call_ms": 0., "calls": 0})
                    entry["event_ms"] += start.elapsed_time(end)
                    entry["host_call_ms"] += host_ms
                    entry["calls"] += 1
                if "sparse_backend" not in phases:
                    raise RuntimeError(f"{name}: instrumented Sparse backend was not executed")
                results[name].append({"complete_instrumented": timing, "phases": phases})
    summaries = {}
    for name, samples in results.items():
        phases = sorted({phase for sample in samples for phase in sample["phases"]})
        summaries[name] = {
            phase: {"median_event_ms": statistics.median(s["phases"][phase]["event_ms"] for s in samples),
                    "min_event_ms": min(s["phases"][phase]["event_ms"] for s in samples),
                    "max_event_ms": max(s["phases"][phase]["event_ms"] for s in samples),
                    "median_host_call_ms": statistics.median(s["phases"][phase]["host_call_ms"] for s in samples)}
            for phase in phases
        }
    return {"scope": "separate instrumented pass; original streams and computations; component events overlap across streams; their sum is NOT E2E; normal timings remain separate",
            "repeats": repeats, "summary": summaries, "samples": results}
