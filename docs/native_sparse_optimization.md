# Native sparse attention optimization

## Baseline

The optimization branch starts at upstream Anemoi
`97a1c8b14f26f387214c8cfb8fc7e890390b93b4`, with the active H200 runtime
changes preserved in a separate baseline commit. No newer Anemoi code is
substituted. `native_sparse_baseline.json` records the source and binary hashes.

The complete dereferenced historical runtime is preserved separately as
`historical_runtime.tar.gz`, SHA256
`7f28861cfc5900fcff0ce00167e2a49df6f0e28ab5694fd0bd956e9681c86499`.
The archive includes the original native extensions and inactive backup files;
those binaries and backups are not installed into this source checkout.

## Experimental boundaries

- E0: the historical source and historical binary, before any repair.
- E0c: independently verified Prefix correctness, with no performance changes.
- E1: remove unused quantized operands, preserving the original mainloop.
- E2: replace the executor with a native FP16 backend and freeze routing.
- E3: combine E1 and E2. E4 optimizes metadata and scheduling separately.
- BF16 is an independent experimental arm with its own BF16 reference.

Never use an unverified E0 result as the mathematical oracle. Record the actual
loaded module, its SHA256, device architecture, dependency versions, competing
GPU workloads, and whether the run is exploratory or a stable timing run.
Do not permit silent dense, Triton, or other backend fallback.

The historical Python environment must remain unchanged. A new venv may reuse
its installed Torch via an explicitly recorded `.pth` path, but all newly
installed packages and compiled artifacts belong to the independent workspace.

## Validation order

1. Historical binary Prefix and ragged masked-reference tests.
2. Correctness repair and independent regression tests, if necessary.
3. Preparation equivalence and allocation/timing measurements.
4. Native backend correctness, production-shape admission, and kernel timing.
5. Full attention timing, dynamic metadata, stream and graph tests.
6. Matched H3 generation and quality regression without changing method settings.

SM90, SM100 and SM120 are separate targets. A result on one is not validation
of either of the others. No complete H3 generation is admitted by a CPU test
or a small attention microbenchmark alone.

## FP16-only fused preparation

`ANEMOI_FP16_PREPARATION=native` selects the Q64-only preparation specialization
on the SM89/SM90 executor. It keeps the original input narrowing, spatial gather,
Mean/Max descriptor loops and packed FP16 operands. Quantized Q/K/V, scales,
amax buffers and unused smooth-K work are omitted. Empty tensor placeholders
preserve the historical return contract. The default `legacy` mode remains
available for E0c/E2 ablations; unsupported precision combinations fail explicitly.

`benchmarks/benchmark_fp16_preparation.py` checks bitwise descriptor/packing,
DraftMap and global route equivalence before reporting preparation-only timing.
Full attention and generation timing are separate gates, not implied by this test.

## Native cuDNN executor

`backends/native_sparse.py` accepts padded BHSD FP16/BF16 operands and explicit
per-query-head indices/counts. It performs no casts, layout copies, mask merging,
per-row Top-K substitution or attention fallback. SM100 Q64 rejects FP16.
The original Dense Prefix Query must remain outside this video executor.
All Prefix KV blocks are explicitly included in each video-query selection.

`lower_explicit_metadata` consumes trusted original-router IDs and counts. Their
values must be unique valid logical video block IDs, with counts in `[0,Nvideo]`.
It never reads `.item()` or copies metadata to the CPU. Its named Triton kernel
only lowers metadata; it is not a Triton attention implementation or fallback.
The full worst-case capacity is retained, only valid slots are written, and
caller-owned workspaces can be reused. Callers must not concurrently share a
mutable workspace across requests or streams.

Pinned frontend 1.35.1 corresponds to upstream release
`9fcfa0e86cff618778fcfb9eb0e96b541dcf2cef`; the installed BSA API matches that
release source SHA256
`bc46e44f198246362adbd6a83b5dd514d87d3ff9aaa2a8e1cb7f3de7667200d3`.
Use the separate cu12/cu13 requirement files only in a new environment with a
compatible Torch already selected. The measured environment used Torch
2.9.1+cu128 and Triton 3.5.1. These requirement files do not install or upgrade
Torch, the system driver, or the CUDA toolkit.

| Target | FP16 small output/LSE | Dynamic graph and two streams | Full H3 |
|---|---|---|---|
| H200 SM90 | Six Prefix cases passed | Pending | Not run |
| RTX5090 SM120 | Six Prefix cases passed | Passed | Not run |
| H100 SM90 | Not run | Not run | Not run |
| B200 SM100 | BF16 only; not run | Not run | Not run |

The 5090 driver 570.144 requires the tested CUDA-12 bindings; selecting the newest
CUDA-13 bindings failed driver admission. H200 driver 620.70.06 admitted the
tested CUDA-13 stack. Do not infer either software stack works on another host.

Run `benchmarks/validate_native_sparse.py` for independent FP32 output/LSE
references, and `benchmarks/validate_native_sparse_graph.py` for actual capture,
in-place metadata updates and separate stream/workspace ownership.
`benchmarks/benchmark_native_sparse.py` measures frozen synthetic global-budget
routing. Its backend-call event time includes internal scheduling; use its
profiling iteration and Nsight kernel breakdown for true mainloop-only time.
The cuDNN API always returns natural LSE in this version; the historical E0c
operator has no LSE. This distinction is recorded, not hidden.

## Opt-in complete attention dispatch

`ANEMOI_SPARSE_BACKEND=cudnn` selects the integrated executor on SM90/SM120
pure-FP16 Q64 paths. The original gather/pooling and global router run unchanged.
Only their logical IDs are lowered for cuDNN; Dense Prefix Query, stream waits
and inverse output assembly are retained. Unsupported precision or Q128 requests
raise instead of silently changing dtype, routing or backend.

On SM90 the ablation switches are E0c=`legacy/legacy`, E1=`legacy/native`,
E2=`cudnn/legacy`, E3=`cudnn/native`, in backend/preparation order. The native
preparation switch is not an SM120 optimization: its original pure-FP16 branch
already skips quantized operand generation. SM120 uses E0c/E2 until its distinct
packing/pooling bottlenecks have been profiled and optimized independently.

`benchmarks/validate_integrated_sparse.py` runs the actual complete executor and
checks every selected logical ID/count against E0c, then compares the restored
original-order output with independent FP32 masked attention. This includes all
Prefix Queries and Video Queries, not only a standalone sparse mainloop.
