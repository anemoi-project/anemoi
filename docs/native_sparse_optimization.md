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
