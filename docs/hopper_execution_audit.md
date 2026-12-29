# Whole DraftAttention 2 execution audit

Acceptance is complete Attention latency at unchanged operands, router and
precision. Owned-vs-cuDNN sparse mainloop latency is a diagnostic, not an
acceptance prerequisite. H100 real-device acceptance remains pending.

The active BF16 path uses the same original FP16-narrowed router descriptors,
global 2-D block-pair Top-K, Prefix joint normalization and Ragged 2-D layout.
No INT8/FP8/FP4 operands are generated. BF16 input / FP16-inner historical
baselines must be reported separately from native BF16 execution.

## Executed families and adaptation opportunities

This inventory follows the actual H3 layer25 BF16 executor, then accounts for
the other original CUDA translation units. It does not infer architecture
efficiency from a directory name.

| Stage / source | Actual implementation and current status | Next evidence-driven opportunity |
|---|---|---|
| Layout | Cached `ragged_2d` indices, slot-valid, counts, inverse | Preserve spatial gathers; no contiguous-token repartition |
| Packing + Mean/Max pooling | `sm89/raster_preprocess.cu`; Q/K fused scalar token traversal plus separate V traversal; private BF16 specialization | New `sm90/hopper_vector_prepare.cu`: one vector QKV gather, original ordered FP32 sum of narrowed FP16 values via shared staging; no HBM FP16 intermediates |
| DraftMap | `sm120/h3_draft_probability.cu` also compiled into the SM89 extension; cuBLAS Tensor Core GEMMs and fused FP32 row-softmax/descriptor mixture | Library dispatch already architecture-specific; preserve GEMM rounding and final probability. Profile intermediate logits before fusion |
| Global Router | `sm89/h3_route_precision.cu` includes shared `sm120/h3_route_precision.cu`; CUB composite stable radix sort, precision scatter, active-row pack | Not a Tensor Core problem. Largest custom component is precision scatter; inspect its HBM traffic and exact-tie/anchor contracts before changing rank selection |
| LUT | Original physical-route materialization for owned kernel; explicit GPU Prefix metadata for cuDNN | Potential direct LUT generation in row compaction, but current materialization is only about0.22ms owned /0.07ms explicit. Preserve capacity/overflow and empty-row contracts |
| Dense Prefix | Original raw-Q/K/V, independent CUDA stream, Torch Flash or explicitly selected cuDNN SDPA | Launch order creates a measurable queueing issue; test packing-first submission while keeping input-ready event before packing. Do not insert a false dependency on packed KV |
| Sparse Attention | Original SM89 `mma.sync/cp.async` FP16 port retained; SM90 split-K/V port retained; owned SM90a TMA/WGMMA BF16 and cuDNN BF16 candidates | Async lifetime fixes, index windows and locality are separate ablations; no unsupported fallback |
| Assembly | `sm89/output_assembly.cu` fused gather via inverse, zero completion and BHSD->BSHD output; BF16 private specialization | About2.1ms: direct sparse output scatter may save HBM materialization, but must account for losing TMA epilogue and retaining Prefix output |
| Quantization / other phases | `sm89/value_preprocess.cu`, quantizing raster specializations and low-bit mixed-attention instantiations | Compiled historical capabilities, not executed in native BF16. Do not spend kernel tuning effort on inactive low-bit code |

## Actual correlated timeline, before the new peripheral experiments

Remote evidence under the independent H200 root:
`evidence/hopper_native_97756e1/attention_components.nsys-rep`, its exported
SQLite, and `attention_timeline.json`. The analyzer links GPU correlation IDs
to CPU launch ranges; it does not assume that the CPU NVTX duration equals GPU
execution time. The11-repeat instrumented pass is separate from normal E2E.

For owned uniform-overlap + LUT prefetch, medians in milliseconds:

| Stage | Actual GPU kernel sum | Start relative to first GPU kernel | End |
|---|---:|---:|---:|
| Dense Prefix |19.975|0.000|19.975|
| Packing + pooling, two kernels |8.274|13.485|21.759|
| DraftMap, two GEMMs + fused softmax |1.098|21.778|22.885|
| Router, eight kernels |7.921|22.889|30.871|
| Implicit LUT |0.224|30.875|31.098|
| Sparse mainloop |47.386|31.102|78.388|
| Assembly |2.128|78.392|80.645|

Columns are independent medians; do not add them or subtract their medians to
derive a per-replay critical path. Full representative per-kernel timelines and
stream IDs are in the JSON. Prefix overlaps packing kernels for6.483ms median;
there is no Prefix/mainloop overlap in this capture. The21.666ms packing event
span previously reported includes queueing; it is not21.666ms of packing compute.
The Q/K preparation kernel is about6.47ms and V about1.81ms in a representative
call. Fused packing/pooling cannot be assigned separate independent times without
changing the implementation; the measurement labels them jointly.

Actual Router trace uses `CUB_200802_SM_900`, three OneSweep passes. The
representative precision scatter is2.224ms, active-row pack1.269ms and sort
initialization0.653ms. This is stronger evidence than assuming every operation
under a `sm89` directory still runs an Ada-specific computational mainloop.

## New experiments and gates

`da738d9` adds vectorized QKV packing and exact-order shared pooling; `169254a`
adds an independent `after_prepare` Prefix *submission* policy. The Prefix
stream retains the event recorded at original input readiness. Packing is
submitted first, but Prefix does not consume or wait on packed operands.

Both are explicit experimental controls, with original defaults retained:

```bash
ANEMOI_HOPPER_PREPARATION=vector_fused
ANEMOI_HOPPER_PREFIX_SCHEDULE=after_prepare
```

The private peripheral build is separately hashed.24 peripheral cases pass
exact packed BF16, bitwise original Mean/Max, no-lowbit, assembly, dynamic-input
Graph replay and two-stream checks. Three independent36-case complete executor
gates cover preparation alone, submission alone and their combination, checking
FP32 output and bitwise original IDs/Counts across six Prefix lengths.
Real raw-H3 full-shape E2E and bounded Nsight measurements are still required
before retaining either optimization. Graph/stream peripheral gates do not by
themselves establish complete model graph compatibility.

Traversal reversal / video-first and distributing K/V issue across consumer
warps pass independent mathematical and lifetime gates, but their first paired
frozen measurements do not beat uniform prefetch. They remain ablations, not
default improvements. No generation or video-quality claim follows from any of
these measurements.
