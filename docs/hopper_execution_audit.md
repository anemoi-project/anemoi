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

## Validated preparation and first complete-path ablations

Remote `hopper_native_da738d9/production_preparation.json` isolates real raw
BF16 preparation without concurrent Prefix.31 alternating calls give5.2207ms
original ->2.6652ms vectorized (profiler kernel sums5.2043->2.6547ms). All14
returned tensors, including original Mean/Max, are bitwise equal at production
shape. Both allocate4,855,169,024 result/peak-increment bytes: no HBM workspace
was added or memory reduction invented. Full Racecheck reports0 hazards. Actual
SASS includes128-bit global loads/stores; scalarized video stores also remain,
so vector source syntax alone should not be described as all-wide instructions.

`hopper_native_169254a/vector_prefix_attention.json`,19 alternating real-H3
Attention calls: owned uniform-prefetch81.1749ms -> vector preparation79.4720ms
(19/19 paired samples faster, median paired saving1.7942ms). Submission-only
80.9494ms and vector+deferred Prefix80.2241ms are not improvements over vector
alone. Under the original Prefix-first submission, actual packing compute
8.254->3.259ms starts13.539->16.888ms after the first GPU launch; Prefix overlap
6.423->3.068ms hides much of the compute saving. With packing-first submission,
packing finishes2.941ms, but the Prefix runs2.922->23.316ms and interferes with
subsequent critical-path work; changing launch order is not an automatic win.

The next tested independent component is FA4 SM90 Dense Prefix, leaving Sparse
mainloop and routing unchanged. `f620e96/prefix_gate.json` passes10 full-FP32
dense configurations and dynamic Graph / two-stream checks.
`fdc9734/fa4_prefix_integrated_gate.json` passes36 complete-executor cases with
unchanged IDs/Counts.

First31-call complete Attention ablation (`fdc9734/fa4_prefix_attention.json`):

| Sparse backend | Preparation | Prefix / submission | Median ms |
|---|---|---|---:|
| owned uniform prefetch | original | Torch Flash / original |81.2497|
| owned uniform prefetch | vector | Torch Flash / original |79.4904|
| owned uniform prefetch | original | FA4 SM90 / original |73.7223|
| owned uniform prefetch | vector | FA4 SM90 / original |71.9264|
| owned uniform prefetch | vector | FA4 SM90 / deferred |73.4061|
| cuDNN | original | Torch Flash / original |78.5049|
| cuDNN | vector | FA4 SM90 / original |70.1139|
| cuDNN | vector | FA4 SM90 / deferred |68.9208|

Dense BF16 Torch cuDNN669.1201ms (Torch Flash1038.2153ms). These are real full
Attention measurements, not generation. Owned joint changes reduce latency
about11.5% versus the paired owned control; the cuDNN combination is a separate
candidate and its submission-policy winner differs. An independent31-call
repeat is required before default promotion.

Actual Nsys Prefix is `FlashAttentionForwardSm90` (168regs/thread,164864shared
bytes,local0), with8.911ms median versus Torch Flash20.158ms in the separate
component pass. Owned Sparse mainloop47-50ms remains the largest component.
Bounded traces and timelines preserve these differences rather than assuming
phase times transfer unchanged between combinations. H100 acceptance, model
graph admission and complete H3 quality/generation results remain pending.

## Independent repeat and reproducible entry point

`fdc9734/fa4_prefix_repeat.json` independently repeats31 alternating calls without
Nsight collection during normal timing (a separate Torch profiling pass follows):
owned control81.4685ms -> joint73.8067ms; cuDNN control79.4803ms -> joint67.5102ms.
Both joint candidates win31/31 paired samples in both independent runs. This
supports an Attention gain, while the71.93->73.81ms variation limits precision
of any absolute claim. Optimized Dense674.1598ms gives owned S_H200=9.1341x
and cuDNN S_H200=9.9860x in the repeat; the first run is9.3028x/9.7085x.
No same-precision S_5090 or generation ratio is established by these data.

The FA4 Prefix export has PTX `.target sm_90a`, ELF image reported as `sm_90` by
CUDA12.9 cuobjdump, and actual HGMMA/TMA. The export manifest, instruction and
pipeline JSON preserve exact hashes and tool outputs; naming alone is not proof.

On H200, reproduce the paired real-input Attention comparison in the independent
experiment root (existing immutable binaries and cached isolated dependencies):

```bash
cd /data/zhouxiaoling/anemoi-native-sparse-20261228
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/external/fa4_deps_v1"
export ANEMOI_HOPPER_NATIVE_MANIFEST="$PWD/evidence/hopper_native_cf2ec4b/build.json"
export ANEMOI_HOPPER_PERIPHERAL_MANIFEST="$PWD/evidence/hopper_native_da738d9/peripheral_build.json"
env/bin/python worktrees/fdc9734/benchmarks/benchmark_hopper_attention.py \
  --snapshot h3/real_raw_layer25_v1/real_sparse_layer25.pt \
  --fa4-prefix-root external/flash_attention_sm90_blockmask_v1 \
  --repeats 31 --profile-repeats 1 \
  --candidates C1_bf16_uniform_overlap_prefetch \
    C1_bf16_uniform_overlap_prefetch_vector_prepare_fa4_prefix \
    cuDNN_bf16_same_peripherals \
    cuDNN_bf16_same_peripherals_vector_prepare_defer_prefix_fa4_prefix \
  --output /new/nonexistent/paired_attention.json
```

Check fresh GPU occupancy first. Do not overwrite the evidence paths or silently
reuse these binaries on a different architecture. These experimental flags have
not changed the library's default production dispatch.

Source `e5dd616` extends the independent H3 preparer to freeze these controls,
the pinned FA4 tree's Python source hashes and both binary manifests. Config and
dependency checks pass with unchanged canonical method settings. H200 model
pilot `h3/hopper_joint_fa4_prefix_pilot_v1` is running with the owned joint path,
original Prefix submission, native1344x768/362 geometry and original10-update
pilot scope. It is not a complete49-update generation or a fixed-tail video;
the original schedule/tail remains in the config beyond the pilot cutoff.
Do not modify its source, environment or results while active.
