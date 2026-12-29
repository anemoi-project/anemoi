# DraftAttn Hopper native BF16 experiment

This phase preserves `sm90_original_kernel_port.md` as the FP16 baseline. It
implements an owned WGMMA/TMA forward in
`csrc/attention/cuda/sm90/hopper_native_bf16.cu`. The first SM90a build passed144 mathematical GPU configurations and six
dynamic-graph/two-stream configurations. The owned executor is now integrated
with BF16 fused packing/pooling and output assembly. Full Attention GPU tests
and a real-input replay pass; Hopper H3 generation is not yet admitted.

The first implementation uses one producer warpgroup (24 registers/thread) and
one consumer warpgroup (232-register allocation limit). Only one producer lane
issues TMA. The producer walks the original **implicit-Prefix** LUT; Counts
include Prefix blocks while LUT slots omit Prefix IDs. K/V have independent
ready barriers. A consumer release barrier prevents ring-slot reuse until all
WGMMA reads finish. Stages1/2/3 and query-fast/head-fast static CTA order are
separate candidate dimensions. They do not alter any selected block or token.

QK uses shared/shared WGMMA, PV register/shared WGMMA; probability operands are
BF16 and accumulators/normalization FP32. LSE is standard natural log Z, and
empty rows return zero output / negative-infinite LSE. Batch-dependent valid
lengths and arbitrary positive finite attention scales are admitted. Physical
Q/KV capacities are multiples of64; valid Key lengths provide Ragged masking.
Invalid slots must be finite (normal packing should initialize them safely).
Graph/stream, lifetime, empty-row and mathematical checks remain mandatory.

The original B0/B1 baseline consumes FP16 internally. Any experiment wrapping
it with BF16 I/O must explicitly label and time those conversions; it must not
be called a native BF16 arithmetic comparison. The new implementation does not
convert to FP16/FP8/INT8. H100 is the acceptance target; H200 testing does not
establish an H100 measurement.

Builds are immutable and isolated:

```bash
CUDA_HOME=/usr/local/cuda-12.9 TORCH_CUDA_ARCH_LIST=9.0a MAX_JOBS=1 \
  python benchmarks/build_hopper_native.py \
  --kittens-root /pinned/ThunderKittens \
  --build-directory /new/build/path --output /new/build/receipt.json
```

FastVideo `59bc24d5e2b18149eb507d0e030b5468937a7a3f`,
`fastvideo-kernel/csrc/attention/block_sparse_h100.cu` is the initial mainloop
reference (Apache-2.0). The derived code replaces its scheduling, synchronization,
metadata ABI, scalar scale/statistics and empty-row handling. Preserve this
attribution and the repository Apache-2.0 license when distributing it.
ThunderKittens `6c27e28c8115d1839d9eeeb530913c184a75fc87` supplies header-only
TMA/WGMMA primitives (MIT, copyright2024 HazyResearch). Use its unmodified
LICENSE with redistributed dependencies. No third-party binary is substituted
for the owned native operator.

FA3/FA4 source candidate commit:
`928cdea0aaa96ea99a366109cc64d4207a69b84d`. Server raw-content access failed;
a filtered Git transport checkout succeeded. The actual SM90 forward, sparse
producer/consumer, configuration and interface sources were inspected.
`benchmarks/patches/fa4_sm90_constexpr_v_bounds.patch` records an isolated
compile-time guard correction required by the installed CuTe DSL4.9.1. The
original source remains unchanged in its separate pinned checkout.


The first real-input screen was negative: with7 of56 real layer25 heads and
production Q/KV lengths, C1 best23.20ms versus cuDNN10.55ms/FastVideo10.99ms,
including their mandatory GPU Prefix-ABI preparation. The GPU had an unrelated
129.9GB job at100% compute utilization; these exploratory numbers cannot be
formal performance conclusions. The captured FP16 values round-trip through
BF16 exactly, but original model input dtype was not captured and is not proven.
The replay group explicitly uses BF16 operands and unchanged captured routes.

The compact-producer experiment adds160-thread CTAs (one producer warp and a
128-thread aligned consumer warpgroup), without partial-warpgroup setmaxnreg.
The256-thread version remains selectable. `resources` reports compiler function
attributes and CUDA occupancy estimates, never measured hardware utilization.
The shared allocator was read: its1024-aligned base and Tile sizes already
satisfy alignment. Removing a redundant trailing1024-byte reserve permits the
D128/Stages3 layout to fit two CTAs by shared-memory capacity. Actual register
and occupancy results and performance still require each build's receipt.

## Initial real-input results and earlier overlap

The update11/layer25 diagnostic captured original BF16 BSHD inputs and verified
the historical fused packing bitwise at the actual Sparse execution point.
The 10.12GB artifact stays on H200 at
`h3/real_raw_layer25_v1/real_sparse_layer25.pt`, SHA256
`cf9df966aedb5aa48e1a0d719f6cb07b2612cc25a449d69f230f2a2225e478b0`.
This was one forward from the admitted update10 state, with zero scheduler
updates. It is not a generated video or a generation timing result.

`evidence/hopper_native_9c4f4fb/real_attention_layer25.json` measures the full
Attention on those raw BF16 inputs, including the unchanged router and all
preparation/assembly. Nine alternating samples gave median119.632ms for B0
(BF16 input, FP16 inner),81.131ms for the owned inline Stage1 kernel,90.389ms
for producer1/Stage2 and74.466ms for BF16 cuDNN with the same peripherals.
Full Dense BF16 Torch Flash was1034.841ms and Torch cuDNN667.335ms. Thus the
owned same-card BF16 Attention speedup was8.2254x versus the faster Dense
control. The B0-to-owned ratio is not a same-arithmetic kernel comparison.
These H200 observations do not establish H100 performance or a matched BF16
RTX5090 comparison. GPU0 was free of other compute jobs; changing clocks and
the other GPU's load still require recording and repeat measurements.

Pooling and route IDs/Counts remain bitwise equal to the original traversal.
The full integration gate passed48 Prefix/pooling/backend configurations;
the BF16 peripheral gate passed48 cases without any low-bit payloads.
Layer25 Counts span43..268 (mean108.5999), with no Prefix-only rows or >512
rows. Do not assign a different layer's1735-block tail to this capture.

Commit2f7dbae adds actual asynchronous QK(i)/PV(i-1)/Softmax(i) overlap with
independent release frontiers, using FA3's SM90 mainloop as reference. It passed
96 mathematical cases, eight edges and four Graph/two-stream configurations.
It is rejected as the default: in
`evidence/hopper_native_0e58331/frozen_layer25_h56.json`,15 interleaved full
56-head samples gave53.815ms inline Stage1,60.007ms producer1/Stage2,
78.409ms overlap/Stage2 and138.453ms overlap/Stage3. cuDNN with mandatory
dynamic Prefix-ABI conversion was43.181ms, FastVideo51.785ms. These are frozen
backend spans, not complete Attention times. No hardware-counter explanation
is claimed: Nsight Compute is unavailable with ERR_NVGPUCTRPERM.

The full-Attention Torch profile identifies a Dense Prefix Flash component
around17ms and the native inline mainloop around49.7ms. Kernel sums are not
the critical-path time. The next isolated comparisons are register-budget CTA
target3 versus4 and Flash versus cuDNN Dense Prefix with the owned mainloop
unchanged. Neither candidate is a validated optimization until its numerical
gate and complete Attention measurement pass. Historical H3 pilot regression
(607.114s E0c versus632.675s cuDNN E3) remains unresolved at generation level.

## PTXAS serialization root cause and repaired overlap

The early overlap candidates above expressed asynchronous MMA in CUDA, but
their machine code did not retain the intended pipeline. Full build logs contain
PTXAS **info** C7514 (non-WGMMA accumulator access) and C7518 (branch-path WG.DP
dependencies). D128 had149 registers/thread and no spill; SASS nevertheless
placed wait0/fence between individual HGMMA instructions. Neither source-level
async calls nor absence of compiler warnings was sufficient evidence.

Commit `bd0fcd3` separates prologue, uniform steady state and drain. Physical MMA
is issued even for zero-valid selected blocks, with P=0; empty rows still return
zero/-inf. Compiler-only operand fences preserve the live ranges of asynchronous
scores, output and register-source P without adding hardware WGMMA fences.
The repaired function has no C7514/C7518. D128 static HGMMA groups are
`[8,8,4,4]` with wait-group1, compared with the earlier nearly per-instruction
serialization. `inspect_hopper_pipeline.py` preserves exact diagnostic and
instruction evidence. These observations establish codegen, not hardware-counter
utilization or a measured overlap percentage.

On the same real layer25 frozen inputs,25 alternating calls measured serial
LUT-prefetch50.3038ms, old K1/V2 overlap65.1614ms, repaired uniform
overlap50.0160ms, and cuDNN including required ABI materialization45.9120ms.
The repaired overlap is not yet a demonstrated winner over serial prefetch.
Evidence:`evidence/hopper_native_bd0fcd3/frozen_uniform.json` and bounded Nsys.

Separately,19 alternating **complete Attention** calls measured serial84.6096ms,
serial LUT-prefetch78.2767ms, old overlap94.6227ms and cuDNN74.3040ms. Dense
BF16 Flash1037.7063ms and cuDNN670.7643ms establish same-card owned speedup
8.5691x and cuDNN9.0273x. All candidates reproduce captured routes and pass
sampled FP32 references. GPU0 had no external process before/after, but clocks
changed and GPU1 had another job: preserve the exploratory/stability qualification.
Evidence:`evidence/hopper_native_95bfc39/attention_prefetch_pipelines.json`.

Commit `53512b4` now combines the repaired overlap with warp-cooperative index
and valid-length prefetch. Variant4 keeps the CTA sync; variant5 independently
tests using completed WGMMA groups to release buffers without those CTA syncs.
Both pass48 mathematical configurations,4 edges,18 long-window cases and
Graph/two-stream gates, and preserve grouped HGMMA/wait1 without C75xx. Their
Racecheck, complete-integration and production-shape performance gates are still
pending at this checkpoint. No default dispatch has changed.

Full-route analysis gives Video-only adjacent Jaccard0.3627 mean/0.36585 median,
Counts43..268 with CV0.1673. Query group2/4/8 request-to-unique-block ratios
1.4759/1.9478/2.7495 estimate potential reuse only. Count-based scheduling-tail
models are not measured CTA lifetimes. L2/HBM/stall claims remain unavailable
while Nsight Compute reports ERR_NVGPUCTRPERM. FA4 SM90 direct-LUT iteration,
runtime scheduling and H100 real-device acceptance remain open work.


## Real-input asynchronous / masking / scheduling checkpoint

The following receipts are on H200 under the independent experiment root;
small JSON copies are in `optimization/evidence/gpu_tests/h200/hopper_native_bf16`.
No default backend was changed by these experiments.

`hopper_native_97756e1/attention_components.json`: 19 alternating raw-BF16
complete Attention calls, unchanged captured routes and sampled FP32 checks:
serial LUT-prefetch81.709ms, uniform overlap+prefetch80.753ms,
unit-rescale-skip82.370ms, cuDNN with identical peripherals75.928ms.
Dense BF16 Torch cuDNN666.692ms is faster than Flash1035.959ms;
same-card Attention ratios are8.2559x owned and8.7806x cuDNN sparse.
These are neither frozen-kernel nor generation ratios. Matched5090 BF16 is pending.
A separate11-repeat component pass uses each component's actual CUDA stream:
owned Sparse47.388ms, packing/pooling21.666ms, routing7.964ms,
concurrent Dense Prefix20.165ms, assembly2.130ms, LUT0.227ms;
cuDNN Sparse44.169ms and explicit metadata0.074ms. Components overlap and
include event-span queue/host effects; summing them is not Attention E2E.
Bounded Nsight Systems evidence is preserved alongside the JSON.

Variants5 (completion-sync removal) and7 (dedicated producer warp, independent
K/QK and V/PV release frontiers) pass full Racecheck with zero hazards but regress
performance. Variant6 skips unit output-rescales before QK issue; grouped MMA
and correctness pass, but complete Attention regresses. All remain ablations.
Do not infer a benefit from sync removal or producer specialization alone.

`hopper_native_6b0eea7/fa4_blockmask_gate.json` passes28 mathematical/boundary
cases plus updated-metadata Graph and two-stream tests. The isolated patch
`fa4_sm90_block_valid_mask.patch` replaces per-score generic mask callbacks with
one valid-length load per K64 block and the native SM90 R2P mask. It preserves
Prefix joint normalization, ragged and zero-valid semantics. Pinned upstream
is928cdea0aaa96ea99a366109cc64d4207a69b84d. In25 alternating frozen calls:
FA4 generic overlap90.142ms -> blockmask overlap61.308ms; blockmask serial
70.621ms, owned uniform+prefetch50.816ms, cuDNN46.054ms.
Required FA4 metadata materialization is about0.068ms in a separate profiler pass;
it cannot explain the tens-of-ms generic mask gap. Actual FA4 launch resources
are256threads,255registers/thread,82944shared bytes, local0. Static resources
are not hardware utilization. The legal whole-warpgroup224/24 register-budget
candidate passes the same semantic gates, but profiler kernel sums61.912 versus
61.500ms do not establish a material extra kernel win; event-span differences
need queue/host-gap qualification. It is not the default.

`hopper_native_af1aa67/cta_intervals_v2.json` uses a separate globaltimer/smid
specialization; output and natural LSE equal the uninstrumented kernel bitwise.
95872 CTAs across132SMs were recorded per replay. Last-SM completion after median
SM completion occupies0.119%-0.248% of the interval envelope; all132SMs have a
timestamped resident CTA at99.5%. This does not measure executing warps or idle
hardware counters. Head-major plain median51.822ms versus query-major80.001ms;
tracing changes medians by1.05%/1.34%. Event spans validate each interval envelope,
but head-major envelopes vary69.748/59.417/50.404ms even after moving CPU summaries
outside the capture burst. Preserve the earlier anomalous v1 trace too; CPU
statistics were not proven the cause. A large pure tail imbalance is not supported
by these captures; bulk locality/supply remains a better next hypothesis.

H100 acceptance, matched two-card BF16, and complete Hopper H3 generation/quality
remain open. The historical10-update H3 pilot regression is not resolved by these
Attention measurements. Nsight Compute ERR_NVGPUCTRPERM remains a hard limitation;
no L2-hit, HBM-byte, warp-stall or dynamic-overlap percentage is claimed.
