# Anemoi SM120 / Hopper execution audit

This audit compares complete DraftAttention 2 execution as well as its frozen
executor. H100 final acceptance is pending. No historical runtime, environment,
completed artifact or other user's task is modified. New experiments use
independent detached worktrees of `optimization/native-sparse-attention-backends`.

## What is established

The historical SM120 advantage is reproducible on synthetic and the same real
H3 FP16 operands, in both the sparse mainloop and complete Attention. It is not solely an adapter
conversion effect. Hopper's reference is a different cuDNN implementation, with
a different hardware pipeline. A comparison of “our kernel” against a single
architecture-independent “cuDNN kernel” does not describe the actual experiment.

The remaining current Hopper BF16 gap is much smaller than the original port's
FP16 gap. Current owned and cuDNN BF16 kernels have similar launch resources;
the large SM120 register/shared-memory difference does not carry over. Exact
attribution of every millisecond still requires the controlled source-feature
ablations described below. Static code is not hardware-counter evidence.

## Source and binary identity

The pinned public upstream default in this checkout is `origin/master`, commit
`97a1c8b14f26f387214c8cfb8fc7e890390b93b4` (2026-09-29). We do not silently replace
it with a newer repository state or assume a branch named `main` exists.
`benchmarks/audit_source_identity.py` records upstream/current SHA256 for89
tracked source files;56 were unchanged at the initial audit checkpoint.

The actual SM120 FP16 instantiation, `q64_attention.cuh`, phase composer and
primitives match this upstream byte for byte. The host initializer-list fix is
a compile-compatibility fix outside the FP16 dispatch. The shared DraftMap source
adds SM90 admission only for the SM89 entry. Experimental Router changes are
guarded; historical SM120 binaries are reused and hashed independently of the
new source checkout. Source equivalence alone does not prove binary identity.

cuDNN frontend1.35.1 corresponds to upstream release commit
`9fcfa0e86cff618778fcfb9eb0e96b541dcf2cef`; CuTeDSL4.9.1 and Torch2.9.1+cu128 are
recorded in each experiment. Installed BSA API SHA256 is
`bc46e44f198246362adbd6a83b5dd514d87d3ff9aaa2a8e1cb7f3de7667200d3`.
The SM90 forward's optimization comments belong to the distributed wheel:
its SHA matches wheel RECORD. They are not evidence of an unrecorded local patch.

Local small evidence: `optimization/evidence/cross_architecture_audit/` in the
parent workspace. Full tensors, disassembly, binaries and Nsight traces stay in
the corresponding server's `audit/cross_architecture_v1/` directory.

## Original execution path, including inactive-code traps

| Component | Actual original mechanism | Retained / changed on Hopper |
|---|---|---|
| Partition | Cached Ragged2D indices, slot-valid, counts, inverse; spatial blocks, not consecutive-token rechunking | Retained exactly |
| SM120 pure FP16 preparation | Spatial CUDA pack; original FP32 Mean and Max reductions; no low-bit operand phase selected | Retained baseline; fused Max variant remains a separately measured peripheral optimization |
| Historical SM89 preparation | Fused traversal also generated unused quantized payloads in pure FP16 | E1 disables payload generation, retaining original traversal and rounding |
| DraftMap | Mean/Max descriptors, library GEMMs, fused probability calculation | Same route arithmetic; newer BF16 executor still uses original narrowed descriptors |
| Router | Stable per-head global 2-D pair ranking, anchors, variable row counts | Same selection; retained scatter/warp compaction changes execution, not budgets or IDs |
| LUT | Logical video IDs lowered to physical blocks; SM120 pure FP16 consumes explicit Prefix IDs, SM89 uses implicit Prefix | Owned Hopper consumes native implicit physical LUT; cuDNN gets explicit IDs |
| QK/PV | Four-warp SM120 `mma.sync`, `ldmatrix`, vector `cp.async`;64x64 logical blocks | Owned Hopper uses SM90a WGMMA/TMA with the same selected block set |
| Shared storage | Q16KiB plus aliased K/V16KiB;128-byte XOR swizzle; output reuses storage | Hopper WGMMA-safe layouts, independent asynchronous K/V frontiers |
| Softmax | Online FP32 max/sum/output state; masked Ragged tail; V copy overlaps score processing | Same mathematical normalization with BF16 MMA operands; output/LSE verified independently |
| Prefix Query | Dense raw-input branch on a separate stream, full valid KV | Preserved; FA4 SM90 Dense Prefix is an independent improvement |
| Assembly | Fused inverse spatial gather and BHSD-to-BSHD output, Prefix integration | Preserved, BF16 specialization added; about2.1–2.3ms in recent H200 traces |
| Lifetime / Graph | Request-static layout caches, asynchronous launches, stream join before assembly | Dynamic Graph and stream gates retained; complete-model Graph admission is separate |

**Important correction:** `inst_q64_k64_d128_fp16.cu` defines `MPA_CTA_Q=64` and
`MPA_WARP_Q=16`. Thus `num_tiles_q=1`, not2. The D128 two-fragment score-stash /
Q-reload branch elsewhere in the phase composer is **inactive** in this actual
Q64 comparison. It must not be cited as the measured source of the5090 win.
Likewise, implicit Prefix is not a special advantage of the actual SM120 path:
its FP16 launcher passes0 implicit stages and consumes explicit Prefix IDs.

The original is not a completely serial, overlap-free kernel. In its active
single-fragment path, V's `cp.async` is committed before online softmax, row-sum
and probability conversion, and waited immediately before PV. It deliberately
reuses K storage for V. Increasing hardware sophistication can lose this resource
tradeoff; mere presence of TMA does not guarantee lower latency.

## Recovered history and fresh synthetic reproduction

Historical production geometry: grid107x24x42,56heads,D128,Prefix1415,
Q64/K64, density0.05, Mean0.8/Max0.2, all internal FP16. The early random std1
test recorded132.6135ms original vs148.7901ms cuDNN complete Attention. Separate
profiler records identify76.3059ms original vs93.0136ms cuDNN sparse mainloop.
These are historical synthetic Attention results, not real H3 generation.

The new deterministic synthetic reproduction uses exact, hash-verified dyadic
FP16 inputs (PCG64 seeds43001/2/3); it does not claim bitwise identity to the
earlier std1 random workload. Both arms share QKV, exact frozen routing, scale,
valid lengths, precision and Dense Prefix backend.31 calls alternate arm order.

| SM120 scope | Original executor | cuDNN | Interpretation |
|---|---:|---:|---|
| Mainloop compute, separate Torch profiling |77.2498ms|94.0959ms|Profiler kernel sum,3 samples; corroborated by bounded Nsight |
| Frozen backend CUDA event span |78.1774ms|95.1788ms|Includes launch/scheduling, excludes dynamic LUT preparation |
| Complete Attention, common original peripherals |129.1015ms|146.7644ms|Original faster31/31 paired calls |
| Complete Attention, common retained peripherals |117.6912ms|135.0680ms|Original faster31/31 paired calls |
| Independent complete repeat, original peripherals |129.1724ms|146.7682ms|Second31-call run |
| Independent complete repeat, retained peripherals |117.4366ms|135.0572ms|Second31-call run |

The data support a real kernel difference under these conditions. They do not
prove how much of it comes from register lifetime, shared capacity, instruction
issue or cache behavior. The directly measured metadata difference is only
about0.41ms (legacy0.5081ms vs explicit lowering0.0947ms) and favors cuDNN, so it
cannot explain cuDNN's approximately17ms disadvantage here. These stage timings
are independently sampled and must not be algebraically subtracted from E2E.

## Actual architecture-specific kernels and resources

Bounded Nsight launch metadata,128threads/CTA for each sparse kernel:

| Device / precision | Actual kernel | Registers/thread | Total shared bytes | Local bytes/thread |
|---|---|---:|---:|---:|
|5090 FP16|`mixed_attention_sm120_q64_kernel<128,false,true,false>`|168|32768|0|
|5090 FP16|`BlockSparseAttnForwardSm120Blk64`|244|49280|0|
|H200 BF16 current owned|`draftattn_hopper_uniform_overlap_bf16`, prefetch|146|66816|0|
|H200 BF16 cuDNN|`BlockSparseAttnForwardSm90Blk64`|142|65664|0|

The original SM120 block is `(32,4,1)` and cuDNN's is `(128,1,1)`. Reporting
blockX alone would incorrectly call the original a32-thread kernel; the launch
analyzer now reports all dimensions and their product. Both launch95872 CTAs
for this production shape, not different logical Query masks.

SM120 cuDNN uses TMA with warp-level FP16/BF16 MMA, not WGMMA or tcgen05. It keeps
Q fragments resident in registers across the selected-list loop; original
Anemoi's shared-Q design has a different register/shared-read tradeoff. cuDNN
uses separate Q/K/V storage and TMA output store, always producing LSE. Original
FP16 returns no usable LSE. This additional contract is recorded rather than
silently equated with optional-LSE execution.

Hopper cuDNN uses WGMMA/TMA, K1/V2 buffering, register-source PV and
`wait_group1`, plus list/length prefetch, masking and conditional-rescale
specializations. Current owned code has recovered genuine grouped HGMMA /
wait1 codegen, native Prefix consumption and index windows. Both now have
roughly the same storage and residency class. Static SASS shows instruction
families and issue groups; it does not measure dynamic overlap or utilization.

An earlier SM120 V-prefetch ablation independently increased owned shared
memory32→48KiB at unchanged168registers and regressed frozen82.114→84.467ms,
repeat82.142→84.545ms. This supports a resource-sensitive tradeoff, but explains
neither the entire cuDNN difference nor measured achieved occupancy. It remains
rejected. NCU reports `ERR_NVGPUCTRPERM`; no driver permission changes or retries.

## Actual H3 operands and matching status

Original H200 layer25 raw snapshot SHA256:
`cf9df966aedb5aa48e1a0d719f6cb07b2612cc25a449d69f230f2a2225e478b0`.
The compact artifact removes only redundant packed QKV; it retains original raw
BF16 QKV, exact explicit route, valid lengths and Ragged layout. Compact SHA256:
`7753b9e85938a951cd3a9ed7d68677428e7860c6e228cb7097207dbac40e94b0`,
5,367,129,877bytes. Large tensors are never sent into model context or downloaded
to the Mac. Direct inter-server routes failed; encrypted compressed SSH streaming
through the Mac network is an explicitly recorded fallback, without disk staging.

The FP16 audit explicitly casts the original BF16 values before both executors.
Frozen comparisons use the captured route on both cards. Complete Attention
keeps each card's unmodified Router and verifies identical new/old selections
within that card. Across cards,288 Count rows and290 selection rows differ,
with298 symmetric-difference block pairs out of10,411,688 captured pairs.
These distinct scopes are never described as bitwise-identical cross-card E2E routes. Captured counts43–268,
mean108.5999, are materially less uniform than the synthetic history's68–154.
New seven-head and full56head H200 references and exact-route gates pass.

H20031-call real FP16 repeat, same original peripherals: E0c120.3861ms vs
cuDNN76.3261ms. With retained FP16 peripherals:116.8858 vs78.2333ms. The peripheral
change is not automatically beneficial to cuDNN; stream/resource interaction
must be measured. Frozen compute86.0528 vs44.9736ms in a separate3-call profiler
pass. Dynamic metadata0.2402 vs0.0998ms. Frozen prepared backend event spans
94.5544 vs43.8725ms. These are distinct timing scopes, not additive medians.

The cross-server transfer is complete and SHA-verified. Actual5090 FP16,
31 alternating calls, two repeats on the same real artifact/frozen route:

| Scope | Original Anemoi | cuDNN |
|---|---:|---:|
| Frozen compute, first independent profiler pass |78.914ms|96.058ms|
| Frozen compute, independent repeat |78.887ms|96.351ms|
| Frozen including dynamic metadata preparation |82.201ms|97.551ms|
| Complete original peripherals |132.461ms|147.961ms|
| Complete retained peripherals |121.676ms|136.462ms|
| Complete original peripherals, repeat |132.124ms|147.866ms|
| Complete retained peripherals, repeat |121.717ms|136.434ms|

The win/reversal survives matched real operands. Device-local Router differences
are recorded separately above. BF16 owned Hopper is not an FP16 port ablation.
H200 FP16 port controls, same real input/retained peripherals: original correct
116.722ms, alias layout116.673ms, split-K/V112.512ms, cuDNN72.937ms. Pure kernels
are86.930/86.959/81.848/45.812ms respectively in a separate profiler pass.

## Controlled cuDNN source-feature attribution

36 Prefix/ragged/empty/poison/Output/LSE mathematical cases pass. Every feature
configuration has its own JIT cache, because upstream's constructor flags are
not present in its API cache key. Installed source is unchanged. Two31-call
BF16 real-frozen repeats, including dynamic ABI preparation:

| Feature configuration | First ms | Repeat ms |
|---|---:|---:|
| Default |47.638|47.916|
| No window prefetch |48.640|48.823|
| No lean consumer |52.598|52.867|
| No window or lean |52.222|52.251|
| Full boxes, no window |47.145|47.328|
| Plain |51.520|51.793|

The combined lean mask/conditional-rescale feature contributes about5ms;
window prefetch contributes about1ms in this experiment. Their interactions
are not additive. The two pieces of the lean feature have not been separately
GPU-validated. The opt-in split-feature diagnostic harness is preserved but
unvalidated, and is not used in the release path. Full boxes are not promoted
from this frozen-only result.

Owned lane-hoisted Ragged mask variant11 passes48 mathematical cases plus
Graph/Stream gates. Two event passes show51.706→50.723ms and51.702→50.755ms,
but independent pure-compute profiling is inconsistent. Complete Attention
70.707→70.874ms regresses. It is not promoted. No new owned-mainloop candidates
are developed for the cuDNN release.

## Current BF16 Attention and model-level limits

At the earlier audit checkpoint, actual-raw-input BF16 complete Attention, common vector preparation,
FA4 Dense Prefix and optimized exact Router: owned70.4675ms vs cuDNN65.6285ms.
The actual correlated timeline gives sparse mainloop medians about49.82/46.24ms
with resources shown above. The remaining E2E gap includes branch interference,
not only independently timed sparse mainloops.

That checkpoint's validated full Dense FA4 SM90 denominator is562.1450ms, faster than Torch
cuDNN671.6121ms and Torch Flash1040.3015ms. Thus current BF16 Attention speedup
is7.9774x owned and8.5656x cuDNN. Earlier9–10x used a weaker Dense denominator.
Historical5090 FP1612.467x is not a matched BF16 comparator.

The final installed-profile31-call repeat records owned66.009ms, cuDNN64.455ms,
and fastest Dense FA4567.024ms: BF16 S_H2008.590x/8.797x. cuDNN wins18/31
paired calls; instrumented samples can reverse this small difference. These
figures supersede the earlier checkpoint rather than changing its denominator.
H100 acceptance and a matched BF165090 Dense denominator remain unavailable.

The matched10-update BF16 model pilots took602.6389s original peripherals vs
605.5428s vector+FA4 Prefix. Both used100 owned calls and identical20 verification
decisions (8Accept/12Reject). Dense warmup forward sums492.6836/494.9992s explain
2.3156s of the2.9040s total difference, while sparse core totals8.1178/8.4159s
also fail to establish a model gain. It is incorrect to promote Attention-only
improvements as generation speedup or describe these as complete49-update runs.

The later full49-update cuDNN Relay run takes1971.838s versus3023.548s native H3
Torch Flash Dense (1.533x complete denoising); verifier/replay/synchronization
are included. It records261 ACCEPT/129 REJECT,1950 actual cuDNN calls and
80.934GiB peak allocated, versus75.286GiB Dense. The first8 updates and final2
are Dense. Shared-server load and Sparse-only first-use instrumentation are
recorded; this is not a fastest-full-model-FA4 or H100 result.

Both358-frame exports and GPU quality evaluation finish: PSNR18.428dB,
SSIM0.719916, LPIPS0.218891 versus Dense. These are not lossless-quality results;
without a full49-update old-Sparse reference, they do not isolate the effect of
replacing the backend. Audio numeric SNR3.319dB is not perceptual audio quality.
See [release evidence](evidence/h3_release_validation.json) and the explicit
limits in [hopper_cudnn.md](hopper_cudnn.md).

## Root causes, confidence and revised work

1. **Why5090 wins:** a reproducible mainloop advantage plus retained specialized
   preparation; explicit metadata cost does not explain it. The smaller original
   shared footprint and shorter operand live ranges are code/resource-supported
   hypotheses, partially supported by the rejected extra-V-buffer ablation.
   No dynamic counter evidence establishes a unique percentage attribution.
2. **Algorithm-specific advantages:** native64-block routing, exact spatial
   packing, variable row lists, fused preparation and assembly survive on Hopper.
   They do not require changing the sparse algorithm or reducing its budget.
3. **What was lost / recovered:** the first generic native path added explicit
   Prefix ABI conversion; owned now consumes the original implicit LUT. The
   first overlap implementation was actually serialized by PTXAS C7514/C7518;
   repaired uniform lifetimes recover real grouped MMA codegen. Initial232reg
   dual-WG design was reduced to146reg current execution. These are measured
   implementation regressions and repairs, not a claim that FA3 is unsuitable.
4. **What is not lost:** no per-Query KV gather, merged masks, extra logical
   blocks, low-bit operands or mandatory global BHSD copy has been introduced
   in the current owned path. Two independent K/V frontiers do cost shared
   capacity compared with the old aliasing kernel, while enabling async MMA.
5. **Why audited Hopper cuDNN led:** it has the same native hardware foundation
   with a more specialized inner iteration. Remaining measured gap is about
   3–5ms at that checkpoint, subsequently narrowed to about1.55ms in the normal
   release repeat. This is not explained by missing WGMMA or high occupancy alone.
   Source-feature ablations independently disable prefetch, lean softmax and
   row-aware boxes, using private JIT caches; installed code stays untouched.
   This separates their contributions without changing the released cuDNN code.
6. **Release choice:** the admitted Hopper BF16 path uses cuDNN with Anemoi's
   retained specialized peripherals. Owned Hopper remains explicitly selectable
   experimentation; no further owned Mainloop candidates are added. Future
   peripheral changes require complete paired E2E gains and mathematical,
   route, Prefix, Graph and stream gates. An owned-kernel win is not a release
   condition; H100 remains the final hardware acceptance target.

## Reproduction and outstanding matrix

H200 root `/data/zhouxiaoling/anemoi-native-sparse-20261228`;5090 root
`/tmp/anemoi-native-sparse-20261228`. New FP16 metadata-inclusive audit source is
`worktrees/audit-f59f286`; causal cuDNN source-feature harness is
`worktrees/audit-features`. Each invocation checks fresh GPU state and uses an
idle GPU. Shared-server external processes are recorded even when another GPU
is idle; no results are called isolated H100 acceptance.

```bash
CUDA_VISIBLE_DEVICES=0 env/bin/python \
  worktrees/audit-f59f286/benchmarks/benchmark_matched_dense_sparse.py \
  --snapshot audit/cross_architecture_v1/paired_real.pt \
  --expected-snapshot-sha256 7753b9e85938a951cd3a9ed7d68677428e7860c6e228cb7097207dbac40e94b0 \
  --repeats 31 --profile-repeats 3 --skip-dense \
  --groups E0c retained native_legacy_peripherals native \
  --profile-attention --output /new/nonexistent/paired.json
```

`--skip-dense` is explicit: this sparse-vs-sparse audit does not invent a Dense
denominator. Normal timing and bounded Nsight capture are separate invocations.
Under external CUPTI collection use `--skip-torch-profile --nsys`; missing Torch
CUDA events are unavailable evidence, never0ms kernels. Nsight captures include
raw backend, actual metadata allocation/materialization, prepared backend and
complete Attention with NVTX labels. Workspace results report incremental peak
and live output bytes; they are not assumed to equal total process VRAM.

The verified same-real-input5090 reproduction, SM90 FP16 layout controls,
source-feature ablations and both new bounded timelines are complete. The new
release chooses cuDNN for admitted SM90 BF16 Q64, retains SM120 original, and
preserves owned Hopper as explicit experimentation. See [hopper_cudnn.md](hopper_cudnn.md)
for the actual default profile, current paired results and installation.

Pending: matched BF165090 efficient Dense denominator; H100 and SM100 hardware;
full49-update old-Sparse quality comparison; fastest-full-model-FA4 generation
reference; perceptual audio quality and other model cases. Full Relay Sparse,
native Dense and GPU quality are complete and tracked separately from historical
pilots. Unsupported combinations stay N/A.
