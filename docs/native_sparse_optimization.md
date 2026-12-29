# Native sparse attention optimization

## Current Hopper release profile

SM90 BF16 Q64 defaults to the optimized cuDNN Sparse path, with the validated
vector preparation, exact warp-pack Router and FA4 Dense Prefix. Installation,
dispatch, measured results and outstanding model/hardware acceptance are in
[hopper_cudnn.md](hopper_cudnn.md). Owned Hopper kernels below remain explicit
experiments. Historical measurements below are not current generation claims.

## Acceptance metric and current matched evidence

The primary objective is `S_H200 >= S_5090`, where each S is that device's
fastest validated Dense divided by Sparse at the **same timing level**.
Old/new Sparse improvement is secondary. Kernel, complete Attention and full H3
generation have independent denominators. Generation includes verification,
rejection/replay, communication and synchronization; neither synthetic Attention
nor the10-update pilot establishes generation speedup.

`benchmarks/benchmark_matched_dense_sparse.py` generates identical FP16 raw QKV
from bounded CPU PCG64 chunks, records SHA256, then uses the actual original
spatial preparation, DraftMap and global pair router. Both physical devices'
production input hashes and frozen active-route hashes match. Each Sparse arm
checks exact route IDs/counts before timing. Raw backends reuse those frozen
operands/routes, with separate explicit-SM120 and implicit-Prefix-SM90 ABIs.
Dense attends to every real KV using exclusive Torch Flash or cuDNN SDPA; both
are sampled against FP32 and the faster measured candidate supplies the
denominator. No sparse mask, dtype conversion, math fallback or first JIT is
included in the warm results. This is the fastest **tested** Dense candidate,
not proof of the optimum across every available external implementation.

First production-shape results, FP16, video107x24x42, H56,D128,Prefix1415:

| Device / scope | Dense ms | E0c Sparse ms | Optimized Sparse ms | Dense / optimized Sparse |
|---|---:|---:|---:|---:|
| H200 / video-query backend GPU compute |636.514|86.493|42.990|14.806x|
| RTX5090 / video-query backend GPU compute |1523.543|80.424|80.424|18.944x|
| H200 / complete Attention |631.036|123.554|68.618|9.196x|
| RTX5090 / complete Attention |1514.181|131.538|120.939|12.520x|

The target is **not met** at either Attention level. The first row scopes sum
actual GPU compute kernels inside raw backend calls (including cuDNN's small
scheduler kernels), with three profiler repetitions; event spans are reported
separately and are not called pure mainloop time. Complete Attention uses nine
alternating event/wall samples and includes packing/pooling/router/metadata,
Dense Prefix Query and output assembly. The tested devices were idle before
launch, but other GPUs on each host were busy; these are exploratory results
pending a formal load/clock-stability audit. Receipts live outside this repo in
`optimization/evidence/gpu_tests/{h200,sm120}/matched_production_v1.json`.

Reproduce with the appropriate isolated Python and visible GPU:

```bash
python benchmarks/benchmark_matched_dense_sparse.py \
  --frames 107 --heads 56 --prefix 1415 --repeats 9 --profile-repeats 3 \
  --output /new/evidence/matched.json
```

## Real H3 frozen-input diagnostic

`capture_h3_sparse_operands.py` successfully captured layers1/25/50 of one real
canonical Relay forward at effective update11, restoring the admitted E0c
post-update10 state by exact hash. This completes ZERO scheduler updates and is
not generation. Each5.42GB snapshot remains on H200 in
`h3/real_operands_update11_v2`, with a SHA256 manifest. No QKV was copied to Mac.
Layer50 contains rows selecting all1735 KV blocks; row-count tails are real.

`replay_h3_sparse_operands.py` validates bounded real rows against FP32 and
alternates old/new executors within one GPU process. Layer25 backend medians
were96.287ms E0c and42.898ms cuDNN; compute-kernel medians86.832/44.832ms.
cuDNN's first-call wall was1669.5ms, separately recorded. Layer50 also passed,
with86.872/41.499ms compute medians. A bounded actual-H3 Nsight capture confirms
the warmed `bsa_fwd_sm90` kernel at41.020ms. This supports a warmed Mainloop
improvement, but does not resolve the historical pilot's end-to-end regression.

The pilot's Sparse-core update9/10 totals were6.357/6.148s E0c versus
29.757/3.737s E3. Initialization contributes a strong hypothesis; no part of
that cold cost may be silently discarded. Full generation and actual native
Dense dtype still require a new, instrumented model run.

```bash
python benchmarks/replay_h3_sparse_operands.py \
  --snapshot /server/h3/real_operands_update11_v2/real_sparse_layer50.pt \
  --repeats 9 --profile-repeats 3 --output /new/evidence/replay.json
```

Isolated `--tune-sm90` experiments do not patch installed packages. On real
layer50, default/full-tile-TMA/Split2/Split4 backend medians were
42.055/43.074/59.235/60.155ms. All18 small Prefix/output/natural-LSE references
pass, but no tuning candidate demonstrated a win. Their private compilation
caches prevent constructor-option experiments from reusing the default binary.

## Opt-in Dense Prefix dispatch experiment

Complete Attention profiling identifies about17ms of GPU compute in the
original Dense Prefix Query, versus40ms in the sparse Mainloop. The opt-in
`ANEMOI_PREFIX_SDPA_BACKEND=cudnn` uses exclusive cuDNN SDPA for this same Dense
subproblem, preserving dtype, scale and all-valid-KV semantics. The default is
unchanged; `flash` is also an explicit exclusive mode. Unsupported dispatch
fails instead of falling back. No Sparse routes or joint video-query softmax
are changed. cuDNN Prefix is experimental until repeated performance and H3
quality admission; it is not automatically enabled by `ANEMOI_SPARSE_BACKEND`.

Small integrated24-case FP32 references pass with exact IDs/counts; direct
FP16/BF16 Prefix, changed-input CUDA Graph Replay and two-stream checks pass
all16 cases. First production comparison: default69.539ms vs cuDNN Prefix
67.279ms complete Attention; the Prefix kernel itself17ms ->9.956ms. Most of
the Prefix work overlaps preparation, so its isolated savings do not translate
one-for-one into Attention latency. Repeat validation is recorded separately.
The independent11-repeat run measured69.841 ->67.510ms (1.0345x), output max
absolute difference0.00003052 and exact route IDs/counts. This remains opt-in:
the resulting H200 S=9.439x is still below the repeated5090 retained S=12.467x.

```bash
python benchmarks/validate_integrated_sparse.py --prefix-sdpa cudnn --output /new/integrated.json
python benchmarks/validate_prefix_sdpa.py --output /new/streams_graph.json
python benchmarks/benchmark_matched_dense_sparse.py --frames 107 --heads 56 \
  --prefix 1415 --test-prefix-cudnn --output /new/matched_prefix.json
```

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
| H200 SM90 | Six Prefix cases FP16 and BF16 passed | Passed | Relay 10-update E3 admission passed; full49/quality pending |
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

## Profile-driven SM120 preparation optimization

`ANEMOI_SM120_FP16_PREPARATION=fused_max` reuses the compiled FP16-only CUDA
preparation traversal for spatial packing and Max descriptors, without allocating
quantized operands. It keeps the original PyTorch FP32 Mean reduction unchanged.
Only pure-FP16 Q64 is admitted; other settings raise. The default stays `legacy`.
This is an SM120 peripheral optimization, not an SM100 pipeline or a new router.
The input contract is finite valid Q/K/V; invalid physical slots are zero-filled
by packing and excluded from Max descriptors through the existing slot mask.

The discarded all-fused-Mean prototype differed by up to 0.000244140625 in pooled
FP16 descriptors on the production synthetic shape. Although that sample's route
did not change, it was rejected. The retained variant preserves packed operands,
Mean/Max descriptors, DraftMap, route IDs/counts, and final legacy output bitwise.

SM120 production-shape profiling identified the native mainloop regression:
legacy sparse 76.306 ms versus cuDNN SM120 blk64 93.014 ms in separate profiled
single calls. Both retained the same approximately 34 ms Dense Prefix kernel;
packing was approximately 6.6 ms, with substantial additional reduction/masking
work. Kernel names and compressed Kineto traces are preserved in the evidence.
The pinned cuDNN API explicitly rejects `kv_splits != 1` on SM120, so unsupported
Split-KV tuning is not attempted there.

Production synthetic complete-attention measurements on an initially idle 5090
GPU3, nine samples, FP16 std=1 inputs, original global router, 107x24x42 video
grid, 56 heads, D128, Prefix1415:

| Arm | Median CUDA-event ms | Relative to E0c | Output vs E0c |
|---|---:|---:|---|
| E0c | 132.3270 | 1.000x | Reference |
| E2 cuDNN | 148.0860 | 0.894x | relative L2 0.00051315 |
| E4_prep = E0c + fused packing/Max | 122.5872 | 1.079x | Bitwise equal |

Preparation-only retained variant: 18.7372 -> 8.5216 ms. Complete-attention peak
allocated memory was unchanged at 12,806,968,320 bytes for E0c/E4_prep; do not
claim a peak-memory saving from shorter-lived preparation buffers.
These are synthetic Attention E2E results, not H3 generation or quality results.
Repeated stable-host measurements are still required for a formal speedup claim.

H200 preparation-only was rerun sequentially without another own benchmark:
28.9666 -> 15.2357 ms, while other users still occupied the GPU at 100%.
The removed payload remains 2,378,512,416 bytes; BF16-input-to-FP16 preparation
also preserved packed operands, descriptors and routes in the small test.

Use `benchmarks/profile_integrated_sparse.py --group E0c|E2|E4_prep --output ...`
for a single warmed complete-attention Kineto capture and bounded kernel summary.
`benchmark_fp16_preparation.py --reference sm120 --preserve-reference-mean`
checks the retained preparation variant against the original pack/pooling path.

## Direct FastVideo Hopper BF16 arm

The independent BF16 adapter calls only the isolated native operator, never the
FastVideo Python auto-dispatch entry point. It admits SM90, batch1, contiguous
BHSD BF16, D64/D128, and the fixed D**-0.5 scale. Unsupported devices, precision
and scales raise instead of casting or falling back. Build manifests pin
FastVideo `59bc24d5e2b18149eb507d0e030b5468937a7a3f` and ThunderKittens
`6c27e28c8115d1839d9eeeb530913c184a75fc87`; the loader verifies the binary SHA256.

`benchmarks/build_fastvideo_sm90.py` compiles the unmodified Hopper CUDA file
plus a minimal project-owned registration binding, targeting **9.0a**, against
the isolated Torch2.9.1 environment. This is a tested source build, not a claim
that the upstream wheel's Torch2.12.0 dependency is met. No historical package,
driver, source or environment is upgraded. Set the isolated environment's `bin`
on PATH for Ninja and CUDA_HOME to the compatible CUDA12.9 toolkit before build.

The kernel dereferences its first KV ID before the main loop. When empty rows
are admitted, the adapter creates safe physical metadata (at least one access),
then restores mathematical empty-row output0 and LSE=-inf. This explicit path
clones indices and masks outputs on GPU; its cost is not hidden. Normal nonempty
Prefix1415 production rows need no such copy. Native statistics are converted
from `-sqrt(D)*ln(Z)` to natural LSE; all Prefix KV participate in one softmax.

H200 GPU references pass all six Prefix lengths with BF16-specific FP32 output
and LSE oracles, ragged63/60/64, finite padding poison and unused-index poison.
Actual graph replay observes changed metadata, and two independent stream owners
pass. The shared input validator also passes the repeated cuDNN FP16 regression.
Static forward SASS contains 40 HGMMA, 10 UTMALDG and 4 UTMASTG instructions across
the D64/D128 specializations; D128 reports128 registers and no local memory.

Frozen production-shape BF16 backend calls under external H200 load, nine
samples: cuDNN142.4334 ms versus FastVideo162.2572 ms. Same BF16 tensors and
frozen routes; output relative L2 between backends0.0030444, natural-LSE max
difference0.00002480. This is **not** FP16-vs-BF16 or complete-attention timing.
FastVideo is therefore retained as a validated BF16 candidate, not promoted as
the fastest executor or integrated into the default FP16 H3 path.

```bash
export ANEMOI_FASTVIDEO_SM90_MANIFEST=/absolute/path/to/fastvideo_sm90_build.json
python benchmarks/validate_native_sparse.py --backend fastvideo_hopper --dtype bf16 --output fastvideo_check.json
python benchmarks/validate_native_sparse_graph.py --backend fastvideo_hopper --dtype bf16 --output fastvideo_graph.json
python benchmarks/benchmark_native_sparse.py --dtype bf16 --fastvideo --blocks 1712 --heads 56 --prefix 1415 --output fastvideo_bench.json
```

## Remaining validation boundaries

Nsight Systems traces and actual kernel summaries exist for SM90 and production
SM120 attention. Nsight Compute on both hosts fails with ERR_NVGPUCTRPERM. No
counter-based Tensor Core utilization, warp-stall or achieved-occupancy numbers
are claimed. Profiling does not change shared GPU clocks or flush other users'
caches, and this task does not modify driver permissions to bypass that limit.

SM120's declared `MPA_FP16_PIPELINE` and `MPA_FP16_CTA_K` constants are unused in
the current phase implementation; merely changing them is not a real pipeline
optimization. Any later change needs a distinct native launch and GPU oracle.
H100/B200 remain physically untested. H3 generation, acceptance/replay counts,
matched Dense quality and new-verifier-grid GPU admission remain separate gates.

## Prepared, unverified SM100 FlashInfer adapter

`backends/flashinfer_sm100.py` is an experimental standalone BF16 D128 MHA
adapter for SM100/103 only. Hopper and SM120 raise before importing FlashInfer.
It freezes original explicit IDs/counts/valid lengths, accepts rectangular Q/KV,
uses only `backend="cute"`, passes no quantization scales, requires explicit
Split-KV1..256 (never `auto`), and defaults to static scheduling. Natural LSE is
optional. This is not a validated B200 kernel, installed environment or H3 path.

Set `ANEMOI_FLASHINFER_SOURCE_ROOT` to an editable, clean FlashInfer checkout at
`fc1894356579d013dbf47c0cb1bf8dee100014a9`. The lazy loader checks its Git commit,
critical API/core/dispatch hashes and imported module path. Dependency installation,
CUDA/CuTe compatibility, JIT compilation, graph capture, empty-row behavior and
native kernel profiling still require actual SM100 hardware.

Input BHSD-to-BSHD arguments are strided zero-copy views. Source audit found an
important extra cost: this pinned BF16 API always copies native BHSD output into
contiguous BSHD before returning. Restoring this adapter's contiguous BHSD adds
another output copy. Both copies belong in Attention E2E, not kernel-only time;
do not report this path as zero-copy or assume an `out=` buffer removes them.
The current original H3 assembler also requires FP16 video output. Integrating
this BF16 arm requires separately tested BF16 packing/output assembly, not an
unrecorded cast to FP16. No such cast or algorithm/routing fallback is added.

`tests/test_flashinfer_sm100_contracts.py` checks CPU-only field mapping, input
view aliasing and rejection of other architectures/implicit FP16/automatic splits.
Mocks bypass CUDA validation only in the mapping test; these tests do not prove
native numerical correctness, performance, memory admission or device support.

## H3 native-backend admission harness

`benchmarks/prepare_h3_native_run.py` uses the project's canonical H3 pointer,
official preparation tool and validators in a fresh output directory. It keeps
the existing threshold69, coefficient function, conditioning/seed, scheduler,
1344x768/362-internal geometry, verifier107x6x11, and all other method parameters.
It refuses overwrite, requires a clean frozen Anemoi worktree with prebuilt
extensions, records its commit and binary hashes, and creates the TP1 `single`
loader config required by the canonical H200 entry point. The stale source-local
TP8 loader file is not treated as the effective parallel configuration.

Use a separate frozen Diffusers runtime copy with `--diffusers-runtime`. Both
original Runtime trees and completed/active sources remain untouched. The
launcher checks source/extension fingerprints and free memory before any model
loading. Its weights-plus28-GiB headroom check is a preliminary safety gate,
**not** a proof of full production-shape admission or absence of later OOM.

The inherited optional external FA2 extension fails its Torch ABI import on this
host. This is recorded, not ignored or counted as Sparse execution. The new
common harness explicitly selects Diffusers `_native_flash` and Torch's exclusive
SDPA FLASH_ATTENTION context for the identical Dense components in every arm.
It does not permit math/efficient SDPA fallback. Sparse E3 still must call the
strict cuDNN adapter. This Dense choice must also be retained in new E0c and
matched Dense-reference runs; historical timings with unknown dispatch are not
interchangeable references.

`--pilot` uses the existing entry point's first10 updates of the unchanged
49-update schedule, including its initial native/wrapped identity check and
new-grid verifier exercise. This is an admission prefix, not a shortened formal
generation or a delivered video. No pilot is labeled a completed fixed-tail
result. Formal generation keeps all49 effective updates and Dense updates48/49.

`run_prepared_h3.py` is copied and hashed into each run. Launch its generated
`native_launch.json` argv with the exact recorded environment; it uses isolated
single-process torchrun, records failures and peak memory, and never changes
other jobs, GPU clocks, parallelism, model precision or offload settings.
Completion still requires auditing the original profile, actual loaded extension
paths, verification records, and matched quality outputs; a process exit0 alone
is not a generation/quality pass.

The first model-loading pilot loaded all638 parameters, then failed on a missing
`Qwen3VLForConditionalGeneration` import from inherited Transformers4.56.0. It
never entered denoising. The isolated environment now pins Transformers4.57.3
(`requirements-native-sparse-h3.txt`); the historical environment stays unchanged.
The launcher exercises the actual Qwen3-VL and H3 modular-pipeline lazy imports
before model loading and records module paths, hashes and package versions.
Run the generated launch command with `--check-dependencies-only` appended for a
preflight without loading weights or running inference. These third-party
imports can initialize the CUDA context; this is explicitly recorded and must
not be described as a CPU-only check. This check also rejects Anemoi/Diffusers
imports outside the frozen runtime pointers. Passing it is not GPU admission.

The corrected E3 pilot `admission_E3_torch_flash_pilot_v5` completed10 updates:
video/audio native-versus-wrapped full50-layer Dense outputs were bitwise equal;
all20 five-layer verifier records passed branch isolation/RNG/next-input checks,
with8 accepts and12 full-block Dense replays. Peak allocated memory was
82.0287GiB. This uses the canonical **Relay** prompt, not Catch or Dynamic
Attribute5. Its shared-load632.675-second denoise prefix is not a formal
generation speedup or a completed49-update/fixed-tail result. The matched E0c
pilot has now also passed all10 updates and20 verifications, with the same
8 accepts/12 rejects. Its denoise prefix took607.114 seconds versus632.675 for
E3 (E3 was4.21% slower in these shared-load observations). Real-H3 sparse-core
event totals were12.505 seconds for E0c versus33.494 for E3. The synthetic
attention gain therefore does **not** establish a real-H3 speedup. Next isolate
both executors on identical captured real-model operands and routing before
promoting the new backend. Full49-update generation/quality remains pending.

`--profile-native-call 2` records the warmed second actual cuDNN video-backend
call through CUDA profiler start/stop. Launch with `launch_prepared_h3.py
--experiment ... --nsys /path/to/nsys` to retain a bounded real-H3 native-kernel
trace. This synchronizes the captured call; report such runs as profiling runs.
The runner counts every strict cuDNN call and rejects a completed cuDNN arm
that made none. The detached supervisor records launch occupancy, executed argv,
PIDs and terminal exit status, and refuses to relaunch an existing run directory.

## Rejected SM120 V-prefetch experiment

The measured baseline uses the retained fused packing/Max preparation plus the
original FP32 Mean, original router and legacy FP16 mainloop. A separately named
native experiment gives V its own16KiB shared buffer and starts its asynchronous
copy before QK MMA. Six FP32 Prefix references pass and both frozen-mainloop and
complete production-shape outputs remain bitwise identical.

This change regresses the production Shape. First run: frozen backend call
82.1143→84.4672ms; complete attention122.2836→124.9486ms. Repeat:
82.1420→84.5445ms and122.9485→125.1822ms. A bounded Nsight trace identifies the
actual legacy mainloop at76.6900ms and the experimental mainloop at82.0960ms.
Both use168 registers/thread with no compiler-reported spills; shared storage
increases32→48KiB and estimated resident CTAs drop3→2. These are resource
metadata and observed timings, not hardware-counter proof of a stall mechanism.

The experiment is **rejected** and no production CUDA header or dispatch change
is retained. `benchmarks/experiments/sm120_vprefetch.patch`, the separate native
binding, builder and benchmark preserve the negative result for reproduction.
The builder applies the patch only to an immutable copy inside a fresh build
directory. It never patches or overwrites the installed Anemoi source/binary.
Its event results measure backend calls; use the saved Nsight kernel spans for
mainloop-only timing. This variant was not promoted or claimed as graph/stream
validated. The previously validated SM120 preparation optimization remains.
