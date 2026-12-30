# Hopper cuDNN execution profile

The default **SM90 BF16 Q64** path is DraftAttention2 with vectorized Ragged
Packing/Pooling, the exact retained-rank/warp-pack Router, explicit GPU Prefix
metadata, FA4 SM90 Dense Prefix, cuDNN BSA and BF16 output assembly. It uses no
low-bit attention operands. SM120 retains the original Anemoi implementation;
other existing configurations retain their original behavior. H100 final
hardware acceptance is pending; measurements here are H200 NVL results.

## Install in an independent environment

Validated: Linux x86_64, Python3.12, Torch2.9.1+cu128, CUDA Toolkit12.9,
cuDNN frontend1.35.1, CuTeDSL4.9.1. This is the new Python CuTe BSA API, not
merely the cuDNN runtime bundled with Torch. Do not upgrade a historical H3 env.

```bash
git clone --branch optimization/native-sparse-attention-backends \
  https://github.com/anemoi-project/anemoi.git
cd anemoi
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-hopper.txt
python -m pip install --no-deps nvidia-cudnn-frontend==1.35.1
MPA_SKIP_CUDA_BUILD=1 python -m pip install --no-deps --no-build-isolation -e .
CUDA_HOME=/usr/local/cuda-12.9 MPA_PYTHON="$VIRTUAL_ENV/bin/python" \
  bash scripts/install_hopper.sh "$PWD/build/hopper"
export ANEMOI_HOPPER_CONFIG="$PWD/build/hopper/runtime.json"
```

The installer was exercised from source with SM90a code generation on a5090
host, GPUs hidden, CUDA12.8, against existing isolated Python dependencies.
This caught and fixed disabled BF16 implicit conversions; all three libraries
compile and configure successfully. A separate complete CUDA12.9 H200 source
installation also passes the default integrated GPU gate, BSA Output/LSE and
dynamic Graph/two-stream gates. D64 and D128 each pass12 integrated mathematical
cases plus full-pipeline Graph/stream isolation. This is not a claim of a pristine from-empty
Python environment installation. If PyPI is unavailable, standard `PIP_NO_INDEX`
and `PIP_FIND_LINKS` can point at the exact cached wheels.

The installer refuses an existing output directory. It builds the original
shared DraftMap extension plus vector peripherals and exact Router for SM90a;
**it does not build the experimental owned Sparse Mainloop**. Build logs and
hashed source/binary manifests stay under the install directory. To reuse a
pinned, already reviewed FA4 checkout, pass it as the installer's second argument.

FA4 is pinned to `928cdea0aaa96ea99a366109cc64d4207a69b84d`, with the recorded
constexpr V-bounds and block-valid-mask patches. Its source hashes are checked
before loading. quack0.5.3 and torch-c-dlpack-ext0.1.5 are installed in an isolated
target directory: quack's published metadata pins an incompatible older dev DSL.
cuDNN frontend's metadata requests the CUDA13 DSL extra; `--no-deps` deliberately
preserves this tested CUDA12 stack. These are explicit compatibility choices,
not permission to silently mix arbitrary versions.

H3 model dependencies, checkpoint, conditioning, canonical source preparation
and preflight are separate from installing the Attention backend. Reuse the
project's prepared H3 environment and immutable model artifacts.

## Select and confirm the backend

`ANEMOI_SPARSE_BACKEND=auto` is the default. The admitted SM90 cell requires
BF16 Q/K/V, batch1, D64/D128, Q64/K64, MHA and unquantized Prefix. The public
API retains the historical name `fp16_ratio` for the floating-point budget;
the Hopper profile keeps packed operands and outputs **BF16**, while preserving
the original narrowed-FP16 pooling/Router numerical contract.

```python
from anemoi import QuantConfig, SparseConfig, VisualLayout, anemoi_attention

output = anemoi_attention(
    q, k, v, attn_mask=None,  # same-device BF16 BSHD
    layout=VisualLayout(video_shape=(t, h, w), prefix_tokens=prefix),
    layer=layer,
    sparse_config=SparseConfig(query_block_size=64, sparsity_ratio=0.95),
    quant_config=QuantConfig(int8_ratio=0.0, fp16_ratio=1.0,
                            prefix_kv_precision="fp16", prefix_query_precision="fp16"),
)
```

Set `ANEMOI_SPARSE_BACKEND=hopper_cudnn` to require this cell strictly.
Unsupported cells fail rather than being reported as cuDNN execution. `auto`
keeps unsupported existing precision/architecture cells on their historical
backend. `legacy` explicitly reproduces the historical path; `sm90` selects
the FP16 compatibility/layout port; `hopper_native` explicitly selects the
experimental owned BF16 path and requires its separate native manifest.

The once-per-configuration log states the actual Sparse backend, dtype,
Prefix backend, preparation, Router and schedule. The selected cuDNN profile
cannot be redirected to owned MMA by `ANEMOI_HOPPER_MAINLOOP`. Explicit
peripheral overrides remain available for controlled ablations.

There is no Dense Sparse-mask fallback. Dense Prefix queries intentionally
attend to every valid original Key; Video queries use every valid Prefix Key
plus exactly the selected Video blocks in one joint Softmax. LSE is natural-log
LSE. Padding values are finite and safely initialized by the original packer.

## Correctness and concurrency

```bash
CUDA_VISIBLE_DEVICES=0 python benchmarks/validate_hopper_release.py --output /new/release_gate.json
CUDA_VISIBLE_DEVICES=0 python benchmarks/validate_hopper_release.py --head-dimension 64 --output /new/release_d64_gate.json
CUDA_VISIBLE_DEVICES=0 python benchmarks/validate_native_sparse.py --dtype bf16 --output /new/bsa_gate.json
CUDA_VISIBLE_DEVICES=0 python benchmarks/validate_native_sparse_graph.py --dtype bf16 --output /new/bsa_graph.json
```

The default profile passes12 integrated Prefix/Pooling mathematical cases,
exact IDs/Counts checks, full-pipeline Graph replay with changing routing and
two-stream bitwise isolation. Final CPU regression:265 passed,34 skipped,184 subtests (GPU cases skipped
with devices hidden).
SM120 auto-versus-legacy passes six FP16/BF16 Prefix cases bitwise and makes
zero cuDNN calls. The existing BSA gates cover empty rows, poisoned metadata,
Ragged valid lengths, arbitrary positive Scale, Output and LSE.

cuDNN's JIT specialization cache is reused. It is not a CPU per-step planning
wrapper. Metadata conversion stays on GPU; its optional workspace argument
supports explicit caller ownership. Graph allocations belong to each capture;
outputs and metadata are not globally aliased across concurrent streams. We
do not add an unverified global workspace cache merely to reduce allocations.
Warm relevant shapes before timing/capture/concurrent first use. Python profile
defaults use ContextVar and do not mutate process-global environment settings.

## Real-input performance and reproduction

One captured canonical Relay H3 layer25, raw BF16 BSHD,56 heads,D128,
Prefix1415, Video grid `[107,24,42]`, density0.05; exact same route within each
comparison.31 alternating normal calls, first JIT excluded:

| Complete Attention | Median ms | Precision |
|---|---:|---|
| Original correct SM90 compatibility baseline |122.317|BF16 model input, FP16 inner operands |
| Owned Hopper + optimized peripherals |66.009|BF16 |
| Final default Anemoi + cuDNN |64.455|BF16 |
| Full Dense FA4 SM90 |567.024|BF16, all original Keys |

Final versus fastest validated Dense: **8.797x** at Attention E2E. Versus
historical port:1.898x, explicitly including the FP16-to-BF16 execution change;
this is not a pure same-arithmetic Mainloop gain. Versus owned BF16:1.024x in
this normal paired run. Instrumented profiles can reverse such a small gap;
do not select a backend from one profiled sample.

Bounded correlated Nsight sample (stage sums overlap across streams):
final Pack/Pool2.913ms, Router5.007ms, DraftMap1.245ms, explicit Metadata0.072ms,
Dense Prefix8.749ms, Sparse branch45.619ms, Assembly2.303ms. Actual BSA Mainloop
45.587ms,142 registers/thread,65664 shared bytes,128 threads/CTA. The Sparse
branch also contains about0.03ms of small GPU order-preparation kernels.
These are instrumented kernel intervals, not additive E2E medians or hardware
counter utilization. NCU counter access is unavailable (`ERR_NVGPUCTRPERM`).

```bash
CUDA_VISIBLE_DEVICES=0 python benchmarks/benchmark_hopper_attention.py \
  --snapshot /server/real_sparse_layer25.pt \
  --fa4-prefix-root /pinned/flash-attention --repeats 31 --profile-repeats 3 \
  --candidates Final_cuDNN --output /new/real_attention.json
```

The snapshot stays on its server. Frozen backend tests use
`benchmark_hopper_native.py --external` with the existing verified native
manifest for historical owned controls; this is benchmark-only and does not
add an owned-kernel dependency to deployed cuDNN inference. Store exact loaded
extension hashes, source commit, GPU state and timing scope with every result.

## H3 integration

Prepare an independent run from the **current** project policy pointer:

```bash
python benchmarks/prepare_h3_native_run.py \
  --policy-pointer /project/configs/h3_current.json --output /new/h3_cudnn \
  --runtime-source "$PWD" --diffusers-runtime /validated/h3_runtime \
  --backend hopper_cudnn --hopper-config "$ANEMOI_HOPPER_CONFIG" \
  --preparation native --device 0 --diagnose-first-use
python benchmarks/launch_prepared_h3.py --experiment /new/h3_cudnn
```

The preparer freezes runtime config, source, native manifests and FA4 hashes;
the runner counts actual cuDNN calls and fails a completed Sparse run with none.
Canonical H3 settings remain unchanged:1344x768,362 internal/358 delivered frames,
seed43,49 updates,8 Dense warmup, final Dense48/49, current pooling/verifier and
fixed thresholds. A10-update pilot is not a full-generation result.

The complete49-update Relay cuDNN and matched native Dense runs have finished:

| Model scope | Final cuDNN Sparse | Native H3 Dense |
|---|---:|---:|
| Full49-update denoising wall time |1971.838s|3023.548s|
| Peak allocated GPU memory |80.934GiB|75.286GiB|

The denoising ratio is **1.533x**, including verifier, rejection/replay,
communication and synchronization. It excludes model loading and VAE decoding;
it is not derived from the8.797x captured-input Attention ratio. The Sparse run
records1,950 actual cuDNN calls,261 ACCEPT/129 REJECT layer-block decisions
(66.92% acceptance), and129 replayed blocks. The checked update sequence is
warmup1–8, middle9–47, Dense tail48/49 with no tail verification. Both runs have
identical initial AV noise; run configuration differences are only run
identifier and Sparse-versus-Dense variant.

The Sparse run enables first-use diagnostics; Dense has no such diagnostics.
The server is shared and Dense uses **native H3 Torch Flash**, not optimized
full-model FA4. Thus1.533x is an exploratory same-case result with that
denominator, not H100 acceptance or proof against the fastest full-model Dense.
The projection/normalization/RoPE-inclusive profile retains stage boundaries.
Recorded core event totals include Sparse128.726s, LR verifier14.514s, Dense
replay671.729s and Dense warmup/tail520.818s; these are profiled event spans, not
hardware utilization counters or a disjoint additive E2E decomposition.

Both videos export358 delivered frames at1344x768/24FPS from362 requested
internal frames. All delivered encoded RGB frames were evaluated on GPU:

| Sparse versus Dense metric | Value |
|---|---:|
| PSNR |18.428dB|
| SSIM |0.719916|
| LPIPS AlexNet |0.218891|
| Audio numeric relative L2 |0.682432|
| Audio numeric SNR |3.319dB|

These values do **not** establish lossless or unchanged quality. They compare
the complete Sparse method with Dense, not two Sparse backends. The earlier
BF16 owned pilot matches the first20 cuDNN decisions (8 ACCEPT/12 REJECT), but
a complete49-update old-Sparse quality baseline is absent. Do not attribute all
Sparse–Dense differences to cuDNN or claim full old/new quality equivalence.
Audio is a start-aligned AAC numeric comparison at32kHz; perceptual audio
quality is unmeasured. PSNR uses aggregate RGB MSE; SSIM uses valid11x11
Gaussian windows/sigma1.5; LPIPS0.1 AlexNet runs at original resolution.

Export uses the frozen Diffusers implementation's official
`MiniMaxH3AfterDenoiseStep` before its unpacked-latent DecodeStep. The original
failed export and logs are preserved. This fixes the export boundary without
changing denoised latents or any generation setting; both arms use the same
decoder fix. See [full model evidence](evidence/h3_release_validation.json)
and [runtime/export provenance](evidence/h3_release_provenance.json).

For repeat quality validation, use the isolated H3 evaluation environment with
lpips0.1.4, av13.1.0, torchvision0.24.1+cu128 and the recorded Torch build.
`complete_h3_release_validation.py` queues prepared runs on an idle GPU, exports
and checks full49-update/tail policy. Its `TORCH_HOME` must already contain
`hub/checkpoints/alexnet-owt-7be5be79.pth`, SHA256
`7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02`;
the quality gate refuses an unverified/absent cache rather than downloading.

| Architecture | Default | Verified scope |
|---|---|---|
| H200 SM90 |Optimized cuDNN BF16 Q64, D64/D128|Source installation, mathematical/LSE/Graph/streams, real Attention and full Relay run|
| H100 SM90 |Same admitted cuDNN path|Hardware acceptance pending; H200 times are not H100 measurements|
| RTX5090 SM120 |Original Anemoi|Six FP16/BF16 auto/legacy bitwise cases, no cuDNN calls; historical real-input performance retained|
| B200 SM100 |Historical behavior; explicit adapters experimental|Actual hardware unverified|

H100, SM100, other model cases, matched BF165090 efficient-Dense comparison and
fastest full-model FA4 Dense remain unvalidated. The earlier mainloop work and
historical pilots are retained as evidence, not promoted as generation wins.

Detailed history and rejected candidates: [cross-architecture audit](cross_architecture_audit.md)
and [execution audit](hopper_execution_audit.md). Large captures, weights, input
tensors, compiled libraries and credentials are excluded from this branch.
