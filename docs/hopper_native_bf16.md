# DraftAttn Hopper native BF16 experiment

This phase preserves `sm90_original_kernel_port.md` as the FP16 baseline. It
implements an owned WGMMA/TMA forward in
`csrc/attention/cuda/sm90/hopper_native_bf16.cu`. Compilation and GPU gates are
pending at the initial source commit; code presence is not validation.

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
a filtered Git transport checkout is being attempted. A missing source file
must remain unaudited rather than guessed from current documentation.
