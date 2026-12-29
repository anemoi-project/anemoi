# Original Anemoi FP16 kernel: SM90 layout port

This opt-in path derives from Anemoi's original SM89 Q64/K64 FP16 kernel. It
retains the existing `cp.async`, `ldmatrix`, `mma.sync`, online softmax,
FP16 probability conversion and implicit-Prefix LUT ABI. It is not a
TMA/WGMMA/FA3 implementation. Router, packing/pooling and output assembly
are unchanged. The earlier H200 patches already admitted SM90 at the common
device gates; the new extension gives the layout port its own build, operator
namespace and identifiable GPU kernel names.
The original H3 wrapper and shell launcher's remaining SM89/SM120-only gates
are also extended to SM90; the launcher selects SM90 compilation when run there.

Both variants use a 128B-aligned base and the original 128B XOR swizzle,
compatible with the original fragment consumers on Hopper's 32 four-byte banks.
`alias` keeps Q plus a shared K/V buffer (32KiB at D128). The experimental
`split_kv` uses separate Q, K and V buffers (48KiB) and issues V copies before
QK computation. Actual resource usage and any benefit require measurement.
Neither variant is enabled by default. No external attention backend is called.

Build in a fresh source worktree and isolated existing environment:

```bash
CUDA_HOME=/usr/local/cuda-12.9 MPA_BUILD_COMPONENTS=sm90_fp16 \
  MPA_CUDA_ARCH_LIST=9.0 MAX_JOBS=2 python setup.py build_ext --inplace
```

`sm90_fp16` builds only the new extension. `sm90` additionally builds the
original preprocessing/router/assembly extension. A copied E0c extension for
those unchanged execution stages must be identified by its actual path and
SHA256 in the test receipt; do not overwrite an existing runtime binary.

```bash
ANEMOI_SPARSE_BACKEND=sm90 ANEMOI_SM90_LAYOUT=alias \
  ANEMOI_FP16_PREPARATION=native python your_existing_entrypoint.py
python benchmarks/validate_sm90_port.py --output /new/path/sm90_gate.json
python benchmarks/validate_integrated_sparse.py --sm90-port --output /new/path/integrated.json
python benchmarks/replay_h3_sparse_operands.py --sm90-port \
  --snapshot /server/local/real_sparse_layer25.pt --output /new/path/replay.json
```

`ANEMOI_SM90_LAYOUT=split_kv` explicitly selects the experiment. Only real
SM90, FP16, MHA, D64/D128, positive block-aligned physical Q/KV capacities
are admitted. Raw empty-route output remains undefined as in E0c; production
assembly zeroes those rows. Raw LSE is unavailable, reported as an empty tensor.
Tests compare the same empty-row completion and never fabricate statistics.

## Verified FP16 results

Built `6770743` for `sm_90` with CUDA12.9, Torch2.9.1+cu128/Python3.12. The
native inputs are unchanged through replay source `f064e5d`. Extension SHA256:
`8d20d183da3ff3e1639464b3014e4b8356a1c2396abe717aae0c3c49aba38c84`.
The copied E0c preprocessing/router/assembly binary remains
`561ece1f6ac90d8824099d6c3dd5d43d78ee11d8205f6f6ae9abc82a7afe66bb`.

- 99 CPU build/dispatch/contract tests passed on Linux.
- 48 small GPU configurations, each with both layouts: FP32 output references
  pass and completed outputs are bitwise equal to E0c. Covers D64/D128, batch2,
  Prefix0/1/64/65/129/1415, 3/4 video blocks, custom scale, finite poisoned KV
  padding and poisoned unused LUT capacity. Maximum absolute error0.016268.
- Both layouts pass dynamic-metadata CUDA Graph replay and two-stream checks.
- 36 complete-executor cases pass mathematical output and exact router IDs/counts.

Real H3 Relay update11/layer25, frozen full56-head production operands:

| Backend | GPU compute median ms | Backend event median ms |
|---|---:|---:|
| E0c original | 86.9186 | 88.2583 |
| SM90 alias | 87.6593 | 94.2422 |
| SM90 split K/V | 82.5872 | 83.5731 |
| cuDNN native SM90 | 44.8726 | 42.3956 |

Nine alternating event samples and three GPU-profiler repetitions. Sampled FP32
output references pass (E0c and both port variants max error0.0081253). This is
video-query backend scope, not complete Attention. PyTorch peak allocated
7.8243GiB. GPU0 was idle before this full replay; GPU1 was externally loaded.
The earlier14-head replay was under direct external load on GPU0 and is a
separate exploratory result. Do not mix event spans and GPU-compute durations.

Matched full production-shape **synthetic** FP16 complete Attention:

| Backend / preparation | Attention E2E median ms |
|---|---:|
| E0c / legacy preparation | 123.8099 |
| E1 original / FP16-only preparation | 115.8988 |
| SM90 alias / FP16-only preparation | 119.3454 |
| SM90 split K/V / FP16-only preparation | 111.6916 |
| cuDNN sparse / FP16-only preparation | 69.1591 |
| cuDNN sparse + opt-in cuDNN Dense Prefix | 66.4630 |
| Fastest tested same-input Dense (Torch cuDNN SDPA) | 631.2330 |

Same preparation isolates a3.63% E2E reduction for split K/V against E1; alias
does not improve latency. Combined E0c→split includes the independent E1 change.
All full-shape route IDs/counts match. Raw input and active-route hashes match
the preceding cross-card production benchmark. Selected GPU0 was idle before
launch; other GPU remained busy. Clock/load sidecar is retained for audit.
This does not establish generation speedup or a formal H100 result. The best
tested H200 Dense/Sparse Attention ratio here is9.4975x, still below the prior
5090 result12.467x. The standalone port's same-scope ratio is5.6516x.

Bounded Nsight on real14-head inputs identifies the actual original/alias/split
kernels at21.9099/21.9027/20.7930ms. Static SASS contains HMMA/LDGSTS/LDSM,
not an asserted WGMMA/TMA upgrade. Both D128 variants use168 registers/thread,
no compiler-reported spills, and1KiB static shared memory in addition to their
32/48KiB dynamic allocations. These are resource facts, not measured occupancy
or stall counters. Nsight Compute permission remains unavailable.

Evidence: `../../evidence/gpu_tests/h200/sm90_original_port/` relative to the
independent repository root. Server source:
`/data/zhouxiaoling/anemoi-native-sparse-20261228/worktrees/sm90_port_f064e5d`;
server receipts: `evidence/sm90_port_{6770743,f064e5d}/` under that experiment root.
H100 execution is unverified; SM100/SM120 are explicitly rejected by this port.
Historical Runtime and completed source snapshots remain unchanged.

## Next authorized phase

The user now requests BF16 I/O and a genuine Hopper-native WGMMA/TMA path.
Preserve all FP16 receipts above. Create separately labeled BF16 references;
the existing original mainloop computes in FP16 internally and cannot be
misrepresented as a native BF16 baseline. Investigate the pinned FastVideo/TK
mainloop and fixed-commit FA3/FA4 sources, then build a DraftAttn-owned path
that directly consumes the original implicit-Prefix LUT. Required preparation
and metadata conversions remain inside the appropriate timing boundaries.
