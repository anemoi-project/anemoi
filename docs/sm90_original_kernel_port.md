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

At implementation commit creation: Python compilation and 49 build-contract
tests passed locally. GPU compilation, mathematical references, graph/stream
checks and timings are pending. Local contract-test collection requiring Triton
cannot run on the Mac; run it in the isolated Linux/CUDA environment instead.
