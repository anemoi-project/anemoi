#!/usr/bin/env bash
# Run inside a NEW environment with Torch + requirements-hopper.txt installed.
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="${MPA_PYTHON:-python}"
install_root="${1:?usage: install_hopper.sh NEW_INSTALL_ROOT [EXISTING_PINNED_FA4_ROOT]}"
if [[ -e "$install_root" ]]; then
  echo "Refusing to overwrite existing install root: $install_root" >&2
  exit 1
fi
mkdir -p "$install_root"
install_root="$(cd "$install_root" && pwd)"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.9}"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=9.0a
export MAX_JOBS="${MAX_JOBS:-2}"
"$python_bin" -m pip install --no-deps --target "$install_root/fa4_deps" \
  quack-kernels==0.5.3 torch-c-dlpack-ext==0.1.5
if [[ $# -ge 2 ]]; then
  fa4_root="$(cd "$2" && pwd)"
else
  fa4_root="$install_root/flash-attention"
  git clone --filter=blob:none --no-checkout https://github.com/Dao-AILab/flash-attention.git "$fa4_root"
  git -C "$fa4_root" checkout --detach 928cdea0aaa96ea99a366109cc64d4207a69b84d
  git -C "$fa4_root" apply "$repo_root/benchmarks/patches/fa4_sm90_constexpr_v_bounds.patch"
  git -C "$fa4_root" apply "$repo_root/benchmarks/patches/fa4_sm90_block_valid_mask.patch"
fi
# The shared original DraftMap operator remains part of the exact Router.
MPA_PYTHON="$python_bin" MPA_CUDA_HOME="$CUDA_HOME" MPA_CUDA_ARCH_LIST=9.0a \
  MPA_BUILD_COMPONENTS=sm89 MPA_MAX_JOBS="$MAX_JOBS" MPA_BUILD_ROOT="$install_root/shared" \
  bash "$repo_root/scripts/build_attention_cuda.sh" > "$install_root/shared_build.log" 2>&1
"$python_bin" "$repo_root/benchmarks/build_hopper_peripherals.py" \
  --build-directory "$install_root/peripherals" --output "$install_root/peripheral_build.json" \
  > "$install_root/peripheral_build.log" 2>&1
"$python_bin" "$repo_root/benchmarks/build_hopper_router.py" \
  --build-directory "$install_root/router" --output "$install_root/router_build.json" \
  > "$install_root/router_build.log" 2>&1
"$python_bin" "$repo_root/scripts/configure_hopper.py" --output "$install_root/runtime.json" \
  --peripheral-manifest "$install_root/peripheral_build.json" \
  --router-manifest "$install_root/router_build.json" --fa4-root "$fa4_root" \
  --fa4-pythonpath "$install_root/fa4_deps"
echo "Set ANEMOI_HOPPER_CONFIG=$install_root/runtime.json (SM90 BF16 Q64 defaults to cuDNN)."
