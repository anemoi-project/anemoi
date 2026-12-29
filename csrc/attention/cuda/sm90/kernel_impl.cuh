#pragma once

// Retain Anemoi's original softmax, FP16 stage arithmetic and Prefix LUT ABI.
// Only the explicitly selected SM90 layout changes the shared allocation and
// the point at which the current V tile is issued. No third-party attention op.
#define MPA_CTA_Q 64
#define MPA_WARP_Q 16
#define MPA_K64_BLOCK_MODE 1
#define MPA_SM90_LAYOUT 1
#define MPA_SHARED_ALIGNMENT 128
#include "../sm89/mixed_attention.cuh"
#include "launch.h"

namespace mpa::attention::sm90 {
namespace {
template <uint32_t D>
void launch_dimension(const LaunchArgs& a) {
  MPA_SM90_LAUNCH_NAME<D, false, true, false>(
      nullptr, nullptr, nullptr, a.q, a.k, a.v, nullptr, a.output,
      nullptr, nullptr, a.indices, a.counts, nullptr, nullptr, nullptr,
      a.valid, nullptr, a.prefix, a.batch, a.q_length, a.kv_length, 0,
      a.q_heads, a.kv_heads, a.scale, a.stream);
}
}  // namespace
void MPA_SM90_PUBLIC_LAUNCH(const LaunchArgs& a) {
  if (a.dimension == 64) launch_dimension<64>(a);
  else launch_dimension<128>(a);
}
}  // namespace mpa::attention::sm90
