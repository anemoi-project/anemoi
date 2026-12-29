#pragma once

#include "../sm89/primitives/permuted_smem.cuh"

namespace mpa::attention::sm90 {

// Hopper still has 32 four-byte banks. The original 128B XOR swizzle is
// compatible with cp.async + ldmatrix + mma.sync; changing to a WGMMA/TMA
// layout without changing those consumers would corrupt their fragments.
template <uint32_t HeadDim, uint32_t QueryRows, bool SeparateV>
struct Fp16Layout {
  static_assert(HeadDim == 64 || HeadDim == 128);
  static_assert(QueryRows == 64);
  static constexpr uint32_t alignment = 128;
  static constexpr uint32_t vector_elements = 8;
  static constexpr uint32_t row_vectors = HeadDim / vector_elements;
  static constexpr uint32_t q_bytes = QueryRows * HeadDim * sizeof(half);
  static constexpr uint32_t kv_bytes = 64 * HeadDim * sizeof(half);
  static constexpr uint32_t k_offset = q_bytes;
  static constexpr uint32_t v_offset = SeparateV ? q_bytes + kv_bytes : q_bytes;
  static constexpr uint32_t bytes = q_bytes + kv_bytes * (SeparateV ? 2 : 1);
  static_assert(q_bytes % alignment == 0 && kv_bytes % alignment == 0);
  static_assert(bytes <= 48 * 1024);
  using tile = smem_t<SwizzleMode::k128B, row_vectors>;
};

}  // namespace mpa::attention::sm90
