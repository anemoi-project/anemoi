#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace mpa::attention::sm90 {
struct LaunchArgs {
  half *q, *k, *v, *output;
  int32_t *indices, *counts;
  const int32_t* valid;
  uint32_t prefix, batch, q_length, kv_length, q_heads, kv_heads, dimension;
  float scale;
  cudaStream_t stream;
};
void launch_alias(const LaunchArgs& args);
void launch_split_kv(const LaunchArgs& args);
}  // namespace mpa::attention::sm90
