/*
 * Copyright 2026 Mixed Attention Project Contributors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Ported from mixed_precision_attention commit
 * e318368c15a2962885df2117c35710e86837d5d1.  FP16 pooled operands feed a
 * cuBLAS GEMM with FP32 accumulation; row softmax keeps max, sum, and exp in
 * FP32 and rounds only the final probability to FP16. K-tail reuses the same
 * GEMM contract with one mean and one or two extreme descriptors per K64 block.
 */

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cmath>
#include <type_traits>
#include <cstdint>
#include <limits>
#include <utility>

#include "api.h"

namespace {

constexpr int kSoftmaxThreads = 128;
constexpr int kWarpSize = 32;
constexpr int kSoftmaxWarps = kSoftmaxThreads / kWarpSize;
constexpr int kKTailThreads = 256;
constexpr int kKTailWarps = kKTailThreads / kWarpSize;
constexpr int kKTailTokens = 64;
constexpr int64_t kMaxGridX = 2147483647LL;
constexpr cublasComputeType_t kDraftComputeType = CUBLAS_COMPUTE_32F;
constexpr cublasGemmAlgo_t kDraftAlgorithm = CUBLAS_GEMM_DEFAULT_TENSOR_OP;

inline int64_t checked_positive_product(
    int64_t lhs, int64_t rhs, const char* description) {
  TORCH_CHECK(lhs > 0 && rhs > 0, description, " factors must be positive");
  TORCH_CHECK(
      lhs <= std::numeric_limits<int64_t>::max() / rhs,
      description,
      " exceeds int64 range");
  return lhs * rhs;
}

inline void check_cublas(cublasStatus_t status, const char* operation) {
  TORCH_CHECK(
      status == CUBLAS_STATUS_SUCCESS,
      operation,
      " failed with cuBLAS status ",
      static_cast<int>(status));
}

inline void check_pool_tensor(
    const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.defined(), name, " must be a defined tensor");
  TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous BHSD");
  TORCH_CHECK(
      tensor.scalar_type() == at::ScalarType::Half,
      name,
      " must have dtype torch.float16");
  TORCH_CHECK(tensor.dim() == 4, name, " must have shape [B,H,R,D]");
  TORCH_CHECK(
      tensor.size(0) > 0 && tensor.size(1) > 0 && tensor.size(2) > 0,
      name,
      " batch, head, and row dimensions must be positive");
  TORCH_CHECK(
      tensor.size(3) == 64 || tensor.size(3) == 128,
      name,
      " head dimension must be 64 or 128");
}

__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));
  }
  return value;
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    value += __shfl_down_sync(0xffffffffu, value, offset);
  }
  return value;
}

template <bool IsMax>
__device__ __forceinline__ float block_reduce(
    float value, float* __restrict__ warp_scratch) {
  const int lane = threadIdx.x % kWarpSize;
  const int warp = threadIdx.x / kWarpSize;
  value = IsMax ? warp_max(value) : warp_sum(value);
  if (lane == 0) {
    warp_scratch[warp] = value;
  }
  __syncthreads();

  if (warp == 0) {
    value = lane < kSoftmaxWarps
        ? warp_scratch[lane]
        : (IsMax ? -CUDART_INF_F : 0.0f);
    value = IsMax ? warp_max(value) : warp_sum(value);
    if (lane == 0) {
      warp_scratch[0] = value;
    }
  }
  __syncthreads();
  return warp_scratch[0];
}

__global__ __launch_bounds__(kSoftmaxThreads) void row_softmax_fp16_kernel(
    half* logits_probability,
    int64_t row_count,
    int64_t columns) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= row_count) {
    return;
  }
  const int64_t row_offset = row * columns;
  __shared__ float warp_scratch[kSoftmaxWarps];

  float local_max = -CUDART_INF_F;
  for (int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    local_max = fmaxf(
        local_max, __half2float(logits_probability[row_offset + column]));
  }
  const float row_max = block_reduce<true>(local_max, warp_scratch);

  float local_sum = 0.0f;
  for (int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    local_sum += expf(
        __half2float(logits_probability[row_offset + column]) - row_max);
  }
  const float inverse_sum =
      1.0f / block_reduce<false>(local_sum, warp_scratch);

  for (int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    const float normalized = expf(
        __half2float(logits_probability[row_offset + column]) - row_max) *
        inverse_sum;
    logits_probability[row_offset + column] = __float2half_rn(normalized);
  }
}

__global__ __launch_bounds__(kSoftmaxThreads)
void row_softmax_fusion_fp16_kernel(
    half* mean_logits_probability,
    const half* __restrict__ max_logits,
    int64_t row_count,
    int64_t columns,
    float maxpool_weight) {
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= row_count) return;
  const int64_t row_offset = row * columns;
  __shared__ float mean_scratch[kSoftmaxWarps];
  __shared__ float max_scratch[kSoftmaxWarps];

  float local_mean_max = -CUDART_INF_F;
  float local_max_max = -CUDART_INF_F;
  for (int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    local_mean_max = fmaxf(
        local_mean_max,
        __half2float(mean_logits_probability[row_offset + column]));
    local_max_max = fmaxf(
        local_max_max, __half2float(max_logits[row_offset + column]));
  }
  const float mean_row_max = block_reduce<true>(
      local_mean_max, mean_scratch);
  const float max_row_max = block_reduce<true>(local_max_max, max_scratch);

  float local_mean_sum = 0.0f;
  float local_max_sum = 0.0f;
  for (int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    local_mean_sum += expf(
        __half2float(mean_logits_probability[row_offset + column]) -
        mean_row_max);
    local_max_sum += expf(
        __half2float(max_logits[row_offset + column]) - max_row_max);
  }
  const float mean_inverse_sum = 1.0f / block_reduce<false>(
      local_mean_sum, mean_scratch);
  const float max_inverse_sum = 1.0f / block_reduce<false>(
      local_max_sum, max_scratch);
  const float mean_weight = 1.0f - maxpool_weight;

  for (int64_t column = threadIdx.x; column < columns;
       column += blockDim.x) {
    const float mean_probability = expf(
        __half2float(mean_logits_probability[row_offset + column]) -
        mean_row_max) * mean_inverse_sum;
    const float max_probability = expf(
        __half2float(max_logits[row_offset + column]) - max_row_max) *
        max_inverse_sum;
    mean_logits_probability[row_offset + column] = __float2half_rn(
        mean_weight * mean_probability + maxpool_weight * max_probability);
  }
}

template <int TailCount, int HeadDim>
__global__ __launch_bounds__(kKTailThreads) void k_tail_descriptor_kernel(
    const half* __restrict__ k_pool,
    const half* __restrict__ packed_k,
    const int32_t* __restrict__ valid_counts,
    half* __restrict__ descriptors,
    int64_t blocks,
    int64_t prefix_blocks) {
  const int64_t head_block = static_cast<int64_t>(blockIdx.x);
  const int64_t logical_block = head_block % blocks;
  const int64_t packed_blocks = prefix_blocks + blocks;
  const int64_t packed_block =
      (head_block / blocks) * packed_blocks + prefix_blocks + logical_block;
  const int64_t mean_base = head_block * HeadDim;
  const int64_t packed_base = packed_block * kKTailTokens * HeadDim;
  const int64_t descriptor_base =
      head_block * (TailCount + 1) * HeadDim;
  const int count = valid_counts[logical_block];
  const int warp = threadIdx.x / kWarpSize;
  const int lane = threadIdx.x % kWarpSize;
  __shared__ float distances[kKTailTokens];
  __shared__ int extremes[2];

#pragma unroll
  for (int round = 0; round < kKTailTokens / kKTailWarps; ++round) {
    const int token = round * kKTailWarps + warp;
    float distance = 0.0f;
    if (token < count) {
#pragma unroll
      for (int element = 0; element < HeadDim / kWarpSize; ++element) {
        const int channel = lane * (HeadDim / kWarpSize) + element;
        const float delta =
            __half2float(packed_k[packed_base + token * HeadDim + channel]) -
            __half2float(k_pool[mean_base + channel]);
        distance += delta * delta;
      }
    }
    distance = warp_sum(distance);
    if (lane == 0 && token < count) {
      distances[token] = distance;
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    float first_distance = -CUDART_INF_F;
    int first = 0;
    float second_distance = -CUDART_INF_F;
    int second = 0;
    for (int token = 0; token < count; ++token) {
      const float distance = distances[token];
      if (distance > first_distance) {
        if constexpr (TailCount == 2) {
          second_distance = first_distance;
          second = first;
        }
        first_distance = distance;
        first = token;
      } else if constexpr (TailCount == 2) {
        if (distance > second_distance) {
          second_distance = distance;
          second = token;
        }
      }
    }
    extremes[0] = first;
    if constexpr (TailCount == 2) {
      extremes[1] = count > 1 ? second : first;
    }
  }
  __syncthreads();

  if (threadIdx.x < HeadDim) {
    const int channel = threadIdx.x;
    descriptors[descriptor_base + channel] = k_pool[mean_base + channel];
    descriptors[descriptor_base + HeadDim + channel] =
        packed_k[packed_base + extremes[0] * HeadDim + channel];
    if constexpr (TailCount == 2) {
      descriptors[descriptor_base + 2 * HeadDim + channel] =
          packed_k[packed_base + extremes[1] * HeadDim + channel];
    }
  }
}

template <int TailCount>
__device__ __forceinline__ float k_tail_log_n(
    const half* __restrict__ expanded_logits,
    int64_t row_offset,
    int64_t key_block,
    const int32_t* __restrict__ valid_counts) {
  const int count = valid_counts[key_block];
  const int64_t offset = row_offset + key_block * (TailCount + 1);
  const float mean = __half2float(expanded_logits[offset]);
  if (count <= 1) {
    return mean;
  }
  const float first = __half2float(expanded_logits[offset + 1]);
  if constexpr (TailCount == 1) {
    const float bulk =
        (static_cast<float>(count) * mean - first) /
        static_cast<float>(count - 1);
    const float weighted_bulk = logf(static_cast<float>(count - 1)) + bulk;
    const float maximum = fmaxf(weighted_bulk, first);
    return maximum +
        logf(expf(weighted_bulk - maximum) + expf(first - maximum));
  } else {
    const float second = __half2float(expanded_logits[offset + 2]);
    if (count == 2) {
      const float maximum = fmaxf(first, second);
      return maximum + logf(expf(first - maximum) + expf(second - maximum));
    }
    const float bulk =
        (static_cast<float>(count) * mean - first - second) /
        static_cast<float>(count - 2);
    const float weighted_bulk = logf(static_cast<float>(count - 2)) + bulk;
    const float maximum = fmaxf(weighted_bulk, fmaxf(first, second));
    return maximum + logf(
        expf(weighted_bulk - maximum) + expf(first - maximum) +
        expf(second - maximum));
  }
}

template <int TailCount>
__global__ __launch_bounds__(kSoftmaxThreads)
void k_tail_probability_kernel(
    const half* __restrict__ expanded_logits,
    const int32_t* __restrict__ valid_counts,
    half* __restrict__ probability,
    int64_t blocks) {
  const int64_t output_row = static_cast<int64_t>(blockIdx.x);
  const int64_t logits_row_offset =
      output_row * blocks * (TailCount + 1);
  const int64_t probability_row_offset = output_row * blocks;
  __shared__ float warp_scratch[kSoftmaxWarps];

  float local_max = -CUDART_INF_F;
  for (int64_t key_block = threadIdx.x; key_block < blocks;
       key_block += blockDim.x) {
    local_max = fmaxf(
        local_max,
        k_tail_log_n<TailCount>(
            expanded_logits, logits_row_offset, key_block, valid_counts));
  }
  const float row_max = block_reduce<true>(local_max, warp_scratch);

  float local_sum = 0.0f;
  for (int64_t key_block = threadIdx.x; key_block < blocks;
       key_block += blockDim.x) {
    const float log_n = k_tail_log_n<TailCount>(
        expanded_logits, logits_row_offset, key_block, valid_counts);
    local_sum += expf(log_n - row_max);
  }
  const float inverse_sum =
      1.0f / block_reduce<false>(local_sum, warp_scratch);

  for (int64_t key_block = threadIdx.x; key_block < blocks;
       key_block += blockDim.x) {
    const float log_n = k_tail_log_n<TailCount>(
        expanded_logits, logits_row_offset, key_block, valid_counts);
    probability[probability_row_offset + key_block] =
        __float2half_rn(expf(log_n - row_max) * inverse_sum);
  }
}

void launch_draft_gemm(
    const torch::Tensor& q_pool,
    const torch::Tensor& k_pool,
    torch::Tensor& logits,
    cublasHandle_t handle) {
  const int64_t batch_size = q_pool.size(0);
  const int64_t q_heads = q_pool.size(1);
  const int64_t kv_heads = k_pool.size(1);
  const int64_t query_rows = q_pool.size(2);
  const int64_t key_rows = k_pool.size(2);
  const int64_t head_dim = q_pool.size(3);
  const int64_t queries_per_kv = q_heads / kv_heads;
  const int64_t batch_kv_heads = checked_positive_product(
      batch_size, kv_heads, "Draft B*Hkv");
  const int64_t q_operand_stride = checked_positive_product(
      query_rows, head_dim, "Draft Q operand head stride");
  const int64_t k_operand_stride = checked_positive_product(
      key_rows, head_dim, "Draft K operand head stride");
  const int64_t output_stride = checked_positive_product(
      query_rows, key_rows, "Draft logits head stride");
  const int64_t grouped_q_operand_stride = checked_positive_product(
      queries_per_kv, q_operand_stride, "Draft grouped Q head stride");
  const int64_t grouped_output_stride = checked_positive_product(
      queries_per_kv, output_stride, "Draft grouped logits head stride");

  TORCH_CHECK(
      query_rows <= std::numeric_limits<int>::max() &&
          key_rows <= std::numeric_limits<int>::max(),
      "Draft row/column count exceeds cuBLAS int range");
  TORCH_CHECK(
      head_dim <= std::numeric_limits<int>::max(),
      "Draft head dimension exceeds cuBLAS int range");
  TORCH_CHECK(
      queries_per_kv <= std::numeric_limits<int>::max(),
      "Draft GQA group exceeds cuBLAS batch range");
  TORCH_CHECK(
      batch_kv_heads <= std::numeric_limits<int>::max(),
      "Draft B*Hkv exceeds cuBLAS batch range");

  const float alpha = 1.0f / std::sqrt(static_cast<float>(head_dim));
  constexpr float beta = 0.0f;
  const half* q_ptr =
      reinterpret_cast<const half*>(q_pool.data_ptr<at::Half>());
  const half* k_ptr =
      reinterpret_cast<const half*>(k_pool.data_ptr<at::Half>());
  half* logits_ptr = reinterpret_cast<half*>(logits.data_ptr<at::Half>());

  // Row-major Q*K^T is emitted through the equivalent column-major K*Q^T.
  // Choose the cheaper affine GQA batching axis exactly as the donor does.
  if (queries_per_kv < batch_kv_heads) {
    for (int64_t query_in_group = 0; query_in_group < queries_per_kv;
         ++query_in_group) {
      check_cublas(
          cublasGemmStridedBatchedEx(
              handle,
              CUBLAS_OP_T,
              CUBLAS_OP_N,
              static_cast<int>(key_rows),
              static_cast<int>(query_rows),
              static_cast<int>(head_dim),
              &alpha,
              k_ptr,
              CUDA_R_16F,
              static_cast<int>(head_dim),
              k_operand_stride,
              q_ptr + query_in_group * q_operand_stride,
              CUDA_R_16F,
              static_cast<int>(head_dim),
              grouped_q_operand_stride,
              &beta,
              logits_ptr + query_in_group * output_stride,
              CUDA_R_16F,
              static_cast<int>(key_rows),
              grouped_output_stride,
              static_cast<int>(batch_kv_heads),
              kDraftComputeType,
              kDraftAlgorithm),
          "Draft cublasGemmStridedBatchedEx");
    }
    return;
  }

  for (int64_t batch = 0; batch < batch_size; ++batch) {
    for (int64_t kv_head = 0; kv_head < kv_heads; ++kv_head) {
      const int64_t first_q_head = kv_head * queries_per_kv;
      const half* q_group =
          q_ptr + (batch * q_heads + first_q_head) * q_operand_stride;
      const half* k_head =
          k_ptr + (batch * kv_heads + kv_head) * k_operand_stride;
      half* logits_group =
          logits_ptr + (batch * q_heads + first_q_head) * output_stride;
      check_cublas(
          cublasGemmStridedBatchedEx(
              handle,
              CUBLAS_OP_T,
              CUBLAS_OP_N,
              static_cast<int>(key_rows),
              static_cast<int>(query_rows),
              static_cast<int>(head_dim),
              &alpha,
              k_head,
              CUDA_R_16F,
              static_cast<int>(head_dim),
              0,
              q_group,
              CUDA_R_16F,
              static_cast<int>(head_dim),
              q_operand_stride,
              &beta,
              logits_group,
              CUDA_R_16F,
              static_cast<int>(key_rows),
              output_stride,
              static_cast<int>(queries_per_kv),
              kDraftComputeType,
              kDraftAlgorithm),
          "Draft cublasGemmStridedBatchedEx");
    }
  }
}

cublasHandle_t checked_current_draft_handle(cudaStream_t stream) {
  cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
  cudaStream_t handle_stream = nullptr;
  check_cublas(
      cublasGetStream(handle, &handle_stream), "Draft cublasGetStream");
  TORCH_CHECK(
      handle_stream == stream,
      "PyTorch cuBLAS handle is not bound to the current CUDA stream");
  cublasPointerMode_t pointer_mode;
  check_cublas(
      cublasGetPointerMode(handle, &pointer_mode),
      "Draft cublasGetPointerMode");
  TORCH_CHECK(
      pointer_mode == CUBLAS_POINTER_MODE_HOST,
      "Draft GEMM requires PyTorch's host cuBLAS pointer mode");
  return handle;
}

}  // namespace

namespace {

torch::Tensor h3_draft_probability_impl(
    torch::Tensor q_pool,
    torch::Tensor k_pool,
    std::optional<torch::Tensor> q_max_pool_optional,
    std::optional<torch::Tensor> k_max_pool_optional,
    double maxpool_weight,
    int required_major,
    int required_minor,
    const char* operation_name) {
  TORCH_CHECK(
      std::isfinite(maxpool_weight) && maxpool_weight >= 0.0 &&
          maxpool_weight <= 1.0,
      "maxpool_weight must be finite and in [0, 1]");
  check_pool_tensor(q_pool, "q_pool");
  check_pool_tensor(k_pool, "k_pool");
  TORCH_CHECK(
      q_pool.device() == k_pool.device(),
      "q_pool and k_pool must share one CUDA device");
  TORCH_CHECK(
      q_pool.size(0) == k_pool.size(0),
      "q_pool and k_pool batch dimensions must match");
  TORCH_CHECK(
      q_pool.size(2) == k_pool.size(2),
      "q_pool and k_pool row dimensions must match");
  TORCH_CHECK(
      q_pool.size(3) == k_pool.size(3),
      "q_pool and k_pool head dimensions must match");
  TORCH_CHECK(
      q_pool.size(1) % k_pool.size(1) == 0,
      "Q pool heads must be divisible by KV pool heads");
  if (maxpool_weight != 0.0) {
    TORCH_CHECK(
        q_max_pool_optional.has_value() && k_max_pool_optional.has_value(),
        "nonzero maxpool_weight requires q_max_pool and k_max_pool");
    check_pool_tensor(*q_max_pool_optional, "q_max_pool");
    check_pool_tensor(*k_max_pool_optional, "k_max_pool");
    TORCH_CHECK(
        q_max_pool_optional->device() == q_pool.device() &&
            k_max_pool_optional->device() == k_pool.device() &&
            q_max_pool_optional->sizes() == q_pool.sizes() &&
            k_max_pool_optional->sizes() == k_pool.sizes(),
        "max pools must match their mean-pool shapes and devices");
  }

  c10::cuda::CUDAGuard device_guard(q_pool.device());
  const cudaDeviceProp* properties =
      at::cuda::getDeviceProperties(q_pool.get_device());
  TORCH_CHECK(
      ((properties->major == required_major && properties->minor == required_minor) || (required_major == 8 && required_minor == 9 && properties->major == 9 && properties->minor == 0)),
      operation_name,
      " requires sm_",
      required_major,
      required_minor,
      ", found sm_",
      properties->major,
      properties->minor);

  const int64_t rows = q_pool.size(2);
  const int64_t output_head_stride = checked_positive_product(
      rows, rows, "Draft probability head stride");
  const int64_t output_heads = checked_positive_product(
      q_pool.size(0), q_pool.size(1), "Draft B*Hq");
  checked_positive_product(
      output_heads, output_head_stride, "Draft probability elements");

  auto logits = torch::empty(
      {q_pool.size(0), q_pool.size(1), rows, rows}, q_pool.options());
  const cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(q_pool.get_device());
  cublasHandle_t handle = checked_current_draft_handle(stream);

  const int64_t softmax_rows = checked_positive_product(
      output_heads, rows, "Draft softmax row count");
  TORCH_CHECK(
      softmax_rows <= kMaxGridX, "Draft softmax grid.x exceeds CUDA limit");
  if (maxpool_weight == 0.0) {
    launch_draft_gemm(q_pool, k_pool, logits, handle);
    row_softmax_fp16_kernel<<<
        static_cast<unsigned int>(softmax_rows),
        kSoftmaxThreads,
        0,
        stream>>>(
        reinterpret_cast<half*>(logits.data_ptr<at::Half>()),
        softmax_rows,
        rows);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return logits;
  }

  const torch::Tensor& q_max_pool = *q_max_pool_optional;
  const torch::Tensor& k_max_pool = *k_max_pool_optional;
  if (maxpool_weight == 1.0) {
    launch_draft_gemm(q_max_pool, k_max_pool, logits, handle);
    row_softmax_fp16_kernel<<<
        static_cast<unsigned int>(softmax_rows),
        kSoftmaxThreads,
        0,
        stream>>>(
        reinterpret_cast<half*>(logits.data_ptr<at::Half>()),
        softmax_rows,
        rows);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return logits;
  }

  launch_draft_gemm(q_pool, k_pool, logits, handle);
  auto max_logits = torch::empty_like(logits);
  launch_draft_gemm(q_max_pool, k_max_pool, max_logits, handle);
  row_softmax_fusion_fp16_kernel<<<
      static_cast<unsigned int>(softmax_rows),
      kSoftmaxThreads,
      0,
      stream>>>(
      reinterpret_cast<half*>(logits.data_ptr<at::Half>()),
      reinterpret_cast<const half*>(max_logits.data_ptr<at::Half>()),
      softmax_rows,
      rows,
      static_cast<float>(maxpool_weight));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return logits;
}

}  // namespace

torch::Tensor sm120_h3_draft_probability(
    torch::Tensor q_pool,
    torch::Tensor k_pool,
    std::optional<torch::Tensor> q_max_pool,
    std::optional<torch::Tensor> k_max_pool,
    double maxpool_weight) {
  return h3_draft_probability_impl(
      std::move(q_pool),
      std::move(k_pool),
      std::move(q_max_pool),
      std::move(k_max_pool),
      maxpool_weight,
      12,
      0,
      "sm120_h3_draft_probability");
}

torch::Tensor sm89_h3_draft_probability(
    torch::Tensor q_pool,
    torch::Tensor k_pool,
    std::optional<torch::Tensor> q_max_pool,
    std::optional<torch::Tensor> k_max_pool,
    double maxpool_weight) {
  return h3_draft_probability_impl(
      std::move(q_pool),
      std::move(k_pool),
      std::move(q_max_pool),
      std::move(k_max_pool),
      maxpool_weight,
      8,
      9,
      "sm89_h3_draft_probability");
}

namespace {

template <int TailCount>
torch::Tensor k_tail_probability_impl(
    torch::Tensor q_pool,
    torch::Tensor k_pool,
    torch::Tensor packed_k,
    torch::Tensor valid_counts,
    int64_t prefix_blocks) {
  check_pool_tensor(q_pool, "q_pool");
  check_pool_tensor(k_pool, "k_pool");
  check_pool_tensor(packed_k, "packed_k");
  TORCH_CHECK(
      q_pool.device() == k_pool.device() &&
          q_pool.device() == packed_k.device(),
      "K-tail inputs must share one CUDA device");
  TORCH_CHECK(
      q_pool.size(0) == k_pool.size(0) &&
          q_pool.size(0) == packed_k.size(0),
      "K-tail batch dimensions must match");
  TORCH_CHECK(
      k_pool.size(1) == packed_k.size(1),
      "K-tail K head dimensions must match");
  TORCH_CHECK(
      q_pool.size(1) % k_pool.size(1) == 0,
      "K-tail Q heads must be divisible by K heads");
  TORCH_CHECK(
      q_pool.size(2) == k_pool.size(2),
      "K-tail Q/K pool row dimensions must match");
  TORCH_CHECK(
      (q_pool.size(3) == 64 || q_pool.size(3) == 128) &&
          k_pool.size(3) == q_pool.size(3) &&
          packed_k.size(3) == q_pool.size(3),
      "K-tail requires matching head dimensions in {64,128}");
  TORCH_CHECK(prefix_blocks >= 0, "prefix_blocks must be nonnegative");
  TORCH_CHECK(
      valid_counts.defined() && valid_counts.is_cuda() &&
          valid_counts.device() == q_pool.device() &&
          valid_counts.is_contiguous() &&
          valid_counts.scalar_type() == at::ScalarType::Int &&
          valid_counts.dim() == 1 &&
          valid_counts.numel() == q_pool.size(2),
      "valid_counts must be same-device contiguous CUDA int32 [R]");

  const int64_t blocks = q_pool.size(2);
  TORCH_CHECK(
      prefix_blocks <= std::numeric_limits<int64_t>::max() - blocks,
      "prefix_blocks+R exceeds int64 range");
  const int64_t packed_blocks = prefix_blocks + blocks;
  TORCH_CHECK(
      packed_blocks <= std::numeric_limits<int64_t>::max() / kKTailTokens &&
          packed_k.size(2) == packed_blocks * kKTailTokens,
      "packed_k token extent must be (prefix_blocks+R)*64");
  const int64_t descriptor_blocks = checked_positive_product(
      checked_positive_product(q_pool.size(0), k_pool.size(1), "K-tail B*Hkv"),
      blocks,
      "K-tail descriptor blocks");
  TORCH_CHECK(
      descriptor_blocks <= kMaxGridX,
      "K-tail descriptor grid.x exceeds CUDA limit");
  TORCH_CHECK(
      blocks <= std::numeric_limits<int64_t>::max() / (TailCount + 1),
      "K-tail expanded rows exceed int64 range");
  const int64_t expanded_rows = blocks * (TailCount + 1);
  const int64_t output_heads = checked_positive_product(
      q_pool.size(0), q_pool.size(1), "K-tail B*Hq");
  const int64_t probability_rows = checked_positive_product(
      output_heads, blocks, "K-tail probability rows");
  TORCH_CHECK(
      probability_rows <= kMaxGridX,
      "K-tail probability grid.x exceeds CUDA limit");
  checked_positive_product(
      probability_rows, blocks, "K-tail probability elements");

  c10::cuda::CUDAGuard device_guard(q_pool.device());
  const cudaDeviceProp* properties =
      at::cuda::getDeviceProperties(q_pool.get_device());
  TORCH_CHECK(
      properties->major == 12 && properties->minor == 0,
      "K-tail probability requires SM120, found sm_",
      properties->major,
      properties->minor);
  const cudaStream_t stream =
      at::cuda::getCurrentCUDAStream(q_pool.get_device());

  auto descriptors = torch::empty(
      {k_pool.size(0), k_pool.size(1), expanded_rows, q_pool.size(3)},
      k_pool.options());
  const auto launch_descriptor = [&](auto head_dim_tag) {
    constexpr int HeadDim = decltype(head_dim_tag)::value;
    k_tail_descriptor_kernel<TailCount, HeadDim><<<
        static_cast<unsigned int>(descriptor_blocks),
        kKTailThreads,
        0,
        stream>>>(
        reinterpret_cast<const half*>(k_pool.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(packed_k.data_ptr<at::Half>()),
        valid_counts.data_ptr<int32_t>(),
        reinterpret_cast<half*>(descriptors.data_ptr<at::Half>()),
        blocks,
        prefix_blocks);
  };
  if (q_pool.size(3) == 64) {
    launch_descriptor(std::integral_constant<int, 64>{});
  } else {
    launch_descriptor(std::integral_constant<int, 128>{});
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  auto expanded_logits = torch::empty(
      {q_pool.size(0), q_pool.size(1), blocks, expanded_rows},
      q_pool.options());
  cublasHandle_t handle = checked_current_draft_handle(stream);
  launch_draft_gemm(q_pool, descriptors, expanded_logits, handle);

  auto probability = torch::empty(
      {q_pool.size(0), q_pool.size(1), blocks, blocks}, q_pool.options());
  k_tail_probability_kernel<TailCount><<<
      static_cast<unsigned int>(probability_rows),
      kSoftmaxThreads,
      0,
      stream>>>(
      reinterpret_cast<const half*>(expanded_logits.data_ptr<at::Half>()),
      valid_counts.data_ptr<int32_t>(),
      reinterpret_cast<half*>(probability.data_ptr<at::Half>()),
      blocks);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return probability;
}

}  // namespace

torch::Tensor sm120_h3_k_tail_r1_probability(
    torch::Tensor q_pool,
    torch::Tensor k_pool,
    torch::Tensor packed_k,
    torch::Tensor valid_counts,
    int64_t prefix_blocks) {
  return k_tail_probability_impl<1>(
      q_pool, k_pool, packed_k, valid_counts, prefix_blocks);
}

torch::Tensor sm120_h3_k_tail_r2_probability(
    torch::Tensor q_pool,
    torch::Tensor k_pool,
    torch::Tensor packed_k,
    torch::Tensor valid_counts,
    int64_t prefix_blocks) {
  return k_tail_probability_impl<2>(
      q_pool, k_pool, packed_k, valid_counts, prefix_blocks);
}
