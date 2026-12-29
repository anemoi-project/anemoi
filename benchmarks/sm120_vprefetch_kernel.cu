// A separately named, nondefault experiment. The installed Anemoi binary stays intact.
#define MPA_CTA_Q 64
#define MPA_WARP_Q 16
#define MPA_K64_BLOCK_MODE 1
#define MPA_EXPERIMENTAL_FP16_V_PREFETCH 1
#define MPA_ATTENTION_KERNEL_ENTRY experimental_sm120_fp16_vprefetch_kernel
#define MPA_ATTENTION_LAUNCH_ENTRY launch_experimental_sm120_fp16_vprefetch
#include "q64_attention.cuh"

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <tuple>
#include <vector>

std::tuple<at::Tensor, at::Tensor> sm120_vprefetch_forward(
    at::Tensor query, at::Tensor key, at::Tensor value,
    at::Tensor ids, at::Tensor counts, at::Tensor valid, double scale) {
  TORCH_CHECK(query.is_cuda() && query.dim() == 4, "expected CUDA BHSD query");
  c10::cuda::CUDAGuard guard(query.device());
  const auto* prop = at::cuda::getDeviceProperties(query.get_device());
  TORCH_CHECK(prop->major == 12 && prop->minor == 0, "experiment requires SM120");
  for (const auto& tensor : {query, key, value, ids, counts, valid}) {
    TORCH_CHECK(tensor.is_cuda() && tensor.is_contiguous() && tensor.device() == query.device(),
                "all tensors must be contiguous on the same CUDA device");
  }
  TORCH_CHECK(query.size(0) > 0 && query.size(1) > 0 && query.size(2) > 0 && query.size(3) == 128,
              "experiment requires positive BHSD and D128");
  TORCH_CHECK(key.dim() == 4 && key.sizes() == value.sizes() && key.size(0) == query.size(0) &&
              key.size(1) > 0 && query.size(1) % key.size(1) == 0 && key.size(2) > 0 &&
              key.size(2) % 64 == 0 && key.size(3) == 128, "invalid KV shape");
  TORCH_CHECK(query.scalar_type() == at::kHalf && key.scalar_type() == at::kHalf &&
              value.scalar_type() == at::kHalf, "FP16 only");
  TORCH_CHECK(ids.scalar_type() == at::kInt && counts.scalar_type() == at::kInt &&
              valid.scalar_type() == at::kInt, "metadata must be INT32");
  TORCH_CHECK(ids.sizes() == at::IntArrayRef({query.size(0), query.size(1),
              (query.size(2) + 63) / 64, key.size(2) / 64}), "invalid index shape");
  TORCH_CHECK(counts.sizes() == at::IntArrayRef({query.size(0), query.size(1),
              (query.size(2) + 63) / 64}) &&
              valid.sizes() == at::IntArrayRef({query.size(0), key.size(2) / 64}), "invalid count shape");
  TORCH_CHECK(std::isfinite(scale) && scale > 0, "scale must be finite and positive");
  auto output = at::empty_like(query);
  auto lse = at::empty({0}, query.options().dtype(at::kFloat));
  launch_experimental_sm120_fp16_vprefetch<128, false, true, false>(
      nullptr, nullptr, nullptr,
      reinterpret_cast<half*>(query.data_ptr<at::Half>()),
      reinterpret_cast<half*>(key.data_ptr<at::Half>()),
      reinterpret_cast<half*>(value.data_ptr<at::Half>()), nullptr,
      reinterpret_cast<half*>(output.data_ptr<at::Half>()),
      nullptr, nullptr, ids.data_ptr<int32_t>(), counts.data_ptr<int32_t>(),
      nullptr, nullptr, nullptr, valid.data_ptr<int32_t>(), nullptr, 0,
      query.size(0), query.size(2), key.size(2), 0, query.size(1), key.size(1),
      static_cast<float>(scale), at::cuda::getCurrentCUDAStream(query.get_device()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {output, lse};
}

std::vector<int64_t> sm120_vprefetch_metadata() {
  auto kernel = mpa::attention::experimental_sm120_fp16_vprefetch_kernel<128, false, true, false>;
  constexpr int bytes = 49152;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  cudaFuncAttributes attr{};
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));
  int active = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, 128, bytes));
  return {attr.numRegs, static_cast<int64_t>(attr.sharedSizeBytes), bytes, active};
}
