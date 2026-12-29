#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>
#include "launch.h"

namespace {
std::tuple<torch::Tensor, torch::Tensor> forward(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor ids, torch::Tensor counts, torch::Tensor valid,
    double scale, int64_t prefix, bool separate_v) {
  TORCH_CHECK(q.is_cuda(), "SM90 operands must be CUDA");
  c10::cuda::CUDAGuard guard(q.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(properties->major == 9 && properties->minor == 0,
              "SM90 native port requires H100/H200; no architecture fallback");
  for (const auto& t : {q, k, v, ids, counts, valid}) {
    TORCH_CHECK(t.is_cuda() && t.device() == q.device() && t.is_contiguous(),
                "operands and metadata must be contiguous on the same GPU");
  }
  TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.sizes() == k.sizes(),
              "Q/K/V require BHSD and matching K/V");
  TORCH_CHECK(q.scalar_type() == at::kHalf && k.scalar_type() == at::kHalf &&
              v.scalar_type() == at::kHalf, "SM90 port requires FP16 without casts");
  TORCH_CHECK(q.size(0) > 0 && q.size(1) > 0 && q.size(2) > 0 &&
              q.size(2) % 64 == 0 && k.size(2) > 0 && k.size(2) % 64 == 0,
              "Q/KV require positive 64-slot physical blocks");
  TORCH_CHECK(q.size(0) == k.size(0) && q.size(1) == k.size(1) &&
              q.size(3) == k.size(3) && (q.size(3) == 64 || q.size(3) == 128),
              "first SM90 port supports MHA with D64/D128");
  TORCH_CHECK(ids.scalar_type() == at::kInt && counts.scalar_type() == at::kInt &&
              valid.scalar_type() == at::kInt, "metadata must be int32");
  TORCH_CHECK(ids.sizes() == torch::IntArrayRef({q.size(0), q.size(1), q.size(2) / 64, k.size(2) / 64}) &&
              counts.sizes() == torch::IntArrayRef({q.size(0), q.size(1), q.size(2) / 64}) &&
              valid.sizes() == torch::IntArrayRef({q.size(0), k.size(2) / 64}),
              "implicit-Prefix metadata shape mismatch");
  TORCH_CHECK(prefix >= 0 && prefix <= k.size(2) / 64 && std::isfinite(scale) && scale > 0,
              "invalid Prefix stages or scale");
  auto output = torch::empty_like(q);
  mpa::attention::sm90::LaunchArgs args{
      reinterpret_cast<half*>(q.data_ptr<at::Half>()),
      reinterpret_cast<half*>(k.data_ptr<at::Half>()),
      reinterpret_cast<half*>(v.data_ptr<at::Half>()),
      reinterpret_cast<half*>(output.data_ptr<at::Half>()),
      ids.data_ptr<int32_t>(), counts.data_ptr<int32_t>(), valid.data_ptr<int32_t>(),
      static_cast<uint32_t>(prefix), static_cast<uint32_t>(q.size(0)),
      static_cast<uint32_t>(q.size(2)), static_cast<uint32_t>(k.size(2)),
      static_cast<uint32_t>(q.size(1)), static_cast<uint32_t>(k.size(1)),
      static_cast<uint32_t>(q.size(3)), static_cast<float>(scale),
      at::cuda::getCurrentCUDAStream(q.get_device())};
  if (separate_v) mpa::attention::sm90::launch_split_kv(args);
  else mpa::attention::sm90::launch_alias(args);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {output, torch::empty({0}, q.options().dtype(at::kFloat))};
}
}  // namespace

TORCH_LIBRARY(anemoi_sm90, library) {
  library.def("fp16_forward(Tensor q, Tensor k, Tensor v, Tensor ids, Tensor counts, "
              "Tensor valid, float scale, int prefix=0, bool separate_v=False) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(anemoi_sm90, CUDA, library) {
  library.impl("fp16_forward", TORCH_FN(forward));
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {}
