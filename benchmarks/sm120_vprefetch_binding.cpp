#include <torch/extension.h>
#include <tuple>
#include <vector>

std::tuple<at::Tensor, at::Tensor> sm120_vprefetch_forward(
    at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, double);
std::vector<int64_t> sm120_vprefetch_metadata();

TORCH_LIBRARY(anemoi_sm120_vprefetch, library) {
  library.def("forward(Tensor query, Tensor key, Tensor value, Tensor ids, Tensor counts, "
              "Tensor valid, float scale) -> (Tensor, Tensor)");
  library.def("metadata() -> int[]", &sm120_vprefetch_metadata);
}
TORCH_LIBRARY_IMPL(anemoi_sm120_vprefetch, CUDA, library) {
  library.impl("forward", TORCH_FN(sm120_vprefetch_forward));
}
