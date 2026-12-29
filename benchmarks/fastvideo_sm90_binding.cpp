#include <torch/extension.h>
#include <vector>

std::vector<torch::Tensor> block_sparse_attention_forward(
    torch::Tensor query,
    torch::Tensor key,
    torch::Tensor value,
    torch::Tensor indices,
    torch::Tensor counts,
    torch::Tensor valid_key_counts);

TORCH_LIBRARY(anemoi_fastvideo_sm90, library) {
  library.def("forward(Tensor query, Tensor key, Tensor value, Tensor indices, "
              "Tensor counts, Tensor valid_key_counts) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(anemoi_fastvideo_sm90, CUDA, library) {
  library.impl("forward", TORCH_FN(block_sparse_attention_forward));
}
