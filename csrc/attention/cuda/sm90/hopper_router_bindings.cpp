// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
draftattn_hopper_route_precision(torch::Tensor, int64_t, int64_t, int64_t,
    std::optional<torch::Tensor>, std::optional<torch::Tensor>, int64_t, bool);

TORCH_LIBRARY(draftattn_hopper_router, lib) {
  lib.def("route(Tensor probability, int high, int middle, int low, "
          "Tensor? anchors, Tensor? anchor_ids, int anchor_count, bool warp_pack=False) -> "
          "(Tensor, Tensor, Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(draftattn_hopper_router, CUDA, lib) {
  lib.impl("route", TORCH_FN(draftattn_hopper_route_precision));
}
