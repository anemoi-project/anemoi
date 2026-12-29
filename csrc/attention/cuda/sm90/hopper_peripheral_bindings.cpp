// SPDX-License-Identifier: Apache-2.0
// Isolated registrations: reuse original fused traversal/assembly, no attention fallback.
#include <torch/extension.h>
#include "../sm89/api.h"

H3SM89Int8Prepared prepare_h3_bf16_operands(
    torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t,bool);
H3SM89Int8Prepared prepare_h3_bf16_vector_operands(
    torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,int64_t,bool);
torch::Tensor assemble_h3_bf16_output(
    torch::Tensor,torch::Tensor,torch::Tensor,std::optional<torch::Tensor>,
    std::optional<torch::Tensor>,std::optional<torch::Tensor>,int64_t);

TORCH_LIBRARY(draftattn_hopper_peripherals,lib) {
  lib.def("prepare(Tensor query, Tensor key, Tensor value, Tensor indices, Tensor slot_valid, "
          "Tensor counts, int prefix, bool maxpool=False) -> "
          "(Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor)");
  lib.def("prepare_vector(Tensor query, Tensor key, Tensor value, Tensor indices, Tensor slot_valid, "
          "Tensor counts, int prefix, bool maxpool=False) -> "
          "(Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor)");
  lib.def("assemble(Tensor prefix, Tensor video, Tensor inverse, Tensor? low=None, "
          "Tensor? middle=None, Tensor? high=None, int block=64) -> Tensor");
}
TORCH_LIBRARY_IMPL(draftattn_hopper_peripherals,CUDA,lib) {
  lib.impl("prepare",TORCH_FN(prepare_h3_bf16_operands));
  lib.impl("prepare_vector",TORCH_FN(prepare_h3_bf16_vector_operands));
  lib.impl("assemble",TORCH_FN(assemble_h3_bf16_output));
}
