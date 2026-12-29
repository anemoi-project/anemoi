// SPDX-License-Identifier: Apache-2.0
// Derived from FastVideo block_sparse_h100.cu, commit 59bc24d5e2b18149eb507d0e030b5468937a7a3f.
// Modifications: DraftAttn implicit-Prefix ABI, producer/consumer ring pipeline,
// independent K/V barriers, configurable scale/order, batch padding and empty rows.
// Uses ThunderKittens (MIT, HazyResearch); see docs/hopper_native_bf16.md.
#include "kittens.cuh"
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>
#include <math_constants.h>

using namespace kittens;

namespace draftattn_hopper {

template<int D> struct Globals {
  using tile = st_bf<64, D>;
  using ltile = col_vec<st_fl<64, D>>;
  using data_gl = gl<bf16, -1, -1, -1, -1, tile>;
  using lse_gl = gl<float, -1, -1, -1, -1, ltile>;
  data_gl q, k, v, o;
  lse_gl l;
  bf16* output;
  float* lse;
  const int32_t *ids, *counts, *valid;
  int qrows, kvblocks, heads, kvheads, capacity, prefix, order;
  float scale;
};

template<int D>
__device__ int block_id(const Globals<D>& g, int row, int iteration) {
  return iteration < g.prefix ? iteration : g.ids[row * g.capacity + iteration - g.prefix];
}

template<int D>
__device__ void empty_output(const Globals<D>& g, int b, int h, int qrow, int lane, int threads) {
  const size_t base = ((size_t(b) * g.heads + h) * g.qrows + qrow) * 64;
  for (int i=lane; i<64*D; i+=threads) g.output[base * D + i] = __float2bfloat16(0.f);
  for (int i=lane; i<64; i+=threads) g.lse[base + i] = -CUDART_INF_F;
}

template<int D, int Stages>
__global__ __launch_bounds__(256, 1)
void draftattn_hopper_ws_bf16(const __grid_constant__ Globals<D> g) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using Tile = typename Globals<D>::tile;
  using LTile = typename Globals<D>::ltile;
  const int b = blockIdx.z;
  const int h = g.order == 0 ? blockIdx.x / g.qrows : blockIdx.x % g.heads;
  const int qr = g.order == 0 ? blockIdx.x % g.qrows : blockIdx.x / g.heads;
  const int row = (b * g.heads + h) * g.qrows + qr;
  const int count = g.counts[row];
  if (count == 0) {
    empty_output(g,b,h,qr,threadIdx.x,256);
    return;
  }
  const int kh = h / (g.heads / g.kvheads);
  extern __shared__ __align__(1024) int shared[];
  tma_swizzle_allocator allocator(shared);
  Tile (&q)[1] = allocator.allocate<Tile,1>();
  Tile (&k)[Stages] = allocator.allocate<Tile,Stages>();
  Tile (&v)[Stages] = allocator.allocate<Tile,Stages>();
  LTile (&l)[1] = allocator.allocate<LTile,1>();
  __shared__ semaphore q_ready, k_ready[Stages], v_ready[Stages], released[Stages];
  if (threadIdx.x == 0) {
    init_semaphore(q_ready,0,1);
    for (int s=0;s<Stages;++s) {
      init_semaphore(k_ready[s],0,1);
      init_semaphore(v_ready[s],0,1);
      init_semaphore(released[s],1,0);
    }
  }
  __syncthreads();
  if (threadIdx.x < 128) {
    warpgroup::decrease_registers<24>();
    if (threadIdx.x == 0) {
      coord<Tile> q_coord = {b,h,qr,0};
      tma::expect_bytes(q_ready,sizeof(Tile));
      tma::load_async(q[0],g.q,q_coord,q_ready);
      for (int i=0;i<count;++i) {
        // Read the next indirect address before waiting for a reusable slot.
        const int id = block_id(g,row,i);
        const int slot = i % Stages;
        if (i >= Stages) wait(released[slot],((i / Stages)-1)&1);
        coord<Tile> kv_coord = {b,kh,id,0};
        tma::expect_bytes(k_ready[slot],sizeof(Tile));
        tma::load_async(k[slot],g.k,kv_coord,k_ready[slot]);
        tma::expect_bytes(v_ready[slot],sizeof(Tile));
        tma::load_async(v[slot],g.v,kv_coord,v_ready[slot]);
      }
    }
    return;
  }
  warpgroup::increase_registers<232>();
  rt_fl<16,64> scores;
  rt_bf<16,64> probabilities;
  rt_fl<16,D> output;
  col_vec<rt_fl<16,64>> maximum, norm, rescale, scaled_maximum;
  neg_infty(maximum);
  zero(norm);
  zero(output);
  bool any_valid = false;
  const float scale2 = g.scale * 1.4426950408889634f;
  wait(q_ready,0);
  for (int i=0;i<count;++i) {
    const int slot = i % Stages;
    const int phase = (i / Stages)&1;
    const int id = block_id(g,row,i);
    const int valid = g.valid[b*g.kvblocks+id];
    wait(k_ready[slot],phase);
    if (valid > 0) {
      warpgroup::mm_ABt(scores,q[0],k[slot]);
      copy(rescale,maximum);
      mul(rescale,rescale,scale2);
      warpgroup::mma_async_wait();
      right_fill(scores,scores,valid,base_types::constants<float>::neg_infty());
      row_max(maximum,scores,maximum);
      mul(scores,scores,scale2);
      mul(scaled_maximum,maximum,scale2);
      sub_row(scores,scores,scaled_maximum);
      exp2(scores,scores);
      sub(rescale,rescale,scaled_maximum);
      exp2(rescale,rescale);
      mul(norm,norm,rescale);
      row_sum(norm,scores,norm);
      copy(probabilities,scores);
      mul_row(output,output,rescale);
      wait(v_ready[slot],phase);
      warpgroup::mma_AB(output,probabilities,v[slot]);
      warpgroup::mma_async_wait();
      any_valid = true;
    } else {
      wait(v_ready[slot],phase);
    }
    // Named barrier1 belongs only to the consumer warpgroup. The producer
    // can overwrite a ring slot only after all outstanding WGMMA reads finish.
    warpgroup::sync(1);
    if (threadIdx.x == 128) arrive(released[slot]);
  }
  if (!any_valid) {
    empty_output(g,b,h,qr,threadIdx.x-128,128);
    return;
  }
  div_row(output,output,norm);
  warpgroup::store(q[0],output);
  mul(scaled_maximum,maximum,g.scale);
  log(norm,norm);
  add(norm,norm,scaled_maximum);
  warpgroup::store(l[0],norm);
  warpgroup::sync(1);
  if (threadIdx.x / 32 == 4) {
    coord<Tile> out_coord = {b,h,qr,0};
    coord<LTile> lse_coord = {b,h,0,qr};
    tma::store_async(g.o,q[0],out_coord);
    tma::store_async(g.l,l[0],lse_coord);
    tma::store_async_wait();
  }
#else
  // Host dispatch and the build receipt both require sm_90a. This device pass
  // intentionally fails instead of presenting an empty architecture stub.
  asm volatile("trap;");
#endif
}

template<int D, int Stages>
void launch(torch::Tensor q, torch::Tensor k, torch::Tensor v,
            torch::Tensor ids, torch::Tensor counts, torch::Tensor valid,
            torch::Tensor out, torch::Tensor lse, float scale, int prefix, int order) {
  using G=Globals<D>;
  using DG=typename G::data_gl;
  using LG=typename G::lse_gl;
  unsigned b=q.size(0),h=q.size(1),kh=k.size(1),qs=q.size(2),ks=k.size(2);
  auto ptr=[](torch::Tensor t) { return reinterpret_cast<bf16*>(t.data_ptr<c10::BFloat16>()); };
  G g{DG{ptr(q),b,h,qs,D},DG{ptr(k),b,kh,ks,D},DG{ptr(v),b,kh,ks,D},DG{ptr(out),b,h,qs,D},
      LG{lse.data_ptr<float>(),b,h,1,qs},ptr(out),lse.data_ptr<float>(),
      ids.data_ptr<int32_t>(),counts.data_ptr<int32_t>(),valid.data_ptr<int32_t>(),
      int(qs/64),int(ks/64),int(h),int(kh),int(ids.size(3)),prefix,order,scale};
  constexpr int bytes=sizeof(typename G::tile)*(1+2*Stages)+sizeof(typename G::ltile)+1024;
  auto kernel=draftattn_hopper_ws_bf16<D,Stages>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
  kernel<<<dim3((qs/64)*h,1,b),256,bytes,at::cuda::getCurrentCUDAStream(q.get_device())>>>(g);
}

std::tuple<torch::Tensor,torch::Tensor> forward(
    torch::Tensor q,torch::Tensor k,torch::Tensor v,torch::Tensor ids,
    torch::Tensor counts,torch::Tensor valid,double scale,int64_t prefix,int64_t stages,int64_t order) {
  TORCH_CHECK(q.is_cuda(),"Hopper native inputs must be CUDA");
  c10::cuda::CUDAGuard guard(q.device());
  auto props=at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major==9 && props->minor==0,"Hopper native requires SM90; no fallback");
  for (const auto& t:{q,k,v,ids,counts,valid})
    TORCH_CHECK(t.is_cuda() && t.device()==q.device() && t.is_contiguous(),"same-device contiguous tensors required");
  TORCH_CHECK(q.dim()==4 && k.dim()==4 && v.sizes()==k.sizes(),"BHSD Q/K/V required");
  TORCH_CHECK(q.scalar_type()==at::kBFloat16 && k.scalar_type()==at::kBFloat16 && v.scalar_type()==at::kBFloat16,
              "native BF16 only: no implicit cast");
  TORCH_CHECK(q.size(0)>0 && q.size(1)>0 && q.size(2)>0 && k.size(1)>0 && k.size(2)>0 &&
              q.size(2)%64==0 && k.size(2)%64==0 && q.size(0)==k.size(0) &&
              q.size(1)%k.size(1)==0 && q.size(3)==k.size(3) && (q.size(3)==64 || q.size(3)==128),
              "block-aligned capacities, compatible heads and D64/D128 required");
  TORCH_CHECK(ids.scalar_type()==at::kInt && counts.scalar_type()==at::kInt && valid.scalar_type()==at::kInt,
              "int32 implicit-Prefix LUT/counts/valid lengths required");
  TORCH_CHECK(ids.dim()==4 && ids.size(0)==q.size(0) && ids.size(1)==q.size(1) && ids.size(2)==q.size(2)/64 &&
              ids.size(3)>0 && counts.sizes()==torch::IntArrayRef({q.size(0),q.size(1),q.size(2)/64}) &&
              valid.sizes()==torch::IntArrayRef({q.size(0),k.size(2)/64}),"metadata shape mismatch");
  TORCH_CHECK(prefix>=0 && prefix<=k.size(2)/64 && std::isfinite(scale) && scale>0,"invalid Prefix/scale");
  TORCH_CHECK(stages>=1 && stages<=3 && (order==0 || order==1),"uncompiled pipeline/order requested");
  auto out=torch::empty_like(q);
  auto lse=torch::empty({q.size(0),q.size(1),q.size(2)},q.options().dtype(at::kFloat));
#define DISPATCH(D,S) launch<D,S>(q,k,v,ids,counts,valid,out,lse,float(scale),int(prefix),int(order))
  if (q.size(3)==64) {
    if(stages==1) DISPATCH(64,1); else if(stages==2) DISPATCH(64,2); else DISPATCH(64,3);
  } else {
    if(stages==1) DISPATCH(128,1); else if(stages==2) DISPATCH(128,2); else DISPATCH(128,3);
  }
#undef DISPATCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out,lse};
}
} // namespace draftattn_hopper

TORCH_LIBRARY(draftattn_hopper_native,lib) {
  lib.def("forward(Tensor q, Tensor k, Tensor v, Tensor ids, Tensor counts, Tensor valid, "
          "float scale, int prefix=0, int stages=2, int order=0) -> (Tensor, Tensor)");
}
TORCH_LIBRARY_IMPL(draftattn_hopper_native,CUDA,lib) {
  lib.impl("forward",TORCH_FN(draftattn_hopper::forward));
}
