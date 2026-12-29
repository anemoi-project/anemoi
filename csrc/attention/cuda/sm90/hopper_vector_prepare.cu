// SPDX-License-Identifier: Apache-2.0
// QKV gather/packing and ordered pooling. Original SM89 pooling arithmetic
// is deliberately retained; only the data traversal and staging are changed.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <type_traits>
#include <cstdint>
#include "../sm89/api.h"

namespace {
struct Input {
  const __nv_bfloat16* pointer;
  int64_t batch, head, token;
};

template<int D,bool MaxPool>
__global__ void hopper_vector_pack_ordered_pool(
    Input query,Input key,Input value,
    const int64_t* __restrict__ indices,const bool* __restrict__ slot_valid,
    const int32_t* __restrict__ counts,
    __nv_bfloat16* __restrict__ packed_q,__nv_bfloat16* __restrict__ packed_k,
    __nv_bfloat16* __restrict__ packed_v,
    half* __restrict__ mean_q,half* __restrict__ mean_k,
    half* __restrict__ max_q,half* __restrict__ max_k,
    int64_t heads,int64_t video_blocks,int64_t prefix_tokens,int64_t prefix_blocks) {
  __shared__ half narrowed_q[64*D];
  __shared__ half narrowed_k[64*D];
  __shared__ int64_t raw_tokens[64];
  __shared__ bool valid_tokens[64];
  const int64_t block=blockIdx.x;
  const int64_t head=blockIdx.y,batch=blockIdx.z;
  const int64_t hb=batch*heads+head;
  const bool prefix=block<prefix_blocks;
  const int64_t vb=block-prefix_blocks;
  if(threadIdx.x<64) {
    const int t=threadIdx.x;
    valid_tokens[t]=prefix ? block*64+t<prefix_tokens : slot_valid[vb*64+t];
    raw_tokens[t]=prefix ? block*64+t : prefix_tokens+indices[vb*64+t];
  }
  __syncthreads();
  // One 16-byte load/store per operand and vector. Token indices are shared
  // by Q,K,V; no intermediate packed FP16 Q/K/V is materialized in HBM.
  for(int vector=threadIdx.x;vector<64*D/8;vector+=blockDim.x) {
    const int token=vector/(D/8),channel=(vector%(D/8))*8;
    const bool valid=valid_tokens[token];
    const int64_t raw=raw_tokens[token];
    uint4 qp=make_uint4(0,0,0,0),kp=qp,vp=qp;
    if(valid) {
      if(!prefix) qp=*reinterpret_cast<const uint4*>(query.pointer+batch*query.batch+head*query.head+raw*query.token+channel);
      kp=*reinterpret_cast<const uint4*>(key.pointer+batch*key.batch+head*key.head+raw*key.token+channel);
      vp=*reinterpret_cast<const uint4*>(value.pointer+batch*value.batch+head*value.head+raw*value.token+channel);
    }
    const int64_t kv_offset=((hb*(prefix_blocks+video_blocks)+block)*64+token)*D+channel;
    *reinterpret_cast<uint4*>(packed_k+kv_offset)=kp;
    *reinterpret_cast<uint4*>(packed_v+kv_offset)=vp;
    if(!prefix) {
      const int64_t q_offset=((hb*video_blocks+vb)*64+token)*D+channel;
      *reinterpret_cast<uint4*>(packed_q+q_offset)=qp;
      const auto* qv=reinterpret_cast<const __nv_bfloat16*>(&qp);
      const auto* kv=reinterpret_cast<const __nv_bfloat16*>(&kp);
      #pragma unroll
      for(int j=0;j<8;++j) {
        narrowed_q[token*D+channel+j]=__float2half_rn(__bfloat162float(qv[j]));
        narrowed_k[token*D+channel+j]=__float2half_rn(__bfloat162float(kv[j]));
      }
    }
  }
  if(prefix)return; // Uniform CTA branch; no pooling for Prefix Keys.
  __syncthreads();
  // Keep the original left-to-right FP32 sum of narrowed FP16 values.
  // A tree reduction would change DraftMap/Top-K on sensitive inputs.
  if(threadIdx.x<D) {
    const int channel=threadIdx.x;
    float qs=0.f,ks=0.f,qm=-CUDART_INF_F,km=-CUDART_INF_F;
    #pragma unroll 1
    for(int token=0;token<64;++token) {
      if(valid_tokens[token]) {
        const float q=__half2float(narrowed_q[token*D+channel]);
        const float k=__half2float(narrowed_k[token*D+channel]);
        qs=__fadd_rn(qs,q);ks=__fadd_rn(ks,k);
        if constexpr(MaxPool) {qm=fmaxf(qm,q);km=fmaxf(km,k);}
      }
    }
    const int64_t offset=(hb*video_blocks+vb)*D+channel;
    mean_q[offset]=__float2half_rn(qs/float(counts[vb]));
    mean_k[offset]=__float2half_rn(ks/float(counts[vb]));
    if constexpr(MaxPool) {max_q[offset]=__float2half_rn(qm);max_k[offset]=__float2half_rn(km);}
  }
}
} // namespace

H3SM89Int8Prepared prepare_h3_bf16_vector_operands(
    torch::Tensor q,torch::Tensor k,torch::Tensor v,torch::Tensor indices,
    torch::Tensor slot_valid,torch::Tensor counts,int64_t prefix,bool maxpool) {
  TORCH_CHECK(q.is_cuda(),"Hopper vector preparation requires CUDA");
  c10::cuda::CUDAGuard guard(q.device());
  const auto* props=at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major==9 && props->minor==0,"Hopper vector preparation requires SM90; no fallback");
  TORCH_CHECK(q.dim()==4 && q.size(0)>0 && q.size(1)>0 && (q.size(3)==64 || q.size(3)==128),"BHSD D64/D128 required");
  for(const auto& t:{q,k,v}) {
    TORCH_CHECK(t.is_cuda() && t.device()==q.device() && t.scalar_type()==at::kBFloat16 && t.sizes()==q.sizes(),"same-device same-shape BF16 operands required");
    TORCH_CHECK(t.stride(3)==1 && t.stride(0)%8==0 && t.stride(1)%8==0 && t.stride(2)%8==0 && reinterpret_cast<uintptr_t>(t.data_ptr())%16==0,"16-byte vector-aligned BHSD view required");
  }
  TORCH_CHECK(prefix>=0 && prefix<q.size(2),"invalid Prefix length");
  for(const auto& t:{indices,slot_valid,counts})
    TORCH_CHECK(t.is_cuda() && t.device()==q.device() && t.is_contiguous() && t.dim()==1,"contiguous same-device 1D layout required");
  TORCH_CHECK(indices.scalar_type()==at::kLong && slot_valid.scalar_type()==at::kBool && counts.scalar_type()==at::kInt,"layout dtypes must be int64/bool/int32");
  TORCH_CHECK(indices.numel()>0 && indices.numel()%64==0 && slot_valid.numel()==indices.numel() && counts.numel()==indices.numel()/64,"Q64 ragged layout capacities mismatch");
  const int64_t blocks=counts.numel(),pb=(prefix+63)/64,d=q.size(3),b=q.size(0),h=q.size(1);
  TORCH_CHECK(h<=65535 && b<=65535 && blocks+pb<=2147483647,"grid limits exceeded");
  const auto half_options=q.options().dtype(at::kHalf);
  auto mq=torch::empty({b,h,blocks,d},half_options),mk=torch::empty_like(mq);
  auto xq=maxpool ? torch::empty_like(mq) : torch::empty({0},half_options);
  auto xk=maxpool ? torch::empty_like(mq) : torch::empty({0},half_options);
  auto pq=torch::empty({b,h,blocks*64,d},q.options());
  auto pk=torch::empty({b,h,(blocks+pb)*64,d},q.options()),pv=torch::empty_like(pk);
  auto input=[](torch::Tensor t) {return Input{reinterpret_cast<const __nv_bfloat16*>(t.data_ptr()),t.stride(0),t.stride(1),t.stride(2)};};
  auto bf=[](torch::Tensor t){return reinterpret_cast<__nv_bfloat16*>(t.data_ptr());};
  auto hp=[](torch::Tensor t){return reinterpret_cast<half*>(t.data_ptr());};
  const auto launch=[&](auto dimension,auto has_max) {
    hopper_vector_pack_ordered_pool<decltype(dimension)::value,decltype(has_max)::value><<<dim3(blocks+pb,h,b),256,0,at::cuda::getCurrentCUDAStream(q.get_device())>>>(
      input(q),input(k),input(v),indices.data_ptr<int64_t>(),slot_valid.data_ptr<bool>(),counts.data_ptr<int32_t>(),bf(pq),bf(pk),bf(pv),hp(mq),hp(mk),hp(xq),hp(xk),h,blocks,prefix,pb);
  };
  if(d==64) {if(maxpool)launch(std::integral_constant<int,64>{},std::true_type{});else launch(std::integral_constant<int,64>{},std::false_type{});}
  else {if(maxpool)launch(std::integral_constant<int,128>{},std::true_type{});else launch(std::integral_constant<int,128>{},std::false_type{});}
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  auto qi=torch::empty({0},q.options().dtype(at::kChar)),ki=torch::empty_like(qi);
  auto vi=torch::empty({0},q.options().dtype(at::ScalarType::Float8_e4m3fn));
  auto qs=torch::empty({0},q.options().dtype(at::kFloat)),ks=torch::empty_like(qs),vs=torch::empty_like(qs);
  auto km=torch::empty({0},half_options);
  return {mq,mk,pq,pk,pv,qi,ki,vi,qs,ks,vs,km,xq,xk};
}
