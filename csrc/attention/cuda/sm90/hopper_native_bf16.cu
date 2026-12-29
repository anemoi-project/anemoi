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
#include <optional>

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
  int64_t* cta_timing;
};

template<int D,int Traversal=0>
__device__ int block_id(const Globals<D>& g, int row, int iteration) {
  // Change only the execution permutation, never the Router LUT/Counts.
  // 1: reverse the selected list (as in the audited cuDNN sparse iterator).
  // 2: visit selected video first, then Prefix; keep order within both regions.
  if constexpr(Traversal==1) iteration=g.counts[row]-1-iteration;
  if constexpr(Traversal==2) {
    const int video=max(g.counts[row]-g.prefix,0);
    iteration=iteration<video ? iteration+g.prefix : iteration-video;
  }
  return iteration < g.prefix ? iteration : g.ids[row * g.capacity + iteration - g.prefix];
}

template<int D>
__device__ void empty_output(const Globals<D>& g, int b, int h, int qrow, int lane, int threads) {
  const size_t base = ((size_t(b) * g.heads + h) * g.qrows + qrow) * 64;
  for (int i=lane; i<64*D; i+=threads) g.output[base * D + i] = __float2bfloat16(0.f);
  for (int i=lane; i<64; i+=threads) g.lse[base + i] = -CUDART_INF_F;
}

template<int D,int Traversal=0>
__device__ void sparse_window_entry(const Globals<D>& g, int row, int b, int iteration,
                                   int count, int& id, int& valid) {
  id=0; valid=0;
  if (iteration<count) {
    id=block_id<D,Traversal>(g,row,iteration);
    valid=g.valid[b*g.kvblocks+id];
  }
}

template<int D, int Stages, int ProducerWarps, int InlineCtas=3, bool IndexPrefetch=false>
__global__ __launch_bounds__(ProducerWarps == 0 ? 128 : (ProducerWarps == 1 ? 160 : 256), ProducerWarps == 0 ? InlineCtas : (ProducerWarps == 1 ? 2 : 1))
void draftattn_hopper_ws_bf16(const __grid_constant__ Globals<D> g) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using Tile = typename Globals<D>::tile;
  using LTile = typename Globals<D>::ltile;
  constexpr int threads = ProducerWarps == 0 ? 128 : (ProducerWarps == 1 ? 160 : 256);
  constexpr int consumer_start = ProducerWarps == 4 ? 128 : 0;
  constexpr int producer_start = ProducerWarps == 1 ? 128 : 0;
  const int b = blockIdx.z;
  const int h = g.order == 0 ? blockIdx.x / g.qrows : blockIdx.x % g.heads;
  const int qr = g.order == 0 ? blockIdx.x % g.qrows : blockIdx.x / g.heads;
  const int row = (b * g.heads + h) * g.qrows + qr;
  const int count = g.counts[row];
  if (count == 0) {
    empty_output(g,b,h,qr,threadIdx.x,threads);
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
  if constexpr (ProducerWarps == 0) {
    if (threadIdx.x == 0) {
      tma::expect_bytes(q_ready,sizeof(Tile));
      tma::load_async(q[0],g.q,coord<Tile>{b,h,qr,0},q_ready);
      for (int i=0;i<Stages && i<count;++i) {
        const int id=block_id(g,row,i);
        coord<Tile> kv_coord={b,kh,id,0};
        tma::expect_bytes(k_ready[i],sizeof(Tile));
        tma::load_async(k[i],g.k,kv_coord,k_ready[i]);
        tma::expect_bytes(v_ready[i],sizeof(Tile));
        tma::load_async(v[i],g.v,kv_coord,v_ready[i]);
      }
    }
  }
  const bool producer = ProducerWarps == 1 ? threadIdx.x >= 128 :
                        (ProducerWarps == 4 && threadIdx.x < 128);
  if (producer) {
    // setmaxnreg is a full-warpgroup operation. A single producer warp uses
    // ordinary register allocation and must not participate in redistribution.
    if constexpr (ProducerWarps == 4) warpgroup::decrease_registers<24>();
    if (threadIdx.x == producer_start) {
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
  if constexpr (ProducerWarps == 4) warpgroup::increase_registers<232>();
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
  int window_id=0, following_id=0, window_valid=0, following_valid=0;
  if constexpr (IndexPrefetch) {
    // Every lane owns one entry of two 32-element windows. All lanes perform
    // the shuffles, including those that do not issue a TMA transaction.
    const int lane=threadIdx.x&31;
    sparse_window_entry(g,row,b,lane,count,window_id,window_valid);
    sparse_window_entry(g,row,b,32+lane,count,following_id,following_valid);
  }
  for (int i=0;i<count;++i) {
    const int slot = i % Stages;
    const int phase = (i / Stages)&1;
    int id,valid,prefetched_next_id=0;
    if constexpr (IndexPrefetch) {
      if (i>0 && (i&31)==0) {
        window_id=following_id; window_valid=following_valid;
        sparse_window_entry(g,row,b,i+32+(threadIdx.x&31),count,following_id,following_valid);
      }
      id=__shfl_sync(0xffffffff,window_id,i&31);
      valid=__shfl_sync(0xffffffff,window_valid,i&31);
      prefetched_next_id=__shfl_sync(0xffffffff,
          (i+Stages)/32>i/32 ? following_id : window_id,(i+Stages)&31);
    } else {
      id=block_id(g,row,i);
      valid=g.valid[b*g.kvblocks+id];
    }
    wait(k_ready[slot],phase);
    if (valid > 0) {
      warpgroup::mm_ABt(scores,q[0],k[slot]);
      copy(rescale,maximum);
      mul(rescale,rescale,scale2);
      warpgroup::mma_async_wait();
    } else if constexpr (ProducerWarps == 0) {
      // Every lane must have consumed the current K phase before it can be
      // rearmed, even when no WGMMA collective runs for a zero-length block.
      warpgroup::sync(1);
    }
    if constexpr (ProducerWarps == 0) {
      if (threadIdx.x == 0 && i+Stages<count) {
        const int next_id=IndexPrefetch ? prefetched_next_id : block_id(g,row,i+Stages);
        tma::expect_bytes(k_ready[slot],sizeof(Tile));
        tma::load_async(k[slot],g.k,coord<Tile>{b,kh,next_id,0},k_ready[slot]);
      }
    }
    if (valid > 0) {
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
    if constexpr (ProducerWarps == 0) {
      if (threadIdx.x == 0 && i+Stages<count) {
        const int next_id=IndexPrefetch ? prefetched_next_id : block_id(g,row,i+Stages);
        tma::expect_bytes(v_ready[slot],sizeof(Tile));
        tma::load_async(v[slot],g.v,coord<Tile>{b,kh,next_id,0},v_ready[slot]);
      }
    } else if (threadIdx.x == consumer_start) arrive(released[slot]);
  }
  if (!any_valid) {
    empty_output(g,b,h,qr,threadIdx.x-consumer_start,128);
    return;
  }
  div_row(output,output,norm);
  warpgroup::store(q[0],output);
  mul(scaled_maximum,maximum,g.scale);
  log(norm,norm);
  add(norm,norm,scaled_maximum);
  warpgroup::store(l[0],norm);
  warpgroup::sync(1);
  if (threadIdx.x / 32 == consumer_start / 32) {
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

// FA3-style intra-warpgroup overlap: QK(i) precedes PV(i-1) in the
// asynchronous MMA queue. wait_group<1> exposes scores(i), while Softmax(i)
// runs concurrently with PV(i-1). P registers and O rescale wait for PV.
// Independent K/V release frontiers let the producer refill K early.
template<int D,int Stages,bool EarlyRescale=false>
__global__ __launch_bounds__(160,2)
void draftattn_hopper_overlap_bf16(const __grid_constant__ Globals<D> g) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using Tile=typename Globals<D>::tile;
  using LTile=typename Globals<D>::ltile;
  const int b=blockIdx.z;
  const int h=g.order==0 ? blockIdx.x/g.qrows : blockIdx.x%g.heads;
  const int qr=g.order==0 ? blockIdx.x%g.qrows : blockIdx.x/g.heads;
  const int row=(b*g.heads+h)*g.qrows+qr;
  const int count=g.counts[row];
  if(count==0) { empty_output(g,b,h,qr,threadIdx.x,160); return; }
  const int kh=h/(g.heads/g.kvheads);
  extern __shared__ __align__(1024) int shared[];
  tma_swizzle_allocator allocator(shared);
  Tile (&q)[1]=allocator.allocate<Tile,1>();
  Tile (&k)[Stages]=allocator.allocate<Tile,Stages>();
  Tile (&v)[Stages]=allocator.allocate<Tile,Stages>();
  LTile (&l)[1]=allocator.allocate<LTile,1>();
  __shared__ semaphore q_ready,k_ready[Stages],v_ready[Stages],k_free[Stages],v_free[Stages];
  if(threadIdx.x==0) {
    init_semaphore(q_ready,0,1);
    for(int s=0;s<Stages;++s) {
      init_semaphore(k_ready[s],0,1); init_semaphore(v_ready[s],0,1);
      init_semaphore(k_free[s],1,0); init_semaphore(v_free[s],1,0);
    }
  }
  __syncthreads();
  if(threadIdx.x>=128) {
    if(threadIdx.x==128) {
      tma::expect_bytes(q_ready,sizeof(Tile));
      tma::load_async(q[0],g.q,coord<Tile>{b,h,qr,0},q_ready);
      for(int i=0;i<count;++i) {
        const int slot=i%Stages,id=block_id(g,row,i);
        const int free_phase=((i/Stages)-1)&1;
        if(i>=Stages) wait(k_free[slot],free_phase);
        tma::expect_bytes(k_ready[slot],sizeof(Tile));
        tma::load_async(k[slot],g.k,coord<Tile>{b,kh,id,0},k_ready[slot]);
        if(i>=Stages) wait(v_free[slot],free_phase);
        tma::expect_bytes(v_ready[slot],sizeof(Tile));
        tma::load_async(v[slot],g.v,coord<Tile>{b,kh,id,0},v_ready[slot]);
      }
    }
    return;
  }
  rt_fl<16,64> scores;
  rt_bf<16,64> probabilities;
  rt_fl<16,D> output;
  col_vec<rt_fl<16,64>> maximum,norm,rescale,scaled_maximum;
  neg_infty(maximum); zero(norm); zero(output);
  const float scale2=g.scale*1.4426950408889634f;
  bool any_valid=false;
  int previous_valid=0;
  wait(q_ready,0);
  for(int i=0;i<count;++i) {
    const int slot=i%Stages,phase=(i/Stages)&1;
    const int valid=g.valid[b*g.kvblocks+block_id(g,row,i)];
    wait(k_ready[slot],phase);
    if(valid>0) warpgroup::mm_ABt(scores,q[0],k[slot]);
    if(i>0) {
      // O is no longer an async destination here. Move its previous scale
      // under the new QK instead of serializing it after the current Softmax.
      if constexpr (EarlyRescale) {
        if(previous_valid>0) mul_row(output,output,rescale);
      }
      const int prev_slot=(i-1)%Stages,prev_phase=((i-1)/Stages)&1;
      wait(v_ready[prev_slot],prev_phase);
      if(previous_valid>0) warpgroup::mma_AB(output,probabilities,v[prev_slot]);
    }
    // QK was committed first. With two groups, wait only for scores; PV may
    // keep accumulating into O during the following max/exp/sum operations.
    if(valid>0 && i>0 && previous_valid>0) warpgroup::mma_async_wait<1>();
    else if(valid>0) warpgroup::mma_async_wait();
    warpgroup::sync(1);
    if(threadIdx.x==0) arrive(k_free[slot]);
    if(valid>0) {
      copy(rescale,maximum); mul(rescale,rescale,scale2);
      right_fill(scores,scores,valid,base_types::constants<float>::neg_infty());
      row_max(maximum,scores,maximum);
      mul(scores,scores,scale2); mul(scaled_maximum,maximum,scale2);
      sub_row(scores,scores,scaled_maximum); exp2(scores,scores);
      sub(rescale,rescale,scaled_maximum); exp2(rescale,rescale);
      mul(norm,norm,rescale); row_sum(norm,scores,norm);
    }
    // P(i-1) remains live in registers, and O is an async destination, until
    // PV(i-1) completes. Neither can be overwritten/rescaled prematurely.
    if(i>0 && previous_valid>0) warpgroup::mma_async_wait();
    warpgroup::sync(1);
    if(i>0 && threadIdx.x==0) arrive(v_free[(i-1)%Stages]);
    if(valid>0) {
      copy(probabilities,scores);
      if constexpr (!EarlyRescale) mul_row(output,output,rescale);
      any_valid=true;
    }
    previous_valid=valid;
  }
  const int last_slot=(count-1)%Stages,last_phase=((count-1)/Stages)&1;
  wait(v_ready[last_slot],last_phase);
  if(previous_valid>0) {
    if constexpr (EarlyRescale) mul_row(output,output,rescale);
    warpgroup::mma_AB(output,probabilities,v[last_slot]);
    warpgroup::mma_async_wait();
  }
  warpgroup::sync(1);
  if(threadIdx.x==0) arrive(v_free[last_slot]);
  if(!any_valid) {empty_output(g,b,h,qr,threadIdx.x,128);return;}
  div_row(output,output,norm); warpgroup::store(q[0],output);
  mul(scaled_maximum,maximum,g.scale);log(norm,norm);add(norm,norm,scaled_maximum);
  warpgroup::store(l[0],norm);warpgroup::sync(1);
  if(threadIdx.x/32==0) {
    tma::store_async(g.o,q[0],coord<Tile>{b,h,qr,0});
    tma::store_async(g.l,l[0],coord<LTile>{b,h,0,qr});
    tma::store_async_wait();
  }
#else
  asm volatile("trap;");
#endif
}

// Asymmetric inline pipeline: one K slot, two V slots, no dedicated producer.
// K(i+1) starts after QK(i) retires; V(i+1) starts only after PV(i-1)
// releases its alternating slot. This isolates a data-lifetime design change
// from arbitrary Stage/Launch-Bounds sweeps.
template<int D,bool ElideCompletedMmaSync=false>
__global__ __launch_bounds__(128,3)
void draftattn_hopper_inline_overlap_bf16(const __grid_constant__ Globals<D> g) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using Tile=typename Globals<D>::tile;
  using LTile=typename Globals<D>::ltile;
  const int b=blockIdx.z;
  const int h=g.order==0 ? blockIdx.x/g.qrows : blockIdx.x%g.heads;
  const int qr=g.order==0 ? blockIdx.x%g.qrows : blockIdx.x/g.heads;
  const int row=(b*g.heads+h)*g.qrows+qr,count=g.counts[row];
  if(count==0) {empty_output(g,b,h,qr,threadIdx.x,128);return;}
  const int kh=h/(g.heads/g.kvheads);
  extern __shared__ __align__(1024) int shared[];
  tma_swizzle_allocator allocator(shared);
  Tile (&q)[1]=allocator.allocate<Tile,1>();
  Tile (&k)[1]=allocator.allocate<Tile,1>();
  Tile (&v)[2]=allocator.allocate<Tile,2>();
  LTile (&l)[1]=allocator.allocate<LTile,1>();
  __shared__ semaphore q_ready,k_ready,v_ready[2];
  if(threadIdx.x==0) {
    init_semaphore(q_ready,0,1);init_semaphore(k_ready,0,1);
    init_semaphore(v_ready[0],0,1);init_semaphore(v_ready[1],0,1);
  }
  __syncthreads();
  if(threadIdx.x==0) {
    const int id=block_id(g,row,0);
    tma::expect_bytes(q_ready,sizeof(Tile));
    tma::load_async(q[0],g.q,coord<Tile>{b,h,qr,0},q_ready);
    tma::expect_bytes(k_ready,sizeof(Tile));
    tma::load_async(k[0],g.k,coord<Tile>{b,kh,id,0},k_ready);
    tma::expect_bytes(v_ready[0],sizeof(Tile));
    tma::load_async(v[0],g.v,coord<Tile>{b,kh,id,0},v_ready[0]);
  }
  rt_fl<16,64> scores;
  rt_bf<16,64> probabilities;
  rt_fl<16,D> output;
  col_vec<rt_fl<16,64>> maximum,norm,rescale,scaled_maximum;
  neg_infty(maximum);zero(norm);zero(output);
  const float scale2=g.scale*1.4426950408889634f;
  bool any_valid=false;
  int previous_valid=0;
  wait(q_ready,0);
  for(int i=0;i<count;++i) {
    const int id=block_id(g,row,i),valid=g.valid[b*g.kvblocks+id];
    wait(k_ready,i&1);
    if(valid>0) warpgroup::mm_ABt(scores,q[0],k[0]);
    if(i>0) {
      if(previous_valid>0) mul_row(output,output,rescale);
      wait(v_ready[(i-1)&1],((i-1)/2)&1);
      if(previous_valid>0) warpgroup::mma_AB(output,probabilities,v[(i-1)&1]);
    }
    if(valid>0 && i>0 && previous_valid>0) warpgroup::mma_async_wait<1>();
    else if(valid>0) warpgroup::mma_async_wait();
    // A completed collective QK already retires every Shared-K read and
    // implies all participating warps consumed this K-ready phase. With no
    // QK (zero valid Keys), retain the explicit rendezvous before rearming.
    if constexpr (ElideCompletedMmaSync) {
      if(valid<=0) warpgroup::sync(1);
    } else warpgroup::sync(1);
    // All consumers have retired QK(i); K's single slot may now be reused.
    if(threadIdx.x==0 && i+1<count) {
      const int next=block_id(g,row,i+1);
      tma::expect_bytes(k_ready,sizeof(Tile));
      tma::load_async(k[0],g.k,coord<Tile>{b,kh,next,0},k_ready);
    }
    if(valid>0) {
      copy(rescale,maximum);mul(rescale,rescale,scale2);
      right_fill(scores,scores,valid,base_types::constants<float>::neg_infty());
      row_max(maximum,scores,maximum);
      mul(scores,scores,scale2);mul(scaled_maximum,maximum,scale2);
      sub_row(scores,scores,scaled_maximum);exp2(scores,scores);
      sub(rescale,rescale,scaled_maximum);exp2(rescale,rescale);
      mul(norm,norm,rescale);row_sum(norm,scores,norm);
    }
    if(i>0 && previous_valid>0) warpgroup::mma_async_wait();
    // The same completion rule applies to PV(i-1). At i=0, V1 has never
    // been read, so its initial fill needs no consumer rendezvous.
    if constexpr (ElideCompletedMmaSync) {
      if(i>0 && previous_valid<=0) warpgroup::sync(1);
    } else warpgroup::sync(1);
    // The slot of V(i-1) is free, including its zero-valid-length path.
    if(threadIdx.x==0 && i+1<count) {
      const int next=block_id(g,row,i+1),slot=(i+1)&1;
      tma::expect_bytes(v_ready[slot],sizeof(Tile));
      tma::load_async(v[slot],g.v,coord<Tile>{b,kh,next,0},v_ready[slot]);
    }
    if(valid>0) {copy(probabilities,scores);any_valid=true;}
    previous_valid=valid;
  }
  wait(v_ready[(count-1)&1],((count-1)/2)&1);
  if(previous_valid>0) {
    mul_row(output,output,rescale);
    warpgroup::mma_AB(output,probabilities,v[(count-1)&1]);
    warpgroup::mma_async_wait();
  }
  if(!any_valid) {empty_output(g,b,h,qr,threadIdx.x,128);return;}
  div_row(output,output,norm);warpgroup::store(q[0],output);
  mul(scaled_maximum,maximum,g.scale);log(norm,norm);add(norm,norm,scaled_maximum);
  warpgroup::store(l[0],norm);warpgroup::sync(1);
  if(threadIdx.x/32==0) {
    tma::store_async(g.o,q[0],coord<Tile>{b,h,qr,0});
    tma::store_async(g.l,l[0],coord<LTile>{b,h,0,qr});
    tma::store_async_wait();
  }
#else
  asm volatile("trap;");
#endif
}

// Compiler-only operand fences: preserve the lifetime of both async MMA
// destinations and register-source P until the explicit wait retires them.
// Unlike mma_fence(), this emits no hardware WGMMA/proxy fence.
template<class Tile> __device__ inline void compiler_tile_fence(Tile& tile) {
  #pragma unroll
  for(int i=0;i<Tile::height;++i) {
    #pragma unroll
    for(int j=0;j<Tile::width;++j) {
      #pragma unroll
      for(int k=0;k<Tile::packed_per_tile;++k) {
        if constexpr(std::is_same_v<typename Tile::T,float>) {
          asm volatile("" : "+f"(tile.tiles[i][j].data[k].x) :: "memory");
          asm volatile("" : "+f"(tile.tiles[i][j].data[k].y) :: "memory");
        } else asm volatile("" : "+r"(*reinterpret_cast<uint32_t*>(&tile.tiles[i][j].data[k])) :: "memory");
      }
    }
  }
}

// TK row-major16x16 fragments: even packed entries contain the top row,
// odd entries the bottom row; x/y are adjacent columns. Hoist the lane's
// first-column subtraction once, then compare against immediate offsets.
// This follows the mask-limit idea isolated in the pinned cuDNN SM90 audit,
// while preserving TK's actual operand layout and the complete original LUT.
__device__ inline void mask_from_thread_limit(rt_fl<16,64>& scores,int valid) {
  if(valid>=64) return;
  const int limit=valid-2*(int(threadIdx.x)&3);
  #pragma unroll
  for(int j=0;j<rt_fl<16,64>::width;++j) {
    #pragma unroll
    for(int k=0;k<rt_fl<16,64>::packed_per_tile;++k) {
      const float invalid=-CUDART_INF_F;
      const int column=j*16+(k/2)*8;
      auto& x=scores.tiles[0][j].data[k];
      x.x=column<limit ? x.x : invalid;
      x.y=column+1<limit ? x.y : invalid;
    }
  }
}

template<bool LeanMask=false,class Scores,class Vec>
__device__ inline void uniform_online_softmax(Scores& scores,int valid,float scale2,
    Vec& maximum,Vec& norm,Vec& rescale,Vec& scaled_maximum) {
  copy(rescale,maximum);mul(rescale,rescale,scale2);
  if constexpr(LeanMask) mask_from_thread_limit(scores,valid);
  else right_fill(scores,scores,valid,base_types::constants<float>::neg_infty());
  row_max(maximum,scores,maximum);
  mul(scores,scores,scale2);mul(scaled_maximum,maximum,scale2);
  // A zero-valid block before any valid block has max=-inf. Use zero only
  // for the exponent offset; retain the true running maximum and norm=0.
  #pragma unroll
  for(int i=0;i<Vec::outer_dim;++i) {
    #pragma unroll
    for(int j=0;j<Vec::inner_dim;++j) {
      auto& x=scaled_maximum.data[i][j];
      x.x=x.x==-CUDART_INF_F ? 0.f : x.x;
      x.y=x.y==-CUDART_INF_F ? 0.f : x.y;
    }
  }
  sub_row(scores,scores,scaled_maximum);exp2(scores,scores);
  sub(rescale,rescale,scaled_maximum);exp2(rescale,rescale);
  mul(norm,norm,rescale);row_sum(norm,scores,norm);
}

template<class Tile,class Vec>
__device__ inline void rescale_output_if_changed(Tile& output,const Vec& rescale) {
  bool changed=false;
  #pragma unroll
  for(int i=0;i<Vec::outer_dim;++i) {
    #pragma unroll
    for(int j=0;j<Vec::inner_dim;++j) {
      const auto x=rescale.data[i][j];
      changed|=x.x!=1.f || x.y!=1.f;
    }
  }
  // Multiplication by exactly one cannot change finite O. Vote per warp so
  // the branch is uniform over every register-tile row handled by that warp.
  if(__any_sync(0xffffffff,changed)) mul_row(output,output,rescale);
  compiler_tile_fence(output);
}

// Uniform MMA prologue / steady state / drain. Invalid selected blocks still
// issue their physical MMA tiles, with P=0 and no effective Keys. This avoids
// divergent MMA paths that PTXAS C7518 serialized in the first overlap design.
template<bool Enabled> struct CtaInterval {
  int64_t* record;
  __device__ __forceinline__ CtaInterval(int64_t* records,int row,int count) {
    if constexpr(Enabled) if(threadIdx.x==0) {
      record=records+int64_t(row)*4;
      unsigned int sm;unsigned long long now;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now) :: "memory");
      record[0]=now;record[2]=sm;record[3]=count;
    }
  }
  __device__ __forceinline__ ~CtaInterval() {
    if constexpr(Enabled) if(threadIdx.x==0) {
      unsigned long long now;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now) :: "memory");
      record[1]=now;
    }
  }
};

template<int D,bool IndexPrefetch=false,bool ElideCompletedMmaSync=false,bool SkipUnitRescale=false,bool DedicatedProducer=false,bool TraceCtas=false,int Traversal=0,bool StaggerIssues=false,bool LeanMask=false>
__global__ __launch_bounds__(DedicatedProducer ? 160 : 128,DedicatedProducer ? 2 : 3)
void draftattn_hopper_uniform_overlap_bf16(const __grid_constant__ Globals<D> g) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using Tile=typename Globals<D>::tile;
  using LTile=typename Globals<D>::ltile;
  const int b=blockIdx.z;
  const int h=g.order==0 ? blockIdx.x/g.qrows : blockIdx.x%g.heads;
  const int qr=g.order==0 ? blockIdx.x%g.qrows : blockIdx.x/g.heads;
  const int row=(b*g.heads+h)*g.qrows+qr,count=g.counts[row];
  CtaInterval<TraceCtas> interval(g.cta_timing,row,count);
  if(count==0) {empty_output(g,b,h,qr,threadIdx.x,DedicatedProducer ? 160 : 128);return;}
  const int kh=h/(g.heads/g.kvheads);
  extern __shared__ __align__(1024) int shared[];
  tma_swizzle_allocator allocator(shared);
  Tile (&q)[1]=allocator.allocate<Tile,1>();
  Tile (&k)[1]=allocator.allocate<Tile,1>();
  Tile (&v)[2]=allocator.allocate<Tile,2>();
  LTile (&l)[1]=allocator.allocate<LTile,1>();
  __shared__ semaphore q_ready,k_ready,v_ready[2],k_free,v_free[2];
  if(threadIdx.x==0) {
    init_semaphore(q_ready,0,1);init_semaphore(k_ready,0,1);
    init_semaphore(v_ready[0],0,1);init_semaphore(v_ready[1],0,1);
    if constexpr(DedicatedProducer) {
      init_semaphore(k_free,1,0);
      init_semaphore(v_free[0],1,0);init_semaphore(v_free[1],1,0);
    }
  }
  __syncthreads();
  if constexpr(DedicatedProducer) {
    if(threadIdx.x>=128) {
      // An extra complete warp supplies the unchanged sparse list. No partial
      // warpgroup setmaxnreg is legal here. QK completion releases K; PV
      // completion independently releases the corresponding V ring slot.
      int current=0,following=0,unused=0;
      if constexpr(IndexPrefetch) {
        sparse_window_entry<D,Traversal>(g,row,b,threadIdx.x&31,count,current,unused);
        sparse_window_entry<D,Traversal>(g,row,b,32+(threadIdx.x&31),count,following,unused);
      }
      if(threadIdx.x==128) {
        tma::expect_bytes(q_ready,sizeof(Tile));
        tma::load_async(q[0],g.q,coord<Tile>{b,h,qr,0},q_ready);
      }
      for(int i=0;i<count;++i) {
        if constexpr(IndexPrefetch) {
          if(i && (i&31)==0) {
            current=following;
            sparse_window_entry<D,Traversal>(g,row,b,i+32+(threadIdx.x&31),count,following,unused);
          }
        }
        const int id=IndexPrefetch ? __shfl_sync(0xffffffff,current,i&31) : block_id<D,Traversal>(g,row,i);
        if(threadIdx.x==128) {
          if(i) wait(k_free,(i-1)&1);
          tma::expect_bytes(k_ready,sizeof(Tile));
          tma::load_async(k[0],g.k,coord<Tile>{b,kh,id,0},k_ready);
          if(i>=2) wait(v_free[i&1],((i/2)-1)&1);
          tma::expect_bytes(v_ready[i&1],sizeof(Tile));
          tma::load_async(v[i&1],g.v,coord<Tile>{b,kh,id,0},v_ready[i&1]);
        }
      }
      return;
    }
  }
  int window_id=0,following_id=0,window_valid=0,following_valid=0;
  if constexpr(IndexPrefetch) {
    sparse_window_entry<D,Traversal>(g,row,b,threadIdx.x&31,count,window_id,window_valid);
    sparse_window_entry<D,Traversal>(g,row,b,32+(threadIdx.x&31),count,following_id,following_valid);
  }
  const int id0=IndexPrefetch ? __shfl_sync(0xffffffff,window_id,0) : block_id<D,Traversal>(g,row,0);
  const int id1_prefetched=IndexPrefetch ? __shfl_sync(0xffffffff,window_id,1) : 0;
  const int first_valid=IndexPrefetch ? __shfl_sync(0xffffffff,window_valid,0) : g.valid[b*g.kvblocks+id0];
  if(!DedicatedProducer && threadIdx.x==0) {
    tma::expect_bytes(q_ready,sizeof(Tile));
    tma::load_async(q[0],g.q,coord<Tile>{b,h,qr,0},q_ready);
    tma::expect_bytes(k_ready,sizeof(Tile));
    tma::load_async(k[0],g.k,coord<Tile>{b,kh,id0,0},k_ready);
    tma::expect_bytes(v_ready[0],sizeof(Tile));
    tma::load_async(v[0],g.v,coord<Tile>{b,kh,id0,0},v_ready[0]);
  }
  rt_fl<16,64> scores;
  rt_bf<16,64> probabilities;
  rt_fl<16,D> output;
  col_vec<rt_fl<16,64>> maximum,norm,rescale,scaled_maximum;
  neg_infty(maximum);zero(norm);zero(output);
  const float scale2=g.scale*1.4426950408889634f;
  bool any_valid=first_valid>0;
  wait(q_ready,0);wait(k_ready,0);
  warpgroup::mm_ABt(scores,q[0],k[0]);warpgroup::mma_async_wait();
  compiler_tile_fence(scores);
  if constexpr(!ElideCompletedMmaSync) warpgroup::sync(1);
  if(DedicatedProducer && threadIdx.x==0) arrive(k_free);
  if(!DedicatedProducer && threadIdx.x==(StaggerIssues ? 32 : 0) && count>1) {
    const int id1=IndexPrefetch ? id1_prefetched : block_id<D,Traversal>(g,row,1);
    tma::expect_bytes(k_ready,sizeof(Tile));
    tma::load_async(k[0],g.k,coord<Tile>{b,kh,id1,0},k_ready);
    if constexpr(!StaggerIssues) {
      tma::expect_bytes(v_ready[1],sizeof(Tile));
      tma::load_async(v[1],g.v,coord<Tile>{b,kh,id1,0},v_ready[1]);
    }
  }
  uniform_online_softmax<LeanMask>(scores,first_valid,scale2,maximum,norm,rescale,scaled_maximum);
  copy(probabilities,scores);
  for(int i=1;i<count;++i) {
    int valid,lookahead_id=0,current_id=0;
    if constexpr(IndexPrefetch) {
      if((i&31)==0) {
        window_id=following_id;window_valid=following_valid;
        sparse_window_entry<D,Traversal>(g,row,b,i+32+(threadIdx.x&31),count,following_id,following_valid);
      }
      valid=__shfl_sync(0xffffffff,window_valid,i&31);
      if constexpr(StaggerIssues) current_id=__shfl_sync(0xffffffff,window_id,i&31);
      lookahead_id=__shfl_sync(0xffffffff,(i+1)/32>i/32 ? following_id : window_id,(i+1)&31);
    } else {
      current_id=block_id<D,Traversal>(g,row,i);
      valid=g.valid[b*g.kvblocks+current_id];
    }
    if constexpr(StaggerIssues) {
      // The previous loop drained PV(i-2), so slot i%2 is free. Warp0
      // supplies V(i) while warp1 supplies K(i+1) below, after wait1.
      // Keep both producers inside the original consumer warpgroup.
      if(threadIdx.x==0) {
        tma::expect_bytes(v_ready[i&1],sizeof(Tile));
        tma::load_async(v[i&1],g.v,coord<Tile>{b,kh,current_id,0},v_ready[i&1]);
      }
    }
    // The optional branch must finish before issuing QK: branching over an
    // accumulator operation while another MMA is in flight previously caused
    // PTXAS C7518 serialization. Preserve the uniform MMA issue path below.
    if constexpr(SkipUnitRescale) rescale_output_if_changed(output,rescale);
    wait(k_ready,i&1);
    warpgroup::mm_ABt(scores,q[0],k[0]);
    if constexpr(!SkipUnitRescale) mul_row(output,output,rescale);
    wait(v_ready[(i-1)&1],((i-1)/2)&1);
    warpgroup::mma_AB(output,probabilities,v[(i-1)&1]);
    warpgroup::mma_async_wait<1>();compiler_tile_fence(scores);
    if constexpr(!ElideCompletedMmaSync) warpgroup::sync(1);
    if(DedicatedProducer && threadIdx.x==0) arrive(k_free);
    if(!DedicatedProducer && threadIdx.x==(StaggerIssues ? 32 : 0) && i+1<count) {
      const int next=IndexPrefetch ? lookahead_id : block_id<D,Traversal>(g,row,i+1);
      tma::expect_bytes(k_ready,sizeof(Tile));
      tma::load_async(k[0],g.k,coord<Tile>{b,kh,next,0},k_ready);
    }
    uniform_online_softmax<LeanMask>(scores,valid,scale2,maximum,norm,rescale,scaled_maximum);
    warpgroup::mma_async_wait();
    compiler_tile_fence(output);compiler_tile_fence(probabilities);
    if constexpr(!ElideCompletedMmaSync) warpgroup::sync(1);
    if(DedicatedProducer && threadIdx.x==0) arrive(v_free[(i-1)&1]);
    if(!DedicatedProducer && !StaggerIssues && threadIdx.x==0 && i+1<count) {
      const int next=IndexPrefetch ? lookahead_id : block_id<D,Traversal>(g,row,i+1),slot=(i+1)&1;
      tma::expect_bytes(v_ready[slot],sizeof(Tile));
      tma::load_async(v[slot],g.v,coord<Tile>{b,kh,next,0},v_ready[slot]);
    }
    copy(probabilities,scores);any_valid|=valid>0;
  }
  if constexpr(SkipUnitRescale) rescale_output_if_changed(output,rescale);
  else mul_row(output,output,rescale);
  wait(v_ready[(count-1)&1],((count-1)/2)&1);
  warpgroup::mma_AB(output,probabilities,v[(count-1)&1]);
  warpgroup::mma_async_wait();compiler_tile_fence(output);
  if(!any_valid) {empty_output(g,b,h,qr,threadIdx.x,128);return;}
  div_row(output,output,norm);warpgroup::store(q[0],output);
  mul(scaled_maximum,maximum,g.scale);log(norm,norm);add(norm,norm,scaled_maximum);
  warpgroup::store(l[0],norm);warpgroup::sync(1);
  if(threadIdx.x/32==0) {
    tma::store_async(g.o,q[0],coord<Tile>{b,h,qr,0});
    tma::store_async(g.l,l[0],coord<LTile>{b,h,0,qr});
    tma::store_async_wait();
  }
#else
  asm volatile("trap;");
#endif
}

template<int D,bool IndexPrefetch>
auto select_uniform_overlap(int variant,bool trace_ctas=false) {
  if(trace_ctas) return &draftattn_hopper_uniform_overlap_bf16<D,IndexPrefetch,false,false,false,true>;
  if(variant==11) return &draftattn_hopper_uniform_overlap_bf16<D,IndexPrefetch,false,false,false,false,0,false,true>;
  if(variant==10) return &draftattn_hopper_uniform_overlap_bf16<D,IndexPrefetch,false,false,false,false,0,true>;
  if(variant==9) return &draftattn_hopper_uniform_overlap_bf16<D,IndexPrefetch,false,false,false,false,2>;
  if(variant==8) return &draftattn_hopper_uniform_overlap_bf16<D,IndexPrefetch,false,false,false,false,1>;
  if(variant==7) return &draftattn_hopper_uniform_overlap_bf16<D,IndexPrefetch,false,false,true>;
  if(variant==6) return &draftattn_hopper_uniform_overlap_bf16<D,IndexPrefetch,false,true>;
  if(variant==5) return &draftattn_hopper_uniform_overlap_bf16<D,IndexPrefetch,true>;
  return &draftattn_hopper_uniform_overlap_bf16<D,IndexPrefetch>;
}

template<int D, int Stages> constexpr int shared_bytes() {
  using G = Globals<D>;
  // The extern base is 1024-aligned, and every preceding Tile is a multiple
  // of 1024 bytes. The allocator adds no leading/inter-Tile padding. LTile
  // is last, so no trailing alignment reserve is needed either.
  static_assert(sizeof(typename G::tile) % 1024 == 0);
  return sizeof(typename G::tile)*(1+2*Stages)+sizeof(typename G::ltile);
}

template<int D, int Stages, int ProducerWarps, int InlineCtas=3, bool IndexPrefetch=false>
void launch(torch::Tensor q, torch::Tensor k, torch::Tensor v,
            torch::Tensor ids, torch::Tensor counts, torch::Tensor valid,
            torch::Tensor out, torch::Tensor lse, float scale, int prefix, int order, bool overlap,int overlap_variant,int64_t* cta_timing=nullptr) {
  using G=Globals<D>;
  using DG=typename G::data_gl;
  using LG=typename G::lse_gl;
  unsigned b=q.size(0),h=q.size(1),kh=k.size(1),qs=q.size(2),ks=k.size(2);
  auto ptr=[](torch::Tensor t) { return reinterpret_cast<bf16*>(t.data_ptr<c10::BFloat16>()); };
  G g{DG{ptr(q),b,h,qs,D},DG{ptr(k),b,kh,ks,D},DG{ptr(v),b,kh,ks,D},DG{ptr(out),b,h,qs,D},
      LG{lse.data_ptr<float>(),b,h,1,qs},ptr(out),lse.data_ptr<float>(),
      ids.data_ptr<int32_t>(),counts.data_ptr<int32_t>(),valid.data_ptr<int32_t>(),
      int(qs/64),int(ks/64),int(h),int(kh),int(ids.size(3)),prefix,order,scale,cta_timing};
  const bool inline_overlap=overlap && overlap_variant>=2;
  const int bytes=inline_overlap ? shared_bytes<D,1>()+sizeof(typename Globals<D>::tile) : shared_bytes<D,Stages>();
  auto kernel=overlap ? (inline_overlap ? (overlap_variant>=4 ? select_uniform_overlap<D,IndexPrefetch>(overlap_variant,cta_timing!=nullptr) : (overlap_variant==3 ? draftattn_hopper_inline_overlap_bf16<D,true> : draftattn_hopper_inline_overlap_bf16<D>)) :
      (overlap_variant==1 ? draftattn_hopper_overlap_bf16<D,Stages,true> : draftattn_hopper_overlap_bf16<D,Stages>)) :
      draftattn_hopper_ws_bf16<D,Stages,ProducerWarps,InlineCtas,IndexPrefetch>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes));
  kernel<<<dim3((qs/64)*h,1,b),inline_overlap ? (overlap_variant==7 ? 160 : 128) : (overlap ? 160 : (ProducerWarps == 0 ? 128 : (ProducerWarps == 1 ? 160 : 256))),bytes,at::cuda::getCurrentCUDAStream(q.get_device())>>>(g);
}

std::tuple<torch::Tensor,torch::Tensor> forward(
    torch::Tensor q,torch::Tensor k,torch::Tensor v,torch::Tensor ids,
    torch::Tensor counts,torch::Tensor valid,double scale,int64_t prefix,int64_t stages,int64_t order,int64_t producer_warps,bool overlap,int64_t inline_cta_target,bool index_prefetch,int64_t overlap_variant,std::optional<torch::Tensor> cta_timing) {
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
  TORCH_CHECK(producer_warps==0 || producer_warps==1 || producer_warps==4,"producer_warps must be 0, 1 or 4");
  TORCH_CHECK(overlap_variant>=0 && overlap_variant<=11 && (overlap || overlap_variant==0),"invalid overlap variant");
  TORCH_CHECK(!overlap || (overlap_variant>=2 ? producer_warps==(overlap_variant==7 ? 1 : 0) && stages==2 : producer_warps==1 && stages>=2),"overlap variant requires its compiled producer/buffer configuration");
  TORCH_CHECK(inline_cta_target==3 || (inline_cta_target==4 && producer_warps==0 && !overlap),"CTA target4 requires inline producer0 without overlap");
  TORCH_CHECK(!index_prefetch || ((producer_warps==0 || (overlap && overlap_variant==7 && producer_warps==1)) && (!overlap || overlap_variant>=4) && inline_cta_target==3),"index prefetch requires inline target3 or uniform overlap");
  int64_t* trace_ptr=nullptr;
  if(cta_timing.has_value()) {
    const auto& trace=cta_timing.value();
    TORCH_CHECK(overlap && overlap_variant==4 && producer_warps==0,"CTA interval diagnostics require uniform variant4");
    TORCH_CHECK(trace.is_cuda() && trace.device()==q.device() && trace.is_contiguous() && trace.scalar_type()==at::kLong &&
        trace.sizes()==torch::IntArrayRef({counts.numel(),4}),"CTA intervals require contiguous same-device int64 [rows,4]");
    trace_ptr=trace.data_ptr<int64_t>();
  }
  auto out=torch::empty_like(q);
  auto lse=torch::empty({q.size(0),q.size(1),q.size(2)},q.options().dtype(at::kFloat));
#define DISPATCH(D,S) do { if(index_prefetch) launch<D,S,0,3,true>(q,k,v,ids,counts,valid,out,lse,float(scale),int(prefix),int(order),overlap,overlap_variant,trace_ptr); \
                     else if(producer_warps==0 && inline_cta_target==4) launch<D,S,0,4>(q,k,v,ids,counts,valid,out,lse,float(scale),int(prefix),int(order),overlap,overlap_variant,trace_ptr); \
                     else if(producer_warps==0) launch<D,S,0>(q,k,v,ids,counts,valid,out,lse,float(scale),int(prefix),int(order),overlap,overlap_variant,trace_ptr); \
                     else if(producer_warps==1) launch<D,S,1>(q,k,v,ids,counts,valid,out,lse,float(scale),int(prefix),int(order),overlap,overlap_variant,trace_ptr); \
                     else launch<D,S,4>(q,k,v,ids,counts,valid,out,lse,float(scale),int(prefix),int(order),overlap,overlap_variant,trace_ptr); } while(0)
  if (q.size(3)==64) {
    if(stages==1) DISPATCH(64,1); else if(stages==2) DISPATCH(64,2); else DISPATCH(64,3);
  } else {
    if(stages==1) DISPATCH(128,1); else if(stages==2) DISPATCH(128,2); else DISPATCH(128,3);
  }
#undef DISPATCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out,lse};
}

template<int D,int S,int ProducerWarps,int InlineCtas=3,bool IndexPrefetch=false> std::vector<int64_t> resource_info(bool overlap,int overlap_variant) {
  const bool inline_overlap=overlap && overlap_variant>=2;
  auto kernel=overlap ? (inline_overlap ? (overlap_variant>=4 ? select_uniform_overlap<D,IndexPrefetch>(overlap_variant) : (overlap_variant==3 ? draftattn_hopper_inline_overlap_bf16<D,true> : draftattn_hopper_inline_overlap_bf16<D>)) :
      (overlap_variant==1 ? draftattn_hopper_overlap_bf16<D,S,true> : draftattn_hopper_overlap_bf16<D,S>)) :
      draftattn_hopper_ws_bf16<D,S,ProducerWarps,InlineCtas,IndexPrefetch>;
  const int dynamic_bytes=inline_overlap ? shared_bytes<D,1>()+sizeof(typename Globals<D>::tile) : shared_bytes<D,S>();
  const int threads=inline_overlap ? (overlap_variant==7 ? 160 : 128) : (overlap ? 160 : (ProducerWarps == 0 ? 128 : (ProducerWarps == 1 ? 160 : 256)));
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,dynamic_bytes));
  cudaFuncAttributes attributes;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes,kernel));
  int resident=0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,kernel,threads,dynamic_bytes));
  return {attributes.numRegs,int64_t(attributes.sharedSizeBytes),dynamic_bytes,
          int64_t(attributes.localSizeBytes),threads,resident};
}

std::vector<int64_t> resources(torch::Tensor q,int64_t stages,int64_t producer_warps,bool overlap,int64_t inline_cta_target,bool index_prefetch,int64_t overlap_variant) {
  TORCH_CHECK(q.is_cuda(),"CUDA query required");
  c10::cuda::CUDAGuard guard(q.device());
  auto props=at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(props->major==9 && props->minor==0,"SM90 only");
  TORCH_CHECK(q.dim()==4 && (q.size(3)==64 || q.size(3)==128),"D64/D128 required");
  TORCH_CHECK(stages>=1 && stages<=3 && (producer_warps==0 || producer_warps==1 || producer_warps==4),"uncompiled resources requested");
  TORCH_CHECK(overlap_variant>=0 && overlap_variant<=11 && (overlap || overlap_variant==0),"invalid overlap variant");
  TORCH_CHECK(!overlap || (overlap_variant>=2 ? producer_warps==(overlap_variant==7 ? 1 : 0) && stages==2 : producer_warps==1 && stages>=2),"invalid overlap producer/stages");
  TORCH_CHECK(inline_cta_target==3 || (inline_cta_target==4 && producer_warps==0 && !overlap),"invalid CTA target");
  TORCH_CHECK(!index_prefetch || ((producer_warps==0 || (overlap && overlap_variant==7 && producer_warps==1)) && (!overlap || overlap_variant>=4) && inline_cta_target==3),"index prefetch requires inline target3 or uniform overlap");
#define RES(D,S) if(index_prefetch) return resource_info<D,S,0,3,true>(overlap,overlap_variant); else if(producer_warps==0 && inline_cta_target==4) return resource_info<D,S,0,4>(overlap,overlap_variant); else if(producer_warps==0) return resource_info<D,S,0>(overlap,overlap_variant); else if(producer_warps==1) return resource_info<D,S,1>(overlap,overlap_variant); else return resource_info<D,S,4>(overlap,overlap_variant)
  if(q.size(3)==64) {
    if(stages==1) { RES(64,1); } if(stages==2) { RES(64,2); } RES(64,3);
  } else {
    if(stages==1) { RES(128,1); } if(stages==2) { RES(128,2); } RES(128,3);
  }
#undef RES
}
} // namespace draftattn_hopper

TORCH_LIBRARY(draftattn_hopper_native,lib) {
  lib.def("forward(Tensor q, Tensor k, Tensor v, Tensor ids, Tensor counts, Tensor valid, "
          "float scale, int prefix=0, int stages=2, int order=0, int producer_warps=4, bool overlap=False, int inline_cta_target=3, bool index_prefetch=False, int overlap_variant=0, Tensor(a!)? cta_timing=None) -> (Tensor, Tensor)");
  lib.def("resources(Tensor q, int stages=2, int producer_warps=4, bool overlap=False, int inline_cta_target=3, bool index_prefetch=False, int overlap_variant=0) -> int[]");
}
TORCH_LIBRARY_IMPL(draftattn_hopper_native,CUDA,lib) {
  lib.impl("forward",TORCH_FN(draftattn_hopper::forward));
  lib.impl("resources",TORCH_FN(draftattn_hopper::resources));
}
