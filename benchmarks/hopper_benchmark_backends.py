"""Required dynamic ABI conversion and explicit fixed-source FA4 SM90 loading."""
from __future__ import annotations

import importlib.machinery
from functools import lru_cache
import sys
import types
from pathlib import Path

import torch
import triton
import triton.language as tl


@triton.jit
def _materialize_explicit(ids,counts,out,capacity:tl.constexpr,prefix:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0)
    total=tl.load(counts+row)
    for start in range(0,total,BLOCK):
        pos=start+tl.arange(0,BLOCK)
        physical=tl.load(ids+row*capacity+pos-prefix,mask=(pos>=prefix)&(pos<total),other=0)
        tl.store(out+row*capacity+pos,tl.where(pos<prefix,pos,physical),mask=pos<total)


def materialize_explicit(ids,counts,prefix,workspace):
    _materialize_explicit[(counts.numel(),)](ids,counts,workspace,ids.size(-1),prefix,256)
    return workspace


@lru_cache(maxsize=1)
def fa4_interface(source_root):
    root=Path(source_root).resolve(strict=True)
    if "flash_attn" in sys.modules:
        raise RuntimeError("FA4 experiment requires a fresh process without a preloaded FA2 package")
    # Load the reviewed pure CuTe package without executing the unrelated FA2
    # root __init__, whose installed binary has a different Torch ABI here.
    package=types.ModuleType("flash_attn")
    package.__path__=[str(root/"flash_attn")]
    package.__package__="flash_attn"
    package.__spec__=importlib.machinery.ModuleSpec("flash_attn",loader=None,is_package=True)
    sys.modules["flash_attn"]=package
    from flash_attn.cute.interface import _flash_attn_fwd
    from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
    import cutlass.cute as cute

    @cute.jit
    def ragged_mask(batch,head,qidx,kidx,seqlen_info,aux_tensors):
        # SM90 mask_mod receives one-element SSA vectors, not scalar Coord
        # leaves. Extract only for the global-memory gather; return SSA bool.
        assert cute.size(batch.shape)==1 and cute.size(kidx.shape)==1
        return (kidx%64) < aux_tensors[0][batch[0],kidx[0]//64]

    return _flash_attn_fwd,BlockSparseTensorsTorch,ragged_mask


def fa4_calls(root,q,k,v,ids,counts,valid,scale,prefix):
    fwd,metadata_type,mask=fa4_interface(root)
    workspace=torch.empty_like(ids)
    # SM90's load-list JIT traces both branches even when the full list is
    # absent. A real zero-count list avoids a None-index trace without adding
    # any effective KV blocks. Its indices can alias masked storage because no
    # full-list slot is ever consumed. This static zero tensor is reusable.
    full_counts=torch.zeros_like(counts)
    metadata=metadata_type(counts,workspace,full_counts,workspace,block_size=(64,64))
    def execute(overlap):
        materialize_explicit(ids,counts,prefix,workspace)
        out=torch.empty_like(q)
        result=fwd(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),softmax_scale=scale,
                   tile_mn=(64,64),mma_pv_is_rs=True,intra_wg_overlap=overlap,num_splits=1,
                   _arch=90,mask_mod=mask,block_sparse_tensors=metadata,return_lse=True,
                   out=out.transpose(1,2),aux_tensors=[valid])
        return result[0].transpose(1,2),result[1]
    return {"C2_fa4_sm90_overlap":lambda:execute(True),"C2_fa4_sm90_serial":lambda:execute(False)}
