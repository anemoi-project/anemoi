"""Explicit pinned CuTe SM90 Dense Prefix experiment; never an auto fallback."""
from functools import lru_cache
import hashlib
import importlib.machinery
import os
from pathlib import Path
import subprocess
import sys
import types

import torch
from ..hopper_runtime import artifact_path, verify_fa4_config

FA4_COMMIT="928cdea0aaa96ea99a366109cc64d4207a69b84d"


@lru_cache(maxsize=1)
def load_prefix_fa4(source_root):
    root=Path(source_root).resolve(strict=True)
    commit=subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()
    if commit!=FA4_COMMIT:raise RuntimeError("unreviewed FA4 Hopper source")
    verify_fa4_config(root)
    existing=sys.modules.get("flash_attn.cute.interface")
    if existing is not None:
        if not Path(existing.__file__).resolve().is_relative_to(root):
            raise RuntimeError("FA4 package already loaded from a different source")
        return existing._flash_attn_fwd
    if "flash_attn" in sys.modules:
        raise RuntimeError("FA4 Prefix requires a fresh process without a preloaded FA2 package")
    package=types.ModuleType("flash_attn")
    package.__path__=[str(root/"flash_attn")]
    package.__package__="flash_attn"
    package.__spec__=importlib.machinery.ModuleSpec("flash_attn",loader=None,is_package=True)
    sys.modules["flash_attn"]=package
    # Avoid the unrelated top-level FA2 binary import. The pinned CuTe source
    # and the isolated constexpr-V guard are recorded by the experiment receipt.
    from flash_attn.cute.interface import _flash_attn_fwd
    return _flash_attn_fwd


def prefix_fa4_provenance():
    root=Path(artifact_path("fa4"))
    names=("interface.py","config.py","flash_fwd_sm90.py","softmax.py","mask.py")
    diff=subprocess.check_output(["git","-C",str(root),"diff","HEAD","--"])
    return dict(root=str(root),commit=FA4_COMMIT,local_diff_sha256=hashlib.sha256(diff).hexdigest(),
        sources={n:hashlib.sha256((root/"flash_attn/cute"/n).read_bytes()).hexdigest() for n in names})


def fa4_hopper_dense_prefix(query,key,value):
    if not query.is_cuda or torch.cuda.get_device_capability(query.device)!=(9,0):
        raise RuntimeError("FA4 Hopper Prefix requires SM90; no fallback")
    if any(t.dtype!=torch.bfloat16 or t.device!=query.device for t in (query,key,value)):
        raise ValueError("explicit BF16 same-device Prefix operands required")
    if query.ndim!=4 or key.ndim!=4 or value.shape!=key.shape or query.shape[2:]!=key.shape[2:] or query.size(0)!=key.size(0):
        raise ValueError("MHA BSHD Prefix operands required")
    fwd=load_prefix_fa4(artifact_path("fa4"))
    # All original Keys, original scale, no sparse mask or dtype conversion.
    output=fwd(query,key,value,softmax_scale=query.size(-1)**-.5,
               _arch=90,num_splits=1,return_lse=False)[0]
    return output.transpose(1,2)
