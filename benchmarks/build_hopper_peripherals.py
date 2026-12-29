"""Build a private BF16 storage specialization of the original fused peripherals."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import torch
from torch.utils.cpp_extension import load

ROOT=Path(__file__).resolve().parents[1]


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--build-directory",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    if os.environ.get("TORCH_CUDA_ARCH_LIST")!="9.0a":raise RuntimeError("explicit 9.0a target required")
    args.build_directory.mkdir(parents=True,exist_ok=False)
    # Include-relative dependencies are copied with the source; no mutation of
    # the historical extension, environment or runtime is needed.
    snapshot=args.build_directory.resolve()/"source"
    shutil.copytree(ROOT/"csrc",snapshot/"csrc")
    names=("sm90/hopper_peripheral_bindings.cpp","sm89/raster_preprocess.cu","sm89/output_assembly.cu","sm90/hopper_vector_prepare.cu")
    sources=[snapshot/"csrc/attention/cuda"/x for x in names]
    hashes={str(p.relative_to(snapshot)):digest(p) for p in (snapshot/"csrc").rglob("*") if p.is_file()}
    source_hash=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    library=load(name="draftattn_hopper_peripherals_"+source_hash[:12],sources=[str(p) for p in sources],
                 extra_include_paths=[str(snapshot/"csrc/attention"),str(snapshot/"csrc/attention/cuda"),str(snapshot/"csrc/attention/cuda/sm89")],
                 extra_cflags=["-O3","-std=c++17"],
                 extra_cuda_cflags=["-O3","-std=c++17","--use_fast_math","-lineinfo","-Xptxas=-v",
                                   "-U__CUDA_NO_HALF_OPERATORS__","-U__CUDA_NO_HALF_CONVERSIONS__","-U__CUDA_NO_BFLOAT16_CONVERSIONS__"],
                 build_directory=str(args.build_directory.resolve()),is_python_module=False,verbose=True)
    record={"library":library,"library_sha256":digest(library),"architecture":"sm_90a",
            "snapshot":str(snapshot),"source_hashes":hashes,"torch":torch.__version__,"torch_cuda":torch.version.cuda,
            "commit":subprocess.check_output(["git","-C",str(ROOT),"rev-parse","HEAD"],text=True).strip(),
            "scope":"original fused traversal, original FP16 router pools, BF16 packed operands and fused BF16 output assembly; no attention mainloop"}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps({k:v for k,v in record.items() if k!="source_hashes"},indent=2))


if __name__=="__main__":main()
