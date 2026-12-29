"""Write an immutable SM90 runtime config from existing verified dependencies."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--peripheral-manifest",type=Path,required=True)
    parser.add_argument("--router-manifest",type=Path,required=True)
    parser.add_argument("--fa4-root",type=Path,required=True)
    parser.add_argument("--fa4-pythonpath",type=Path,action="append",default=[],help="isolated pinned quack/dlpack dependencies")
    args = parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    artifacts = {}
    for name,path in (("peripheral",args.peripheral_manifest),("router",args.router_manifest)):
        path = path.resolve(strict=True)
        receipt = json.loads(path.read_text())
        if receipt["architecture"] != "sm_90a" or digest(receipt["library"]) != receipt["library_sha256"]:
            raise RuntimeError(f"unverified {name} build")
        artifacts[name] = dict(manifest=str(path), manifest_sha256=digest(path),
                               library=receipt["library"],library_sha256=receipt["library_sha256"])
    import torch
    for artifact in artifacts.values():torch.ops.load_library(artifact["library"])
    if len(torch.ops.draftattn_hopper_router.route.default._schema.arguments)!=8:
        raise RuntimeError("old Router ABI; rebuild the warp-pack Router with this checkout")
    if not hasattr(torch.ops.draftattn_hopper_peripherals,"prepare_vector"):
        raise RuntimeError("old peripheral ABI; rebuild vector preparation with this checkout")
    fa4 = args.fa4_root.resolve(strict=True)
    commit = subprocess.check_output(["git","-C",str(fa4),"rev-parse","HEAD"],text=True).strip()
    if commit != "928cdea0aaa96ea99a366109cc64d4207a69b84d":
        raise RuntimeError("unreviewed FA4 commit")
    versions = {name:importlib.metadata.version(name) for name in
                ("torch","nvidia-cudnn-frontend","nvidia-cutlass-dsl","apache-tvm-ffi")}
    if versions["nvidia-cudnn-frontend"] != "1.35.1" or versions["nvidia-cutlass-dsl"] != "4.9.1":
        raise RuntimeError("use the validated cuDNN frontend1.35.1 / CuTeDSL4.9.1 environment")
    record = dict(schema_version=1,architecture="sm_90a",profile="hopper_cudnn",
                  peripheral_manifest=artifacts["peripheral"]["manifest"],router_manifest=artifacts["router"]["manifest"],
                  artifacts=artifacts,fa4_root=str(fa4),fa4_commit=commit,versions=versions,
                  fa4_pythonpath=[str(p.resolve(strict=True)) for p in args.fa4_pythonpath],
                  fa4_sources={str(p.relative_to(fa4)):digest(p) for p in sorted((fa4/"flash_attn/cute").rglob("*.py"))})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x") as stream:json.dump(record,stream,indent=2);stream.write("\n")
    print(json.dumps(dict(config=str(args.output.resolve()),sha256=digest(args.output),versions=versions),indent=2))


if __name__ == "__main__":main()
