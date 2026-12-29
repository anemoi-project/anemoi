"""Record static instruction evidence from an exact immutable GPU artifact."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess


def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(8*1024**2),b""):h.update(chunk)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--cuobjdump",type=Path,required=True)
    parser.add_argument("--sass",type=Path,required=True,help="new raw disassembly file")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--function-substring",default="draftattn_hopper_",help="select owned forwards or an exported reference cubin")
    parser.add_argument("--required-instruction",action="append",help="required opcode family; defaults to Hopper MMA/TMA")
    args=parser.parse_args()
    if args.output.exists() or args.sass.exists():raise FileExistsError("refusing to replace instruction evidence")
    manifest=json.loads(args.manifest.read_text())
    library=Path(manifest["library"]).resolve(strict=True)
    if manifest["architecture"] not in ("sm_90a","sm_90","sm_120a","sm_120") or digest(library)!=manifest["library_sha256"]:
        raise RuntimeError("unverified GPU library")
    required=args.required_instruction
    if not required:
        if manifest["architecture"].startswith("sm_120"):
            raise ValueError("SM120 audit must declare its actual expected opcode families")
        required=["HGMMA","UTMALDG","UTMASTG"]
    with args.sass.open("x") as stream:
        subprocess.run([str(args.cuobjdump),"--dump-sass",str(library)],stdout=stream,check=True)
    functions={};variants={};architectures=set();current=None;current_variants=None
    with args.sass.open() as stream:
        for line in stream:
            arch=re.search(r"(?:arch =|code for|\.target)\s+(sm_\d+a?)\b",line)
            if arch:architectures.add(arch[1])
            function=re.search(r"Function : (\S+)",line)
            if function:
                current=functions.setdefault(function[1],Counter())
                current_variants=variants.setdefault(function[1],Counter())
            instruction=re.match(r"\s*/\*[0-9a-f]+\*/\s+(?:@!?\w+\s+)?([A-Z][A-Z0-9_.]*)\b",line)
            if instruction and current is not None:
                current[instruction[1].split(".")[0]]+=1
                current_variants[instruction[1]]+=1
    forwards={name:counts for name,counts in functions.items() if args.function_substring in name}
    if architectures!={manifest["architecture"]} or not forwards:raise RuntimeError("unexpected code targets/functions")
    for name,counts in forwards.items():
        if not all(counts[k] for k in required):
            raise RuntimeError(f"missing declared instruction family: {name}")
    record={"manifest":str(args.manifest.resolve()),"manifest_sha256":digest(args.manifest),
            "library":str(library),"library_sha256":digest(library),"architectures":sorted(architectures),
            "cuobjdump":str(args.cuobjdump.resolve()),"cuobjdump_sha256":digest(args.cuobjdump),
            "raw_sass":str(args.sass.resolve()),"raw_sass_sha256":digest(args.sass),
            "functions":forwards,"script_sha256":digest(__file__),
            "required_instruction_families":required,
            "opcode_variants":{name:variants[name] for name in forwards},
            "scope":"static instruction counts, not executed instruction counts, utilization, overlap or stall measurements"}
    with args.output.open("x") as stream:json.dump(record,stream,indent=2);stream.write("\n")
    print(json.dumps({"architectures":record["architectures"],"verified_forward_variants":len(forwards)}))


if __name__=="__main__":main()
