"""Audit compiler serialization diagnostics and static WGMMA issue groups."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--sass",type=Path,required=True)
    parser.add_argument("--build-log",type=Path)
    parser.add_argument("--function-substring",default="overlap_bf16")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    functions={};current=None
    with args.sass.open() as stream:
        for line in stream:
            function=re.search(r"Function : (\S+)",line)
            if function:
                current=functions.setdefault(function[1],[]) if args.function_substring in function[1] else None
            instruction=re.match(r"\s*/\*([0-9a-f]+)\*/\s+(?:@!?\w+\s+)?((?:HGMMA|WARPGROUP)\S*)\s*(.*?)\s*;",line)
            if instruction and current is not None:
                current.append(dict(address=instruction[1],opcode=instruction[2],operands=instruction[3]))
    if not functions:raise RuntimeError("selected forward absent from disassembly")
    summaries={}
    for name,events in functions.items():
        runs=[];run=0
        for event in events:
            if event["opcode"].startswith("HGMMA"):run+=1
            elif run:runs.append(run);run=0
        if run:runs.append(run)
        waits=[e for e in events if "DEPBAR" in e["opcode"]]
        summaries[name]={"hgmma_runs_between_fences_or_waits":runs,
            "has_wait_group_1":any(re.search(r",\s*0x1\b",e["operands"]) for e in waits),
            "events":events}
    diagnostics=[]
    if args.build_log:
        for line in args.build_log.read_text().splitlines():
            if re.search(r"C75\d+",line) and args.function_substring in line:diagnostics.append(line.strip())
    record={"sass":str(args.sass.resolve()),"sass_sha256":hashlib.sha256(args.sass.read_bytes()).hexdigest(),
            "build_log":str(args.build_log.resolve()) if args.build_log else None,
            "compiler_serialization_diagnostics":diagnostics,"functions":summaries,
            "scope":"static control-flow/codegen audit; instruction counts are not dynamic execution counts or stall metrics"}
    with args.output.open("x") as stream:json.dump(record,stream,indent=2);stream.write("\n")
    print(json.dumps({"functions":len(functions),"serialization_diagnostics":len(diagnostics)}))


if __name__=="__main__":main()
