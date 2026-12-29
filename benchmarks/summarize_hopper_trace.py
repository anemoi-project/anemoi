"""Extract actual launch resources from an Nsight Systems SQLite export.

CUDA blocks may be (32, 4, 1); blockX alone is not the thread count.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--sqlite",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--name-contains",action="append",help="kernel name substring; repeat for multiple backends")
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    connection=sqlite3.connect(args.sqlite.resolve().as_uri()+"?mode=ro",uri=True)
    columns=("kernel_name","kernel_span_ms","registers_per_thread","static_shared_bytes","dynamic_shared_bytes",
             "local_bytes_per_thread","block_x","block_y","block_z","grid_x","grid_y","grid_z")
    query="""select s.value,(k.end-k.start)/1e6,k.registersPerThread,k.staticSharedMemory,
        k.dynamicSharedMemory,k.localMemoryPerThread,k.blockX,k.blockY,k.blockZ,k.gridX,k.gridY,k.gridZ
        from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName
        where """
    patterns=args.name_contains or ["draftattn_hopper","BlockSparseAttnForwardSm90Blk64","FlashAttentionForwardSm90"]
    query+=" or ".join("instr(s.value, ?) > 0" for _ in patterns)+" order by k.start"
    rows=[dict(zip(columns,row)) for row in connection.execute(query,patterns)]
    for row in rows:
        row["threads_per_cta"]=row["block_x"]*row["block_y"]*row["block_z"]
        row["ctas"]=row["grid_x"]*row["grid_y"]*row["grid_z"]
        row["total_shared_bytes"]=row["static_shared_bytes"]+row["dynamic_shared_bytes"]
    if not rows:raise RuntimeError("no expected owned/reference forward in bounded capture")
    record={"sqlite":str(args.sqlite.resolve()),"kernels":rows,
            "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "scope":"one bounded Nsight Systems capture; actual launches and resource metadata, not hardware performance counters",
            "unmeasured":["Tensor Core utilization","L2 hit rate","HBM bytes","warp stalls","per-CTA execution times"]}
    with args.output.open("x") as stream:json.dump(record,stream,indent=2);stream.write("\n")
    print(json.dumps({"kernels":len(rows),"resources_recorded":True}))


if __name__=="__main__":main()
