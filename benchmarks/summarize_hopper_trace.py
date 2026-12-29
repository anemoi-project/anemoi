"""Extract actual launch resources from an Nsight Systems SQLite export."""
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
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    connection=sqlite3.connect(args.sqlite.resolve().as_uri()+"?mode=ro",uri=True)
    columns=("kernel_name","kernel_span_ms","registers_per_thread","static_shared_bytes","dynamic_shared_bytes",
             "local_bytes_per_thread","block_x","grid_x","grid_y","grid_z")
    query="""select s.value,(k.end-k.start)/1e6,k.registersPerThread,k.staticSharedMemory,
        k.dynamicSharedMemory,k.localMemoryPerThread,k.blockX,k.gridX,k.gridY,k.gridZ
        from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.demangledName
        where s.value like '%draftattn_hopper%' or s.value like '%BlockSparseAttnForwardSm90Blk64%'
        or s.value like '%FlashAttentionForwardSm90%'
        order by k.start"""
    rows=[dict(zip(columns,row)) for row in connection.execute(query)]
    if not rows:raise RuntimeError("no expected owned/reference forward in bounded capture")
    record={"sqlite":str(args.sqlite.resolve()),"kernels":rows,
            "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "scope":"one bounded Nsight Systems capture; actual launches and resource metadata, not hardware performance counters",
            "unmeasured":["Tensor Core utilization","L2 hit rate","HBM bytes","warp stalls","per-CTA execution times"]}
    with args.output.open("x") as stream:json.dump(record,stream,indent=2);stream.write("\n")
    print(json.dumps({"kernels":len(rows),"resources_recorded":True}))


if __name__=="__main__":main()
