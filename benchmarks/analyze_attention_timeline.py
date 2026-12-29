"""Bounded offline phase/stream analysis of a captured Nsight Systems SQLite.

Associate GPU launches through CUDA correlation IDs with CPU NVTX ranges, not
by assuming that GPU execution occurs inside the CPU range. No GPU required.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3
import statistics


def merge(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start, end])
    return result


def duration(intervals):
    return sum(b-a for a,b in merge(intervals)) / 1e6


def intersection(a, b):
    a, b = merge(a), merge(b)
    i = j = 0
    total = 0
    while i < len(a) and j < len(b):
        total += max(0, min(a[i][1], b[j][1])-max(a[i][0], b[j][0]))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return total / 1e6


def analyze(path,candidate_prefixes=()):
    conn = sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    strings = dict(conn.execute("SELECT id,value FROM StringIds"))
    ranges = [dict(row) for row in conn.execute("SELECT * FROM NVTX_EVENTS WHERE end IS NOT NULL")]
    for row in ranges:
        row["label"] = row["text"] or strings.get(row["textId"], "")
    prefixes=("C1_", "cuDNN_", "B0_", "B1_",*candidate_prefixes)
    candidates = [r for r in ranges if r["label"].startswith(prefixes)]
    phases = [r for r in ranges if r["label"].startswith("attention.phase.")]
    def correlated(table):
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
            return []
        return [dict(row) for row in conn.execute(f"""SELECT k.*,r.start AS host_start,r.globalTid AS host_tid
            FROM {table} k JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
            ON k.correlationId=r.correlationId AND k.start>=r.start""")]
    rows = correlated("CUPTI_ACTIVITY_KIND_KERNEL")
    memory_rows = []
    for table, kind in (("CUPTI_ACTIVITY_KIND_MEMSET", "memset"), ("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy")):
        memory_rows.extend({**row, "kind": kind} for row in correlated(table))
    samples = defaultdict(list)
    assigned = set()
    for candidate in candidates:
        host_start,host_end,tid = candidate["start"],candidate["end"],candidate["globalTid"]
        kernels = [r for r in rows if r["host_tid"] == tid and host_start <= r["host_start"] < host_end]
        if not kernels:
            continue
        memory = [r for r in memory_rows if r["host_tid"]==tid and host_start<=r["host_start"]<host_end]
        applicable = [r for r in phases if r["globalTid"]==tid and host_start<=r["start"] and r["end"]<=host_end]
        first = min(r["start"] for r in kernels + memory)
        last = max(r["end"] for r in kernels + memory)
        groups = defaultdict(list)
        launches = []
        for k in kernels:
            key = (k["deviceId"],k["contextId"],k["correlationId"],k["start"])
            if key in assigned:
                raise AssertionError("a GPU launch belongs to multiple candidate ranges")
            assigned.add(key)
            owners = [r for r in applicable if r["start"]<=k["host_start"]<r["end"]]
            phase = max(owners,key=lambda r:r["start"])["label"].removeprefix("attention.phase.") if owners else "unscoped"
            groups[phase].append(k)
            launches.append(dict(phase=phase,name=strings[k["demangledName"]],stream=k["streamId"],
                start_ms=(k["start"]-first)/1e6,end_ms=(k["end"]-first)/1e6,
                registers=k["registersPerThread"],shared_bytes=k["staticSharedMemory"]+k["dynamicSharedMemory"],
                local_bytes=k["localMemoryPerThread"]))
        memory_groups = defaultdict(list)
        memory_operations = []
        for r in memory:
            owners = [p for p in applicable if p["start"]<=r["host_start"]<p["end"]]
            phase = max(owners,key=lambda p:p["start"])["label"].removeprefix("attention.phase.") if owners else "unscoped"
            memory_groups[phase].append(r)
            memory_operations.append(dict(phase=phase,kind=r["kind"],bytes=r["bytes"],stream=r["streamId"],
                start_ms=(r["start"]-first)/1e6,end_ms=(r["end"]-first)/1e6))
        intervals={name:[(r["start"],r["end"]) for r in ks] for name,ks in groups.items()}
        phase_stats={name:dict(kernel_count=len(ks),kernel_sum_ms=sum(r["end"]-r["start"] for r in ks)/1e6,
            kernel_union_ms=duration(intervals[name]),streams=sorted({r["streamId"] for r in ks}),
            start_ms=(min(r["start"] for r in ks)-first)/1e6,end_ms=(max(r["end"] for r in ks)-first)/1e6)
            for name,ks in groups.items()}
        for name in groups.keys() | memory_groups.keys():
            phase_memory = memory_groups[name]
            all_intervals = intervals.get(name,[]) + [(r["start"],r["end"]) for r in phase_memory]
            stats = phase_stats.setdefault(name,dict(kernel_count=0,kernel_sum_ms=0.,kernel_union_ms=0.,streams=[]))
            stats.update(activity_union_ms=duration(all_intervals),
                memory_operation_count=len(phase_memory),memory_operation_bytes=sum(r["bytes"] for r in phase_memory),
                memory_operation_sum_ms=sum(r["end"]-r["start"] for r in phase_memory)/1e6,
                start_ms=(min(a for a,b in all_intervals)-first)/1e6,
                end_ms=(max(b for a,b in all_intervals)-first)/1e6)
        prefix=intervals.get("dense_prefix",[])
        samples[candidate["label"]].append(dict(
            gpu_kernel_envelope_ms=(max(r["end"] for r in kernels)-min(r["start"] for r in kernels))/1e6,
            gpu_activity_envelope_ms=(last-first)/1e6,
            gpu_activity_union_ms=duration([(r["start"],r["end"]) for r in kernels+memory]),
            compute_union_ms=duration([(r["start"],r["end"]) for r in kernels]),phases=phase_stats,
            prefix_kernel_overlap_ms={name:intersection(prefix,iv) for name,iv in intervals.items() if name!="dense_prefix"},
            launches=launches,memory_operations=memory_operations))
    if not samples:
        raise RuntimeError("no correlated candidate launches; use instrumented --phase-repeats capture")
    summary={}
    for name,ss in samples.items():
        phase_names=sorted({p for s in ss for p in s["phases"]})
        summary[name]=dict(samples=len(ss),gpu_kernel_envelope_median_ms=statistics.median(s["gpu_kernel_envelope_ms"] for s in ss),
            phases={p:{metric:statistics.median(s["phases"][p][metric] for s in ss if p in s["phases"])
                for metric in ("kernel_count","kernel_sum_ms","kernel_union_ms","activity_union_ms",
                               "memory_operation_count","memory_operation_bytes","memory_operation_sum_ms","start_ms","end_ms")} for p in phase_names},
            prefix_kernel_overlap_median_ms={p:statistics.median(s["prefix_kernel_overlap_ms"].get(p,0) for s in ss)
                for p in phase_names if p!="dense_prefix"})
    return dict(summary=summary,representative_gpu_timelines={name:ss[len(ss)//2] for name,ss in samples.items()},
        correlated_candidate_launches=len(assigned))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--sqlite",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--candidate-prefix",action="append",default=[],help="additional exact NVTX candidate prefix, e.g. frozen/ or attention/")
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    result=analyze(args.sqlite,tuple(args.candidate_prefix))
    result.update(scope="actual correlated GPU kernel intervals; cross-stream phase sums overlap; not hardware utilization or uninstrumented E2E",
        sqlite=str(args.sqlite.resolve()),sqlite_sha256=hashlib.sha256(args.sqlite.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with args.output.open("x") as stream:json.dump(result,stream,indent=2);stream.write("\n")
    print(json.dumps(result["summary"],indent=2))


if __name__=="__main__":main()
