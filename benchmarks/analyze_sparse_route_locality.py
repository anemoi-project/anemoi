"""Bounded CPU analysis of frozen routes; never transfers captured Q/K/V."""
from __future__ import annotations

import argparse
import heapq
import json
from pathlib import Path

import numpy as np
import torch


def summary(values):
    x=np.asarray(values,dtype=np.float64)
    return dict(min=float(x.min()),mean=float(x.mean()),max=float(x.max()),
                std=float(x.std()),p50=float(np.quantile(x,.5)),
                p90=float(np.quantile(x,.9)),p99=float(np.quantile(x,.99)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--snapshot",type=Path,required=True)
    parser.add_argument("--identity-receipt",type=Path,required=True,help="prior benchmark receipt that hashed this immutable capture")
    parser.add_argument("--prefix-tokens",type=int,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=396,help="analytical concurrent CTA slots, not a measured hardware value")
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    if args.workers<1:parser.error("workers must be positive")
    identity=json.loads(args.identity_receipt.read_text())
    if Path(identity["snapshot"]).resolve()!=args.snapshot.resolve():raise ValueError("receipt is for another capture")
    payload=torch.load(args.snapshot,map_location="cpu",weights_only=True,mmap=True)
    counts=payload["counts"].numpy()
    indices=payload["indices"].numpy()
    valid=payload["valid_key_counts"].numpy()
    if counts.shape[0]!=1:raise ValueError("this locality study requires one captured batch")
    prefix=(args.prefix_tokens+63)//64
    counts=counts[0];indices=indices[0]
    heads,rows=counts.shape
    kvblocks=valid.shape[-1];video_blocks=kvblocks-prefix
    popcount=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1).sum(1)
    intersection={gap:[] for gap in (1,2,4,8,16)}
    grouping={g:[] for g in (2,4,8)}
    per_head=[];selected_keys=[];contiguous_runs=[]
    for h in range(heads):
        c=counts[h]
        if np.any(c<prefix):raise ValueError("Prefix contract violated")
        mask=np.zeros((rows,video_blocks),dtype=np.bool_)
        for row in range(rows):
            ids=indices[h,row,:int(c[row])]
            if not np.array_equal(ids[:prefix],np.arange(prefix)):raise ValueError("explicit Prefix IDs required")
            video=ids[prefix:]-prefix
            if np.any(video<0) or np.any(video>=video_blocks):raise ValueError("invalid active ID")
            if np.unique(video).size!=video.size:raise ValueError("duplicate selected Video block")
            mask[row,video]=True
            selected_keys.append(valid[0,ids].sum())
            sorted_ids=np.sort(video)
            contiguous_runs.append(0 if not len(video) else 1+np.count_nonzero(np.diff(sorted_ids)!=1))
        packed=np.packbits(mask,axis=1,bitorder="little")
        video_counts=c-prefix
        for gap,values in intersection.items():
            if rows<=gap:continue
            overlap=popcount[np.bitwise_and(packed[:-gap],packed[gap:])].sum(1)
            union=video_counts[:-gap]+video_counts[gap:]-overlap
            values.extend((overlap/np.maximum(union,1)).tolist())
        for g,values in grouping.items():
            # Last group may be incomplete. Prefix is counted once per group's
            # ideal union, but once per row in its actual list request count.
            for start in range(0,rows,g):
                union=int(popcount[np.bitwise_or.reduce(packed[start:start+g],axis=0)].sum())+prefix
                requested=int(c[start:start+g].sum())
                values.append((requested,union))
        per_head.append({"head":h,"counts":summary(c),"video_counts":summary(video_counts)})
    def schedule(order):
        queue=[0]*args.workers
        heapq.heapify(queue)
        for work in order:heapq.heapreplace(queue,queue[0]+int(work))
        ideal=float(counts.sum())/args.workers
        return {"makespan_in_selected_blocks":max(queue),"ideal":ideal,
                "excess_over_ideal_fraction":max(queue)/ideal-1}
    record={"scope":"route statistics and analytical reuse/scheduling bounds, not L2/HBM counters or measured CTA durations",
            "snapshot":str(args.snapshot.resolve()),"snapshot_sha256_from_prior_receipt":identity["snapshot_sha256"],
            "identity_receipt":str(args.identity_receipt.resolve()),"snapshot_size":args.snapshot.stat().st_size,
            "counts":summary(counts),"counts_coefficient_of_variation":float(counts.std()/counts.mean()),
            "selected_valid_keys_per_row":summary(selected_keys),"video_contiguous_runs_per_row":summary(contiguous_runs),
            "adjacent_video_jaccard":{str(g):summary(v) for g,v in intersection.items() if v},
            "group_ideal_reuse":{str(g):{"requested_blocks":sum(x for x,y in v),"unique_blocks":sum(y for x,y in v),
                "requested_over_unique":sum(x for x,y in v)/max(sum(y for x,y in v),1)} for g,v in grouping.items()},
            "per_head":per_head,"analytical_worker_slots":args.workers,
            "list_scheduling_proxy":{"head_major":schedule(counts.reshape(-1)),
                "query_major":schedule(counts.T.reshape(-1)),"longest_first":schedule(np.sort(counts,axis=None)[::-1])},
            "unmeasured":["L2 hit rate","HBM bytes","CTA elapsed-time distribution","tail SM idle time"],
            "interpretation":"ideal group reuse assumes sharing all union loads; it neither changes masks nor establishes actual cache misses or a realizable kernel speedup"}
    with args.output.open("x") as stream:json.dump(record,stream,indent=2);stream.write("\n")
    print(json.dumps({k:record[k] for k in ("counts","counts_coefficient_of_variation","group_ideal_reuse","list_scheduling_proxy")},indent=2))


if __name__=="__main__":main()
