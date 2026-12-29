"""Bounded mathematical, dynamic-graph and stream gate for pinned FA4 SM90."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import traceback

import torch

from hopper_benchmark_backends import fa4_calls
from validate_hopper_native import bf16_fixture, oracle, errors
from sparse_benchmark_utils import inventory, file_hash


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--fa4-root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--block-mask",action="store_true")
    parser.add_argument("--register-budget",action="store_true")
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    if args.register_budget and not args.block_mask:parser.error("register diagnostic requires --block-mask")
    fa4_options=dict(block_mask=args.block_mask,sm90_registers=(224,24) if args.register_budget else None)
    root=args.fa4_root.resolve(strict=True)
    revision=subprocess.check_output(["git","-C",str(root),"rev-parse","HEAD"],text=True).strip()
    if revision!="928cdea0aaa96ea99a366109cc64d4207a69b84d":raise RuntimeError("unreviewed FA4 source")
    record={"scope":"FA4 SM90 BF16 mathematical gate, not full Attention or generation",
            "source":str(root),"commit":revision,"source_sm90_sha256":file_hash(root/"flash_attn/cute/flash_fwd_sm90.py"),
            "block_mask":args.block_mask,"source_mask_sha256":file_hash(root/"flash_attn/cute/mask.py"),
            "sm90_registers":fa4_options["sm90_registers"],"source_interface_sha256":file_hash(root/"flash_attn/cute/interface.py"),
            "source_diff":subprocess.check_output(["git","-C",str(root),"diff","HEAD","--","flash_attn/cute/flash_fwd_sm90.py"],text=True),
            "occupancy_before":inventory(),"cases":[],"graph_stream":{},"pass":False}
    try:
        torch.manual_seed(43)
        torch.backends.cuda.matmul.allow_tf32=False
        assert torch.cuda.get_device_capability()==(9,0)
        prefixes=(65,) if args.smoke else (0,1,64,65,129,1415)
        for d in ((128,) if args.smoke else (64,128)):
            for prefix in prefixes:
                values=bf16_fixture(prefix,d,.071,batch=1 if args.smoke else 2,video_blocks=3)
                expected,expected_lse=oracle(values)
                calls=fa4_calls(root,*values,**fa4_options)
                for name,call in calls.items():
                    result={"dimension":d,"prefix":prefix,"candidate":name,**errors(*call(),expected,expected_lse)}
                    record["cases"].append(result)
                    print(json.dumps(result),flush=True)
                    if not result["output_pass"] or not result["lse_pass"]:raise AssertionError(result)
        if not args.smoke:
            for d in (64,128):
                values=list(bf16_fixture(65,d,.3,batch=2,video_blocks=4))
                # Nonempty lists containing zero-valid blocks, distinct batch
                # valid lengths, and fully masked rows are independent of a
                # genuinely empty sparse list.
                values[5][0].zero_();values[5][1,::2]=1;values[5][1,1::2]=0
                expected,expected_lse=oracle(values)
                for name,call in fa4_calls(root,*values,**fa4_options).items():
                    result={"dimension":d,"edge":"zero_valid_blocks","candidate":name,
                            **errors(*call(),expected,expected_lse)}
                    record["cases"].append(result)
                    if not result["output_pass"] or not result["lse_pass"]:raise AssertionError(result)
            tag="blockmask_" if args.block_mask else ""
            if args.register_budget:tag+="reg224_"
            for name in (f"C2_fa4_sm90_{tag}overlap",f"C2_fa4_sm90_{tag}serial"):
                values=bf16_fixture(65,128,.071,video_blocks=4)
                call=fa4_calls(root,*values,**fa4_options)[name]
                other=bf16_fixture(129,128,.071,batch=2)
                others=fa4_calls(root,*other,**fa4_options)
                for _ in range(3):call()
                torch.cuda.synchronize()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):out,lse=call()
                graph.replay()
                torch.cuda.synchronize()
                initial=out.clone()
                ids,counts,prefix=values[3],values[4],values[-1]
                ids[...,:4].copy_((torch.arange(4,device="cuda",dtype=torch.int32)+1)%4+prefix)
                counts.fill_(prefix+4)
                graph.replay()
                torch.cuda.synchronize()
                result=errors(out,lse,*oracle(values))
                result["dynamic_output_changed"]=not torch.equal(initial,out)
                eager=call()
                result["graph_eager_bitwise"]=all(torch.equal(a,b) for a,b in zip((out,lse),eager))
                streams=[torch.cuda.Stream(),torch.cuda.Stream()]
                outputs=[]
                for stream,op in zip(streams,(call,others[name])):
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):outputs.append(op())
                for stream in streams:torch.cuda.current_stream().wait_stream(stream)
                result["two_stream_bitwise"]=all(torch.equal(a,b) for actual,op in zip(outputs,(call,others[name])) for a,b in zip(actual,op()))
                record["graph_stream"][name]=result
                if not all(result[k] for k in ("output_pass","lse_pass","dynamic_output_changed","graph_eager_bitwise","two_stream_bitwise")):raise AssertionError(result)
        record["pass"]=True
    except Exception as exc:
        record["error"]=str(exc)
        record["traceback"]=traceback.format_exc()
        print(record["traceback"],flush=True)
    finally:
        record["occupancy_after"]=inventory()
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(record,indent=2)+"\n")
    if not record["pass"]:raise SystemExit(1)


if __name__=="__main__":
    with torch.inference_mode():main()
