"""Full BF16 executor mathematical and unchanged-router gate on small spatial inputs."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from sparse_benchmark_utils import inventory
from validate_integrated_sparse import mathematical_reference


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    from anemoi.layers.attention.mpa import executor
    from anemoi.layers.attention.mpa.layout import materialize_ragged_2d_layout
    before=inventory()
    assert torch.cuda.get_device_capability()==(9,0)
    torch.manual_seed(43)
    torch.backends.cuda.matmul.allow_tf32=False
    original_router=executor._route_sm89_probability
    cases=[]
    for prefix in (0,1,64,65,129,1415):
        inputs=[torch.randn(1,prefix+1008,2,128,device="cuda",dtype=torch.bfloat16)*.1 for _ in range(3)]
        for b in range((prefix+63)//64):inputs[2][:,b*64:min(prefix,(b+1)*64)]+=b*3
        layout=materialize_ragged_2d_layout("cuda:0",frames=1,height=24,width=42,logical_block=64)
        for weight in (0.,.2):
            captured={}
            def capture(*a,**kw):
                route=original_router(*a,**kw)
                captured["route"]=(route.block_ids.clone(),route.fp16_counts.clone())
                return route
            reference_route=None
            for backend,pw,stage,mainloop,ctas,prefix_backend in (
                    ("legacy",0,1,"owned",3,"flash"),("hopper_native",0,1,"owned",3,"flash"),
                    ("hopper_native",1,2,"owned",3,"flash"),("hopper_native",0,1,"cudnn",3,"flash"),
                    ("hopper_native",0,1,"owned",4,"flash"),("hopper_native",0,1,"owned",3,"cudnn")):
                with patch.dict(os.environ,{"ANEMOI_SPARSE_BACKEND":backend,"ANEMOI_FP16_PREPARATION":"native",
                                            "ANEMOI_HOPPER_PRODUCER_WARPS":str(pw),"ANEMOI_HOPPER_STAGES":str(stage),
                                            "ANEMOI_HOPPER_MAINLOOP":mainloop,"ANEMOI_HOPPER_OVERLAP":"0",
                                            "ANEMOI_HOPPER_INLINE_CTA_TARGET":str(ctas),
                                            "ANEMOI_PREFIX_SDPA_BACKEND":prefix_backend}), \
                     patch.object(executor,"_route_sm89_probability",side_effect=capture):
                    out=executor.execute_ragged_attention(*inputs,prefix_tokens=prefix,video_shape=(1,24,42),layer=0,
                        query_block_size=64,sparsity_ratio=.95,nvfp4_ratio=0.,int8_ratio=0.,fp16_ratio=1.,
                        prefix_kv_precision="fp16",prefix_query_precision="fp16",maxpool_weight=weight)
                if reference_route is None:
                    reference_route=captured["route"]
                    expected=mathematical_reference(*inputs,prefix,layout,reference_route)
                same_route=all(torch.equal(a,b) for a,b in zip(reference_route,captured["route"]))
                difference=out.float()-expected
                result={"prefix":prefix,"maxpool_weight":weight,"backend":backend,"mainloop":mainloop,"producer_warps":pw,"stages":stage,
                        "inline_cta_target":ctas,"prefix_backend":prefix_backend,
                        "route_ids_counts_bitwise_equal":same_route,"output_dtype":str(out.dtype),
                        "fp32_output_pass":torch.allclose(out.float(),expected,atol=.08,rtol=.02),
                        "relative_l2":(difference.norm()/expected.norm().clamp_min(1e-12)).item(),"max_abs":difference.abs().max().item()}
                print(json.dumps(result),flush=True);cases.append(result)
                if not same_route or not result["fp32_output_pass"]:raise AssertionError(result)
    record={"scope":"full spatial BF16-input attention; legacy comparator remains internally FP16",
            "cases":cases,"occupancy_before":before,"occupancy_after":inventory(),
            "native_manifest":json.loads(Path(os.environ["ANEMOI_HOPPER_NATIVE_MANIFEST"]).read_text()),
            "peripheral_manifest":json.loads(Path(os.environ["ANEMOI_HOPPER_PERIPHERAL_MANIFEST"]).read_text())}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":
    with torch.inference_mode():main()
