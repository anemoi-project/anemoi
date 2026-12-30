"""Resume a prepared two-run H3 validation without editing either runtime.

The controller waits for an already launched Sparse run, launches its prepared
Dense reference on an idle GPU, then decodes both and evaluates delivered media.
Every child writes independent artifacts; failed phases are never retried here.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


def read(path):return json.loads(Path(path).read_text())


def save_new(path, value):
    with Path(path).open("x") as stream:json.dump(value,stream,indent=2,allow_nan=False);stream.write("\n")


def wait_exit(run):
    while not (run/"native_exit.json").exists():time.sleep(30)
    if read(run/"native_exit.json")["returncode"]!=0:raise RuntimeError(f"H3 run failed: {run}")
    result=read(run/"result.json")
    if result["status"]!="complete" or result["scheduler_updates"]!=49:
        raise RuntimeError(f"not a full49-update result: {run}")


def wait_idle(device):
    while True:
        line=subprocess.check_output(["nvidia-smi",f"--id={device}","--query-gpu=utilization.gpu,memory.used",
                                      "--format=csv,noheader,nounits"],text=True).strip()
        utilization,used=[int(x.strip()) for x in line.split(",")]
        if utilization==0 and used<512:return
        time.sleep(30)


def decode(run,label):
    import torch
    pointers=read(run/"runtime_paths.json");config=read(run/"run_config.json")
    sys.path[:0]=[pointers["anemoi_pythonpath"],pointers["diffusers_pythonpath"]]
    os.environ["H3_MODEL_ROOT"]=config["checkpoint"]
    # Denoising keeps its frozen runtime. Export fixes belong to this checked
    # out controller, without editing or silently replacing the model snapshot.
    decoder_source=Path(__file__).resolve().parents[1]/"anemoi/models/minimax_h3/runtime.py"
    spec=importlib.util.spec_from_file_location("anemoi_release_decoder",decoder_source)
    decoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(decoder)
    output=run/"release_media";output.mkdir(exist_ok=False)
    latent=run/"denoised_state.pt"
    artifact=torch.load(latent,map_location="cpu",weights_only=True)
    results={"candidates":{label:{}}}
    start=time.perf_counter()
    decoder.decode_and_export({label:artifact},results,output,label)
    save_new(output/"decode_process.json",dict(wall_s_including_vae_loading=time.perf_counter()-start,
                                              decoder_source=str(decoder_source),
                                              decoder_source_sha256=hashlib.sha256(decoder_source.read_bytes()).hexdigest(),
                                              latent_sha256=hashlib.sha256(latent.read_bytes()).hexdigest()))


def ssim(x,y):
    import torch
    import torch.nn.functional as F
    axis=torch.arange(11,device=x.device,dtype=x.dtype)-5
    g=(-axis.square()/(2*1.5**2)).exp();g/=g.sum()
    weight=(g[:,None]*g[None,:]).expand(3,1,11,11).contiguous()
    # Standard local SSIM, data range1, valid11x11 Gaussian windows, RGB mean.
    mx,my=[F.conv2d(t,weight,groups=3) for t in (x,y)]
    xx=F.conv2d(x*x,weight,groups=3)-mx*mx
    yy=F.conv2d(y*y,weight,groups=3)-my*my
    xy=F.conv2d(x*y,weight,groups=3)-mx*my
    return (((2*mx*my+.01**2)*(2*xy+.03**2))/((mx*mx+my*my+.01**2)*(xx+yy+.03**2))).mean()


def quality(sparse,dense,output):
    import av
    import lpips
    import numpy as np
    import torch
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    cached=Path(os.environ.get("TORCH_HOME",str(Path.home()/".cache/torch")))/"hub/checkpoints/alexnet-owt-7be5be79.pth"
    expected="7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"
    if not cached.is_file() or hashlib.sha256(cached.read_bytes()).hexdigest()!=expected:
        raise RuntimeError("verified AlexNet weights must be staged before GPU quality; no implicit download")
    model=lpips.LPIPS(net="alex",verbose=False).cuda().eval()
    def video(run):
        d=read(run/"release_media/benchmark.json")
        return Path(next(iter(d["candidates"].values()))["decode"]["output"])
    files=[video(run) for run in (sparse,dense)]
    containers=[av.open(str(p)) for p in files]
    iterators=[c.decode(video=0) for c in containers]
    values=[]
    with torch.inference_mode():
        for a,b in zip(*iterators,strict=True):
            x,y=[torch.from_numpy(f.to_ndarray(format="rgb24").copy()).cuda().permute(2,0,1)[None].float()/255 for f in (a,b)]
            if x.shape!=y.shape:raise AssertionError("delivered frame shapes differ")
            values.append(((x-y).square().mean().item(),ssim(x,y).item(),model(x,y,normalize=True).mean().item()))
    for c in containers:c.close()
    config=read(sparse/"run_config.json")
    if len(values)!=config["num_frames"]-4:raise AssertionError("wrong delivered frame count")
    mse=sum(x[0] for x in values)/len(values)
    audio=[];rates=[]
    for path in files:
        with av.open(str(path)) as c:
            frames=list(c.decode(audio=0));rates.append(frames[0].sample_rate)
            if any(f.format.name!="fltp" for f in frames):raise RuntimeError("expected decoded AAC float planar samples")
            audio.append(torch.from_numpy(np.concatenate([f.to_ndarray() for f in frames],axis=1)).cuda())
    if rates[0]!=rates[1] or audio[0].size(0)!=audio[1].size(0):raise AssertionError("audio rate/channel mismatch")
    n=min(x.size(1) for x in audio);a,b=[x[:,:n].float() for x in audio]
    error=(a-b).square().sum().item();power=b.square().sum().item()
    save_new(output,dict(scope="all delivered encoded RGB frames; GPU FP32 metrics; AAC numeric comparison, no perceptual audio claim",
        frames=len(values),width=x.size(3),height=x.size(2),psnr_db=-10*math.log10(mse) if mse else None,
        exact_video_pixels=mse==0,ssim=sum(x[1] for x in values)/len(values),lpips_alex=sum(x[2] for x in values)/len(values),
        ssim_definition="RGB, range1, valid11 Gaussian sigma1.5; mean over all frames",
        lpips_definition="AlexNet pretrained0.1, original resolution, normalize=True; all frames",
        audio=dict(sample_rate=rates[0],channels=a.size(0),compared_samples=n,
                   delivered_samples=[t.size(1) for t in audio],alignment="start-aligned common samples; no searched shift",
                   relative_l2=math.sqrt(error/max(power,1e-30)),snr_db=10*math.log10(power/error) if error and power else None),
        gpu=torch.cuda.get_device_name(),torch=torch.__version__,alexnet_sha256=expected))


def summarize(sparse,dense,output):
    configs=[read(p/"run_config.json") for p in (sparse,dense)]
    differences=[key for key in configs[0].keys()|configs[1].keys() if configs[0].get(key)!=configs[1].get(key)]
    if set(differences)-{"run","variant"}:raise AssertionError(differences)
    profiles=[read(p/"profile.json") for p in (sparse,dense)]
    evidence=[read(p/"runtime_evidence_rank0.json") for p in (sparse,dense)]
    if evidence[0]["initial_hash"]!=evidence[1]["initial_hash"]:raise AssertionError("initial AV noise differs")
    result=read(sparse/"result.json");status=read(sparse/"native_run_status.json")
    dense_status=read(dense/"native_run_status.json")
    if status.get("actual_sparse_mainloop")!="cudnn" or not status.get("native_sparse_calls"):
        raise AssertionError("actual model did not call cuDNN")
    counts=Counter(r["decision"] for r in result["records"])
    accepted=sum(n for name,n in counts.items() if name.lower().startswith("accept"))
    rejected=sum(n for name,n in counts.items() if name.lower().startswith("reject"))
    forwards=[]
    with (sparse/"execution.jsonl").open() as stream:
        for line in stream:
            event=json.loads(line)
            if event.get("kind")=="forward_complete":forwards.append(event)
    if [r["diffusion_step"] for r in forwards]!=list(range(1,50)):
        raise AssertionError("missing/duplicated effective scheduler updates")
    if [r["phase"] for r in forwards]!=["warmup"]*8+["middle"]*39+["tail"]*2:
        raise AssertionError("warmup/tail update policy changed")
    if any(r["diffusion_step"]>=48 for r in result["records"]):raise AssertionError("verification entered Dense tail")
    sparse_ranks=profiles[0]["ranks"]
    sparse_ranks=list(sparse_ranks.values()) if isinstance(sparse_ranks,dict) else sparse_ranks
    save_new(output,dict(scope="complete49-update unchanged H3; denoise includes verification/replay/communication/sync; H200 only",
        sparse_run=str(sparse),dense_run=str(dense),config_differences=differences,initial_av_noise_equal=True,
        sparse_denoise_wall_s=profiles[0]["denoise_wall_s"],dense_denoise_wall_s=profiles[1]["denoise_wall_s"],
        denoise_speedup=profiles[1]["denoise_wall_s"]/profiles[0]["denoise_wall_s"],decisions=dict(counts),
        dense_backend=dense_status.get("dense_backend"),
        fastest_full_model_fa4_dense_reference_verified=False,
        measurement_note="shared-server exploration with native H3 Dense reference; not H100 acceptance or proof against optimized full-model FA4 Dense",
        accept_rate=accepted/(accepted+rejected) if accepted+rejected else None,native_cudnn_calls=status["native_sparse_calls"],
        peak_allocated_GiB=status["peak_allocated_bytes"]/2**30,internal_frames=configs[0]["num_frames"],
        dense_peak_allocated_GiB=profiles[1]["peak_allocated_GiB"],
        dense_denoiser_scheduler_cuda_s=sum(s["denoiser_and_scheduler_cuda_ms"] for s in profiles[1]["steps"])/1000,
        sparse_attention_cuda_s_by_rank=[r["attention_cuda_s"] for r in sparse_ranks],
        sparse_communication_cuda_s_by_rank=[r.get("communication_cuda_s") for r in sparse_ranks],
        rejected_layer_blocks=rejected,replay_count=sum(bool(r.get("replay_layers")) for r in result["records"]),
        dense_tail_updates=[48,49],effective_update_policy_checked=True,
        delivered_frames=configs[0]["num_frames"]-4,H100_acceptance="pending",quality=read(output.parent/"quality.json")))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--sparse",type=Path,required=True);parser.add_argument("--dense",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True);parser.add_argument("--device",type=int,default=0)
    parser.add_argument("--phase",choices=("queue","decode_sparse","decode_dense","quality","summary"),default="queue")
    args=parser.parse_args();sparse=args.sparse.resolve();dense=args.dense.resolve();output=args.output.resolve()
    if args.phase.startswith("decode"):
        decode(sparse if args.phase=="decode_sparse" else dense,"cuDNN" if args.phase=="decode_sparse" else "Dense");return
    if args.phase=="quality":quality(sparse,dense,output);return
    if args.phase=="summary":summarize(sparse,dense,output);return
    wait_exit(sparse);wait_idle(args.device)
    launcher=Path(__file__).with_name("launch_prepared_h3.py")
    if not (dense/"native_launch_claim.json").exists():
        subprocess.run([sys.executable,str(launcher),"--experiment",str(dense)],check=True)
    wait_exit(dense)
    for phase in ("decode_sparse","decode_dense","quality","summary"):
        wait_idle(args.device)
        target=output.parent/"quality.json" if phase=="quality" else output
        command=[sys.executable,str(Path(__file__).resolve()),"--sparse",str(sparse),"--dense",str(dense),
                 "--device",str(args.device),"--phase",phase,"--output",str(target)]
        environment=os.environ.copy();environment["CUDA_VISIBLE_DEVICES"]=str(args.device)
        with (output.parent/(phase+".log")).open("x") as log:
            subprocess.run(command,env=environment,stdout=log,stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":main()
