from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def save(path, record):
    path.write_text(json.dumps(record, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-pointer", type=Path, required=True)
    parser.add_argument("--template", default="pool11x6_from_ours_lr025")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-source", type=Path, required=True)
    parser.add_argument("--diffusers-runtime", type=Path)
    parser.add_argument("--backend", choices=("legacy", "cudnn", "hopper_native", "hopper_cudnn"), required=True)
    parser.add_argument("--hopper-config",type=Path)
    parser.add_argument("--hopper-native-manifest",type=Path)
    parser.add_argument("--hopper-peripheral-manifest",type=Path)
    parser.add_argument("--hopper-stages",type=int,default=1)
    parser.add_argument("--hopper-producer-warps",type=int,default=0)
    parser.add_argument("--hopper-overlap",action="store_true")
    parser.add_argument("--hopper-mainloop",choices=("owned","cudnn"),default="owned")
    parser.add_argument("--hopper-preparation",choices=("original","vector_fused"),default="original")
    parser.add_argument("--hopper-prefix-schedule",choices=("original","after_prepare"),default="original")
    parser.add_argument("--fa4-prefix-root",type=Path)
    parser.add_argument("--hopper-inline-cta-target",type=int,choices=(3,4),default=3)
    parser.add_argument("--hopper-index-prefetch",action="store_true")
    parser.add_argument("--hopper-overlap-variant",type=int,choices=tuple(range(11)),default=0)
    parser.add_argument("--preparation", choices=("legacy", "native"), required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--dense-reference", action="store_true")
    parser.add_argument("--capture-real-sparse-from", type=Path,
                        help="one diagnostic update11 forward from a completed canonical10-update pilot")
    parser.add_argument("--profile-native-call", type=int, default=0,
                        help="capture one cuDNN backend call with the CUDA profiler API; exploratory timing only")
    parser.add_argument("--diagnose-first-use", action="store_true")
    parser.add_argument("--prefix-sdpa", choices=("default", "flash", "cudnn", "fa4"), default="default")
    args = parser.parse_args()
    release_config=None
    if args.backend=="hopper_cudnn":
        if args.hopper_config is None or args.preparation!="native":
            raise ValueError("hopper_cudnn requires --hopper-config and --preparation native")
        release_config=json.loads(args.hopper_config.read_text())
        if release_config.get("schema_version")!=1 or release_config.get("architecture")!="sm_90a":
            raise ValueError("invalid Hopper runtime config")
        args.prefix_sdpa="fa4"
        args.fa4_prefix_root=Path(release_config["fa4_root"])
        args.hopper_mainloop="cudnn"
        args.hopper_preparation="vector_fused"
        args.hopper_prefix_schedule="after_prepare"
    fa4_source=None
    if args.prefix_sdpa=="fa4":
        if args.backend not in ("hopper_native","hopper_cudnn") or args.fa4_prefix_root is None:
            raise ValueError("FA4 Prefix requires explicit Hopper BF16 and pinned source")
        fa4_root=args.fa4_prefix_root.resolve(strict=True)
        fa4_commit=subprocess.check_output(["git","-C",str(fa4_root),"rev-parse","HEAD"],text=True).strip()
        if fa4_commit!="928cdea0aaa96ea99a366109cc64d4207a69b84d":raise ValueError("unreviewed FA4 source")
        fa4_source={"root":str(fa4_root),"commit":fa4_commit,
            "files":{str(p.relative_to(fa4_root)):hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted((fa4_root/"flash_attn/cute").rglob("*.py"))}}
    elif args.fa4_prefix_root is not None:raise ValueError("FA4 root supplied without FA4 Prefix")
    hopper_artifacts={}
    if release_config:
        for name in ("peripheral","router"):
            path=Path(release_config[name+"_manifest"]).resolve(strict=True)
            manifest=json.loads(path.read_text())
            library=Path(manifest["library"]).resolve(strict=True)
            if manifest["architecture"]!="sm_90a" or hashlib.sha256(library.read_bytes()).hexdigest()!=manifest["library_sha256"]:
                raise ValueError(f"unverified Hopper {name}")
            hopper_artifacts[name]={"manifest":str(path),"manifest_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                                    "library":str(library),"library_sha256":manifest["library_sha256"]}
    if args.backend=="hopper_native":
        if args.preparation!="native":raise ValueError("Hopper BF16 requires native unquantized preparation")
        if args.hopper_stages not in (1,2,3) or args.hopper_producer_warps not in (0,1,4):raise ValueError("uncompiled Hopper configuration")
        if args.hopper_overlap_variant and not args.hopper_overlap:raise ValueError("overlap variant requires --hopper-overlap")
        if args.hopper_overlap:
            valid=(args.hopper_stages==2 and args.hopper_producer_warps==(1 if args.hopper_overlap_variant==7 else 0)) if args.hopper_overlap_variant>=2 else (
                args.hopper_stages>=2 and args.hopper_producer_warps==1)
            if not valid:raise ValueError("overlap requires its compiled producer/buffer configuration")
        if args.hopper_inline_cta_target==4 and (args.hopper_producer_warps!=0 or args.hopper_overlap):
            raise ValueError("CTA target4 requires the inline serial warpgroup")
        if args.hopper_index_prefetch and ((args.hopper_producer_warps!=0 and not (args.hopper_overlap and args.hopper_overlap_variant==7 and args.hopper_producer_warps==1)) or
                (args.hopper_overlap and args.hopper_overlap_variant<4) or args.hopper_inline_cta_target!=3):
            raise ValueError("index prefetch requires inline target3 or uniform overlap")
        for name,path in (("native",args.hopper_native_manifest),("peripheral",args.hopper_peripheral_manifest)):
            if path is None:raise ValueError(f"Hopper {name} manifest required")
            manifest=json.loads(path.read_text())
            library=Path(manifest["library"]).resolve(strict=True)
            if manifest["architecture"]!="sm_90a" or hashlib.sha256(library.read_bytes()).hexdigest()!=manifest["library_sha256"]:
                raise ValueError(f"unverified Hopper {name} binary")
            hopper_artifacts[name]={"manifest":str(path.resolve()),"manifest_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                                    "library":str(library),"library_sha256":manifest["library_sha256"]}
    if args.dense_reference and (args.pilot or args.backend != "legacy" or args.preparation != "legacy"):
        raise ValueError("the full native Dense control requires legacy switches and no pilot")
    if args.capture_real_sparse_from and (args.pilot or args.dense_reference or args.backend != "cudnn"):
        raise ValueError("real-operand capture is a separate cuDNN diagnostic, never a pilot or generation")
    output = args.output.resolve()
    runtime = args.runtime_source.resolve(strict=True)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    policy = json.loads(args.policy_pointer.read_text())
    template = Path(policy["templates"][args.template]).resolve(strict=True)
    expected = json.loads(template.read_text())
    diagnostic_source, diagnostic_sha = None, None
    if args.capture_real_sparse_from:
        diagnostic_source = args.capture_real_sparse_from.resolve(strict=True)
        result = json.loads((diagnostic_source / "result.json").read_text())
        if result["status"] != "complete" or result["scheduler_updates"] != 10:
            raise ValueError("diagnostic origin must be an admitted10-update pilot")
        if json.loads((diagnostic_source / "native_exit.json").read_text())["returncode"] != 0:
            raise ValueError("diagnostic origin did not exit successfully")
        origin_config = json.loads((diagnostic_source / "run_config.json").read_text())
        for name in ("checkpoint", "seed", "prompt_sha256", "width", "height", "num_frames"):
            if origin_config.get(name) != expected.get(name):
                raise ValueError(f"diagnostic origin is not the same canonical case: {name}")
        diagnostic_sha = hashlib.sha256((diagnostic_source / "denoised_state.pt").read_bytes()).hexdigest()
    revision = subprocess.check_output(["git", "-C", str(runtime), "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(["git", "-C", str(runtime), "diff", "--exit-code", "HEAD", "--"], check=True)
    binaries = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (runtime / "anemoi/layers/attention/mpa").glob("*.so")}
    if not binaries:
        raise RuntimeError("frozen Anemoi runtime has no prebuilt native extension")
    subprocess.run([
        sys.executable, policy["prepare_run"], "--source", str(template.parent), "--out", str(output),
    ], check=True)
    source = output / "source"
    if release_config:
        # Freeze configuration with this independent run, never reuse mutable
        # environment defaults or edit a completed/running source snapshot.
        save(source/"hopper_runtime.json",release_config)
    configuration = json.loads((source / "experiment_config.json").read_text())
    prepared_configuration = dict(configuration)
    if configuration.get("tp_world_size") != 1:
        raise ValueError("this H200 integration preserves the canonical effective TP1 loader")
    if args.pilot:
        configuration["variant"] = "pilot"
    if args.dense_reference:
        configuration["variant"] = "dense_reference"
        shutil.copy2(Path(__file__).with_name("run_h3_dense_reference.py"), source / "run_h3_dense_reference.py")
    if diagnostic_source:
        configuration["variant"] = "diagnostic_real_sparse"
        shutil.copy2(Path(__file__).with_name("capture_h3_sparse_operands.py"), source / "capture_h3_sparse_operands.py")
    changed = [name for name in configuration if configuration[name] != prepared_configuration[name]]
    if changed not in ([], ["variant"]):
        raise RuntimeError("unexpected scientific setting changed after canonical preparation")
    for path in (source / "experiment_config.json", output / "run_config.json"):
        save(path, configuration)
    save(output / "loader_config.json", {"mode": "single", "output_dir": str(output)})
    pointers = json.loads((output / "runtime_paths.json").read_text())
    original_pointers = dict(pointers)
    pointers.update(anemoi_pythonpath=str(runtime), source=str(source))
    if args.diffusers_runtime:
        pointers["diffusers_pythonpath"] = str(args.diffusers_runtime.resolve(strict=True))
    save(output / "runtime_paths.json", pointers)
    for path in (source / "experiment_config.json", output / "run_config.json"):
        subprocess.run([sys.executable, policy["preflight"], str(path), "--reference", str(template)], check=True)
    environment = {
        "CUDA_VISIBLE_DEVICES": str(args.device),
        "ANEMOI_SPARSE_BACKEND": args.backend,
        "ANEMOI_FP16_PREPARATION": args.preparation,
        "H3_MODEL_ROOT": configuration["checkpoint"],
        "ANEMOI_PREFIX_SDPA_BACKEND": args.prefix_sdpa,
    }
    if args.backend=="hopper_native":
        environment.update(ANEMOI_HOPPER_NATIVE_MANIFEST=hopper_artifacts["native"]["manifest"],
            ANEMOI_HOPPER_PERIPHERAL_MANIFEST=hopper_artifacts["peripheral"]["manifest"],
            ANEMOI_HOPPER_STAGES=str(args.hopper_stages),ANEMOI_HOPPER_PRODUCER_WARPS=str(args.hopper_producer_warps),
            ANEMOI_HOPPER_INLINE_CTA_TARGET=str(args.hopper_inline_cta_target),
            ANEMOI_HOPPER_INDEX_PREFETCH="1" if args.hopper_index_prefetch else "0",
            ANEMOI_HOPPER_OVERLAP_VARIANT=str(args.hopper_overlap_variant),
            ANEMOI_HOPPER_OVERLAP="1" if args.hopper_overlap else "0",ANEMOI_HOPPER_ORDER="0",ANEMOI_HOPPER_MAINLOOP=args.hopper_mainloop,
            ANEMOI_HOPPER_PREPARATION=args.hopper_preparation,ANEMOI_HOPPER_PREFIX_SCHEDULE=args.hopper_prefix_schedule)
    if release_config:
        environment["ANEMOI_HOPPER_CONFIG"]=str(source/"hopper_runtime.json")
    if fa4_source:
        environment["ANEMOI_FA4_PREFIX_ROOT"]=fa4_source["root"]
        if "PYTHONPATH" in os.environ:environment["PYTHONPATH"]=os.environ["PYTHONPATH"]
    if "CUDA_TOOLKIT_PATH" in os.environ:
        environment["CUDA_TOOLKIT_PATH"] = os.environ["CUDA_TOOLKIT_PATH"]
    launcher = output / "run_native.py"
    shutil.copy2(Path(__file__).with_name("run_prepared_h3.py"), launcher)
    launch = {
        "argv": [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=1",
                 str(launcher), "--experiment", str(output)],
        "env": environment,
        "requires_fresh_gpu_occupancy_and_memory_check": True,
    }
    if args.profile_native_call:
        if args.backend not in ("cudnn","hopper_native","hopper_cudnn") or args.profile_native_call < 2:
            raise ValueError("profile a warmed native call numbered >=2")
        launch["argv"] += ["--profile-native-call", str(args.profile_native_call)]
    if args.diagnose_first_use:
        launch["argv"] += ["--diagnose-first-use"]
    save(output / "native_launch.json", launch)
    source_hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                     for path in source.iterdir() if path.is_file()}
    save(output / "native_source_manifest.json", source_hashes)
    receipt = {
        "status": "CPU_CONFIG_PASS_NOT_GPU_ADMITTED", "runtime_commit": revision,
        "runtime_source": str(runtime), "native_extensions": binaries,
        "policy_pointer": str(args.policy_pointer.resolve()), "template": str(template),
        "template_sha256": hashlib.sha256(template.read_bytes()).hexdigest(),
        "original_runtime_paths": original_pointers, "runtime_paths": pointers,
        "backend": args.backend, "preparation": args.preparation,
        "hopper_artifacts":hopper_artifacts,"fa4_prefix_source":fa4_source,
        "hopper_preparation":args.hopper_preparation,"hopper_prefix_schedule":args.hopper_prefix_schedule,"hopper_mainloop":args.hopper_mainloop,
        "prefix_sdpa": args.prefix_sdpa, "diagnose_first_use": args.diagnose_first_use,
        "scope": "one diagnostic update11 forward from admitted update10; no scheduler update or generation timing"
                 if diagnostic_source else
                 "matched native full49-update Dense reference; GPU gates still required"
                 if args.dense_reference else
                 "original 49-update scheduler prefix pilot; no delivered video or formal timing"
                 if args.pilot else "formal unchanged canonical H3 settings; GPU gates still required",
        "post_prepare_changed_setting_names": changed,
        "canonical_threshold": expected.get("threshold"),
        "canonical_schedule": expected.get("schedule"),
        "method_parameters_preserved": all(configuration.get(name) == expected.get(name)
                                           for name in ("threshold", "schedule", "coefficient_function",
                                                        "checkpoint", "seed", "prompt_sha256")),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "launcher_sha256": hashlib.sha256(launcher.read_bytes()).hexdigest(),
        "gpu_model_loaded": False,
        "entry_point": "capture_h3_sparse_operands.py" if diagnostic_source else
                       "run_h3_dense_reference.py" if args.dense_reference else "run_experiment.py",
        "experiment_arm": "real sparse operand diagnostic" if diagnostic_source else
                          "Dense" if args.dense_reference else "original Sparse method",
        "diagnostic_source_run": str(diagnostic_source) if diagnostic_source else None,
        "diagnostic_source_artifact_sha256": diagnostic_sha,
    }
    if not receipt["method_parameters_preserved"]:
        raise RuntimeError("canonical method settings drifted")
    save(output / "native_preparation_receipt.json", receipt)
    print(json.dumps({key: receipt[key] for key in ("status", "runtime_commit", "scope", "method_parameters_preserved")}, indent=2))


if __name__ == "__main__":
    main()
