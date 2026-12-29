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
    parser.add_argument("--backend", choices=("legacy", "cudnn"), required=True)
    parser.add_argument("--preparation", choices=("legacy", "native"), required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--dense-reference", action="store_true")
    parser.add_argument("--profile-native-call", type=int, default=0,
                        help="capture one cuDNN backend call with the CUDA profiler API; exploratory timing only")
    args = parser.parse_args()
    if args.dense_reference and (args.pilot or args.backend != "legacy" or args.preparation != "legacy"):
        raise ValueError("the full native Dense control requires legacy switches and no pilot")
    output = args.output.resolve()
    runtime = args.runtime_source.resolve(strict=True)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    policy = json.loads(args.policy_pointer.read_text())
    template = Path(policy["templates"][args.template]).resolve(strict=True)
    expected = json.loads(template.read_text())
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
    configuration = json.loads((source / "experiment_config.json").read_text())
    prepared_configuration = dict(configuration)
    if configuration.get("tp_world_size") != 1:
        raise ValueError("this H200 integration preserves the canonical effective TP1 loader")
    if args.pilot:
        configuration["variant"] = "pilot"
    if args.dense_reference:
        configuration["variant"] = "dense_reference"
        shutil.copy2(Path(__file__).with_name("run_h3_dense_reference.py"), source / "run_h3_dense_reference.py")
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
    }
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
        if args.backend != "cudnn" or args.profile_native_call < 2:
            raise ValueError("profile a warmed cuDNN call numbered >=2")
        launch["argv"] += ["--profile-native-call", str(args.profile_native_call)]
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
        "scope": "matched native full49-update Dense reference; GPU gates still required"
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
        "entry_point": "run_h3_dense_reference.py" if args.dense_reference else "run_experiment.py",
        "experiment_arm": "Dense" if args.dense_reference else "original Sparse method",
    }
    if not receipt["method_parameters_preserved"]:
        raise RuntimeError("canonical method settings drifted")
    save(output / "native_preparation_receipt.json", receipt)
    print(json.dumps({key: receipt[key] for key in ("status", "runtime_commit", "scope", "method_parameters_preserved")}, indent=2))


if __name__ == "__main__":
    main()
