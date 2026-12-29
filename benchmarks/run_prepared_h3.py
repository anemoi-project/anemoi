from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


def write_status(output, record):
    (output / "native_run_status.json").write_text(json.dumps(record, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    args = parser.parse_args()
    output = args.experiment.resolve(strict=True)
    receipt = json.loads((output / "native_preparation_receipt.json").read_text())
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != receipt["launcher_sha256"]:
        raise RuntimeError("prepared launcher source changed")
    launch = json.loads((output / "native_launch.json").read_text())
    if not receipt["method_parameters_preserved"]:
        raise RuntimeError("H3 method settings did not pass canonical preparation")
    for name, expected in launch["env"].items():
        if os.environ.get(name) != expected:
            raise RuntimeError(f"runtime environment differs for {name}")
    source = output / "source"
    manifest = json.loads((output / "native_source_manifest.json").read_text())
    for name, expected in manifest.items():
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"prepared H3 source changed: {name}")
    runtime = Path(receipt["runtime_source"])
    revision = subprocess.check_output(["git", "-C", str(runtime), "rev-parse", "HEAD"], text=True).strip()
    if revision != receipt["runtime_commit"]:
        raise RuntimeError("frozen runtime commit changed")
    subprocess.run(["git", "-C", str(runtime), "diff", "--exit-code", "HEAD", "--"], check=True)
    for name, expected in receipt["native_extensions"].items():
        binary = runtime / "anemoi/layers/attention/mpa" / name
        if hashlib.sha256(binary.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"native binary changed: {name}")
    config = json.loads((source / "experiment_config.json").read_text())
    checkpoint_index = Path(config["checkpoint"]) / "transformer/diffusion_pytorch_model.safetensors.index.json"
    weights_bytes = json.loads(checkpoint_index.read_text())["metadata"]["total_size"]
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    record = {
        "status": "GPU_MEMORY_PREFLIGHT", "scope": receipt["scope"],
        "gpu": torch.cuda.get_device_name(), "capability": list(torch.cuda.get_device_capability()),
        "free_bytes_before_model": free_bytes, "total_bytes": total_bytes,
        "checkpoint_weight_bytes": weights_bytes,
        "checkpoint_index_sha256": hashlib.sha256(checkpoint_index.read_bytes()).hexdigest(),
        "runtime_commit": receipt["runtime_commit"], "native_extensions": receipt["native_extensions"],
        "backend": receipt["backend"], "preparation": receipt["preparation"],
        "torch_version": torch.__version__,
        "versions": {name: importlib.metadata.version(name) for name in
                     ("nvidia-cudnn-frontend", "nvidia-cutlass-dsl", "apache-tvm-ffi")},
        "dense_backend": "intentional torch SDPA FLASH_ATTENTION for identical Dense components; never Sparse fallback",
        "pid": os.getpid(),
    }
    if free_bytes < weights_bytes + 28 * 1024 ** 3:
        record["status"] = "INSUFFICIENT_SHARED_GPU_HEADROOM"
        write_status(output, record)
        raise SystemExit(2)
    record["status"] = "RUNNING_NOT_YET_GPU_ADMITTED"
    write_status(output, record)
    started = time.perf_counter()
    sys.argv = [str(source / "run_experiment.py"), str(source), str(output)]
    pointers = json.loads((output / "runtime_paths.json").read_text())
    sys.path[:0] = [str(source), pointers["anemoi_pythonpath"], pointers["diffusers_pythonpath"]]
    try:
        from diffusers.models.attention_dispatch import attention_backend

        with attention_backend("_native_flash"), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            if torch.backends.cuda.math_sdp_enabled() or torch.backends.cuda.mem_efficient_sdp_enabled():
                raise RuntimeError("Dense SDPA backend was not pinned exclusively to Flash")
            runpy.run_path(str(source / "run_experiment.py"), run_name="__main__")
        torch.cuda.synchronize()
        record["status"] = "COMPLETED_REQUIRE_PROFILE_AND_QUALITY_AUDIT"
    except BaseException as error:
        record.update(status="FAILED", error_type=type(error).__name__, error=str(error)[:2000])
        raise
    finally:
        loaded_extensions = {}
        for name, module in list(sys.modules.items()):
            filename = getattr(module, "__file__", None)
            if filename and Path(filename).name in receipt["native_extensions"]:
                binary = Path(filename)
                loaded_extensions[name] = {"path": str(binary), "sha256": hashlib.sha256(binary.read_bytes()).hexdigest()}
        record.update(wall_seconds_including_model_loading=time.perf_counter() - started,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      loaded_libraries=sorted(torch.ops.loaded_libraries),
                      loaded_extension_modules=loaded_extensions)
        write_status(output, record)


if __name__ == "__main__":
    main()
