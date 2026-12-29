from __future__ import annotations

import argparse
import hashlib
import importlib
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


def check_dependencies(output, pointers, config):
    """Exercise the real lazy imports before allocating the 66-GB model."""
    record = {"status": "CHECKING_IMPORTS_WITHOUT_MODEL", "cuda_initialized_before": torch.cuda.is_initialized()}
    try:
        modules = {}
        transformers = importlib.import_module("transformers")
        for name in ("Qwen2TokenizerFast", "Qwen3VLForConditionalGeneration", "Qwen3VLProcessor"):
            getattr(transformers, name)
        for name in ("transformers", "diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3",
                     "anemoi.models.minimax_h3.runtime"):
            module = importlib.import_module(name)
            path = Path(module.__file__).resolve(strict=True)
            modules[name] = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                             "cuda_initialized_after_import": torch.cuda.is_initialized()}
        for name, pointer in (("diffusers", "diffusers_pythonpath"), ("anemoi", "anemoi_pythonpath")):
            path = Path(importlib.import_module(name).__file__).resolve(strict=True)
            if not path.is_relative_to(Path(pointers[pointer]).resolve(strict=True)):
                raise RuntimeError(f"{name} imported outside the frozen runtime: {path}")
        model_root = Path(config["checkpoint"]).resolve(strict=True)
        if Path(os.environ.get("H3_MODEL_ROOT", "")).resolve() != model_root:
            raise RuntimeError("H3_MODEL_ROOT must match the canonical checkpoint")
        # Exercise the scheduler-only construction that used to fail after all
        # transformer weights were loaded. Never load transformer/VAE/encoder weights.
        module = importlib.import_module("diffusers.modular_pipelines.minimax_h3.modular_blocks_minimax_h3")
        blocks = module.MiniMaxH3Blocks()
        for name in ("text_encoder", "vae_encoder", "decode"):
            blocks.sub_blocks.pop(name)
        pipe = blocks.init_pipeline(str(model_root))
        runtime = importlib.import_module("anemoi.models.minimax_h3.runtime")
        runtime._load_local_components(pipe, ["scheduler", "audio_scheduler"])
        record["scheduler_classes"] = {name: type(getattr(pipe, name)).__name__
                                       for name in ("scheduler", "audio_scheduler")}
        record["model_root"] = str(model_root)
        del pipe, blocks
        record.update(status="IMPORT_PASS_NO_MODEL_NOT_GPU_ADMITTED", modules=modules,
                      versions={name: importlib.metadata.version(name) for name in
                                ("transformers", "tokenizers", "huggingface-hub", "torch", "torchvision")})
    except BaseException as error:
        record.update(status="IMPORT_FAILED", error_type=type(error).__name__, error=str(error)[:2000])
        raise
    finally:
        record["cuda_initialized_after"] = torch.cuda.is_initialized()
        (output / "native_dependency_preflight.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--check-dependencies-only", action="store_true")
    parser.add_argument("--profile-native-call", type=int, default=0)
    parser.add_argument("--diagnose-first-use", action="store_true",
                        help="record first two metadata/backend host and event spans, plus actual Dense SDPA dtypes")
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
    pointers = json.loads((output / "runtime_paths.json").read_text())
    sys.path[:0] = [str(source), pointers["anemoi_pythonpath"], pointers["diffusers_pythonpath"]]
    config = json.loads((source / "experiment_config.json").read_text())
    fa4_source=receipt.get("fa4_prefix_source")
    if fa4_source:
        fa4_root=Path(fa4_source["root"])
        if subprocess.check_output(["git","-C",str(fa4_root),"rev-parse","HEAD"],text=True).strip()!=fa4_source["commit"]:
            raise RuntimeError("FA4 Prefix source revision changed")
        for relative,expected_hash in fa4_source["files"].items():
            if hashlib.sha256((fa4_root/relative).read_bytes()).hexdigest()!=expected_hash:
                raise RuntimeError(f"FA4 Prefix source changed: {relative}")
        from anemoi.layers.attention.mpa.backends.fa4_hopper_prefix import load_prefix_fa4
        load_prefix_fa4(str(fa4_root))
    dependency_record = check_dependencies(output, pointers, config)
    for name,artifact in receipt.get("hopper_artifacts",{}).items():
        for key in ("manifest","library"):
            if hashlib.sha256(Path(artifact[key]).read_bytes()).hexdigest()!=artifact[key+"_sha256"]:
                raise RuntimeError(f"Hopper {name} {key} changed after preparation")
    if args.check_dependencies_only:
        print(json.dumps(dependency_record, indent=2))
        return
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
        "hopper_artifacts":receipt.get("hopper_artifacts",{}),"fa4_prefix_source":fa4_source,
        "hopper_preparation":receipt.get("hopper_preparation","original"),"hopper_prefix_schedule":receipt.get("hopper_prefix_schedule","original"),
        "experiment_arm": receipt.get("experiment_arm", "original Sparse method"),
        "torch_version": torch.__version__,
        "versions": {name: importlib.metadata.version(name) for name in
                     ("nvidia-cudnn-frontend", "nvidia-cutlass-dsl", "apache-tvm-ffi")},
        "dense_backend": "intentional torch SDPA FLASH_ATTENTION for identical Dense components; never Sparse fallback",
        "prefix_sdpa_backend": receipt.get("prefix_sdpa", "default"),
        "pid": os.getpid(),
        "dependency_preflight": dependency_record,
    }
    if free_bytes < weights_bytes + 28 * 1024 ** 3:
        record["status"] = "INSUFFICIENT_SHARED_GPU_HEADROOM"
        write_status(output, record)
        raise SystemExit(2)
    record["status"] = "RUNNING_NOT_YET_GPU_ADMITTED"
    write_status(output, record)
    started = time.perf_counter()
    native_module, original_native = None, None
    original_lower, original_sdpa = None, None
    first_use_events = []
    if args.diagnose_first_use:
        original_sdpa = torch.nn.functional.scaled_dot_product_attention
        record["dense_sdpa_dispatches"] = {}

        def tracked_sdpa(query, key, value, *extra, **keywords):
            signature = json.dumps([str(query.dtype), list(query.shape), list(key.shape), list(value.shape)])
            dispatch = record["dense_sdpa_dispatches"].setdefault(signature, {
                "dtype": str(query.dtype), "query_shape": list(query.shape), "key_shape": list(key.shape),
                "calls": 0, "flash_enabled": torch.backends.cuda.flash_sdp_enabled(),
                "cudnn_enabled": torch.backends.cuda.cudnn_sdp_enabled(),
            })
            dispatch["calls"] += 1
            return original_sdpa(query, key, value, *extra, **keywords)

        torch.nn.functional.scaled_dot_product_attention = tracked_sdpa

    def timed_enqueue(stage, ordinal, operation):
        begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        begin.record()
        tick = time.perf_counter()
        result = operation()
        wall = time.perf_counter() - tick
        end.record()
        first_use_events.append((stage, ordinal, begin, end, wall))
        return result

    if receipt["backend"] in ("cudnn","hopper_native","hopper_cudnn"):
        native_is_cudnn=receipt["backend"] in ("cudnn","hopper_cudnn") or receipt.get("hopper_mainloop")=="cudnn"
        native_attribute="cudnn_sparse_attention" if native_is_cudnn else "hopper_native_attention"
        native_module = importlib.import_module("anemoi.layers.attention.mpa.backends."+
                                               ("native_sparse" if native_is_cudnn else "hopper_native"))
        record["actual_sparse_mainloop"]="cudnn" if native_is_cudnn else "owned_hopper"
        original_native = getattr(native_module,native_attribute)
        record["native_sparse_calls"] = 0
        if args.diagnose_first_use and native_is_cudnn:
            original_lower = native_module.lower_explicit_metadata
            record["metadata_calls"] = 0

            def tracked_lower(*operands, **keywords):
                record["metadata_calls"] += 1
                operation = lambda: original_lower(*operands, **keywords)
                if record["metadata_calls"] <= 2:
                    return timed_enqueue("explicit_metadata", record["metadata_calls"], operation)
                return operation()

            native_module.lower_explicit_metadata = tracked_lower

        def tracked_native(*operands, **keywords):
            record["native_sparse_calls"] += 1
            capture = record["native_sparse_calls"] == args.profile_native_call
            if capture:
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                torch.cuda.nvtx.range_push("H3_native_"+receipt["backend"]+"_sparse_backend_call")
            try:
                operation = lambda: original_native(*operands, **keywords)
                if args.diagnose_first_use and record["native_sparse_calls"] <= 2:
                    result = timed_enqueue(receipt["backend"]+"_backend", record["native_sparse_calls"], operation)
                else:
                    result = operation()
                if capture:
                    torch.cuda.synchronize()
                    record["profiled_native_call"] = {
                        "ordinal": args.profile_native_call, "query_shape": list(operands[0].shape),
                        "key_shape": list(operands[1].shape), "dtype": str(operands[0].dtype),
                        "scope": "one actual H3 video sparse backend call after warm JIT; no preparation/router/assembly",
                    }
                return result
            finally:
                if capture:
                    torch.cuda.nvtx.range_pop()
                    torch.cuda.cudart().cudaProfilerStop()

        setattr(native_module,native_attribute,tracked_native)
    elif args.profile_native_call:
        raise ValueError("native-call profiling requires a native Sparse arm")
    entry = source / receipt.get("entry_point", "run_experiment.py")
    sys.argv = [str(entry), str(source), str(output)]
    try:
        from diffusers.models.attention_dispatch import attention_backend

        with attention_backend("_native_flash"), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            if torch.backends.cuda.math_sdp_enabled() or torch.backends.cuda.mem_efficient_sdp_enabled():
                raise RuntimeError("Dense SDPA backend was not pinned exclusively to Flash")
            runpy.run_path(str(entry), run_name="__main__")
        torch.cuda.synchronize()
        if receipt["backend"] in ("cudnn","hopper_native","hopper_cudnn") and not record["native_sparse_calls"]:
            raise RuntimeError("native arm completed without a native sparse call")
        if args.profile_native_call and "profiled_native_call" not in record:
            raise RuntimeError("requested native sparse profile was never captured")
        record["status"] = "COMPLETED_REQUIRE_PROFILE_AND_QUALITY_AUDIT"
    except BaseException as error:
        record.update(status="FAILED", error_type=type(error).__name__, error=str(error)[:2000])
        raise
    finally:
        if original_sdpa is not None:
            torch.nn.functional.scaled_dot_product_attention = original_sdpa
        if original_native is not None:
            setattr(native_module,native_attribute,original_native)
        if original_lower is not None:
            native_module.lower_explicit_metadata = original_lower
        if first_use_events:
            try:
                torch.cuda.synchronize()
                record["first_use_spans"] = [{"stage": stage, "ordinal": ordinal,
                    "host_enqueue_wall_ms": wall * 1000, "event_span_ms": begin.elapsed_time(end)}
                    for stage, ordinal, begin, end, wall in first_use_events]
            except RuntimeError as error:
                record["first_use_event_error"] = str(error)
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
