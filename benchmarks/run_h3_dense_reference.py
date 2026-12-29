"""Matched native H3 Dense denoising; reuse the exact frozen TP1 model loader."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

import torch
import torch.distributed as dist


SOURCE, OUTPUT = [Path(value).resolve(strict=True) for value in sys.argv[1:3]]
CONFIG = json.loads((SOURCE / "experiment_config.json").read_text())
assert CONFIG["variant"] == "dense_reference"
assert CONFIG["warmup"] == 8 and CONFIG["dense_tail"] == 2
from pool_policy import validate
validate(CONFIG)
from validate_case import validate as validate_geometry
validate_geometry(CONFIG)

loader = SOURCE / "profile_h3_tp8_loader.py"
assert hashlib.sha256(loader.read_bytes()).hexdigest() == CONFIG["tp_loader_sha256"]
old_argv = sys.argv
sys.argv = [str(loader), str(OUTPUT / "loader_config.json")]
namespace = {}
try:
    marker = "\nmeasure={};events=[];input_hash={};counts={};stage_cache={}"
    assert loader.read_text().count(marker) <= 1
    exec(compile(loader.read_text().split(marker)[0], str(loader), "exec"), namespace)
finally:
    sys.argv = old_argv
model, runner = namespace["model"], namespace["runner"]
assert namespace["mode"] == "single" and namespace["world"] == 1
assert str(namespace["MODEL"]) == CONFIG["checkpoint"]
assert len(model.transformer_blocks) == 50
assert all(layer.attn.heads == 56 for layer in model.transformer_blocks)
assert getattr(model, "_h3_sp_attention", None) is None
torch.backends.cuda.matmul.allow_tf32 = False
conditioning = torch.load(CONFIG["conditioning_path"], map_location="cpu", weights_only=True)
assert conditioning["prompt"].strip() == Path(CONFIG["prompt_path"]).read_text().strip()
Wrapper = namespace["MiniMaxH3DenoiseLoopWrapper"]
arguments = type("Arguments", (), dict(model_root=namespace["MODEL"], height=768, width=1344,
    num_frames=362, steps=50, seed=43, prompt_id="relay", output_dir=OUTPUT))()


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def hashes(block):
    return [tensor_hash(block.latents), tensor_hash(block.audio_latents)]


def dense_loop(self, components, state):
    block = self.get_block_state(state)
    assert len(block.timesteps) == len(block.audio_timesteps) == 49
    assert block.latents.shape == (107856, 96)
    denoiser, updater = self.sub_blocks["denoiser"], self.sub_blocks["update"]
    evidence = {
        "scope": "matched native full49-update Dense reference; no Sparse/verification/fallback",
        "case": "canonical Relay", "initial_hash": hashes(block),
        "video_timesteps": block.timesteps.tolist(), "audio_timesteps": block.audio_timesteps.tolist(),
        "scheduler_class": type(components.scheduler).__name__,
        "scheduler_config": dict(components.scheduler.config),
        "seed": CONFIG["seed"], "checkpoint": CONFIG["checkpoint"],
        "prompt_sha256": CONFIG["prompt_sha256"], "world": 1,
        "loader_mode": namespace["mode"], "hr_video_token_grid": [107, 24, 42],
        "precision": "original checkpoint/model dtype and native Dense attention; no implicit FP16 claim",
        "internal_frames": 362, "expected_delivered_frames": 358,
    }
    (OUTPUT / "runtime_evidence_rank0.json").write_text(json.dumps(evidence, indent=2) + "\n")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    steps = []
    for index in range(49):
        previous_video, previous_audio = components.scheduler.step_index, components.audio_scheduler.step_index
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        wall_start = time.perf_counter()
        begin.record()
        components, block = denoiser(components, block, i=index, t=block.timesteps[index])
        assert components.scheduler.step_index == previous_video
        assert components.audio_scheduler.step_index == previous_audio
        components, block = updater(components, block, i=index, t=block.timesteps[index])
        end.record()
        torch.cuda.synchronize()
        assert components.scheduler.step_index == components.audio_scheduler.step_index == index + 1
        step = {"diffusion_step": index + 1, "phase": "dense", "scheduler_updates": 1,
                "denoiser_and_scheduler_wall_s": time.perf_counter() - wall_start,
                "denoiser_and_scheduler_cuda_ms": begin.elapsed_time(end)}
        steps.append(step)
        with (OUTPUT / "execution.jsonl").open("a") as log:
            log.write(json.dumps(step) + "\n")
        (OUTPUT / "progress.json").write_text(json.dumps({"completed_update": index + 1, "total_updates": 49}) + "\n")
        print(json.dumps(step), flush=True)
    elapsed = time.perf_counter() - started
    assert torch.isfinite(block.latents).all() and torch.isfinite(block.audio_latents).all()
    final_hash = hashes(block)
    self.set_block_state(state, block)
    artifact = runner._artifact_from_state(state, arguments, prompt_sha256=CONFIG["prompt_sha256"])
    torch.save(artifact, OUTPUT / "denoised_state.pt")
    profile = {"scope": evidence["scope"], "denoise_wall_s": elapsed, "steps": steps,
               "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30,
               "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30}
    (OUTPUT / "profile.json").write_text(json.dumps(profile, indent=2) + "\n")
    (OUTPUT / "result.json").write_text(json.dumps({"status": "complete", "variant": "dense_reference",
        "scheduler_updates": 49, "final_hash": final_hash, "verified_blocks": 0,
        "sparse_updates": 0, "dense_updates": list(range(1, 50))}, indent=2) + "\n")
    return components, state


Wrapper.__call__ = dense_loop
benchmark = runner._import_benchmark_support()
pipeline = benchmark._build_denoise_pipe(model)
pipeline.set_progress_bar_config(disable=True)
inputs = benchmark._run_inputs(conditioning["prompt_embeds"], conditioning["text_token_tags"], arguments)
with torch.inference_mode():
    pipeline(**inputs)
dist.barrier()
dist.destroy_process_group()
