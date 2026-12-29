"""One diagnostic H3 forward from an admitted step10 state; no generation timing."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import torch
import torch.distributed as dist
import yaml


SOURCE, OUTPUT = [Path(value).resolve(strict=True) for value in sys.argv[1:3]]
CONFIG = json.loads((SOURCE / "experiment_config.json").read_text())
RECEIPT = json.loads((OUTPUT / "native_preparation_receipt.json").read_text())
ORIGIN = Path(RECEIPT["diagnostic_source_run"])
ORIGIN_RESULT = json.loads((ORIGIN / "result.json").read_text())
assert CONFIG["variant"] == "diagnostic_real_sparse"
assert ORIGIN_RESULT["scheduler_updates"] == 10 and ORIGIN_RESULT["status"] == "complete"
assert json.loads((ORIGIN / "native_exit.json").read_text())["returncode"] == 0
assert hashlib.sha256((ORIGIN / "denoised_state.pt").read_bytes()).hexdigest() == RECEIPT["diagnostic_source_artifact_sha256"]
from pool_policy import validate
validate(CONFIG)
loader = SOURCE / "profile_h3_tp8_loader.py"
assert hashlib.sha256(loader.read_bytes()).hexdigest() == CONFIG["tp_loader_sha256"]
namespace = {}
old_argv = sys.argv
sys.argv = [str(loader), str(OUTPUT / "loader_config.json")]
try:
    marker = "\nmeasure={};events=[];input_hash={};counts={};stage_cache={}"
    # Canonical preparation can already trim this file to its loader-only prefix.
    assert loader.read_text().count(marker) <= 1
    exec(compile(loader.read_text().split(marker)[0], str(loader), "exec"), namespace)
finally:
    sys.argv = old_argv
model, runner, h3 = [namespace[key] for key in ("model", "runner", "h3")]
assert namespace["mode"] == "single" and namespace["world"] == 1
assert str(namespace["MODEL"]) == CONFIG["checkpoint"]
torch.backends.cuda.matmul.allow_tf32 = False
conditioning = torch.load(CONFIG["conditioning_path"], map_location="cpu", weights_only=True)
assert conditioning["prompt"].strip() == Path(CONFIG["prompt_path"]).read_text().strip()
mpa = yaml.safe_load((namespace["ROOT"] / "anemoi/examples/minimax-h3/fix8-density005-fp16.yaml").read_text())
assert mpa["sparsity_ratio"] == .95
candidate = runner._resolved_candidate("mpa-ragged2d-mixed", mpa_config=mpa)
candidate["dense_first_steps"] = candidate["dense_first_layers"] = 0
attention = runner._make_mpa_attention(candidate, prefix_tokens=1415, video_shape=(107, 24, 42))
model._h3_sp_attention = attention
from layer_controller import LayerController
controller = LayerController(model, h3, attention, conditioning["text_token_tags"], "active", CONFIG["threshold"])
controller.update, controller.phase = 11, "middle"
resume_path = ORIGIN / "denoised_state.pt"
resume = torch.load(resume_path, map_location="cpu", weights_only=True)
for key in ("seed", "height", "width", "num_frames", "prompt_sha256"):
    expected = CONFIG[key] if key in CONFIG else {"height": 768, "width": 1344, "num_frames": 362}[key]
    assert resume[key] == expected, (key, resume[key], expected)
assert resume["model_path"] == CONFIG["checkpoint"]


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b""):
            result.update(chunk)
    return result.hexdigest()


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def recover_native_state(saved, expected_hash):
    # The standard artifact writer stores FP32. Recover only a bitwise-proven
    # original dtype; fresh-noise dtype does not establish post-update dtype.
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        restored = saved.to(dtype)
        if torch.equal(restored.float(), saved.float()) and tensor_hash(restored) == expected_hash:
            return restored
    raise RuntimeError("artifact cannot reconstruct the original native state hash")


snapshots = []
call_count = 0
capture_layers = tuple(int(value) for value in os.environ.get("ANEMOI_CAPTURE_LAYERS","1,25,50").split(","))
assert capture_layers and tuple(sorted(set(capture_layers))) == capture_layers and min(capture_layers)>=1 and max(capture_layers)<=50
capture_raw_inputs = os.environ.get("ANEMOI_CAPTURE_RAW_INPUTS","0") == "1"
current_raw_inputs = None
from anemoi.layers.attention.mpa.backends import native_sparse
original_native = native_sparse.cudnn_sparse_attention

if capture_raw_inputs:
    from anemoi.layers.attention.mpa import executor as original_executor
    original_entry = original_executor.sm89_ragged_h3_attention

    def capture_original_entry(query,key,value,*arguments,**keywords):
        global current_raw_inputs
        assert current_raw_inputs is None,"unexpected reentrant Sparse attention"
        current_raw_inputs=(query,key,value,keywords)
        try:return original_entry(query,key,value,*arguments,**keywords)
        finally:current_raw_inputs=None

    original_executor.sm89_ragged_h3_attention=capture_original_entry


def capture_native(query, key, value, metadata, valid, **keywords):
    global call_count
    call_count += 1
    result = original_native(query, key, value, metadata, valid, **keywords)
    if call_count not in capture_layers:
        return result
    payload_bytes = sum(t.nbytes for t in (query, key, value, metadata.indices, metadata.counts, valid))
    if capture_raw_inputs:
        assert current_raw_inputs is not None,"raw capture did not come from the Sparse executor"
        payload_bytes += sum(t.nbytes for t in current_raw_inputs[:3])
    if shutil.disk_usage(OUTPUT).free < payload_bytes + 10 * 1024**3:
        raise RuntimeError("insufficient disk for a bounded real-operand snapshot")
    counts = metadata.counts.detach().cpu()
    indices = metadata.indices.detach().cpu()
    capacity = indices.size(-1)
    assert counts.min() >= 0 and counts.max() <= capacity
    # Persist only trusted live IDs; never serialize allocator garbage from unused slots.
    indices.masked_fill_(torch.arange(capacity)[None, None, None, :] >= counts[..., None], -999999)
    payload = {
        "query": query.detach().cpu(), "key": key.detach().cpu(), "value": value.detach().cpu(),
        "indices": indices, "counts": counts, "valid_key_counts": valid.detach().cpu(),
        "softmax_scale": keywords["softmax_scale"], "allow_empty": keywords.get("allow_empty", False),
        "provenance": {"case": "canonical Relay", "diagnostic_only": True, "effective_update": 11,
                       "layer": call_count, "origin_run": str(ORIGIN),
                       "origin_update": 10, "origin_artifact_sha256": RECEIPT["diagnostic_source_artifact_sha256"],
                       "runtime_commit": RECEIPT["runtime_commit"],
                       "native_extensions": RECEIPT["native_extensions"]},
    }
    if capture_raw_inputs:
        raw_q,raw_k,raw_v,options=current_raw_inputs
        from anemoi.layers.attention.mpa.layout import materialize_ragged_2d_layout
        from anemoi.layers.attention.mpa.backends.sm89_k64 import prepare_h3_sm89_int8_operands
        layout=materialize_ragged_2d_layout(query.device,frames=options["video_shape"][0],
            height=options["video_shape"][1],width=options["video_shape"][2],logical_block=64,
            enable_anchors=options.get("enable_anchors",False))
        prepared=prepare_h3_sm89_int8_operands(*(t.permute(0,2,1,3) for t in (raw_q,raw_k,raw_v)),
            layout.indices,layout.slot_valid,layout.counts,prefix_tokens=options["prefix_tokens"],
            query_block_size=64,smooth_k=False,has_maxpool=False,quantize_operands=False)
        assert all(torch.equal(a,b) for a,b in zip(prepared[2:5],(query,key,value))),"raw inputs do not reproduce executed packed operands"
        del prepared
        payload.update(raw_query_bshd=raw_q.detach().cpu(),raw_key_bshd=raw_k.detach().cpu(),raw_value_bshd=raw_v.detach().cpu(),
            layout_indices=layout.indices.cpu(),layout_slot_valid=layout.slot_valid.cpu(),
            layout_counts=layout.counts.cpu(),layout_inverse=layout.inverse.cpu(),
            raw_input_dtype=str(raw_q.dtype),video_shape=list(options["video_shape"]),
            prefix_tokens=options["prefix_tokens"],raw_to_executed_packing_bitwise_equal=True)
    target = OUTPUT / f"real_sparse_layer{call_count:02d}.pt"
    started = time.perf_counter()
    with target.open("xb") as stream:
        torch.save(payload, stream)
    row_counts = counts.flatten().float()
    record = {"path": str(target), "sha256": digest(target), "file_bytes": target.stat().st_size,
              "layer": call_count, "query_shape": list(query.shape), "key_shape": list(key.shape),
              "dtype": str(query.dtype), "snapshot_write_and_hash_wall_s": time.perf_counter() - started,
              "row_count_min_mean_max": [counts.min().item(), row_counts.mean().item(), counts.max().item()],
              "row_count_p50_p90_p99": torch.quantile(row_counts, torch.tensor([.5, .9, .99])).tolist()}
    snapshots.append(record)
    (OUTPUT / "operand_snapshots.json").write_text(json.dumps(snapshots, indent=2) + "\n")
    print(json.dumps(record), flush=True)
    return result


Wrapper = namespace["MiniMaxH3DenoiseLoopWrapper"]


def diagnostic_loop(self, components, state):
    block = self.get_block_state(state)
    assert len(block.timesteps) == 49 and block.latents.shape == (107856, 96)
    restored_dtypes = {}
    for index, name in enumerate(("latents", "audio_latents")):
        original, saved = getattr(block, name), resume[name]
        assert original.shape == saved.shape
        restored = recover_native_state(saved, ORIGIN_RESULT["final_hash"][index])
        restored_dtypes[name] = str(restored.dtype)
        setattr(block, name, restored.to(original.device))
    assert [tensor_hash(block.latents), tensor_hash(block.audio_latents)] == ORIGIN_RESULT["final_hash"]
    assert components.scheduler.step_index is None and components.audio_scheduler.step_index is None
    index = 10
    _, block = self.sub_blocks["denoiser"](components, block, i=index, t=block.timesteps[index])
    torch.cuda.synchronize()
    assert call_count == controller.logical_calls == 50
    assert [item["layer"] for item in snapshots] == list(capture_layers)
    assert components.scheduler.step_index is None and components.audio_scheduler.step_index is None
    record = {"status": "DIAGNOSTIC_CAPTURE_COMPLETE_NOT_GENERATION", "effective_update": 11,
              "native_sparse_calls": call_count, "completed_scheduler_updates": 0,
              "origin_run": str(ORIGIN), "snapshot_count": len(snapshots),
              "verifications": len(controller.records), "threshold": CONFIG["threshold"],
              "restored_state_dtypes": restored_dtypes,
              "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
    (OUTPUT / "capture_result.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record), flush=True)
    self.set_block_state(state, block)
    return components, state


Wrapper.__call__ = diagnostic_loop
benchmark = runner._import_benchmark_support()
pipeline = benchmark._build_denoise_pipe(model)
pipeline.set_progress_bar_config(disable=True)
arguments = type("Arguments", (), dict(model_root=namespace["MODEL"], height=768, width=1344,
    num_frames=362, steps=50, seed=CONFIG["seed"], prompt_id="relay", output_dir=OUTPUT))()
inputs = benchmark._run_inputs(conditioning["prompt_embeds"], conditioning["text_token_tags"], arguments)
native_sparse.cudnn_sparse_attention = capture_native
try:
    with torch.inference_mode():
        pipeline(**inputs)
finally:
    native_sparse.cudnn_sparse_attention = original_native
    if dist.is_initialized():
        dist.destroy_process_group()
