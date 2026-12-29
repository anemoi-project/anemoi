"""Bounded H3 receipts; never emit per-frame arrays or serialized model states."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path


def read(root, name):
    return json.loads((root / name).read_text())


def summarize(root):
    result = read(root, "result.json")
    status = read(root, "native_run_status.json")
    config = read(root, "run_config.json")
    evidence = read(root, "runtime_evidence_rank0.json")
    profile = read(root, "profile.json")
    correctness = read(root, "correctness_rank0.json")
    ranks = profile["ranks"]
    if isinstance(ranks, dict):
        ranks = list(ranks.values())
    records = result["records"]
    steps = []
    for step in sorted({r["diffusion_step"] for r in records}):
        selected = [r for r in records if r["diffusion_step"] == step]
        steps.append(dict(update=step, decisions=dict(Counter(r["decision"] for r in selected)),
                          proposal_cuda_s=sum(r.get("proposal_cuda_s", 0) for r in selected),
                          verification_cuda_s=sum(r.get("verification_cuda_s", 0) for r in selected),
                          replay_cuda_s=sum(r.get("replay_cuda_s", 0) for r in selected)))
    forwards = []
    for line in (root / "model_run.log").read_text(errors="replace").splitlines():
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("kind") == "forward_complete":
            forwards.append({k: event[k] for k in ("diffusion_step", "phase", "full_forward_latency")})
    hr_grid = evidence["hr_video_token_grid"]
    lr_grid = evidence["lr_video_token_grid"]
    decisions = {(r["diffusion_step"], r["block_id"]): r["decision"] for r in records}
    scalar_correctness = {k: v for k, v in correctness.items() if not isinstance(v, (dict, list))}
    return dict(
        run=str(root), status=status["status"], exit=read(root, "native_exit.json"),
        scope=status["scope"], scheduler_updates=result["scheduler_updates"],
        complete_generation=result["scheduler_updates"] == 49,
        backend=status["backend"], actual_sparse_mainloop=status.get("actual_sparse_mainloop"),
        native_sparse_calls=status.get("native_sparse_calls"), commit=status["runtime_commit"],
        sparse_precision="BF16" if status["backend"] in ("hopper_native","hopper_cudnn") else "FP16 historical inner operands",
        dense_sdpa_dispatches=status.get("dense_sdpa_dispatches", {}),
        preparation=status.get("hopper_preparation", status.get("preparation")),
        prefix_backend=status.get("prefix_sdpa_backend"),
        denoise_wall_s=profile["denoise_wall_s"],
        attention_core_cuda_s_by_rank=[{k: v for k, v in r["attention_cuda_s"].items() if k.endswith(":core")}
                                      for r in ranks],
        peak_allocated_GiB_by_rank=[r["peak_allocated_GiB"] for r in ranks],
        hr_grid=hr_grid, lr_grid=lr_grid,
        actual_lr_video_token_fraction=math.prod(lr_grid) / math.prod(hr_grid),
        inherited_spatial_token_ratio_label=evidence.get("spatial_token_ratio"),
        ratio_note="actual grid determines geometry; inherited ratio label is not the measured token fraction",
        decisions=dict(Counter(decisions.values())), steps=steps, forward_wall_s=forwards,
        correctness=scalar_correctness, final_hash=result.get("final_hash"),
        initial_hash=evidence.get("initial_hash"),
        comparisons_note="pilot wall includes warmup, verification, rejects/replay and synchronization; not a full-generation speedup"), config, decisions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    runs = [summarize(path.resolve(strict=True)) for path in args.runs]
    report = {"runs": [r[0] for r in runs], "comparisons_to_first": []}
    first, first_config, first_decisions = runs[0]
    for current, config, decisions in runs[1:]:
        mismatches = sorted(k for k in first_config.keys() | config.keys()
                            if first_config.get(k) != config.get(k))
        common = first_decisions.keys() & decisions.keys()
        report["comparisons_to_first"].append(dict(
            reference=first["run"], candidate=current["run"],
            config_differences=mismatches, matched_decisions=sum(first_decisions[k] == decisions[k] for k in common),
            compared_decisions=len(common), initial_hash_equal=first["initial_hash"] == current["initial_hash"],
            final_hash_equal=first["final_hash"] == current["final_hash"],
            precision_equal=first["sparse_precision"] == current["sparse_precision"],
            pilot_wall_reference_over_candidate=first["denoise_wall_s"] / current["denoise_wall_s"],
            not_formal_generation_speedup=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"runs": [{k: r[k] for k in ("run", "denoise_wall_s", "decisions", "native_sparse_calls")}
                              for r in report["runs"]], "comparisons": report["comparisons_to_first"]}))


if __name__ == "__main__":
    main()
