#!/usr/bin/env python3
"""Run one MiniMax-H3 compressed-weight quality candidate on supported GPUs.

The runner combines SolEngine's pruned-FP8 DiT loader with its lossless
Ulysses packed-QKV exchange.  Every candidate uses the same checkpoint,
conditioning, model fusions, sequence sharding and decode path; only the
post-Ulysses attention callable changes. Both SM89 and SM120 use the same Q64
pure-INT8 policy; runtime dispatch selects the architecture-owned kernel.

The bundled SolEngine runtime snapshot is imported read-only. Persistent
artifacts go to the requested output directory; compilation and runtime caches
default to ``/dev/shm``.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import math
import os
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from anemoi.layers.attention.api import SparseConfig
from anemoi.models.minimax_h3.resources import CHECKPOINT_BYTES, CHECKPOINT_SHA256
from anemoi.models.minimax_h3.runtime import delivery_contract

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RESOURCE_ROOT = Path(
    os.environ.get("ANEMOI_MINIMAX_H3_ROOT", REPO_ROOT / "models/minimax-h3")
)
DEFAULT_SOL_ROOT = PACKAGE_ROOT / "solengine"
DEFAULT_DIFFUSERS = Path(
    os.environ.get("H3_DIFFUSERS_CHECKOUT", DEFAULT_RESOURCE_ROOT / "diffusers")
)
DEFAULT_MODEL_ROOT = Path(os.environ.get("H3_MODEL_ROOT", DEFAULT_RESOURCE_ROOT / "model"))
DEFAULT_CHECKPOINT = Path(
    os.environ.get(
        "H3_DIT_CHECKPOINT",
        DEFAULT_RESOURCE_ROOT
        / "checkpoint/diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors",
    )
)
DEFAULT_CONDITIONING = PACKAGE_ROOT / "assets/official-example-1.pt"
DEFAULT_MPA_CONFIG = REPO_ROOT / "examples/minimax-h3/mpa-ragged2d-mixed.yaml"
PROMPT_SHA256 = "98f36b879692095e099ae824c18d9e93e7006a490e082fd474a5f531769dcf06"
BENCHMARK_SCHEMA = "anemoi.benchmark.minimax_h3.v3"
LONG_SEQUENCE_OFFLOAD_TOKENS = 65536
PROMPTS = {
    "official-example-1": (DEFAULT_CONDITIONING, PROMPT_SHA256),
}


def load_prompt_registry(path: Path) -> dict[str, tuple[Path, str]]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError("prompt registry must be a JSON object")
    prompts: dict[str, tuple[Path, str]] = {}
    for prompt_id, spec in payload.items():
        if not isinstance(prompt_id, str) or not prompt_id:
            raise TypeError("prompt registry IDs must be non-empty strings")
        if not isinstance(spec, dict) or set(spec) != {"path", "sha256"}:
            raise TypeError(f"prompt registry entry {prompt_id!r} must contain path and sha256")
        conditioning = Path(spec["path"]).expanduser()
        if not conditioning.is_absolute():
            conditioning = path.parent / conditioning
        conditioning = conditioning.resolve()
        if not conditioning.is_file():
            raise FileNotFoundError(f"conditioning does not exist: {conditioning}")
        sha256 = spec["sha256"]
        if (
            not isinstance(sha256, str)
            or len(sha256) != 64
            or any(char not in "0123456789abcdefABCDEF" for char in sha256)
        ):
            raise ValueError(f"prompt registry entry {prompt_id!r} has an invalid SHA256")
        prompts[prompt_id] = (conditioning, sha256.lower())
    return prompts


MPA_MAINLINE_CANDIDATE = "mpa-ragged2d-mixed"
_FROZEN_SPARSE_CONFIG = SparseConfig()
_MPA_PROFILES: dict[str, dict[str, Any]] = {
    MPA_MAINLINE_CANDIDATE: {
        "video_sparsity_ratio": _FROZEN_SPARSE_CONFIG.sparsity_ratio,
        "query_block_size": _FROZEN_SPARSE_CONFIG.query_block_size,
        "maxpool_weight": _FROZEN_SPARSE_CONFIG.maxpool_weight,
        "layer_sparsity_bands": _FROZEN_SPARSE_CONFIG.layer_sparsity_bands,
        "average_sparse_layer_sparsity_ratio": 0.80,
        "precision": {
            "nvfp4": 0.0,
            "int8": 1.0,
            "mxfp8": 0.0,
            "fp16": 0.0,
        },
        "prefix_kv_precision": "int8",
        "prefix_query_precision": "int8",
        "diag_jensen": False,
        "enable_anchors": False,
        "smooth_k": False,
        "route_note": "Mean pooled-QK routing with exact per-head global top-k",
        "tile_note": (
            "compact exact cover at logical capacity 64; arbitrary "
            "positive latent grids execute through physical Q64xK64"
        ),
        "skip_compensation": "unselected blocks are dropped",
    }
}
CANDIDATES = ("dense", "official-sol", MPA_MAINLINE_CANDIDATE)
_STABLE_MPA_CONFIG_KEYS = {
    "dense_first_layers",
    "dense_first_steps",
    "fp16_ratio",
    "int8_ratio",
    "nvfp4_ratio",
    "prefix_kv_precision",
    "prefix_query_precision",
    "query_block_size",
    "layer_sparsity_bands",
    "maxpool_weight",
    "sparsity_ratio",
}
_EXPERIMENTAL_MPA_CONFIG_KEYS = _STABLE_MPA_CONFIG_KEYS | {
    "draftmap_proxy",
    "fp8_ratio",
    "mxfp8_ratio",
    "layer_precision_bands",
    "layer_draftmap_bands",
    "diag_jensen",
    "enable_anchors",
    "smooth_k",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate",
        choices=CANDIDATES,
        default=MPA_MAINLINE_CANDIDATE,
        help=(
            "attention candidate; SM89 and SM120 share the Q64 pure-INT8 "
            "production policy with compact ragged 2-D routing"
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sol-root", type=Path, default=DEFAULT_SOL_ROOT)
    parser.add_argument("--diffusers-src", type=Path, default=DEFAULT_DIFFUSERS)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--conditioning", type=Path)
    parser.add_argument("--prompt-id", default="official-example-1")
    parser.add_argument("--prompt-registry", type=Path)
    parser.add_argument(
        "--fp8-ratio",
        type=float,
        help="legacy SM89 low-phase ratio (symmetric INT8 Q/K and E4M3 V)",
    )
    parser.add_argument(
        "--fp16-ratio",
        type=float,
        help="retained sparse blocks assigned to the exact FP16 rescue phase",
    )
    parser.add_argument(
        "--mpa-config",
        type=Path,
        default=DEFAULT_MPA_CONFIG,
        help="YAML file containing the MPA sparsity, precision, and dense schedule",
    )
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--width", type=int, default=1344)
    parser.add_argument("--num-frames", type=int, default=124)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--steps",
        type=int,
        default=50,
        help=(
            "50 for the quality workload; 12 exercises sparse MPA after the "
            "dense-first interval; 2 checks only load and memory"
        ),
    )
    parser.add_argument("--no-decode", action="store_true")
    parser.add_argument(
        "--decode-only",
        action="store_true",
        help="decode an already completed denoised_state.pt without torchrun",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="print the resolved candidate without initializing CUDA/distributed",
    )
    return parser


def _read_mpa_yaml(path: Path, allowed: set[str], schema: str) -> dict[str, Any]:
    path = path.resolve()
    try:
        payload = yaml.safe_load(path.read_text())
    except FileNotFoundError:
        raise FileNotFoundError(f"MPA config does not exist: {path}") from None
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid MPA YAML config {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise TypeError("MPA config must be a YAML mapping")
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(f"unknown MPA config keys in {schema} MPA config: {unknown}")
    return payload


def _read_mpa_config(path: Path) -> dict[str, Any]:
    """Read the release-facing schema shared with the public config objects."""

    payload = _read_mpa_yaml(path, _STABLE_MPA_CONFIG_KEYS, "stable")
    if payload.get("prefix_kv_precision", "int8") not in (
        "nvfp4",
        "int8",
        "fp16",
    ):
        raise ValueError("prefix_kv_precision must be nvfp4, int8, or fp16")
    if payload.get("prefix_query_precision", "int8") not in ("int8", "fp16"):
        raise ValueError("prefix_query_precision must be int8 or fp16")
    return payload


def _read_experimental_mpa_config(path: Path) -> dict[str, Any]:
    """Read the private schema used only for historical experiment replay."""

    return _read_mpa_yaml(path, _EXPERIMENTAL_MPA_CONFIG_KEYS, "experimental")


def _finite_ratio(value: Any, name: str, *, allow_one: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    result = float(value)
    in_range = 0.0 <= result <= 1.0 if allow_one else 0.0 <= result < 1.0
    if not math.isfinite(result) or not in_range:
        interval = "[0, 1]" if allow_one else "[0, 1)"
        raise ValueError(f"{name} must be finite and in {interval}")
    return result


def _apply_mpa_config(profile: dict[str, Any], config: dict[str, Any]) -> None:
    if "query_block_size" in config:
        if type(config["query_block_size"]) is not int or config["query_block_size"] not in (
            64,
            128,
        ):
            raise ValueError("query_block_size must be 64 or 128")
        profile["query_block_size"] = config["query_block_size"]
    if "prefix_kv_precision" in config:
        value = config["prefix_kv_precision"]
        if value not in ("auto", "fp16", "mxfp8", "nvfp4", "int8"):
            raise ValueError("prefix_kv_precision must be auto, fp16, mxfp8, nvfp4, or int8")
        profile["prefix_kv_precision"] = value
    if "prefix_query_precision" in config:
        value = config["prefix_query_precision"]
        if value not in ("auto", "fp16", "int8", "mxfp8", "nvfp4"):
            raise ValueError("prefix_query_precision must be auto, fp16, int8, mxfp8, or nvfp4")
        profile["prefix_query_precision"] = value
    if "draftmap_proxy" in config:
        value = config["draftmap_proxy"]
        if value not in ("mean", "k_tail_r1", "k_tail_r2"):
            raise ValueError("draftmap_proxy must be mean, k_tail_r1, or k_tail_r2")
        profile["draftmap_proxy"] = value
    if "layer_draftmap_bands" in config:
        bands = config["layer_draftmap_bands"]
        if not isinstance(bands, list):
            raise TypeError("layer_draftmap_bands must be an array")
        resolved_draftmap_bands: list[tuple[int, int, str]] = []
        previous_end = 0
        for band in bands:
            if not isinstance(band, list) or len(band) != 3:
                raise ValueError("each layer draftmap band must be [first,last,proxy]")
            first, last, proxy = band
            if (
                type(first) is not int
                or type(last) is not int
                or not 0 <= first < last <= 50
                or first < previous_end
            ):
                raise ValueError("layer draftmap bands must be sorted, disjoint, and within 0..50")
            if proxy not in ("mean", "k_tail_r1", "k_tail_r2"):
                raise ValueError("layer draftmap proxy must be mean, k_tail_r1, or k_tail_r2")
            resolved_draftmap_bands.append((first, last, proxy))
            previous_end = last
        profile["layer_draftmap_bands"] = tuple(resolved_draftmap_bands)
    query_block = int(profile.get("query_block_size", 64))
    if query_block == 128:
        profile["tile_note"] = (
            "per-frame compact logical capacity 128 with 126 real tokens; "
            "physical Q128xK64 execution"
        )

    native_phase_required = {"nvfp4_ratio", "int8_ratio", "fp16_ratio"}
    native_phase_requested = query_block == 128 or bool(
        {"nvfp4_ratio", "int8_ratio", "mxfp8_ratio"} & set(config)
    )
    if native_phase_requested:
        if "fp8_ratio" in config:
            raise ValueError("native phase configs use NVFP4/INT8/MXFP8/FP16, not fp8_ratio")
        if set(config) & native_phase_required != native_phase_required:
            raise ValueError(
                "native phase config must provide nvfp4_ratio, int8_ratio, and fp16_ratio"
            )
        nvfp4 = _finite_ratio(config["nvfp4_ratio"], "nvfp4_ratio", allow_one=True)
        int8 = _finite_ratio(config["int8_ratio"], "int8_ratio", allow_one=True)
        mxfp8 = _finite_ratio(config.get("mxfp8_ratio", 0.0), "mxfp8_ratio", allow_one=True)
        fp16 = _finite_ratio(config["fp16_ratio"], "fp16_ratio", allow_one=True)
        if int8 > 0.0 and mxfp8 > 0.0:
            raise ValueError("INT8 and MXFP8 are alternative middle phases")
        if not math.isclose(nvfp4 + int8 + mxfp8 + fp16, 1.0, abs_tol=1e-6):
            raise ValueError("NVFP4/INT8/MXFP8/FP16 ratios must sum to one")
        profile["precision"] = {
            "nvfp4": nvfp4,
            "int8": int8,
            "mxfp8": mxfp8,
            "fp16": fp16,
        }
    elif ("fp8_ratio" in config) != ("fp16_ratio" in config):
        raise ValueError("MPA config must provide fp8_ratio and fp16_ratio together")
    elif "fp8_ratio" in config:
        fp8 = _finite_ratio(config["fp8_ratio"], "fp8_ratio")
        fp16 = _finite_ratio(config["fp16_ratio"], "fp16_ratio")
        if fp8 <= 0.0 or fp16 <= 0.0 or not math.isclose(fp8 + fp16, 1.0, abs_tol=1e-6):
            raise ValueError("FP8/FP16 ratios must be positive and sum to one")
        profile["precision"] = {"fp8": fp8, "fp16": fp16}

    if "layer_precision_bands" in config:
        if "nvfp4" not in profile["precision"]:
            raise ValueError("layer_precision_bands require native phase precision")
        bands = config["layer_precision_bands"]
        if not isinstance(bands, list):
            raise TypeError("layer_precision_bands must be an array")
        resolved: list[tuple[int | float, ...]] = []
        previous_end = 0
        for band in bands:
            if not isinstance(band, list) or len(band) not in (5, 6):
                raise ValueError(
                    "each layer precision band must be [first,last,NVFP4,INT8,[MXFP8,]FP16]"
                )
            first, last, *ratios = band
            if (
                type(first) is not int
                or type(last) is not int
                or not 0 <= first < last <= 50
                or first < previous_end
            ):
                raise ValueError("layer precision bands must be sorted and disjoint")
            values = tuple(
                _finite_ratio(value, "layer precision ratio", allow_one=True) for value in ratios
            )
            if len(values) == 3:
                values = (values[0], values[1], 0.0, values[2])
            if not math.isclose(sum(values), 1.0, abs_tol=1e-6):
                raise ValueError("layer precision ratios must sum to one")
            if values[1] > 0.0 and values[2] > 0.0:
                raise ValueError("INT8 and MXFP8 are alternative middle phases")
            resolved.append((first, last, *values))
            previous_end = last
        profile["layer_precision_bands"] = tuple(resolved)

    if "sparsity_ratio" in config:
        profile["video_sparsity_ratio"] = _finite_ratio(config["sparsity_ratio"], "sparsity_ratio")

    for name in ("dense_first_steps", "dense_first_layers"):
        if name not in config:
            continue
        value = config[name]
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
        profile[name] = value
    if int(profile.get("dense_first_layers", 2)) > 50:
        raise ValueError("dense_first_layers cannot exceed 50")

    if "diag_jensen" in config:
        if type(config["diag_jensen"]) is not bool:
            raise TypeError("diag_jensen must be a boolean")
        profile["diag_jensen"] = config["diag_jensen"]

    if "maxpool_weight" in config:
        profile["maxpool_weight"] = _finite_ratio(
            config["maxpool_weight"], "maxpool_weight", allow_one=True
        )

    if "enable_anchors" in config:
        if type(config["enable_anchors"]) is not bool:
            raise TypeError("enable_anchors must be a boolean")
        profile["enable_anchors"] = config["enable_anchors"]

    if "smooth_k" in config:
        if type(config["smooth_k"]) is not bool:
            raise TypeError("smooth_k must be a boolean")
        profile["smooth_k"] = config["smooth_k"]

    if "layer_sparsity_bands" in config:
        bands = config["layer_sparsity_bands"]
        if not isinstance(bands, list):
            raise TypeError("layer_sparsity_bands must be an array")
        resolved_bands: list[tuple[int, int, float]] = []
        previous_end = 0
        for band in bands:
            if not isinstance(band, list) or len(band) != 3:
                raise ValueError("each layer sparsity band must be [first, last, sparsity]")
            first, last, sparsity = band
            if (
                type(first) is not int
                or type(last) is not int
                or not 0 <= first < last <= 50
                or first < previous_end
            ):
                raise ValueError("layer sparsity bands must be sorted, disjoint, and within 0..50")
            resolved_bands.append((first, last, _finite_ratio(sparsity, "band sparsity")))
            previous_end = last
        profile["layer_sparsity_bands"] = tuple(resolved_bands)

    k_tail_enabled = profile.get("draftmap_proxy", "mean") in (
        "k_tail_r1",
        "k_tail_r2",
    ) or any(
        proxy in ("k_tail_r1", "k_tail_r2")
        for _, _, proxy in profile.get("layer_draftmap_bands", ())
    )
    if k_tail_enabled and (query_block != 64 or "nvfp4" not in profile.get("precision", {})):
        raise ValueError("K-tail requires portable Q64 native phases")
    if k_tail_enabled and profile.get("diag_jensen", False):
        raise ValueError("K-tail cannot be combined with diag_jensen")
    maxpool_weight = float(profile.get("maxpool_weight", _FROZEN_SPARSE_CONFIG.maxpool_weight))
    if maxpool_weight != 0.0 and (
        profile.get("diag_jensen", False) or k_tail_enabled
    ):
        raise ValueError(
            "maxpool_weight cannot be combined with diag_jensen or K-tail"
        )
    if maxpool_weight != 0.0:
        profile["route_note"] = (
            "Mean/MaxPool probability fusion "
            f"(maxpool_weight={maxpool_weight:g}) with exact per-head global top-k"
        )
    elif k_tail_enabled:
        profile["route_note"] = (
            "native Mean-Q/K-tail probability on configured SM120 Q64 layers; "
            "exact per-head global top-k; missing same-frame ragged adjacency "
            "anchors replace the weakest lowest-precision selections"
        )
    else:
        profile["route_note"] = "Mean pooled-QK routing with exact per-head global top-k"

    base = float(profile["video_sparsity_ratio"])
    per_layer = [base] * 50
    for first, last, sparsity in profile.get("layer_sparsity_bands", ()):
        per_layer[first:last] = [float(sparsity)] * (last - first)
    first_sparse_layer = int(profile.get("dense_first_layers", 2))
    sparse_layers = per_layer[first_sparse_layer:]
    profile["average_sparse_layer_sparsity_ratio"] = (
        round(sum(sparse_layers) / len(sparse_layers), 12) if sparse_layers else 0.0
    )


def _resolved_candidate(
    name: str,
    fp8_ratio: float | None = None,
    fp16_ratio: float | None = None,
    mpa_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if name not in CANDIDATES:
        raise ValueError(f"unknown candidate {name!r}")
    if (fp8_ratio is None) != (fp16_ratio is None):
        raise ValueError("--fp8-ratio and --fp16-ratio must be provided together")
    if fp8_ratio is not None:
        assert fp16_ratio is not None
        if (
            not math.isfinite(fp8_ratio)
            or not math.isfinite(fp16_ratio)
            or min(fp8_ratio, fp16_ratio) <= 0.0
            or fp16_ratio <= 0.0
            or not math.isclose(fp8_ratio + fp16_ratio, 1.0, abs_tol=1e-6)
        ):
            raise ValueError("FP8/FP16 ratios must be finite, positive, and sum to one")
    if name == "dense":
        if mpa_config is not None:
            raise ValueError("--mpa-config is only valid for MPA")
        if fp8_ratio is not None:
            raise ValueError("precision overrides are only valid for MPA")
        return {"kind": "dense"}
    if name == "official-sol":
        if mpa_config is not None:
            raise ValueError("--mpa-config is only valid for MPA")
        if fp8_ratio is not None:
            raise ValueError("official Sol is pinned to its published precision policy")
        return {
            "kind": "official-sol",
            "tau": 1.0,
            "threshold_type": "diag",
            "dense_first_steps": 10,
            "dense_first_layers": 2,
            "sink_mode": "prefix",
        }
    profile = dict(_MPA_PROFILES[name])
    _apply_mpa_config(profile, mpa_config or {})
    if fp8_ratio is not None:
        assert fp16_ratio is not None
        if int(profile.get("query_block_size", 64)) != 64:
            raise ValueError("FP8 CLI overrides apply only to Q64")
        profile["precision"] = {
            "fp8": float(fp8_ratio),
            "fp16": float(fp16_ratio),
        }
    return {
        "kind": "mpa",
        "precision": profile.pop(
            "precision",
            {"nvfp4": 0.0, "int8": 1.0, "mxfp8": 0.0, "fp16": 0.0},
        ),
        "dense_first_steps": 10,
        "dense_first_layers": 2,
        "scheduled_dense": "original-dtype torch SDPA",
        "prefix_query_overwrite": (
            "native dense-sequential INT8"
            if profile.get("prefix_query_precision", "int8") == "int8"
            else "original-dtype torch SDPA"
        ),
        "prefix_kv_precision": profile.pop("prefix_kv_precision", "int8"),
        "prefix_query_precision": profile.pop("prefix_query_precision", "int8"),
        **profile,
    }


def _prepend(path: Path) -> None:
    value = str(path.resolve())
    while value in sys.path:
        sys.path.remove(value)
    sys.path.insert(0, value)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _python_tree_sha256(root: Path) -> str:
    """Hash Python source paths and bytes for reproducible provider provenance."""

    digest = hashlib.sha256()
    paths = sorted(path for path in root.rglob("*.py") if path.is_file())
    if not paths:
        raise FileNotFoundError(f"Python source tree is empty: {root}")
    for path in paths:
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "little"))
        digest.update(relative)
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _attention_precision_note(candidate: dict[str, Any]) -> str:
    kind = candidate["kind"]
    if kind == "dense":
        return (
            "Dense attention uses original-dtype torch SDPA. Model weights are common pruned FP8."
        )
    if kind == "official-sol":
        return (
            "Sol-Attn uses its BF16 Triton sparse kernel and exact BF16 prefix handling. "
            "Model weights are common pruned FP8."
        )
    phase_ratios = "/".join(
        f"{name.upper()}={float(ratio):g}" for name, ratio in candidate.get("precision", {}).items()
    )
    prefix_query = str(candidate.get("prefix_query_precision", "int8")).upper()
    prefix_kv = str(candidate.get("prefix_kv_precision", "int8")).upper()
    return (
        "Scheduled dense calls use original-dtype torch SDPA. Sparse-call "
        f"prefix queries use {prefix_query}; prefix K/V uses {prefix_kv}; "
        f"retained video blocks use {phase_ratios}. Model weights are common "
        "pruned FP8."
    )


def _tensor_sha256(tensor) -> str:
    import torch

    value = tensor.detach().cpu().contiguous().view(-1).view(torch.uint8)
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


def _state_value(state, name: str):
    value = getattr(state, name, None)
    if value is None and hasattr(state, "get"):
        value = state.get(name)
    return value


def _configure_cuda_driver_link(cache_root: Path) -> None:
    """Expose 64-bit libcuda linker names for Triton's runtime helper build."""

    library_paths = [
        Path(item) for item in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if item
    ]
    library_paths.extend(
        (
            Path("/lib/x86_64-linux-gnu"),
            Path("/usr/lib/x86_64-linux-gnu"),
            Path("/usr/lib64"),
            Path("/lib64"),
        )
    )
    driver = next(
        (
            directory / "libcuda.so.1"
            for directory in library_paths
            if (directory / "libcuda.so.1").is_file()
        ),
        None,
    )
    if driver is None:
        return

    link_root = cache_root / "driver-lib"
    link_root.mkdir(parents=True, exist_ok=True)
    for name in ("libcuda.so", "libcuda.so.1"):
        link = link_root / name
        if link.is_symlink() and link.resolve() != driver.resolve():
            link.unlink()
        if not link.exists():
            link.symlink_to(driver.resolve())
    os.environ.setdefault("TRITON_LIBCUDA_PATH", str(link_root))


def _enable_long_sequence_group_offload(
    transformer: Any, sequence_tokens: int
) -> dict[str, Any] | None:
    if sequence_tokens <= LONG_SEQUENCE_OFFLOAD_TOKENS:
        return None
    config = {
        "onload_device": "cuda",
        "offload_device": "cpu",
        "offload_type": "block_level",
        "num_blocks_per_group": 1,
        "non_blocking": False,
        "use_stream": False,
    }
    transformer.enable_group_offload(**config)
    return config


def _configure_environment(args: argparse.Namespace) -> tuple[Path, Path]:
    gb10 = args.sol_root.resolve() / "models/minimax_h3/gb10_fp8"
    optimized = args.sol_root.resolve() / "models/minimax_h3/optimized"
    required = (
        gb10 / "build.py",
        optimized / "ulysses_custom.py",
        args.diffusers_src.resolve() / "src/diffusers/__init__.py",
        args.model_root.resolve() / "transformer/config.json",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"required local sources are missing: {missing}")

    os.environ.setdefault("H3_BENCH_ROOT", str(REPO_ROOT))
    os.environ.setdefault("H3_SOL_ROOT", str(args.sol_root.resolve()))
    os.environ.setdefault("H3_SOL_GB10", str(gb10))
    os.environ.setdefault("H3_DIFFUSERS_SRC", str(args.diffusers_src.resolve() / "src"))
    os.environ.setdefault("H3_MODEL_ROOT", str(args.model_root.resolve()))
    os.environ.setdefault("H3_DIT_CHECKPOINT", str(args.checkpoint.resolve()))
    os.environ.setdefault(
        "H3_SOL_ATTN_ROOT", str(args.sol_root.resolve() / "techniques/sparse_backends")
    )
    local_rank = os.environ.get("LOCAL_RANK", "0")
    temporary_root = Path(os.environ.get("TMPDIR", "/tmp"))
    cache_root = temporary_root / f"anemoi-mpa-{os.getuid()}"
    _configure_cuda_driver_link(cache_root)
    os.environ.setdefault("HF_HOME", str(cache_root / "hf"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(cache_root / f"triton-rank{local_rank}"))
    os.environ.setdefault(
        "TORCHINDUCTOR_CACHE_DIR",
        str(cache_root / f"inductor-rank{local_rank}"),
    )
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_root / "xdg"))
    os.environ.setdefault("TMPDIR", str(temporary_root))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

    _prepend(REPO_ROOT)
    _prepend(args.diffusers_src.resolve() / "src")
    _prepend(args.sol_root.resolve() / "techniques/sparse_backends")
    _prepend(gb10)
    return gb10, optimized


def _import_benchmark_support():
    return importlib.import_module("anemoi.models.minimax_h3.runtime")


def _warm_sparse_provider(
    candidate: dict[str, Any],
    local_heads: int,
    *,
    prefix_tokens: int,
    sequence_tokens: int,
    video_shape: tuple[int, int, int],
) -> None:
    """Compile the candidate's full-sequence operator before loading the DiT."""

    if candidate["kind"] == "dense":
        return
    import torch

    generator = torch.Generator(device="cuda").manual_seed(20260811)
    # Keep the synthetic compiler warm-up on the canonical flat-QKV fallback
    # path.  A split [S,H,3D] allocation is reserved for the live H3 handoff:
    # it is recognized as that private packed layout and must be accompanied by
    # the live transformer's scoped layout token.  Standalone dense tensors
    # exercise the same full-sequence kernels without impersonating that owner.
    q, k, v = (
        torch.randn(
            sequence_tokens,
            local_heads,
            128,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        for _ in range(3)
    )
    if candidate["kind"] == "official-sol":
        from sol_attn import sol_attn

        output = sol_attn(
            q.unsqueeze(0).contiguous(),
            k.unsqueeze(0).contiguous(),
            v.unsqueeze(0).contiguous(),
            tau=1.0,
            thresh_type="diag",
            sink_start=0,
            sink_tokens=prefix_tokens,
        )
    else:
        attention = _make_mpa_attention(
            candidate,
            prefix_tokens=prefix_tokens,
            video_shape=video_shape,
        )
        os.environ["ANEMOI_MPA_WARMUP_SYNC"] = "1"
        try:
            output = attention.mpa(q, k, v, layer=2)
        finally:
            os.environ.pop("ANEMOI_MPA_WARMUP_SYNC", None)
    torch.cuda.synchronize()
    del output, q, k, v
    gc.collect()
    torch.cuda.empty_cache()


def _make_mpa_attention(
    candidate: dict[str, Any],
    *,
    prefix_tokens: int,
    video_shape: tuple[int, int, int],
):
    from anemoi.models.minimax_h3 import H3MPAAttention, H3MPAConfig

    precision = candidate.get(
        "precision",
        {"nvfp4": 0.0, "int8": 1.0, "mxfp8": 0.0, "fp16": 0.0},
    )
    query_block = int(candidate.get("query_block_size", 64))
    return H3MPAAttention(
        H3MPAConfig(
            video_shape=video_shape,
            prefix_tokens=prefix_tokens,
            sparsity_ratio=float(candidate.get("video_sparsity_ratio", 0.8)),
            query_block_size=query_block,
            prefix_kv_precision=str(candidate.get("prefix_kv_precision", "int8")),
            prefix_query_precision=str(candidate.get("prefix_query_precision", "int8")),
            fp8_ratio=float(precision.get("fp8", 0.0)),
            nvfp4_ratio=float(precision.get("nvfp4", 0.0)),
            int8_ratio=float(precision.get("int8", 0.0)),
            mxfp8_ratio=float(precision.get("mxfp8", 0.0)),
            fp16_ratio=float(precision["fp16"]),
            dense_first_steps=int(candidate["dense_first_steps"]),
            dense_first_layers=int(candidate["dense_first_layers"]),
            layers_per_step=50,
            layer_sparsity_bands=tuple(
                tuple(band) for band in candidate.get("layer_sparsity_bands", ())
            ),
            layer_precision_bands=tuple(
                tuple(band) for band in candidate.get("layer_precision_bands", ())
            ),
            draftmap_proxy=str(candidate.get("draftmap_proxy", "mean")),
            layer_draftmap_bands=tuple(
                tuple(band) for band in candidate.get("layer_draftmap_bands", ())
            ),
            diag_jensen=candidate.get("diag_jensen", False),
            enable_anchors=candidate.get("enable_anchors", False),
            smooth_k=candidate.get("smooth_k", False),
            strict=True,
            maxpool_weight=candidate.get("maxpool_weight", _FROZEN_SPARSE_CONFIG.maxpool_weight),
        )
    )


def _build_transformer(bench, checkpoint: Path, model_root: Path):
    import torch

    residency = bench._install_streamed_weight_only_fp8()
    from build import build_pruned_fp8_transformer

    config = json.loads((model_root / "transformer/config.json").read_text())
    started = time.perf_counter()
    transformer, info = build_pruned_fp8_transformer(
        str(checkpoint),
        config,
        device="cuda",
        fuse_qkv=False,
        quantizer="triton",
        fuse_adaln=True,
        fuse_rope=True,
        fuse_swiglu=True,
    )
    torch.cuda.synchronize()
    return transformer, {
        "wall_s_excluded": round(time.perf_counter() - started, 3),
        "resident_allocated_mib": round(torch.cuda.memory_allocated() / 2**20, 1),
        "loader": info,
        "weight_only_residency": residency,
    }


def _switch_to_optimized_modules(optimized: Path) -> None:
    """Avoid GB10/optimized modules with identical unqualified names colliding."""

    for name in ("adaln", "build", "cache_line", "fusion_install", "fusions", "relayout"):
        sys.modules.pop(name, None)
    _prepend(optimized)


def _install_post_ulysses(
    transformer,
    candidate: dict[str, Any],
    *,
    prefix_tokens: int,
    video_shape: tuple[int, int, int],
):
    import sol_attn_h3
    import ulysses_custom

    attention = None
    cleanup = []
    if candidate["kind"] == "official-sol":
        os.environ["SOL_ATTN_CORRECTNESS_GATE"] = "0"
        os.environ["SOL_ATTN_STRICT"] = "1"
        attention = sol_attn_h3.install(
            transformer,
            tau=1.0,
            thresh_type="diag",
            dense_steps=10,
            dense_layers=2,
            sink_mode="prefix",
        )
        cleanup.append(lambda: sol_attn_h3.uninstall(transformer))
    elif candidate["kind"] == "mpa":
        from anemoi.models.minimax_h3 import install_layout_observer

        attention = _make_mpa_attention(
            candidate,
            prefix_tokens=prefix_tokens,
            video_shape=video_shape,
        )
        handle = install_layout_observer(transformer, attention)
        cleanup.append(handle.remove)

    cleanup.append(
        ulysses_custom.install(
            transformer,
            packed=True,
            use_fusion=True,
            attention_fn=attention,
        )
    )
    return attention, cleanup


def _artifact_from_state(
    state,
    args: argparse.Namespace,
    *,
    prompt_sha256: str,
) -> dict[str, Any]:
    return {
        "artifact_schema": 1,
        "model_path": str(args.model_root.resolve()),
        "prompt_sha256": prompt_sha256,
        "seed": args.seed,
        "height": args.height,
        "width": args.width,
        "num_frames": args.num_frames,
        "steps": args.steps,
        "latents": _state_value(state, "latents").detach().float().cpu(),
        "audio_latents": _state_value(state, "audio_latents").detach().float().cpu(),
        **{
            name: _state_value(state, name)
            for name in (
                "num_condition_video_rows",
                "num_condition_audio_rows",
                "num_latent_frames",
                "latent_height",
                "latent_width",
                "num_audio_latents",
            )
        },
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=True) + "\n")


def _decode_existing(args: argparse.Namespace) -> int:
    import torch

    output_dir = args.output_dir.resolve()
    result_path = output_dir / "benchmark.json"
    artifact_path = output_dir / "denoised_state.pt"
    if not result_path.is_file() or not artifact_path.is_file():
        raise FileNotFoundError(
            "--decode-only requires benchmark.json and denoised_state.pt in output-dir"
        )
    results = json.loads(result_path.read_text())
    if results.get("candidate") != args.candidate:
        raise ValueError(f"saved candidate {results.get('candidate')!r} != {args.candidate!r}")
    if results.get("status") not in ("denoised", "complete"):
        raise ValueError(f"saved benchmark status is {results.get('status')!r}")
    artifact = torch.load(artifact_path, map_location="cpu", weights_only=True)
    bench = _import_benchmark_support()
    bench._decode_and_export(
        {args.candidate: artifact},
        results,
        output_dir,
        args.candidate,
    )
    decoded = Path(results["candidates"][args.candidate]["decode"]["output"])
    shutil.copy2(decoded, output_dir / "out.mp4")
    results["status"] = "complete"
    _write_json(result_path, results)
    return 0


def _main_distributed(args: argparse.Namespace, candidate: dict[str, Any]) -> int:
    import torch
    import torch.distributed as dist
    from diffusers.models._modeling_parallel import ContextParallelConfig

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world < 1:
        raise RuntimeError(f"world_size must be positive, got {world}")
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend="nccl",
        rank=rank,
        world_size=world,
        device_id=torch.device(f"cuda:{local_rank}"),
    )
    output_dir = args.output_dir.resolve()
    delivered_frames, duration_s = delivery_contract(args.num_frames)
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "artifacts").mkdir(exist_ok=True)
    dist.barrier()

    checkpoint_status = None
    source_provenance = None
    if rank == 0:
        if not args.checkpoint.is_file() or args.checkpoint.stat().st_size != CHECKPOINT_BYTES:
            raise RuntimeError(f"compressed checkpoint is incomplete: {args.checkpoint}")
        observed = _sha256(args.checkpoint)
        if observed != CHECKPOINT_SHA256:
            raise RuntimeError(f"compressed checkpoint SHA256 {observed} != {CHECKPOINT_SHA256}")
        checkpoint_status = observed
        source_provenance = {
            "sol_h3_integration_sha256": _sha256(
                args.sol_root.resolve() / "models/minimax_h3/optimized/sol_attn_h3.py"
            ),
            "sol_attn_python_tree_sha256": _python_tree_sha256(
                args.sol_root.resolve() / "techniques/sparse_backends/sol_attn"
            ),
            "runner_sha256": _sha256(Path(__file__).resolve()),
        }
    values = [checkpoint_status]
    dist.broadcast_object_list(values, src=0)

    conditioning = torch.load(args.conditioning, map_location="cpu", weights_only=True)
    expected_prompt_sha256 = args.expected_prompt_sha256
    prompt_sha256 = conditioning.get("prompt_sha256")
    if prompt_sha256 != expected_prompt_sha256:
        raise RuntimeError(
            "conditioning cache does not match --prompt-id: "
            f"{prompt_sha256!r} != {expected_prompt_sha256!r}"
        )
    prompt_embeds = conditioning["prompt_embeds"]
    text_token_tags = conditioning["text_token_tags"]
    text_tokens = int(prompt_embeds.shape[1])
    from diffusers.modular_pipelines.minimax_h3.packing import (
        MINIMAX_H3_AUDIO_CHANNELS,
        audio_latent_num_frames,
        video_latent_num_frames,
    )

    audio_tokens = int(audio_latent_num_frames(args.num_frames)) * int(MINIMAX_H3_AUDIO_CHANNELS)
    prefix_tokens = text_tokens + audio_tokens
    video_shape = (
        int(video_latent_num_frames(args.num_frames)),
        args.height // 32,
        args.width // 32,
    )
    sequence_tokens = prefix_tokens + math.prod(video_shape)

    transformer_config = json.loads(
        (args.model_root.resolve() / "transformer/config.json").read_text()
    )
    attention_heads = int(transformer_config["num_attention_heads"])
    if attention_heads % world:
        raise RuntimeError(
            f"MiniMax-H3 has {attention_heads} attention heads, which cannot be "
            f"evenly sharded across world_size={world}"
        )

    bench = _import_benchmark_support()
    _warm_sparse_provider(
        candidate,
        local_heads=attention_heads // world,
        prefix_tokens=prefix_tokens,
        sequence_tokens=sequence_tokens,
        video_shape=video_shape,
    )
    transformer, build = _build_transformer(bench, args.checkpoint, args.model_root)
    group_offload = _enable_long_sequence_group_offload(transformer, sequence_tokens)
    if group_offload is not None:
        torch.cuda.empty_cache()
    build["long_sequence_group_offload"] = group_offload
    build["post_offload_allocated_mib"] = round(torch.cuda.memory_allocated() / 2**20, 1)
    denoise_pipe = bench._build_denoise_pipe(transformer)

    _switch_to_optimized_modules(args.sol_root.resolve() / "models/minimax_h3/optimized")
    from cp_plan import MINIMAX_H3_CP_PLAN, assert_no_attention_mask

    assert_no_attention_mask(transformer)
    if world > 1:
        transformer.enable_parallelism(
            config=ContextParallelConfig(
                ulysses_degree=world,
                ulysses_anything=True,
            ),
            cp_plan=MINIMAX_H3_CP_PLAN,
        )
    attention, cleanup = _install_post_ulysses(
        transformer,
        candidate,
        prefix_tokens=prefix_tokens,
        video_shape=video_shape,
    )

    run_args = argparse.Namespace(
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        steps=args.steps,
        seed=args.seed,
    )
    torch.cuda.empty_cache()
    warm_inputs = bench._run_inputs(prompt_embeds, text_token_tags, run_args)
    warm_inputs["num_inference_steps"] = 2
    warm_started = time.perf_counter()
    warm_state = denoise_pipe(**warm_inputs)
    torch.cuda.synchronize()
    warm_wall = time.perf_counter() - warm_started
    del warm_state, warm_inputs
    gc.collect()
    torch.cuda.empty_cache()

    # A two-point scheduler request performs only one DiT evaluation, so the
    # timestep-direction observers cannot infer a subsequent request boundary
    # from a reversal.  Reinstalling the callable gives the measured request a
    # fresh step-0 clock while retaining all compiled kernels and model fusions.
    if attention is not None:
        for undo in reversed(cleanup):
            undo()
        del attention, cleanup
        attention, cleanup = _install_post_ulysses(
            transformer,
            candidate,
            prefix_tokens=prefix_tokens,
            video_shape=video_shape,
        )

    transfer_timer = bench.OffloadTransferTimer(transformer) if group_offload is not None else None
    if transfer_timer is not None:
        transfer_timer.install()
    timer = bench.EvalTimer(transformer, excluded=transfer_timer)
    timer.install()
    torch.cuda.reset_peak_memory_stats()
    run_inputs = bench._run_inputs(prompt_embeds, text_token_tags, run_args)
    dist.barrier()
    started = time.perf_counter()
    state = denoise_pipe(**run_inputs)
    torch.cuda.synchronize()
    dist.barrier()
    wall_s = time.perf_counter() - started
    timer.remove()
    if transfer_timer is not None:
        transfer_timer.remove()
    samples = timer.samples_ms()
    resident_samples = timer.resident_samples_ms()
    excluded_samples = timer.excluded_samples_ms()
    artifact = _artifact_from_state(state, args, prompt_sha256=prompt_sha256)
    if attention is not None:
        if candidate["kind"] == "official-sol":
            attention._close_request()
        else:
            attention.close_request()
    local = {
        "rank": rank,
        "warmup_wall_s_excluded": round(warm_wall, 3),
        "resident_denoise_wall_s": round(wall_s, 3),
        "transformer_gpu_s": round(sum(samples) / 1000.0, 3),
        "transformer_resident_gpu_s": round(sum(resident_samples) / 1000.0, 3),
        "offload_transfer_gpu_s_excluded": round(sum(excluded_samples) / 1000.0, 3),
        "timing_scope": (
            "transformer CUDA span minus synchronous group-offload transfer spans"
            if transfer_timer is not None
            else "transformer CUDA span; no offload"
        ),
        "per_eval_gpu_ms": [round(value, 3) for value in samples],
        "per_eval_resident_gpu_ms": [round(value, 3) for value in resident_samples],
        "per_eval_offload_transfer_gpu_ms_excluded": [
            round(value, 3) for value in excluded_samples
        ],
        "dit_evals": len(samples),
        "per_eval_gpu_ms_p50": round(statistics.median(samples), 3),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "video_latent_sha256": _tensor_sha256(artifact["latents"]),
        "audio_latent_sha256": _tensor_sha256(artifact["audio_latents"]),
        "attention_stats": attention.stats() if attention is not None else None,
    }
    per_rank: list[Any] = [None] * world
    dist.all_gather_object(per_rank, local)

    results = None
    if rank == 0:
        assert source_provenance is not None
        latent_path = output_dir / "denoised_state.pt"
        torch.save(artifact, latent_path)
        consistent = (
            len({item["video_latent_sha256"] for item in per_rank}) == 1
            and len({item["audio_latent_sha256"] for item in per_rank}) == 1
        )
        if not consistent:
            raise RuntimeError("Ulysses ranks produced different gathered latent states")
        results = {
            "schema": BENCHMARK_SCHEMA,
            "status": "denoised",
            "candidate": args.candidate,
            "candidate_policy": candidate,
            "workload": {
                "resolution": [args.width, args.height],
                "generated_frames": args.num_frames,
                "delivered_frames": delivered_frames,
                "duration_s": duration_s,
                "fps": 24,
                "steps": args.steps,
                "dit_evals": args.steps - 1,
                "seed": args.seed,
                "prompt_id": args.prompt_id,
                "prompt_sha256": prompt_sha256,
                "text_tokens": text_tokens,
                "prefix_tokens": prefix_tokens,
                "sequence_tokens": sequence_tokens,
                "video_shape": list(video_shape),
                "world_size": world,
            },
            "fairness": {
                "same_pruned_fp8_dit": True,
                "same_conditioning": True,
                "same_ulysses_degree": world,
                "same_lossless_stack": [
                    "streamed_weight_only_fp8",
                    "triton_fp8_activation_quantizer",
                    "fused_adaln",
                    "fused_rope",
                    "fused_swiglu",
                    "packed_qkv_ulysses",
                ],
                "attention_precision_note": _attention_precision_note(candidate),
            },
            "provenance": {
                "checkpoint": str(args.checkpoint.resolve()),
                "checkpoint_bytes": CHECKPOINT_BYTES,
                "checkpoint_sha256": values[0],
                "conditioning": str(args.conditioning.resolve()),
                "conditioning_prompt_sha256": prompt_sha256,
                "sol_root": str(args.sol_root.resolve()),
                "diffusers_src": str(args.diffusers_src.resolve()),
                "anemoi_root": str(REPO_ROOT),
                **source_provenance,
            },
            "transformer_build": build,
            "per_rank": per_rank,
            "rank_outputs_bit_identical": consistent,
            "candidates": {
                args.candidate: {
                    "policy": candidate,
                    "resident_denoise_wall_s": max(
                        item["resident_denoise_wall_s"] for item in per_rank
                    ),
                    "transformer_gpu_s_rank0": per_rank[0]["transformer_gpu_s"],
                    "dit_evals": per_rank[0]["dit_evals"],
                    "memory": {
                        "peak_allocated_mib_per_rank": [
                            item["peak_allocated_mib"] for item in per_rank
                        ]
                    },
                    "latent_artifact": str(latent_path),
                }
            },
        }
        _write_json(output_dir / "benchmark.json", results)
        _write_json(
            output_dir / "run_config.json",
            {
                "candidate": args.candidate,
                "candidate_policy": candidate,
                "world_size": world,
                "ulysses_degree": world,
                "decode": not args.no_decode,
                "prompt_id": args.prompt_id,
                "prompt_sha256": prompt_sha256,
                "prefix_tokens": prefix_tokens,
                "sequence_tokens": sequence_tokens,
                "video_shape": list(video_shape),
                "resolution": [args.width, args.height],
                "generated_frames": args.num_frames,
                "delivered_frames": delivered_frames,
                "duration_s": duration_s,
                "seed": args.seed,
            },
        )

    for undo in reversed(cleanup):
        undo()
    # Python keeps a ``for`` target alive after the loop.  The official-Sol
    # uninstall closure captures ``transformer``; retaining that last target
    # therefore kept the full DiT resident and made the following VAE load OOM.
    del undo
    del timer, cleanup, attention
    del state, run_inputs, denoise_pipe, transformer, prompt_embeds, text_token_tags
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    dist.barrier()
    dist.destroy_process_group()

    if rank != 0:
        return 0
    assert results is not None
    if not args.no_decode:
        bench._decode_and_export(
            {args.candidate: artifact},
            results,
            output_dir,
            args.candidate,
        )
        decoded = Path(results["candidates"][args.candidate]["decode"]["output"])
        shutil.copy2(decoded, output_dir / "out.mp4")
    results["status"] = "complete"
    _write_json(output_dir / "benchmark.json", results)
    return 0


def main() -> int:
    args = _parser().parse_args()
    prompts = dict(PROMPTS)
    if args.prompt_registry is not None:
        local_prompts = load_prompt_registry(args.prompt_registry.resolve())
        protected = sorted(set(PROMPTS) & set(local_prompts))
        if protected:
            raise ValueError(f"prompt registry cannot replace built-in prompts: {protected}")
        prompts.update(local_prompts)
    try:
        default_conditioning, args.expected_prompt_sha256 = prompts[args.prompt_id]
    except KeyError:
        raise ValueError(f"unknown --prompt-id {args.prompt_id!r}") from None
    if args.conditioning is None:
        args.conditioning = default_conditioning
    if args.steps < 2:
        raise ValueError("--steps must be at least 2")
    if args.height <= 0 or args.width <= 0 or args.height % 32 or args.width % 32:
        raise ValueError("height/width must be positive multiples of 32")
    delivery_contract(args.num_frames)
    if args.decode_only and args.no_decode:
        raise ValueError("--decode-only and --no-decode are mutually exclusive")
    if args.steps != 50 and not args.no_decode:
        raise ValueError("non-50-step smokes require --no-decode")
    candidate = _resolved_candidate(
        args.candidate,
        args.fp8_ratio,
        args.fp16_ratio,
        _read_mpa_config(args.mpa_config) if args.candidate == MPA_MAINLINE_CANDIDATE else None,
    )
    if args.print_config:
        print(json.dumps({"candidate": args.candidate, "policy": candidate}, indent=2))
        return 0
    _configure_environment(args)
    if args.decode_only:
        return _decode_existing(args)
    return _main_distributed(args, candidate)


if __name__ == "__main__":
    raise SystemExit(main())
