"""Explicit, thread-local defaults for the validated Hopper BF16 execution path."""
from contextvars import ContextVar
from functools import lru_cache, wraps
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import sys

import torch

_PROFILE = ContextVar("anemoi_hopper_profile", default=False)
_DEFAULTS = {
    "ANEMOI_FP16_PREPARATION": "native",
    "ANEMOI_HOPPER_PREPARATION": "vector_fused",
    "ANEMOI_HOPPER_ROUTER": "retained_scatter_warp_pack",
    "ANEMOI_HOPPER_PREFIX_SCHEDULE": "after_prepare",
    "ANEMOI_PREFIX_SDPA_BACKEND": "fa4",
}
_LOG = logging.getLogger(__name__)


def runtime_option(name, default=None):
    """Environment overrides apply locally; never mutate process-global env."""
    return os.environ.get(name, _DEFAULTS.get(name, default) if _PROFILE.get() else default)


@lru_cache(maxsize=4)
def load_runtime_config(path):
    source = Path(path).expanduser().resolve(strict=True)
    record = json.loads(source.read_text())
    if record.get("schema_version") != 1 or record.get("architecture") != "sm_90a":
        raise RuntimeError("invalid Hopper runtime config; run scripts/configure_hopper.py")
    # Configs are immutable per installed build/run. Relative paths resolve
    # against the config, not the invoking process's working directory.
    for key in ("peripheral_manifest", "router_manifest", "fa4_root"):
        value = Path(record[key]).expanduser()
        record[key] = str((source.parent / value).resolve(strict=True) if not value.is_absolute() else value.resolve(strict=True))
    for kind in ("peripheral","router"):
        manifest=Path(record[kind+"_manifest"])
        expected=record["artifacts"][kind]["manifest_sha256"]
        if hashlib.sha256(manifest.read_bytes()).hexdigest()!=expected:
            raise RuntimeError(f"configured Hopper {kind} manifest changed")
    for name,expected in record["versions"].items():
        if importlib.metadata.version(name)!=expected:
            raise RuntimeError(f"Hopper dependency changed after configuration: {name}")
    return record


def runtime_config():
    path = os.environ.get("ANEMOI_HOPPER_CONFIG")
    if not path:
        return {}
    return load_runtime_config(path)


def artifact_path(kind):
    names = {"peripheral": "ANEMOI_HOPPER_PERIPHERAL_MANIFEST",
             "router": "ANEMOI_HOPPER_ROUTER_MANIFEST", "fa4": "ANEMOI_FA4_PREFIX_ROOT"}
    key = "fa4_root" if kind == "fa4" else kind + "_manifest"
    path = os.environ.get(names[kind]) or runtime_config().get(key)
    if not path:
        raise RuntimeError(f"{names[kind]} or ANEMOI_HOPPER_CONFIG is required; no backend fallback")
    return str(Path(path).expanduser().resolve(strict=True))


def verify_fa4_config(root):
    config = runtime_config()
    if config and str(Path(root).resolve()) == config["fa4_root"]:
        for name, expected in config["fa4_sources"].items():
            if hashlib.sha256((Path(root)/name).read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"configured FA4 source changed: {name}")
        for path in reversed(config.get("fa4_pythonpath",[])):
            path=str(Path(path).resolve(strict=True))
            if path not in sys.path:sys.path.insert(0,path)


@lru_cache(maxsize=32)
def _announce(device, dimension, prefix_backend, preparation, router, schedule):
    # Once per configuration, before steady-state/capture. No .item(), sync or
    # device-to-host reads are used for dispatch or logging.
    _LOG.warning("Anemoi SM90: sparse=cuDNN BSA Q64 BF16 kv_splits=1; "
                 "prefix=%s preparation=%s router=%s schedule=%s device=%s D=%s; "
                 "no Dense fallback", prefix_backend, preparation, router, schedule, device, dimension)


def hopper_defaults(function):
    """Keep legacy/SM120 behavior; auto-enable only the admitted BF16 Q64 path.

    The decorator also covers H3's direct sm89_ragged_h3_attention entry point.
    ContextVar defaults keep concurrent callers independent; explicit historical
    backends do not inherit optimized settings from another call or thread.
    """
    @wraps(function)
    def execute(query, key, value, **kwargs):
        requested = os.environ.get("ANEMOI_SPARSE_BACKEND", "auto")
        if requested not in ("auto", "hopper_cudnn"):
            return function(query, key, value, **kwargs)
        capability = torch.cuda.get_device_capability(query.device)
        prefix = kwargs.get("prefix_tokens", 0)
        admitted = (capability == (9, 0) and query.ndim == key.ndim == value.ndim == 4
                    and query.size(0)==1 and query.shape==key.shape==value.shape
                    and query.dtype == key.dtype == value.dtype == torch.bfloat16
                    and query.size(-1) in (64,128) and kwargs.get("query_block_size",64) == 64
                    and kwargs.get("retained_int8_ratio") == 0.0
                    and kwargs.get("retained_fp16_ratio") == 1.0
                    and (prefix == 0 or (kwargs.get("prefix_kv_precision") == "fp16"
                                        and kwargs.get("prefix_query_precision") == "fp16")))
        if requested == "hopper_cudnn" and not admitted:
            raise ValueError("hopper_cudnn requires SM90 BF16 Q64 D64/D128, pure-float route and unquantized Prefix; no fallback")
        if not admitted:
            return function(query, key, value, **kwargs)
        token = _PROFILE.set(True)
        try:
            _announce(str(query.device), query.size(-1), runtime_option("ANEMOI_PREFIX_SDPA_BACKEND"),
                      runtime_option("ANEMOI_HOPPER_PREPARATION"), runtime_option("ANEMOI_HOPPER_ROUTER"),
                      runtime_option("ANEMOI_HOPPER_PREFIX_SCHEDULE"))
            return function(query, key, value, **kwargs)
        finally:
            _PROFILE.reset(token)
    return execute


def active_hopper_profile():
    return _PROFILE.get()
