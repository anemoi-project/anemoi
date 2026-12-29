"""Split cuDNN's combined lean-consumer switch in an immutable audit copy.

The installed NVIDIA source and runtime defaults are never edited. All four
variants use the same copied source and separate compile caches, so the two
compile-time switches cannot accidentally reuse a different variant's binary.
"""
from functools import lru_cache
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import re
import sys
from unittest.mock import patch

import torch


SOURCE_SHA256 = "e654d0b015187429e5f3d9576b48dfc4d4f37417a6aa25d6f8de70022c9d4faf"
COMPONENTS = {
    "lean_both": (True, True),
    "lean_mask_only": (True, False),
    "lean_rescale_only": (False, True),
    "lean_neither": (False, False),
}


def _immutable_write(path, content):
    if path.exists():
        if path.read_text() != content:
            raise RuntimeError(f"audit artifact already exists with different content: {path}")
    else:
        with path.open("x") as stream:
            stream.write(content)


@lru_cache(maxsize=1)
def audit_class(source_dir):
    from cudnn.block_sparse_attention import _interface

    original = Path(inspect.getfile(_interface.BlockSparseAttnForwardSm90Blk64)).resolve()
    raw = original.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise RuntimeError("lean-component audit requires the reviewed cuDNN 1.35.1 SM90 source")
    source = raw.decode()
    guard = "cutlass.const_expr(self.lean_consumer_loop)"
    if source.count(guard) != 6:
        raise RuntimeError("unexpected lean-consumer guard locations")
    copied = source.replace(guard, "cutlass.const_expr(self.audit_lean_mask)")
    copied, changed = re.subn(
        r"cutlass\.const_expr\(self\.audit_lean_mask\)(:\n\s+rescale_o_if_needed\()",
        r"cutlass.const_expr(self.audit_conditional_rescale)\1", copied)
    if changed != 2:
        raise RuntimeError("unexpected conditional-rescale guard locations")
    # All NVIDIA copyright/license text is preserved in the complete source copy.
    digest = hashlib.sha256(copied.encode()).hexdigest()
    directory = Path(source_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"bsa_fwd_sm90_lean_{digest[:16]}.py"
    _immutable_write(target, copied)
    manifest = dict(original_source=str(original), original_sha256=SOURCE_SHA256,
                    audit_source=str(target), audit_sha256=digest,
                    modifications="four mask-setup/application guards and two O-rescale guards separated; no other source edits",
                    flags={name:dict(lean_mask=mask, conditional_rescale=rescale)
                           for name,(mask,rescale) in COMPONENTS.items()})
    _immutable_write(directory / "lean_components_manifest.json", json.dumps(manifest, indent=2)+"\n")
    name = f"_draftattn_cudnn_lean_audit_{digest[:16]}"
    spec = importlib.util.spec_from_file_location(name, target)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.BlockSparseAttnForwardSm90Blk64, manifest


def variants(query, key, value, metadata, valid, scale, allow_empty, source_dir):
    if torch.cuda.get_device_capability(query.device) != (9, 0):
        raise RuntimeError("lean-component source audit requires Hopper")
    from cudnn.block_sparse_attention import _interface
    from cudnn.block_sparse_attention.api import block_sparse_attention_forward

    kernel_class, manifest = audit_class(source_dir)
    calls = {}
    for name,(mask,rescale) in COMPONENTS.items():
        private_cache = {}

        def constructor(*a, mask=mask, rescale=rescale, **kw):
            kernel = kernel_class(*a, **kw, lean_consumer_loop=True)
            kernel.audit_lean_mask = mask
            kernel.audit_conditional_rescale = rescale
            return kernel

        def execute(constructor=constructor, private_cache=private_cache):
            with patch.object(_interface, "BlockSparseAttnForwardSm90Blk64", constructor), \
                 patch.object(_interface.bsa_attn_fwd, "compile_cache", private_cache):
                result = block_sparse_attention_forward(
                    query, key, value, q2k_block_index=metadata.indices,
                    q2k_block_nums=metadata.counts, block_sizes=valid,
                    sparse_block_size=64, allow_empty_block_nums=allow_empty,
                    softmax_scale=scale, layout="bhsd", kv_splits=1, kpage=False)
                return result["o_tensor"], result["lse_tensor"]
        calls[name] = execute
    return calls, manifest
