"""Process-local cuDNN SM90 experiments; never alter installed files or defaults."""
from __future__ import annotations

from unittest.mock import patch

import torch


AUDIT_SPECIALIZATIONS = {
    "audit_default": {},
    "audit_no_window": {"window_prefetch": False},
    "audit_no_lean": {"lean_consumer_loop": False},
    "audit_no_window_no_lean": {"window_prefetch": False, "lean_consumer_loop": False},
    "audit_full_boxes_no_window": {"row_aware_boxes": False, "window_prefetch": False},
    "audit_plain": {"row_aware_boxes": False, "window_prefetch": False, "lean_consumer_loop": False},
}


def specialization_variants(query, key, value, metadata, valid, scale, allow_empty):
    """Causal source-feature ablations; independent JIT cache per exact flags.

    Constructor flags are absent from upstream's cache key. Patching only the
    constructor could silently compare the same binary twice. These process-
    local experiments never edit the installed cuDNN source or production API.
    """
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("SM90 source-feature audit requires Hopper")
    from cudnn.block_sparse_attention import _interface
    from cudnn.block_sparse_attention.api import block_sparse_attention_forward
    original = _interface.BlockSparseAttnForwardSm90Blk64
    result = {}
    for name, flags in AUDIT_SPECIALIZATIONS.items():
        private_cache = {}

        def constructor(*a, flags=flags, **kw):
            return original(*a, **kw, **flags)

        def execute(constructor=constructor, private_cache=private_cache):
            with patch.object(_interface, "BlockSparseAttnForwardSm90Blk64", constructor), \
                 patch.object(_interface.bsa_attn_fwd, "compile_cache", private_cache):
                output = block_sparse_attention_forward(
                    query, key, value, q2k_block_index=metadata.indices,
                    q2k_block_nums=metadata.counts, block_sizes=valid,
                    sparse_block_size=64, allow_empty_block_nums=allow_empty,
                    softmax_scale=scale, layout="bhsd", kv_splits=1, kpage=False)
                return output["o_tensor"], output["lse_tensor"]
        result[name] = execute
    return result


def variants(query, key, value, metadata, valid, scale, allow_empty):
    if torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError("SM90 experiments require Hopper")
    from cudnn.block_sparse_attention.api import block_sparse_attention_forward
    from cudnn.block_sparse_attention import _interface

    def api_call(splits):
        result = block_sparse_attention_forward(
            query, key, value, q2k_block_index=metadata.indices,
            q2k_block_nums=metadata.counts, block_sizes=valid,
            sparse_block_size=64, allow_empty_block_nums=allow_empty,
            softmax_scale=scale, layout="bhsd", kv_splits=splits, kpage=False)
        return result["o_tensor"], result["lse_tensor"]

    # Ragged63 occupies all four 16-row TMA boxes, so the default row-aware
    # machinery cannot save bytes on these video blocks. Test its documented
    # constructor switch, preserving masking and FP32 accumulation.
    original = _interface.BlockSparseAttnForwardSm90Blk64
    private_cache = {}

    def full_tile_constructor(*a, **kw):
        return original(*a, **kw, row_aware_boxes=False, window_prefetch=False)

    def full_tile_call():
        # Constructor switches are absent from upstream's cache key. Keep an
        # independent cache to prevent accidentally reusing the default binary.
        with patch.object(_interface, "BlockSparseAttnForwardSm90Blk64", full_tile_constructor), \
             patch.object(_interface.bsa_attn_fwd, "compile_cache", private_cache):
            return api_call(1)

    return {"full_tile_tma": full_tile_call, "split2": lambda: api_call(2), "split4": lambda: api_call(4)}
