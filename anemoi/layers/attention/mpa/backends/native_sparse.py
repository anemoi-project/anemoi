from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path

import torch
import triton
import triton.language as tl


@dataclass
class ExplicitBlockMetadata:
    indices: torch.Tensor
    counts: torch.Tensor


@triton.jit
def _lower_explicit_indices(
    logical_ids, selected_counts, explicit_ids, explicit_counts,
    logical_capacity: tl.constexpr, physical_capacity: tl.constexpr,
    prefix_blocks: tl.constexpr, tile_size: tl.constexpr,
):
    row = tl.program_id(0)
    count = tl.load(selected_counts + row)
    total = count + prefix_blocks
    tl.store(explicit_counts + row, total)
    for start in range(0, total, tile_size):
        offsets = start + tl.arange(0, tile_size)
        video_offsets = offsets - prefix_blocks
        selected = tl.load(
            logical_ids + row * logical_capacity + video_offsets,
            mask=(video_offsets >= 0) & (video_offsets < count), other=0,
        )
        values = tl.where(offsets < prefix_blocks, offsets, selected + prefix_blocks)
        tl.store(explicit_ids + row * physical_capacity + offsets, values, mask=offsets < total)


def lower_explicit_metadata(
    logical_ids: torch.Tensor,
    selected_counts: torch.Tensor,
    prefix_blocks: int,
    *,
    workspace: ExplicitBlockMetadata | None = None,
) -> ExplicitBlockMetadata:
    if type(prefix_blocks) is not int or prefix_blocks < 0:
        raise ValueError("prefix_blocks must be a nonnegative integer")
    if logical_ids.ndim != 4 or selected_counts.shape != logical_ids.shape[:-1]:
        raise ValueError("expected IDs [B,H,Q_blocks,video_K_blocks] and counts [B,H,Q_blocks]")
    for tensor in (logical_ids, selected_counts):
        if tensor.dtype != torch.int32 or not tensor.is_cuda or not tensor.is_contiguous():
            raise ValueError("routing metadata must be contiguous CUDA int32")
        if tensor.device != logical_ids.device:
            raise ValueError("routing metadata devices must match")
    physical_capacity = logical_ids.size(-1) + prefix_blocks
    expected_shape = (*logical_ids.shape[:-1], physical_capacity)
    if workspace is None:
        workspace = ExplicitBlockMetadata(
            torch.empty(expected_shape, device=logical_ids.device, dtype=torch.int32),
            torch.empty_like(selected_counts),
        )
    if workspace.indices.shape != expected_shape or workspace.counts.shape != selected_counts.shape:
        raise ValueError("workspace shape does not match the exact worst-case capacity")
    for tensor in (workspace.indices, workspace.counts):
        if tensor.dtype != torch.int32 or tensor.device != logical_ids.device or not tensor.is_contiguous():
            raise ValueError("workspace must use matching contiguous CUDA int32 buffers")
    _lower_explicit_indices[(selected_counts.numel(),)](
        logical_ids, selected_counts, workspace.indices, workspace.counts,
        logical_ids.size(-1), physical_capacity, prefix_blocks, 256,
    )
    return workspace


def _validate_native_sparse_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    metadata: ExplicitBlockMetadata,
    valid_key_counts: torch.Tensor,
    *,
    softmax_scale: float,
) -> None:
    if query.ndim != 4 or key.ndim != 4 or key.shape != value.shape:
        raise ValueError("Q/K/V must use BHSD, with equal K/V shapes")
    if query.shape[:2] != key.shape[:2] or query.size(-1) != key.size(-1):
        raise ValueError("native sparse adapter currently requires MHA and equal head dimensions")
    if query.size(2) % 64 or key.size(2) % 64:
        raise ValueError("Q and KV must be physically padded to 64 slots per block")
    if query.dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("only explicit FP16 or BF16 operands are supported")
    for tensor in (query, key, value):
        if tensor.dtype != query.dtype or tensor.device != query.device or not tensor.is_cuda:
            raise ValueError("Q/K/V must share CUDA device and dtype; implicit casting is forbidden")
        if not tensor.is_contiguous():
            raise ValueError("BHSD inputs must be contiguous; layout copies belong to the caller")
    capability = torch.cuda.get_device_capability(query.device)
    if capability not in ((9, 0), (10, 0), (10, 3), (12, 0)):
        raise RuntimeError(f"unvalidated native cuDNN architecture: {capability}")
    if capability[0] == 10 and (query.dtype != torch.bfloat16 or query.size(-1) != 128):
        raise ValueError("SM100/103 Q64 requires BF16 and D128; no dtype or tile fallback")
    if capability == (12, 0) and query.size(-1) != 128:
        raise ValueError("SM120 Q64 adapter currently admits D128 only")
    if not math.isfinite(softmax_scale) or softmax_scale <= 0:
        raise ValueError("softmax_scale must be finite and positive")
    expected_rows = (*query.shape[:2], query.size(2) // 64)
    if metadata.counts.shape != expected_rows or metadata.indices.shape != (*expected_rows, key.size(2) // 64):
        raise ValueError("metadata does not match physical Q/KV blocks")
    if valid_key_counts.shape != (key.size(0), key.size(2) // 64):
        raise ValueError("valid key lengths must have shape [B,KV_blocks]")
    for tensor in (metadata.indices, metadata.counts, valid_key_counts):
        if tensor.dtype != torch.int32 or tensor.device != query.device or not tensor.is_contiguous():
            raise ValueError("backend metadata must use matching contiguous CUDA int32 buffers")


def cudnn_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    metadata: ExplicitBlockMetadata,
    valid_key_counts: torch.Tensor,
    *,
    softmax_scale: float,
    allow_empty: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_native_sparse_inputs(
        query, key, value, metadata, valid_key_counts, softmax_scale=softmax_scale,
    )
    from cudnn.block_sparse_attention.api import block_sparse_attention_forward

    result = block_sparse_attention_forward(
        query, key, value,
        q2k_block_index=metadata.indices,
        q2k_block_nums=metadata.counts,
        block_sizes=valid_key_counts,
        sparse_block_size=64,
        allow_empty_block_nums=allow_empty,
        softmax_scale=softmax_scale,
        layout="bhsd",
        kv_splits=1,
        kpage=False,
    )
    return result["o_tensor"], result["lse_tensor"]


@lru_cache(maxsize=1)
def _fastvideo_hopper_operator(manifest_path: str):
    manifest = json.loads(Path(manifest_path).read_text())
    if manifest["fastvideo_commit"] != "59bc24d5e2b18149eb507d0e030b5468937a7a3f":
        raise RuntimeError("FastVideo build does not match the audited commit")
    if manifest["kittens_commit"] != "6c27e28c8115d1839d9eeeb530913c184a75fc87":
        raise RuntimeError("ThunderKittens build does not match the audited commit")
    library = Path(manifest["library"]).resolve(strict=True)
    if hashlib.sha256(library.read_bytes()).hexdigest() != manifest["library_sha256"]:
        raise RuntimeError("FastVideo binary SHA256 does not match its build receipt")
    torch.ops.load_library(str(library))
    return torch.ops.anemoi_fastvideo_sm90.forward


def fastvideo_hopper_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    metadata: ExplicitBlockMetadata,
    valid_key_counts: torch.Tensor,
    *,
    softmax_scale: float,
    allow_empty: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if torch.cuda.get_device_capability(query.device) != (9, 0):
        raise RuntimeError("FastVideo Hopper requires real SM90; no architecture fallback")
    if query.dtype != torch.bfloat16 or query.size(0) != 1 or query.size(-1) not in (64, 128):
        raise ValueError("FastVideo Hopper requires BF16, batch=1, D64 or D128; no implicit cast")
    if not math.isclose(softmax_scale, query.size(-1) ** -0.5, rel_tol=1.0e-7):
        raise ValueError("FastVideo Hopper has a fixed D**-0.5 softmax scale")
    _validate_native_sparse_inputs(
        query, key, value, metadata, valid_key_counts, softmax_scale=softmax_scale,
    )
    manifest_path = os.environ.get("ANEMOI_FASTVIDEO_SM90_MANIFEST")
    if not manifest_path:
        raise RuntimeError("ANEMOI_FASTVIDEO_SM90_MANIFEST must name the isolated verified build receipt")
    operation = _fastvideo_hopper_operator(manifest_path)
    indices, counts = metadata.indices, metadata.counts
    if allow_empty:
        empty_rows = counts == 0
        indices = indices.clone()
        indices[..., 0] = torch.where(empty_rows, 0, indices[..., 0])
        counts = counts.clamp_min(1)
    with torch.cuda.device(query.device):
        output, statistics = operation(query, key, value, indices, counts, valid_key_counts.view(-1))
    lse = statistics.squeeze(-1).mul(-1.0 / math.sqrt(query.size(-1)))
    if allow_empty:
        empty_tokens = empty_rows.repeat_interleave(64, dim=-1)
        output.masked_fill_(empty_tokens.unsqueeze(-1), 0)
        lse.masked_fill_(empty_tokens, -torch.inf)
    return output, lse
