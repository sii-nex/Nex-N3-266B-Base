# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Plain-BF16 indexer compress + RMSNorm + RoPE + cache insert Triton kernel."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch

from vllm.model_executor.warmup.jit_warmup import WarmupChoices, kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
    VllmTritonJitKernel,
)
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up


@triton.jit(
    do_not_specialize=[
        "state_cache_stride0",
        "state_cache_stride1",
        "block_table_stride",
        "rms_norm_eps",
        "cos_sin_stride",
    ]
)
def _fused_kv_compress_norm_rope_insert_bf16_indexer(
    state_cache_ptr,
    state_cache_stride0,
    state_cache_stride1,
    token_to_req_indices_ptr,
    positions_ptr,
    slot_mapping_ptr,
    block_table_ptr,
    block_table_stride,
    block_size,
    rms_norm_weight_ptr,
    rms_norm_eps,
    cos_sin_cache_ptr,
    cos_sin_stride,
    k_cache_ptr,
    kv_slot_mapping_ptr,
    kv_cache_block_size,
    HEAD_SIZE: tl.constexpr,
    TRITON_BLOCK_SIZE: tl.constexpr,
    STATE_WIDTH: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    OVERLAP: tl.constexpr,
    ROPE_HEAD_DIM: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr,
    KV_BLOCK_STRIDE: tl.constexpr,
):
    token_idx = tl.program_id(0)

    slot_id = tl.load(slot_mapping_ptr + token_idx)
    if slot_id < 0:
        return

    position = tl.load(positions_ptr + token_idx)
    if (position + 1) % COMPRESS_RATIO != 0:
        return

    req_idx = tl.load(token_to_req_indices_ptr + token_idx)

    start = position - (1 + OVERLAP) * COMPRESS_RATIO + 1
    tokens = tl.arange(0, (1 + OVERLAP) * COMPRESS_RATIO)
    pos = start + tokens
    mask_pos = pos >= 0

    block_indices = pos // block_size
    block_numbers = tl.load(
        block_table_ptr + req_idx * block_table_stride + block_indices,
        mask=mask_pos,
        other=0,
    )
    block_offsets = pos % block_size
    head_offset = (tokens >= COMPRESS_RATIO).to(tl.int32) * HEAD_SIZE

    block = tl.arange(0, TRITON_BLOCK_SIZE)
    mask = block < HEAD_SIZE
    block_numbers_i64 = block_numbers.to(tl.int64)

    row_base = (
        state_cache_ptr
        + block_numbers_i64 * state_cache_stride0
        + block_offsets * state_cache_stride1
        + head_offset
    )

    combined_mask = mask_pos[:, None] & mask[None, :]

    score = tl.load(
        row_base[:, None] + STATE_WIDTH + block[None, :],
        mask=combined_mask,
        other=float("-inf"),
    )
    score = tl.softmax(score, dim=0)

    kv = tl.load(
        row_base[:, None] + block[None, :],
        mask=combined_mask,
        other=0.0,
    )

    compressed_kv = tl.sum(kv * score, axis=0)

    rms_w = tl.load(rms_norm_weight_ptr + block, mask=mask, other=0.0)
    variance = tl.sum(compressed_kv * compressed_kv, axis=0) / HEAD_SIZE
    rrms = tl.rsqrt(variance + rms_norm_eps)
    normed = compressed_kv * rrms * rms_w

    kv_slot_idx = tl.load(kv_slot_mapping_ptr + token_idx)
    if kv_slot_idx < 0:
        return
    kv_block_idx = kv_slot_idx // kv_cache_block_size
    kv_pos_in_block = kv_slot_idx % kv_cache_block_size

    cache_block_ptr = k_cache_ptr + kv_block_idx.to(tl.int64) * KV_BLOCK_STRIDE
    out_ptr = cache_block_ptr + kv_pos_in_block * TOKEN_STRIDE

    NOPE_HEAD_DIM: tl.constexpr = HEAD_SIZE - ROPE_HEAD_DIM
    HALF_ROPE: tl.constexpr = ROPE_HEAD_DIM // 2
    NUM_PAIRS: tl.constexpr = TRITON_BLOCK_SIZE // 2
    NOPE_PAIRS: tl.constexpr = NOPE_HEAD_DIM // 2

    normed_2d = tl.reshape(normed, (NUM_PAIRS, 2))
    even, odd = tl.split(normed_2d)

    pair_idx = tl.arange(0, NUM_PAIRS)
    rope_pair_local = pair_idx - NOPE_PAIRS
    is_rope_pair = rope_pair_local >= 0
    cs_idx = tl.maximum(rope_pair_local, 0)

    compressed_pos = (position // COMPRESS_RATIO) * COMPRESS_RATIO
    cache_base = cos_sin_cache_ptr + compressed_pos * cos_sin_stride
    cos_v = tl.load(cache_base + cs_idx, mask=is_rope_pair, other=1.0)
    sin_v = tl.load(cache_base + HALF_ROPE + cs_idx, mask=is_rope_pair, other=0.0)

    new_even = even * cos_v - odd * sin_v
    new_odd = odd * cos_v + even * sin_v
    result = tl.interleave(new_even, new_odd)

    tl.store(out_ptr + block, result.to(tl.bfloat16), mask=mask)


class NexN3BF16IndexerCompressKernel(
    VllmTritonJitKernel["NexN3BF16IndexerCompressKernel.CompileKey"]
):
    @dataclass(frozen=True, slots=True)
    class CompileKey:
        dtype: torch.dtype
        head_size: int
        triton_block_size: int
        state_width: int
        compress_ratio: int
        overlap: bool
        rope_head_dim: int
        token_stride: int
        block_size: int
        kv_cache_block_size: int
        kv_block_stride: int

    kernel = staticmethod(_fused_kv_compress_norm_rope_insert_bf16_indexer)

    def dispatch(
        self,
        *,
        dtype: torch.dtype,
        head_dim: int,
        rope_head_dim: int,
        compress_ratio: int,
        cache_block_size: int,
        cache_alignment: int,
        runtime_state_block_size: int | None = None,
    ) -> CompileKey:
        overlap = compress_ratio == 4
        token_stride = head_dim
        raw_kv_cache_block_size = cache_block_size // compress_ratio
        kv_cache_block_size = max(raw_kv_cache_block_size, 1)
        state_block_size = 4 if compress_ratio == 4 else cache_block_size
        kv_block_stride = round_up(
            kv_cache_block_size * token_stride,
            cache_alignment // 2,
        )
        return self.CompileKey(
            dtype=dtype,
            head_size=head_dim,
            triton_block_size=triton.next_power_of_2(head_dim),
            state_width=head_dim * (1 + overlap),
            compress_ratio=compress_ratio,
            overlap=overlap,
            rope_head_dim=rope_head_dim,
            token_stride=token_stride,
            block_size=runtime_state_block_size or state_block_size,
            kv_cache_block_size=kv_cache_block_size,
            kv_block_stride=kv_block_stride,
        )

    def get_warmup_keys(self, vllm_config: Any) -> list[CompileKey]:
        hf_config = vllm_config.model_config.hf_config
        if hf_config is None:
            return []
        cache_block_size = vllm_config.cache_config.block_size
        head_dim = int(getattr(hf_config, "index_head_dim", 0) or 0)
        rope_head_dim = int(getattr(hf_config, "qk_rope_head_dim", 0) or 0)
        if head_dim <= 0 or rope_head_dim <= 0 or cache_block_size <= 0:
            return []

        return self._trace_dispatch(self.dispatch)(
            dtype=vllm_config.model_config.dtype,
            head_dim=head_dim,
            rope_head_dim=rope_head_dim,
            compress_ratio=4,
            cache_block_size=cache_block_size,
            cache_alignment=512,
            runtime_state_block_size=WarmupChoices(4, 16),
        )

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        fp32_ptr = TritonWarmupTensor(torch.float32, shape=(1, 1))
        int32_ptr = TritonWarmupTensor(torch.int32)
        int64_ptr = TritonWarmupTensor(torch.int64)
        kv_cache = TritonWarmupTensor(
            torch.bfloat16,
            shape=(1, compile_key.kv_cache_block_size, 1),
            strides=(compile_key.kv_block_stride, compile_key.token_stride, 1),
        )
        return dict(
            state_cache=fp32_ptr,
            num_actual=1,
            token_to_req_indices=int32_ptr,
            positions=int64_ptr,
            slot_mapping=int64_ptr,
            block_table=int32_ptr,
            block_size=compile_key.block_size,
            state_width=compile_key.state_width,
            cos_sin_cache=fp32_ptr,
            kv_cache=kv_cache,
            k_cache_metadata=SimpleNamespace(slot_mapping=int64_ptr),
            pdl_kwargs={},
            head_dim=compile_key.head_size,
            rope_head_dim=compile_key.rope_head_dim,
            compress_ratio=compile_key.compress_ratio,
            overlap=compile_key.overlap,
            rms_norm_weight=TritonWarmupTensor(
                compile_key.dtype,
                shape=(compile_key.head_size,),
            ),
            rms_norm_eps=1e-6,
        )

    @kernel_launcher
    def __call__(
        self,
        *,
        state_cache: torch.Tensor,
        num_actual: int,
        token_to_req_indices: torch.Tensor,
        positions: torch.Tensor,
        slot_mapping: torch.Tensor,
        block_table: torch.Tensor,
        block_size: int,
        state_width: int,
        cos_sin_cache: torch.Tensor,
        kv_cache: torch.Tensor,
        k_cache_metadata: Any,
        pdl_kwargs: dict,
        head_dim: int,
        rope_head_dim: int,
        compress_ratio: int,
        overlap: bool,
        rms_norm_weight: torch.Tensor,
        rms_norm_eps: float,
    ) -> LaunchSpec:
        return (num_actual,), dict(
            state_cache_stride0=state_cache.stride(0),
            state_cache_stride1=state_cache.stride(1),
            block_table_stride=block_table.stride(0),
            cos_sin_stride=cos_sin_cache.stride(0),
            k_cache_ptr=kv_cache,
            kv_slot_mapping_ptr=k_cache_metadata.slot_mapping,
            kv_cache_block_size=kv_cache.shape[1],
            HEAD_SIZE=head_dim,
            TRITON_BLOCK_SIZE=triton.next_power_of_2(head_dim),
            STATE_WIDTH=state_width,
            COMPRESS_RATIO=compress_ratio,
            OVERLAP=overlap,
            ROPE_HEAD_DIM=rope_head_dim,
            TOKEN_STRIDE=kv_cache.stride(1),
            KV_BLOCK_STRIDE=kv_cache.stride(0),
            num_warps=1,
            **pdl_kwargs,
        )


_NEX_N3_BF16_INDEXER_COMPRESS_KERNEL = NexN3BF16IndexerCompressKernel()
