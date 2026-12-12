# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Nex-N3 compressor for BF16 output pages and FP32 partial states."""

from typing import Self, cast

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.models.deepseek_v4.compressor import (
    CompressorBackend,
    CompressorMetadata,
    CompressorMetadataBuilder,
    CompressorStateCache,
    _get_c128_boundary,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backend import CommonAttentionMetadata

from .ops.fused_compress_cache import _NEX_N3_BF16_INDEXER_COMPRESS_KERNEL
from .ops.save_partial_states import _NEX_N3_SAVE_PARTIAL_STATES_KERNEL


class NexN3CompressorMetadataBuilder(CompressorMetadataBuilder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        context = self.vllm_config.compilation_config.static_forward_context
        # The BF16 cache planner can enlarge C128 state pages beyond block_size=8.
        self.track_c128_boundary = any(
            context[name].sliding_window == 128 for name in self.layer_names
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> CompressorMetadata:
        metadata = super().build(
            common_prefix_len, common_attn_metadata, fast_build=fast_build
        )
        async_spec_decode = (
            self.vllm_config.scheduler_config.async_scheduling
            and self.vllm_config.speculative_config is not None
        )
        metadata.c128_boundary = (
            _get_c128_boundary(common_attn_metadata)
            if self.track_c128_boundary and not async_spec_decode
            else None
        )
        return metadata


class NexN3CompressorBackend(CompressorBackend):
    @staticmethod
    def get_name() -> str:
        return "NexN3CompressorBackend"

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [256, 512, 1024, 2048]

    @staticmethod
    def get_builder_cls() -> type[NexN3CompressorMetadataBuilder]:
        return NexN3CompressorMetadataBuilder


if hasattr(CompressorStateCache, "get_kv_cache_spec"):
    from vllm.v1.kv_cache_interface import SlidingWindowMLASpec, replace_as

    class _CompressorStateSpec(SlidingWindowMLASpec):
        @classmethod
        def merge(cls, specs: list[Self]) -> Self:
            # vLLM 0.34 merges the indexer and attention C4 states despite
            # their different row widths and block sizes.
            if any(spec != specs[0] for spec in specs[1:]):
                raise AssertionError("Compressor state layouts must match")
            return specs[0]


class NexN3CompressorStateCache(CompressorStateCache):
    if hasattr(CompressorStateCache, "get_kv_cache_spec"):

        def get_kv_cache_spec(self, vllm_config: VllmConfig) -> _CompressorStateSpec:
            spec = super().get_kv_cache_spec(vllm_config)
            return replace_as(spec, _CompressorStateSpec)

    def get_attn_backend(self) -> type[NexN3CompressorBackend]:
        return NexN3CompressorBackend


class NexN3Compressor(nn.Module):
    """Nex-N3 compressor for BF16 output pages and FP32 state."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        compress_ratio: int,
        hidden_size: int,
        head_dim: int,
        rotate: bool = False,
        prefix: str = "",
        k_cache_prefix: str = "",
        use_fp4_cache: bool = False,
    ):
        del rotate
        super().__init__()
        self._use_shared_kernels = (
            current_platform.is_cuda()
            and current_platform.has_device_capability(90)
            and (
                (head_dim == 512 and compress_ratio in (4, 128))
                or (head_dim == 128 and compress_ratio == 4)
            )
        )
        if not self._use_shared_kernels and not current_platform.is_cpu():
            raise NotImplementedError(
                "Nex-N3 BF16 compression requires NVIDIA CUDA SM90+ with "
                "(head_dim=512, compress_ratio in (4, 128)) or "
                f"(head_dim=128, compress_ratio=4); got "
                f"head_dim={head_dim}, compress_ratio={compress_ratio}"
            )
        if use_fp4_cache:
            raise NotImplementedError("Nex-N3 BF16 compression does not use FP4 cache")

        self.compress_ratio = compress_ratio
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.prefix = prefix
        self.k_cache_prefix = k_cache_prefix
        self.use_fp4_cache = False

        config = vllm_config.model_config.hf_config
        self.rope_head_dim = config.qk_rope_head_dim
        self.nope_head_dim = self.head_dim - self.rope_head_dim
        self.rms_norm_eps = config.rms_norm_eps
        self.device = current_platform.device_type
        self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.max_model_len = vllm_config.model_config.max_model_len
        self.max_num_batched_tokens = (
            vllm_config.scheduler_config.max_num_batched_tokens
        )

        self.overlap = compress_ratio == 4
        self.coff = 1 + self.overlap

        self.ape = nn.Parameter(
            torch.empty(
                (compress_ratio, self.coff * self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            ),
            requires_grad=False,
        )
        self.fused_wkv_wgate = MergedColumnParallelLinear(
            self.hidden_size,
            [self.coff * self.head_dim, self.coff * self.head_dim],
            bias=False,
            return_bias=False,
            quant_config=None,
            disable_tp=True,
            prefix=f"{prefix}.fused_wkv_wgate",
        )
        self.norm = RMSNorm(self.head_dim, self.rms_norm_eps)
        self.state_cache = NexN3CompressorStateCache(
            state_dim=2 * self.coff * self.head_dim,
            dtype=torch.float32,
            compress_ratio=compress_ratio,
            prefix=f"{prefix}.state_cache",
        )
        self._static_forward_context = (
            vllm_config.compilation_config.static_forward_context
        )
        if self._use_shared_kernels and vllm_config.kernel_config.enable_jit_warmup:
            self._register_warmup(vllm_config)

    def _register_warmup(self, vllm_config: VllmConfig) -> None:
        _NEX_N3_SAVE_PARTIAL_STATES_KERNEL.register_warmup(
            head_dim=self.head_dim,
            compress_ratio=self.compress_ratio,
            input_dtype=self.fused_wkv_wgate.weight.dtype,
            ape_dtype=self.ape.dtype,
        )
        if self.head_dim == 512:
            from vllm.models.deepseek_v4.nvidia.ops.sparse_attn_compress_cutedsl import (  # noqa: E501
                _SPARSE_ATTN_COMPRESS_NORM_ROPE_STORE_FULL_C4_KERNEL,
                _SPARSE_ATTN_NORM_ROPE_STORE_FULL_KERNEL,
            )

            from .ops.sparse_attn_compress_cutedsl import (
                _NEX_N3_SPARSE_ATTN_COMPRESS_C128_KERNEL,
            )

            if self.compress_ratio == 4:
                _SPARSE_ATTN_COMPRESS_NORM_ROPE_STORE_FULL_C4_KERNEL.register_warmup()
            else:
                _NEX_N3_SPARSE_ATTN_COMPRESS_C128_KERNEL.register_warmup(
                    vllm_config, state_cache_prefix=self.state_cache.prefix
                )
                _SPARSE_ATTN_NORM_ROPE_STORE_FULL_KERNEL.register_warmup()
        else:
            _NEX_N3_BF16_INDEXER_COMPRESS_KERNEL.register_warmup(vllm_config)

    def forward(
        self,
        kv_score: torch.Tensor,
        positions: torch.Tensor,
        rotary_emb,
    ) -> None:
        if not self._use_shared_kernels:
            raise NotImplementedError(
                "Nex-N3 BF16 compression requires NVIDIA CUDA SM90+."
            )

        kv, score = kv_score.split(
            [self.coff * self.head_dim, self.coff * self.head_dim], dim=-1
        )

        forward_context = get_forward_context()
        attn_metadata = forward_context.attn_metadata
        if not isinstance(attn_metadata, dict):
            return

        state_metadata = cast(
            CompressorMetadata, attn_metadata[self.state_cache.prefix]
        )
        slot_mapping = state_metadata.slot_mapping
        block_size = state_metadata.block_size
        state_cache = self.state_cache.kv_cache
        state_width = state_cache.shape[-1] // 2
        pdl_kwargs = {"launch_pdl": False}

        _NEX_N3_SAVE_PARTIAL_STATES_KERNEL(
            kv=kv,
            score=score,
            ape=self.ape,
            positions=positions,
            state_cache=state_cache,
            slot_mapping=slot_mapping,
            block_size=block_size,
            state_width=state_width,
            compress_ratio=self.compress_ratio,
            pdl_kwargs=pdl_kwargs,
        )

        # A captured graph would replay the capture batch's skip decision.
        if (
            self.head_dim == 512
            and self.compress_ratio == 128
            and not torch.cuda.is_current_stream_capturing()
            and state_metadata.c128_boundary is False
        ):
            return

        k_cache_metadata = attn_metadata[self.k_cache_prefix]
        kv_cache = self._static_forward_context[self.k_cache_prefix].kv_cache
        cos_sin_cache = rotary_emb.cos_sin_cache

        if self.head_dim == 512:
            from .ops.sparse_attn_compress_cutedsl import (
                compress_norm_rope_store_bf16_cutedsl,
            )

            compress_norm_rope_store_bf16_cutedsl(
                state_cache=state_cache,
                num_actual=slot_mapping.shape[0],
                token_to_req_indices=state_metadata.token_to_req_indices,
                positions=positions,
                slot_mapping=slot_mapping,
                block_table=state_metadata.block_table,
                block_size=block_size,
                cos_sin_cache=cos_sin_cache,
                kv_cache=kv_cache,
                kv_slot_mapping=k_cache_metadata.slot_mapping,
                head_dim=self.head_dim,
                rope_head_dim=self.rope_head_dim,
                compress_ratio=self.compress_ratio,
                rms_norm_weight=self.norm.weight,
                rms_norm_eps=self.rms_norm_eps,
            )
            return

        _NEX_N3_BF16_INDEXER_COMPRESS_KERNEL(
            state_cache=state_cache,
            num_actual=slot_mapping.shape[0],
            token_to_req_indices=state_metadata.token_to_req_indices,
            positions=positions,
            slot_mapping=slot_mapping,
            block_table=state_metadata.block_table,
            block_size=block_size,
            state_width=state_width,
            cos_sin_cache=cos_sin_cache,
            kv_cache=kv_cache,
            k_cache_metadata=k_cache_metadata,
            pdl_kwargs=pdl_kwargs,
            head_dim=self.head_dim,
            rope_head_dim=self.rope_head_dim,
            compress_ratio=self.compress_ratio,
            overlap=self.overlap,
            rms_norm_weight=self.norm.weight,
            rms_norm_eps=self.rms_norm_eps,
        )
