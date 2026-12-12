# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CuTe DSL C128 compressor supporting 8- or 16-multiple state pages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import Float32, Int32, Int64, const_expr
from quack.compile_utils import make_fake_tensor

from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_cutedsl_helper import (
    CuTeDSLLaunchSpec,
    VllmCuTeDSLJitKernel,
)
from vllm.models.deepseek_v4.nvidia.ops.sparse_attn_compress_cutedsl import (
    _SPARSE_ATTN_COMPRESS_NORM_ROPE_STORE_FULL_C4_KERNEL,
    _SPARSE_ATTN_NORM_ROPE_STORE_FULL_KERNEL,
)


class NexN3SparseAttnCompressC128Kernel(
    VllmCuTeDSLJitKernel["NexN3SparseAttnCompressC128Kernel.CompileKey"]
):
    head_tile = 64
    rows_per_warp = 16
    elems_per_lane = 2
    lanes_per_row = head_tile // elems_per_lane
    num_warps = 8
    stats_lane_stride = lanes_per_row + 1
    final_reduce_steps = 3
    final_reduce_initial_offset = 4
    tb_size = num_warps * 32
    compress_ratio = 128
    rcp_ln2 = 1.4426950408889634

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        head_size: int
        state_width: int
        state_block_size: int = 16

    @staticmethod
    def kernel(compile_key: CompileKey) -> Any:
        head_tile = NexN3SparseAttnCompressC128Kernel.head_tile
        rows_per_warp = NexN3SparseAttnCompressC128Kernel.rows_per_warp
        elems_per_lane = NexN3SparseAttnCompressC128Kernel.elems_per_lane
        lanes_per_row = NexN3SparseAttnCompressC128Kernel.lanes_per_row
        num_warps = NexN3SparseAttnCompressC128Kernel.num_warps
        stats_lane_stride = NexN3SparseAttnCompressC128Kernel.stats_lane_stride
        final_reduce_steps = NexN3SparseAttnCompressC128Kernel.final_reduce_steps
        final_reduce_initial_offset = (
            NexN3SparseAttnCompressC128Kernel.final_reduce_initial_offset
        )
        tb_size = NexN3SparseAttnCompressC128Kernel.tb_size
        compress_ratio = NexN3SparseAttnCompressC128Kernel.compress_ratio
        state_block_size = compile_key.state_block_size
        rcp_ln2 = NexN3SparseAttnCompressC128Kernel.rcp_ln2
        head_dim = compile_key.head_size
        num_splits = head_dim // head_tile
        state_width = compile_key.state_width

        @cute.kernel
        def device_kernel(
            state_cache: cute.Tensor,
            token_to_req_indices: cute.Tensor,
            positions: cute.Tensor,
            slot_mapping: cute.Tensor,
            block_table: cute.Tensor,
            compressed_kv: cute.Tensor,
        ):
            block_id, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            warp_id = cute.arch.make_warp_uniform(tid // 32)
            lane_id = tid % 32
            col_group = lane_id % lanes_per_row

            token_idx = block_id // num_splits
            split_idx = block_id - token_idx * num_splits
            col_base = split_idx * head_tile + col_group * elems_per_lane

            position = Int64(0)
            req_idx = Int32(0)
            slot_id = Int64(-1)
            has_position = token_idx < positions.shape[0]
            has_req_idx = token_idx < token_to_req_indices.shape[0]
            if lane_id == 0:
                slot_id = slot_mapping[token_idx]
            if lane_id == 0 and has_position:
                position = positions[token_idx]
            if lane_id == 0 and has_req_idx:
                req_idx = token_to_req_indices[token_idx]
            slot_id = cute.arch.shuffle_sync(slot_id, offset=0)
            position = cute.arch.shuffle_sync(position, offset=0)
            req_idx = cute.arch.shuffle_sync(req_idx, offset=0)
            boundary = has_position and (
                (position + Int64(1)) % Int64(compress_ratio) == Int64(0)
            )
            start = position - Int64(compress_ratio - 1)
            active = slot_id >= Int64(0) and has_req_idx and boundary

            if active:
                smem = cutlass.utils.SmemAllocator()
                s_max = smem.allocate_tensor(
                    Float32,
                    cute.make_layout(
                        (num_warps, lanes_per_row, elems_per_lane),
                        stride=(stats_lane_stride * elems_per_lane, elems_per_lane, 1),
                    ),
                    byte_alignment=4,
                )
                s_sum = smem.allocate_tensor(
                    Float32,
                    cute.make_layout(
                        (num_warps, lanes_per_row, elems_per_lane),
                        stride=(stats_lane_stride * elems_per_lane, elems_per_lane, 1),
                    ),
                    byte_alignment=4,
                )
                s_product = smem.allocate_tensor(
                    Float32,
                    cute.make_layout(
                        (num_warps, lanes_per_row, elems_per_lane),
                        stride=(stats_lane_stride * elems_per_lane, elems_per_lane, 1),
                    ),
                    byte_alignment=4,
                )

                row_layout = cute.make_layout(
                    (rows_per_warp, elems_per_lane),
                    stride=(elems_per_lane, 1),
                )
                kv_vals = cute.make_rmem_tensor(row_layout, Float32)
                score_vals = cute.make_rmem_tensor(row_layout, Float32)
                local_max = cute.make_rmem_tensor((elems_per_lane,), Float32)
                local_sum = cute.make_rmem_tensor((elems_per_lane,), Float32)
                local_product = cute.make_rmem_tensor((elems_per_lane,), Float32)

                for e in cutlass.range_constexpr(elems_per_lane):
                    local_max[e] = -Float32.inf
                    local_sum[e] = Float32(0.0)
                    local_product[e] = Float32(0.0)

                if const_expr(state_block_size == 8):
                    first_block_index = start // Int64(state_block_size)
                    warp_block_index = first_block_index + (warp_id * 2).to(Int64)
                    warp_offset = Int64(0)
                else:
                    warp_start = start + (warp_id * rows_per_warp).to(Int64)
                    warp_block_index = warp_start // Int64(state_block_size)
                    warp_offset = warp_start % Int64(state_block_size)
                block0_i32 = Int32(0)
                block1_i32 = Int32(0)
                if lane_id == 0:
                    block0_i32 = block_table[req_idx, warp_block_index]
                    if const_expr(state_block_size == 8):
                        block1_i32 = block_table[req_idx, warp_block_index + Int64(1)]
                block0_i32 = cute.arch.shuffle_sync(block0_i32, offset=0)
                if const_expr(state_block_size == 8):
                    block1_i32 = cute.arch.shuffle_sync(block1_i32, offset=0)

                cp_f32x2 = cute.make_copy_atom(
                    cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=64
                )
                final_mask_and_clamp = const_expr(
                    (cute.arch.WARP_SIZE - num_warps) << 8 | (cute.arch.WARP_SIZE - 1)
                )
                col_tile = col_base.to(Int64) // Int64(elems_per_lane)
                score_col_tile = col_tile + Int64(state_width // elems_per_lane)

                for i in cutlass.range_constexpr(rows_per_warp):
                    block_number_i32 = block0_i32
                    if const_expr(state_block_size == 8):
                        block_offset = Int64(i)
                    else:
                        block_offset = warp_offset + Int64(i)
                    if const_expr(i >= state_block_size):
                        block_number_i32 = block1_i32
                        block_offset = Int64(i - state_block_size)
                    row_tensor = state_cache[
                        block_number_i32.to(Int64), block_offset, None
                    ]
                    kv_src = cute.local_tile(
                        row_tensor,
                        tiler=(elems_per_lane,),
                        coord=(col_tile,),
                    )
                    score_src = cute.local_tile(
                        row_tensor,
                        tiler=(elems_per_lane,),
                        coord=(score_col_tile,),
                    )
                    cute.copy(cp_f32x2, kv_src, kv_vals[i, None])
                    cute.copy(cp_f32x2, score_src, score_vals[i, None])

                    for e in cutlass.range_constexpr(elems_per_lane):
                        local_max[e] = cute.arch.fmax(local_max[e], score_vals[i, e])

                for e in cutlass.range_constexpr(elems_per_lane):
                    for i in cutlass.range_constexpr(rows_per_warp):
                        exp_score = cute.math.exp2(
                            (score_vals[i, e] - local_max[e]) * Float32(rcp_ln2),
                            fastmath=True,
                        )
                        local_sum[e] += exp_score
                        local_product[e] += kv_vals[i, e] * exp_score

                for e in cutlass.range_constexpr(elems_per_lane):
                    s_max[warp_id, col_group, e] = local_max[e]
                    s_sum[warp_id, col_group, e] = local_sum[e]
                    s_product[warp_id, col_group, e] = local_product[e]
                cute.arch.sync_threads()

                out_group = tid // num_warps
                final_lane = tid % num_warps
                final_groups_per_pass = const_expr(tb_size // num_warps)
                for pass_idx in cutlass.range_constexpr(
                    head_tile // final_groups_per_pass
                ):
                    out_idx = pass_idx * final_groups_per_pass + out_group
                    out_lane = out_idx // elems_per_lane
                    out_elem = out_idx % elems_per_lane

                    local_warp_max = s_max[final_lane, out_lane, out_elem]
                    global_max = local_warp_max
                    for step in cutlass.range_constexpr(final_reduce_steps):
                        offset = const_expr(final_reduce_initial_offset >> step)
                        global_max = cute.arch.fmax(
                            global_max,
                            cute.arch.shuffle_sync_bfly(
                                global_max,
                                offset=offset,
                                mask_and_clamp=final_mask_and_clamp,
                            ),
                        )

                    scale = cute.math.exp2(
                        (local_warp_max - global_max) * Float32(rcp_ln2),
                        fastmath=True,
                    )
                    global_sum = s_sum[final_lane, out_lane, out_elem] * scale
                    global_product = s_product[final_lane, out_lane, out_elem] * scale
                    for step in cutlass.range_constexpr(final_reduce_steps):
                        offset = const_expr(final_reduce_initial_offset >> step)
                        global_sum += cute.arch.shuffle_sync_bfly(
                            global_sum,
                            offset=offset,
                            mask_and_clamp=final_mask_and_clamp,
                        )
                        global_product += cute.arch.shuffle_sync_bfly(
                            global_product,
                            offset=offset,
                            mask_and_clamp=final_mask_and_clamp,
                        )

                    if final_lane == 0:
                        compressed_kv.iterator[
                            token_idx.to(Int64) * compressed_kv.stride[0]
                            + (split_idx * head_tile + out_idx).to(Int64)
                        ] = global_product / global_sum

        @cute.jit
        def host_entrypoint(
            state_cache: cute.Tensor,
            token_to_req_indices: cute.Tensor,
            positions: cute.Tensor,
            slot_mapping: cute.Tensor,
            block_table: cute.Tensor,
            compressed_kv: cute.Tensor,
            stream: CUstream,
        ):
            grid = (slot_mapping.shape[0] * num_splits, 1, 1)
            device_kernel(
                state_cache,
                token_to_req_indices,
                positions,
                slot_mapping,
                block_table,
                compressed_kv,
            ).launch(grid=grid, block=(tb_size, 1, 1), stream=stream)

        return host_entrypoint

    def dispatch(
        self, *, head_size: int, state_width: int, state_block_size: int = 16
    ) -> CompileKey:
        return self.CompileKey(
            head_size=head_size,
            state_width=state_width,
            state_block_size=state_block_size,
        )

    def get_warmup_keys(
        self, vllm_config: Any, *, state_cache_prefix: str
    ) -> list[CompileKey]:
        hf_config = vllm_config.model_config.hf_config
        context = vllm_config.compilation_config.static_forward_context
        state = context[state_cache_prefix]
        page_size = (
            state.kv_cache.shape[1] if state.kv_cache.ndim == 3 else state.block_size
        )
        return [
            self.dispatch(
                head_size=hf_config.head_dim,
                state_width=hf_config.head_dim,
                state_block_size=page_size,
            ),
        ]

    def warmup_inputs(self, compile_key: CompileKey) -> tuple[Any, ...]:
        head_size = compile_key.head_size
        state_width = compile_key.state_width
        if head_size % NexN3SparseAttnCompressC128Kernel.head_tile != 0:
            raise ValueError("head_size must be divisible by the 64-wide head tile.")
        num_positions = cute.sym_int()
        num_slots = cute.sym_int()
        num_req_indices = cute.sym_int()
        num_blocks = cute.sym_int()
        state_cache_block_size = cute.sym_int()
        block_table_width = cute.sym_int()
        state_cache_width = state_width * 2
        state_cache = cute.runtime.make_fake_tensor(
            Float32,
            (num_blocks, state_cache_block_size, state_cache_width),
            stride=(
                cute.sym_int64(divisibility=16),
                cute.sym_int64(divisibility=16),
                1,
            ),
            assumed_align=16,
        )
        token_to_req_indices = make_fake_tensor(
            Int32,
            (num_req_indices,),
            divisibility=4,
        )
        positions = make_fake_tensor(Int64, (num_positions,), divisibility=8)
        slot_mapping = make_fake_tensor(Int64, (num_slots,), divisibility=8)
        block_table = make_fake_tensor(
            Int32,
            (cute.sym_int(), block_table_width),
            divisibility=1,
        )
        compressed_kv = cute.runtime.make_fake_tensor(
            Float32,
            (num_slots, head_size),
            stride=(head_size, 1),
            assumed_align=4,
        )
        return (
            state_cache,
            token_to_req_indices,
            positions,
            slot_mapping,
            block_table,
            compressed_kv,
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
        head_dim: int,
        compressed_kv: torch.Tensor | None = None,
    ) -> CuTeDSLLaunchSpec[NexN3SparseAttnCompressC128Kernel.CompileKey]:
        compile_key = self.dispatch(
            head_size=head_dim,
            state_width=head_dim,
            state_block_size=state_cache.shape[1],
        )
        if compressed_kv is None:
            compressed_kv = torch.empty(
                (num_actual, head_dim),
                dtype=torch.float32,
                device=state_cache.device,
            )
        launch_args = (
            state_cache,
            token_to_req_indices,
            positions,
            slot_mapping,
            block_table,
            compressed_kv,
        )
        return compile_key, launch_args, compressed_kv


_NEX_N3_SPARSE_ATTN_COMPRESS_C128_KERNEL = NexN3SparseAttnCompressC128Kernel()


def compress_norm_rope_store_bf16_cutedsl(
    *,
    state_cache: torch.Tensor,
    num_actual: int,
    token_to_req_indices: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    block_size: int,
    cos_sin_cache: torch.Tensor,
    kv_cache: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    head_dim: int,
    rope_head_dim: int,
    compress_ratio: int,
    rms_norm_weight: torch.Tensor,
    rms_norm_eps: float,
) -> None:
    """Run CuTe DSL C4 or C128 BF16 compression and store into `kv_cache`."""
    if positions.numel() == 0:
        return
    if kv_cache.ndim != 3:
        raise ValueError(
            f"CuTe DSL sparse-attn compressor expects 3D kv_cache, got {kv_cache.ndim}."
        )
    if compress_ratio == 4:
        _SPARSE_ATTN_COMPRESS_NORM_ROPE_STORE_FULL_C4_KERNEL(
            state_cache=state_cache,
            token_to_req_indices=token_to_req_indices,
            positions=positions,
            slot_mapping=slot_mapping,
            block_table=block_table,
            block_size=block_size,
            rms_norm_weight=rms_norm_weight,
            rms_norm_eps=rms_norm_eps,
            cos_sin_cache=cos_sin_cache,
            kv_cache=kv_cache,
            kv_slot_mapping=kv_slot_mapping,
            compress_ratio=compress_ratio,
            store_full_fp8=False,
            fp8_scale=None,
            head_dim=head_dim,
            rope_head_dim=rope_head_dim,
        )
        return
    if compress_ratio != 128:
        raise ValueError(
            f"CuTe DSL sparse-attn compressor supports compress_ratio 4 or 128, "
            f"got {compress_ratio}."
        )
    if block_size != state_cache.shape[1] or not (
        block_size == 8 or (block_size >= 16 and block_size % 16 == 0)
    ):
        raise ValueError(
            f"Unsupported C128 state page size {block_size}. "
            "Expected 8 or a multiple of 16."
        )
    compressed_kv = _NEX_N3_SPARSE_ATTN_COMPRESS_C128_KERNEL(
        state_cache=state_cache,
        num_actual=num_actual,
        token_to_req_indices=token_to_req_indices,
        positions=positions,
        slot_mapping=slot_mapping,
        block_table=block_table,
        head_dim=head_dim,
    )
    _SPARSE_ATTN_NORM_ROPE_STORE_FULL_KERNEL(
        compressed_kv=compressed_kv,
        positions=positions,
        slot_mapping=slot_mapping,
        rms_norm_weight=rms_norm_weight,
        rms_norm_eps=rms_norm_eps,
        cos_sin_cache=cos_sin_cache,
        kv_cache=kv_cache,
        kv_slot_mapping=kv_slot_mapping,
        compress_ratio=compress_ratio,
        store_full_fp8=False,
        fp8_scale=None,
        head_dim=head_dim,
        rope_head_dim=rope_head_dim,
    )
