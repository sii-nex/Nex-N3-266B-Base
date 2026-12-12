# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native configuration and ModelConfig integration tests for vllm-nex-n3."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import vllm.config.vllm as vllm_config_mod
from vllm.config import ModelConfig, ParallelConfig
from vllm.plugins import load_general_plugins

from vllm_nex_n3.config import NexN3Config
from vllm_nex_n3.registration import ARCHITECTURE

pytestmark = pytest.mark.cpu_test


def test_nex_n3_native_config_loads_without_remote_code(tmp_path: Path) -> None:
    """Plugin-registered `nex_n3` configs load standalone without auto_map."""
    load_general_plugins()

    config_dict = {
        "model_type": "nex_n3",
        "architectures": ["NexN3ForCausalLM"],
        "vocab_size": 1024,
        "hidden_size": 256,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 512,
        "intermediate_size": 512,
        "moe_intermediate_size": 128,
        "first_k_dense_replace": 1,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "qk_rope_head_dim": 64,
        "q_lora_rank": 128,
        "expert_dtype": "bfloat16",
        "compress_ratios": [0, 4, 128, 4],
        "num_hash_layers": 0,
        "torch_dtype": "bfloat16",
    }
    (tmp_path / "config.json").write_text(json.dumps(config_dict))

    nex_n3 = ModelConfig(
        model=str(tmp_path),
        max_model_len=1024,
        trust_remote_code=False,
    )
    assert type(nex_n3.hf_config) is NexN3Config
    assert nex_n3.architectures == [ARCHITECTURE]
    assert nex_n3.tokenizer_mode == "deepseek_v4"
    assert nex_n3.is_deepseek_mla
    assert nex_n3.get_head_size() == 512
    assert nex_n3.get_num_attention_heads(ParallelConfig()) == 4
    assert nex_n3.hf_config.intermediate_size == 512
    assert nex_n3.hf_config.moe_intermediate_size == 128
    assert nex_n3.hf_config.mlp_layer_types == ["moe"] * 4
    assert nex_n3.hf_config.layer_types == [
        "sliding_attention",
        "compressed_sparse_attention",
        "heavily_compressed_attention",
        "compressed_sparse_attention",
    ]
    assert ARCHITECTURE in vllm_config_mod.default_breakable_cudagraph_architectures()

    # Checkpoints may also ship an auto_map shim for external transformers.
    config_dict["auto_map"] = {"AutoConfig": "configuration_nex_n3.NexN3Config"}
    (tmp_path / "config.json").write_text(json.dumps(config_dict))
    with_auto_map = ModelConfig(
        model=str(tmp_path),
        max_model_len=1024,
        trust_remote_code=False,
    )
    assert type(with_auto_map.hf_config) is NexN3Config
    assert with_auto_map.tokenizer_mode == "deepseek_v4"
