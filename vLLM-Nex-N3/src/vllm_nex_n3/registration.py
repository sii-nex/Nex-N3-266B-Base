# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Collision-safe, re-entrant vLLM plugin registration for Nex-N3."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

ARCHITECTURE = "NexN3ForCausalLM"
MODEL_TYPE = "nex_n3"
MODEL_TARGET = "vllm_nex_n3.models.nex_n3:NexN3ForCausalLM"
DEFAULT_TOKENIZER_MODE = "deepseek_v4"

_NEX_N3_CONFIG_CLASS: type | None = None
_NEX_N3_CONVERTOR_CLASS: type | None = None


def _get_model_config_cls() -> type:
    """Return the `VerifyAndUpdateConfig` handler for `NexN3ForCausalLM`."""
    global _NEX_N3_CONFIG_CLASS
    if _NEX_N3_CONFIG_CLASS is None:
        from vllm.model_executor.models.config import DeepseekV4ForCausalLMConfig

        class NexN3ForCausalLMConfig(DeepseekV4ForCausalLMConfig):
            @staticmethod
            def verify_and_update_model_config(model_config: Any) -> None:
                if model_config.tokenizer_mode == "auto":
                    model_config.tokenizer_mode = DEFAULT_TOKENIZER_MODE
                    logger.info(
                        "Defaulting to tokenizer_mode=%r for %s",
                        model_config.tokenizer_mode,
                        ARCHITECTURE,
                    )
                DeepseekV4ForCausalLMConfig.verify_and_update_model_config(model_config)

        _NEX_N3_CONFIG_CLASS = NexN3ForCausalLMConfig
    return _NEX_N3_CONFIG_CLASS


def _get_arch_config_convertor_cls() -> type:
    """Return the `ModelArchConfigConvertor` for `model_type="nex_n3"`."""
    global _NEX_N3_CONVERTOR_CLASS
    if _NEX_N3_CONVERTOR_CLASS is None:
        from vllm.transformers_utils.model_arch_config_convertor import (
            DeepseekV4ModelArchConfigConvertor,
            get_compress_ratios,
        )

        class NexN3ModelArchConfigConvertor(DeepseekV4ModelArchConfigConvertor):
            def is_deepseek_mla(self) -> bool:
                if get_compress_ratios(self.hf_text_config):
                    return getattr(self.hf_text_config, "head_dim", None) is not None
                return getattr(self.hf_text_config, "kv_lora_rank", None) is not None

        _NEX_N3_CONVERTOR_CLASS = NexN3ModelArchConfigConvertor
    return _NEX_N3_CONVERTOR_CLASS


def register() -> None:
    """Register Nex-N3 without eagerly importing GPU or model code.

    General plugins execute in every vLLM process and may be invoked multiple
    times, so all registrations are idempotent and preflighted before mutation
    to prevent half-registered state on collision.
    """
    from transformers import AutoConfig

    import vllm.config.vllm as vllm_config_mod
    from vllm import ModelRegistry
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP
    from vllm.transformers_utils.config import _CONFIG_REGISTRY
    from vllm.transformers_utils.model_arch_config_convertor import (
        MODEL_ARCH_CONFIG_CONVERTORS,
    )

    from vllm_nex_n3.config import NexN3Config

    config_cls = _get_model_config_cls()
    convertor_cls = _get_arch_config_convertor_cls()

    # Preflight all shared registries before mutating any of them.
    try:
        existing_hf = type(AutoConfig.for_model(MODEL_TYPE))
    except (KeyError, ValueError):
        existing_hf = None
    if existing_hf not in (None, NexN3Config):
        raise RuntimeError(
            f"config model_type {MODEL_TYPE!r} is already owned by "
            f"{existing_hf.__module__}.{existing_hf.__name__}"
        )

    existing_vllm_cfg = _CONFIG_REGISTRY.get(MODEL_TYPE)
    if existing_vllm_cfg not in (None, NexN3Config):
        owner = (
            f"{existing_vllm_cfg.__module__}.{existing_vllm_cfg.__name__}"
            if isinstance(existing_vllm_cfg, type)
            else repr(existing_vllm_cfg)
        )
        raise RuntimeError(
            f"vLLM config registry {MODEL_TYPE!r} is already owned by {owner}"
        )

    existing_model = ModelRegistry.models.get(ARCHITECTURE)
    if existing_model is not None:
        registered_target = (
            f"{getattr(existing_model, 'module_name', '')}:"
            f"{getattr(existing_model, 'class_name', '')}"
        )
        if registered_target != MODEL_TARGET:
            raise RuntimeError(
                f"model architecture {ARCHITECTURE!r} is already registered as "
                f"{registered_target or type(existing_model).__name__}"
            )

    existing_model_cfg = MODELS_CONFIG_MAP.get(ARCHITECTURE)
    if existing_model_cfg not in (None, config_cls):
        raise RuntimeError(
            f"MODELS_CONFIG_MAP[{ARCHITECTURE!r}] is already owned by "
            f"{existing_model_cfg.__module__}.{existing_model_cfg.__name__}"
        )

    existing_convertor = MODEL_ARCH_CONFIG_CONVERTORS.get(MODEL_TYPE)
    if existing_convertor not in (None, convertor_cls):
        raise RuntimeError(
            f"MODEL_ARCH_CONFIG_CONVERTORS[{MODEL_TYPE!r}] is already owned by "
            f"{existing_convertor.__module__}.{existing_convertor.__name__}"
        )

    # All collision checks passed; apply registrations idempotently.
    AutoConfig.register(MODEL_TYPE, NexN3Config, exist_ok=True)
    _CONFIG_REGISTRY[MODEL_TYPE] = NexN3Config
    if existing_model is None:
        ModelRegistry.register_model(ARCHITECTURE, MODEL_TARGET)
        logger.info("Registered %s from %s", ARCHITECTURE, MODEL_TARGET)
    MODELS_CONFIG_MAP[ARCHITECTURE] = config_cls
    MODEL_ARCH_CONFIG_CONVERTORS[MODEL_TYPE] = convertor_cls

    if ARCHITECTURE not in vllm_config_mod.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES:
        vllm_config_mod.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES = frozenset(
            vllm_config_mod.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES | {ARCHITECTURE}
        )
        vllm_config_mod.default_breakable_cudagraph_architectures.cache_clear()


__all__ = [
    "ARCHITECTURE",
    "DEFAULT_TOKENIZER_MODE",
    "MODEL_TARGET",
    "MODEL_TYPE",
    "register",
]
