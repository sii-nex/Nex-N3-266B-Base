# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM general plugin for Nex-N3.

`register()` runs in every vLLM process (API server, engine core, and workers),
so module import stays lightweight and model code is imported lazily only when
`NexN3ForCausalLM` is resolved.
"""

from __future__ import annotations

import logging


def register() -> None:
    """Register Nex-N3 config, architecture, and hooks with vLLM."""
    vllm_logger = logging.getLogger("vllm")
    plugin_logger = logging.getLogger(__name__)
    if not plugin_logger.handlers and vllm_logger.handlers:
        plugin_logger.handlers = list(vllm_logger.handlers)
        plugin_logger.setLevel(vllm_logger.level)
        plugin_logger.propagate = False

    from vllm_nex_n3.registration import register as _register

    _register()


__all__ = ["register"]
