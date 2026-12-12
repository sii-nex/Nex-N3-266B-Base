# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Registration, lazy-loading, allowlist, and collision tests for vllm-nex-n3."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from importlib.metadata import entry_points
from pathlib import Path
from types import SimpleNamespace

import pytest
from transformers import AutoConfig

import vllm.config.vllm as vllm_config_mod
from vllm import ModelRegistry
from vllm.model_executor.models.config import MODELS_CONFIG_MAP
from vllm.transformers_utils.config import _CONFIG_REGISTRY
from vllm.transformers_utils.model_arch_config_convertor import (
    MODEL_ARCH_CONFIG_CONVERTORS,
)

from vllm_nex_n3.config import NexN3Config
from vllm_nex_n3.registration import (
    ARCHITECTURE,
    MODEL_TARGET,
    MODEL_TYPE,
    register,
)


@pytest.fixture
def isolated_registries(monkeypatch):
    monkeypatch.setattr(ModelRegistry, "models", ModelRegistry.models.copy())
    monkeypatch.setattr(
        "vllm.transformers_utils.config._CONFIG_REGISTRY",
        _CONFIG_REGISTRY.copy(),
    )
    monkeypatch.setattr(
        "vllm.model_executor.models.config.MODELS_CONFIG_MAP",
        MODELS_CONFIG_MAP.copy(),
    )
    monkeypatch.setattr(
        "vllm.transformers_utils.model_arch_config_convertor.MODEL_ARCH_CONFIG_CONVERTORS",
        MODEL_ARCH_CONFIG_CONVERTORS.copy(),
    )
    monkeypatch.setattr(
        vllm_config_mod,
        "DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES",
        vllm_config_mod.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES - {ARCHITECTURE},
    )
    vllm_config_mod.default_breakable_cudagraph_architectures.cache_clear()

    from vllm.model_executor.models.config import (
        MODELS_CONFIG_MAP as patched_cfg_map,
    )
    from vllm.transformers_utils.config import _CONFIG_REGISTRY as patched_cfg_reg
    from vllm.transformers_utils.model_arch_config_convertor import (
        MODEL_ARCH_CONFIG_CONVERTORS as patched_conv_map,
    )

    ModelRegistry.models.pop(ARCHITECTURE, None)
    patched_cfg_reg.pop(MODEL_TYPE, None)
    patched_cfg_map.pop(ARCHITECTURE, None)
    patched_conv_map.pop(MODEL_TYPE, None)
    yield
    vllm_config_mod.default_breakable_cudagraph_architectures.cache_clear()


def test_registration_module_is_lightweight_in_a_fresh_process() -> None:
    plugin_src = Path(__file__).resolve().parents[1] / "src"
    script = f"""
import sys
sys.path.insert(0, {str(plugin_src)!r})
import vllm_nex_n3
import vllm_nex_n3.registration
unexpected = {{
    name
    for name in (
        'torch',
        'transformers',
        'vllm',
        'vllm_nex_n3.config',
        'vllm_nex_n3.models',
        'vllm_nex_n3.models.nex_n3',
    )
    if name in sys.modules
}}
assert not unexpected, unexpected
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_register_is_reentrant_and_keeps_model_lazy(isolated_registries) -> None:
    register()
    first_model = ModelRegistry.models[ARCHITECTURE]
    register()

    from vllm.model_executor.models.config import MODELS_CONFIG_MAP as cfg_map
    from vllm.transformers_utils.config import _CONFIG_REGISTRY as cfg_reg
    from vllm.transformers_utils.model_arch_config_convertor import (
        MODEL_ARCH_CONFIG_CONVERTORS as conv_map,
    )

    assert isinstance(AutoConfig.for_model(MODEL_TYPE), NexN3Config)
    assert cfg_reg[MODEL_TYPE] is NexN3Config
    assert ModelRegistry.models[ARCHITECTURE] is first_model
    assert (first_model.module_name, first_model.class_name) == tuple(
        MODEL_TARGET.split(":", 1)
    )
    assert ARCHITECTURE in cfg_map
    assert MODEL_TYPE in conv_map
    assert ARCHITECTURE in vllm_config_mod.default_breakable_cudagraph_architectures()


def test_register_call_keeps_model_modules_lazy_in_a_fresh_process() -> None:
    script = """
import sys
from vllm_nex_n3 import register
register()
assert 'vllm_nex_n3.models.nex_n3' not in sys.modules
assert 'vllm_nex_n3.models.nex_n3.nvidia.model' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "collision_target",
    [
        "model_registry",
        "config_registry",
        "models_config_map",
        "arch_convertor",
    ],
)
def test_registration_rejects_foreign_owner_without_partial_mutation(
    isolated_registries,
    monkeypatch,
    collision_target: str,
) -> None:
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP as cfg_map
    from vllm.transformers_utils.config import _CONFIG_REGISTRY as cfg_reg
    from vllm.transformers_utils.model_arch_config_convertor import (
        MODEL_ARCH_CONFIG_CONVERTORS as conv_map,
    )

    foreign_cls = type("ForeignOwner", (), {})
    foreign_cls.__module__ = "another_plugin"

    if collision_target == "model_registry":
        monkeypatch.setitem(
            ModelRegistry.models,
            ARCHITECTURE,
            SimpleNamespace(
                module_name="another_plugin.model", class_name="OtherModel"
            ),
        )
    elif collision_target == "config_registry":
        monkeypatch.setitem(cfg_reg, MODEL_TYPE, foreign_cls)
    elif collision_target == "models_config_map":
        monkeypatch.setitem(cfg_map, ARCHITECTURE, foreign_cls)
    else:
        monkeypatch.setitem(conv_map, MODEL_TYPE, foreign_cls)

    with pytest.raises(RuntimeError, match="already"):
        register()

    # Preflight guarantees untouched registries remain clean on collision.
    if collision_target != "model_registry":
        assert ARCHITECTURE not in ModelRegistry.models
    if collision_target != "models_config_map":
        assert ARCHITECTURE not in cfg_map
    if collision_target != "arch_convertor":
        assert MODEL_TYPE not in conv_map
    assert ARCHITECTURE not in vllm_config_mod.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES


def test_installed_entry_point_is_unique() -> None:
    matching = [
        point
        for point in entry_points(group="vllm.general_plugins")
        if point.name == "nex_n3"
    ]
    assert [(point.name, point.value) for point in matching] == [
        ("nex_n3", "vllm_nex_n3:register")
    ]


@pytest.mark.parametrize("allowlist", ["", "nex_n3"])
def test_real_plugin_loader_honors_allowlist(tmp_path: Path, allowlist: str) -> None:
    script = """
import json
import sys
import vllm.config.vllm as vllm_config_mod
from vllm import ModelRegistry
from vllm.plugins import load_general_plugins

load_general_plugins()
entry = ModelRegistry.models.get('NexN3ForCausalLM')
print(json.dumps({
    'model': None if entry is None else [entry.module_name, entry.class_name],
    'breakable': (
        'NexN3ForCausalLM'
        in vllm_config_mod.default_breakable_cudagraph_architectures()
    ),
    'model_imported': 'vllm_nex_n3.models.nex_n3' in sys.modules,
}))
"""
    env = os.environ.copy()
    env["VLLM_PLUGINS"] = allowlist
    env["VLLM_CACHE_ROOT"] = str(tmp_path / "cache")
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout.splitlines()[-1])
    if allowlist:
        assert payload == {
            "model": ["vllm_nex_n3.models.nex_n3", "NexN3ForCausalLM"],
            "breakable": True,
            "model_imported": False,
        }
    else:
        assert payload == {
            "model": None,
            "breakable": False,
            "model_imported": False,
        }
