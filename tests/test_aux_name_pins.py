"""Task-name-keyed aux pins + model_floors plumbing (operator directive 2026-12-10)."""

import pytest

from dyn_expert_moe import aux_wrap, budget as budget_mod, bundle as bundle_mod
from dyn_expert_moe.session_state import FakeState

NAME_PIN_CFG = {
    "providers": {"optium-local": {"base_url": "http://127.0.0.1:8025/v1", "optium_fork": True}},
    "moe_budget": {
        "enabled": True,
        "default": 8,
        "model_caps": {"qwen4": 256, "default": 64},
        "model_floors": {"qwen4": 4},
        "aux_models": {"vision": 4, "Qwen3-VL-8B-Q4_K_M": 12},
    },
}


def make_bundle(cfg=None):
    cfg = cfg or NAME_PIN_CFG
    return bundle_mod.Bundle(state=FakeState(), effective_config=lambda: cfg, env={})


def test_name_pin_absolute_over_model_pin_and_defaults():
    bundle = make_bundle()
    resolution = bundle.resolve_aux(model="Qwen3-VL-8B-Q4_K_M", aux_name="vision",
                                    config=NAME_PIN_CFG)
    assert resolution is not None
    assert resolution["k"] == 4
    assert resolution["source"] == "aux_pin"


def test_model_pin_when_no_name_key_hits():
    bundle = make_bundle()
    resolution = bundle.resolve_aux(model="Qwen3-VL-8B-Q4_K_M", aux_name="compression",
                                    config=NAME_PIN_CFG)
    assert resolution is not None
    assert resolution["k"] == 12


def test_unlisted_name_falls_through_to_default():
    bundle = make_bundle()
    resolution = bundle.resolve_aux(model="Whatever-7B", aux_name="mcp",
                                    config=NAME_PIN_CFG)
    assert resolution is not None
    assert resolution["k"] == 8


def test_name_pin_case_insensitive():
    bundle = make_bundle()
    resolution = bundle.resolve_aux(model="SomeModel", aux_name="Vision",
                                    config=NAME_PIN_CFG)
    assert resolution is not None
    assert resolution["k"] == 4


def test_floor_enforced_on_aux_wire_path():
    cfg = {
        "providers": {"optium-local": {"base_url": "http://127.0.0.1:8025/v1", "optium_fork": True}},
        "moe_budget": {
            "enabled": True, "default": 8,
            "model_caps": {"qwen4": 256, "default": 64},
            "model_floors": {"qwen4": 4},
            "aux_models": {"title_generation": 2},
        },
    }
    bundle = make_bundle(cfg)
    resolution = bundle.resolve_aux(model="Qwen4-35B-A3B-+BF16", aux_name="title_generation",
                                    config=cfg)
    assert resolution["requested"] == 2
    assert resolution["clamped"] is True
    assert resolution["k"] == 4


def test_inject_uses_task_kwarg_for_name_pin():
    bundle = make_bundle()
    kwargs = {"task": "vision", "provider": "optium-local",
              "base_url": "http://127.0.0.1:8025/v1", "messages": []}
    result = aux_wrap.inject_aux_kwargs(kwargs, bundle, lambda task: None)
    assert result is not None and result["k"] == 4
    assert kwargs["extra_body"]["kv_overrides"]["expert_used_count"] == 4


def test_positional_task_threading():
    assert aux_wrap._positional_task(("vision",)) == "vision"
    assert aux_wrap._positional_task(()) is None
    assert aux_wrap._positional_task((None,)) is None


def test_gate_blocks_non_optium_provider_even_with_name_pin():
    cfg = {
        "providers": {"other": {"base_url": "https://api.example.com/v1"}},
        "moe_budget": dict(NAME_PIN_CFG["moe_budget"], enabled=True),
    }
    bundle = make_bundle(cfg)
    kwargs = {"task": "vision", "provider": "other",
              "base_url": "https://api.example.com/v1", "messages": []}
    assert aux_wrap.inject_aux_kwargs(kwargs, bundle, lambda task: None) is None
    assert "extra_body" not in kwargs
