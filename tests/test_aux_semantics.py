"""Aux funnel semantics — operator clarification cases (2026-12-09):

* same aux model requested from two profiles with different moe_budget.default
  -> BOTH calls carry the pinned aux k;
* non-listed aux model from each profile -> each carries its OWN profile default;
* plus gating via explicit kwargs / main_runtime, task-config model resolution,
  async variant, fail-open behavior, and exact uninstall restoration.
"""

import asyncio
import json

import pytest

from dyn_expert_moe import aux_wrap, bundle as bundle_mod
from dyn_expert_moe.session_state import FakeState

PINNED_MODEL = "Qwen3-VL-8B-Q4_K_M"
UNLISTED_MODEL = "Summarizer-Y-7B"


def make_global_cfg(default):
    return {
        "providers": {"optium-local": {"base_url": "http://127.0.0.1:8025/v1", "optium_fork": True}},
        "moe_budget": {
            "enabled": True,
            "default": default,
            "model_caps": {"qwen4": 256, "default": 64},
            "aux_models": {PINNED_MODEL: 4},
        },
    }


class FakeAuxModule:
    def __init__(self):
        self.calls = []

    def call_llm(self, task=None, *, provider=None, model=None, base_url=None,
                 main_runtime=None, messages=None, extra_body=None, **kwargs):
        self.calls.append({"task": task, "provider": provider, "model": model,
                           "base_url": base_url, "main_runtime": main_runtime,
                           "extra_body": extra_body, "kwargs": kwargs})
        return "response"

    async def async_call_llm(self, task=None, *, provider=None, model=None, base_url=None,
                             main_runtime=None, messages=None, extra_body=None, **kwargs):
        self.calls.append({"task": task, "provider": provider, "model": model,
                           "base_url": base_url, "main_runtime": main_runtime,
                           "extra_body": extra_body, "kwargs": kwargs})
        return "async-response"


def make_bundle(profile_default, env=None):
    cfg = make_global_cfg(profile_default)
    return bundle_mod.Bundle(
        state=FakeState(), effective_config=lambda: cfg,
        env=env if env is not None else {},
    )


@pytest.fixture()
def module():
    return FakeAuxModule()


def install(module, bundle, resolver=None):
    return aux_wrap.install_aux_wrappers(module, bundle, model_resolver=resolver or (lambda task: None))


class TestOperatorCases:
    def test_pinned_model_same_k_from_two_profiles(self, module):
        research = make_bundle(4)
        coding = make_bundle(32)
        uninstall_r = install(module, research)
        module.call_llm(task="vision", provider="optium-local",
                        base_url="http://127.0.0.1:8025/v1", model=PINNED_MODEL, messages=[])
        uninstall_r()
        uninstall_c = install(module, coding)
        module.call_llm(task="vision", provider="optium-local",
                        base_url="http://127.0.0.1:8025/v1", model=PINNED_MODEL, messages=[])
        uninstall_c()
        assert len(module.calls) == 2
        for call in module.calls:
            assert call["extra_body"]["kv_overrides"] == {"expert_used_count": 4}

    def test_unlisted_model_gets_own_profile_default(self, module):
        research = make_bundle(4)
        coding = make_bundle(32)
        uninstall_r = install(module, research)
        module.call_llm(task="title", provider="optium-local",
                        base_url="http://127.0.0.1:8025/v1", model=UNLISTED_MODEL, messages=[])
        uninstall_r()
        uninstall_c = install(module, coding)
        module.call_llm(task="title", provider="optium-local",
                        base_url="http://127.0.0.1:8025/v1", model=UNLISTED_MODEL, messages=[])
        uninstall_c()
        assert [c["extra_body"]["kv_overrides"]["expert_used_count"] for c in module.calls] == [4, 32]


class TestGating:
    def test_non_optium_provider_untouched(self, module):
        bundle = make_bundle(8)
        uninstall = install(module, bundle)
        module.call_llm(task="title", provider="openrouter", model=PINNED_MODEL,
                        base_url="https://openrouter.ai/api/v1", messages=[],
                        extra_body={"service_tier": "auto"})
        uninstall()
        call = module.calls[0]
        assert call["extra_body"] == {"service_tier": "auto"}
        assert "kv_overrides" not in json.dumps(call["extra_body"])

    def test_main_runtime_endpoint_gates(self, module):
        bundle = make_bundle(8)
        uninstall = install(module, bundle)
        module.call_llm(task="compression", model=UNLISTED_MODEL, messages=[],
                        main_runtime={"provider": "optium-local", "base_url": "http://127.0.0.1:8025/v1"})
        uninstall()
        assert module.calls[0]["extra_body"]["kv_overrides"] == {"expert_used_count": 8}

    def test_no_endpoint_info_is_inert(self, module):
        bundle = make_bundle(8)
        uninstall = install(module, bundle)
        module.call_llm(task="whatever", model=PINNED_MODEL, messages=[])
        uninstall()
        assert module.calls[0]["extra_body"] is None

    def test_feature_disabled_inert(self, module):
        cfg = make_global_cfg(8)
        cfg["moe_budget"]["enabled"] = False
        bundle = bundle_mod.Bundle(state=FakeState(), effective_config=lambda: cfg, env={})
        uninstall = install(module, bundle)
        module.call_llm(task="vision", provider="optium-local",
                        base_url="http://127.0.0.1:8025/v1", model=PINNED_MODEL, messages=[])
        uninstall()
        assert module.calls[0]["extra_body"] is None


class TestModelResolution:
    def test_task_config_resolver_supplies_model_for_pin(self, module):
        bundle = make_bundle(8)
        uninstall = install(module, bundle, resolver=lambda task: PINNED_MODEL if task == "vision" else None)
        module.call_llm(task="vision", provider="optium-local",
                        base_url="http://127.0.0.1:8025/v1", messages=[])
        uninstall()
        assert module.calls[0]["extra_body"]["kv_overrides"] == {"expert_used_count": 4}

    def test_preexisting_extra_body_keys_preserved(self, module):
        bundle = make_bundle(8)
        uninstall = install(module, bundle)
        module.call_llm(task="title", provider="optium-local",
                        base_url="http://127.0.0.1:8025/v1", model=UNLISTED_MODEL, messages=[],
                        extra_body={"reasoning": {"enabled": True}})
        uninstall()
        extra_body = module.calls[0]["extra_body"]
        assert extra_body["reasoning"] == {"enabled": True}
        assert extra_body["kv_overrides"] == {"expert_used_count": 8}


class TestWrapperMechanics:
    def test_async_variant_injects(self, module):
        bundle = make_bundle(8)
        uninstall = install(module, bundle)
        result = asyncio.run(module.async_call_llm(
            task="title", provider="optium-local",
            base_url="http://127.0.0.1:8025/v1", model=UNLISTED_MODEL, messages=[]))
        uninstall()
        assert result == "async-response"
        assert module.calls[0]["extra_body"]["kv_overrides"] == {"expert_used_count": 8}

    def test_install_idempotent_and_uninstall_restores(self, module):
        original_sync = module.call_llm
        bundle = make_bundle(8)
        uninstall = install(module, bundle)
        wrapped = module.call_llm
        assert wrapped is not original_sync
        assert getattr(wrapped, aux_wrap.WRAPPED_MARKER, False) is True
        install(module, bundle)
        assert module.call_llm is wrapped
        uninstall()
        assert module.call_llm == original_sync

    def test_wrapper_positional_args_passthrough(self, module):
        bundle = make_bundle(8)
        uninstall = install(module, bundle)
        module.call_llm("title", provider="optium-local",
                        base_url="http://127.0.0.1:8025/v1", model=UNLISTED_MODEL, messages=[])
        uninstall()
        assert module.calls[0]["task"] == "title"

    def test_broken_injection_fails_open(self, module):
        class ExplodingBundle:
            def policy_enabled(self):
                raise RuntimeError("boom")

        uninstall = aux_wrap.install_aux_wrappers(module, ExplodingBundle())
        result = module.call_llm(task="title", provider="optium-local",
                                 base_url="http://127.0.0.1:8025/v1", model=PINNED_MODEL, messages=[])
        uninstall()
        assert result == "response"
        assert module.calls[0]["extra_body"] is None


class TestPresetFallbackOmission:
    """P2c (card t_292c84bd, USER DIRECTIVE 2026-12-09): with NO moe_budget.default
    written anywhere, an unmatched aux model must be OMITTED (server preset hparams
    apply); an absolute aux pin is unaffected and still injects."""

    @staticmethod
    def cfg_no_default():
        return {
            "providers": {"optium-local": {"base_url": "http://127.0.0.1:8025/v1", "optium_fork": True}},
            "moe_budget": {
                "enabled": True,
                "model_caps": {"qwen4": 256, "default": 64},
                "aux_models": {PINNED_MODEL: 4},
            },
        }

    def make_unconfigured_bundle(self):
        cfg = self.cfg_no_default()
        return bundle_mod.Bundle(state=FakeState(), effective_config=lambda: cfg, env={})

    def test_unlisted_aux_unconfigured_not_injected(self, module):
        uninstall = install(module, self.make_unconfigured_bundle())
        module.call_llm(task="title", provider="optium-local",
                        base_url="http://127.0.0.1:8025/v1", model=UNLISTED_MODEL, messages=[])
        uninstall()
        assert module.calls[0]["extra_body"] is None

    def test_pinned_aux_still_injects_without_any_default(self, module):
        uninstall = install(module, self.make_unconfigured_bundle())
        module.call_llm(task="vision", provider="optium-local",
                        base_url="http://127.0.0.1:8025/v1", model=PINNED_MODEL, messages=[])
        uninstall()
        assert module.calls[0]["extra_body"]["kv_overrides"] == {"expert_used_count": 4}
