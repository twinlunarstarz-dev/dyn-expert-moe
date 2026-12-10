"""Wire-shape evidence: gated vs non-gated outbound request JSON.

Writes evidence/sample_requests.json (card evidence item 3) and asserts the
byte-identical-traffic contract for non-optium providers: middleware returns
None and the caller's request object is untouched (no kv_overrides anywhere).
"""

import json
from pathlib import Path

import pytest

from dyn_expert_moe import bundle as bundle_mod, middleware
from dyn_expert_moe.session_state import FakeState

EVIDENCE_PATH = Path(__file__).resolve().parents[1] / "evidence" / "sample_requests.json"

GLOBAL_CFG = {
    "providers": {
        "optium-local": {"base_url": "http://127.0.0.1:8025/v1", "optium_fork": True},
        "openrouter-main": {"base_url": "https://openrouter.ai/api/v1"},
    },
    "moe_budget": {
        "enabled": True,
        "default": 8,
        "presets": {"research": 4, "standard": 8, "coding": 16, "deep": 18},
        "model_caps": {"qwen4": 256, "default": 64},
        "delegates": {"code-worker": 18},
        "aux_models": {"Qwen3-VL-8B-Q4_K_M": 4},
    },
}


def make_bundle(env=None, state=None, profile_default_override=None):
    cfg = json.loads(json.dumps(GLOBAL_CFG))
    if profile_default_override is not None:
        cfg["moe_budget"]["default"] = profile_default_override
    return bundle_mod.Bundle(
        state=state if state is not None else FakeState(),
        effective_config=lambda: cfg,
        env=env if env is not None else {},
    )


# P2c (card t_292c84bd): feature enabled + provider gated, but NO k configured
# anywhere — no default, no profiles sections, no delegates, no aux pins. The
# middleware must OMIT expert_used_count entirely (preset = fallback).
UNCONFIGURED_CFG = {
    "providers": {
        "optium-local": {"base_url": "http://127.0.0.1:8025/v1", "optium_fork": True},
    },
    "moe_budget": {
        "enabled": True,
        "model_caps": {"qwen4": 256, "default": 64},
    },
}


def make_unconfigured_bundle(env=None, state=None):
    cfg = json.loads(json.dumps(UNCONFIGURED_CFG))
    return bundle_mod.Bundle(
        state=state if state is not None else FakeState(),
        effective_config=lambda: cfg,
        env=env if env is not None else {},
    )


BASE_REQUEST = {
    "model": "Qwen4Exp-30B-A3B-Instruct",
    "messages": [{"role": "user", "content": "hello"}],
    "max_tokens": 1024,
    "temperature": 0.6,
}

GATED_CONTEXT = {
    "provider": "optium-local",
    "base_url": "http://127.0.0.1:8025/v1",
    "model": "Qwen4Exp-30B-A3B-Instruct",
    "session_id": "sess-evidence-1",
    "api_mode": "chat_completions",
}

NON_GATED_CONTEXT = {
    "provider": "openrouter-main",
    "base_url": "https://openrouter.ai/api/v1",
    "model": "some/cloud-model",
    "session_id": "sess-evidence-2",
    "api_mode": "chat_completions",
}


@pytest.fixture(scope="module")
def samples():
    bundle = make_bundle()
    cb = middleware.build_llm_request_middleware(bundle)

    gated_out = cb(dict(BASE_REQUEST), **GATED_CONTEXT)
    assert gated_out is not None

    existing_eb_request = dict(BASE_REQUEST)
    existing_eb_request["extra_body"] = {"reasoning": {"enabled": True}, "service_tier": "default"}
    gated_existing = cb(existing_eb_request, **GATED_CONTEXT)
    assert gated_existing is not None

    plain_request = dict(BASE_REQUEST)
    plain_before = json.dumps(plain_request, sort_keys=True)
    non_gated_out = cb(plain_request, **NON_GATED_CONTEXT)
    assert non_gated_out is None
    assert json.dumps(plain_request, sort_keys=True) == plain_before

    disabled_bundle = make_bundle()
    disabled_bundle._effective_config = lambda: {**GLOBAL_CFG, "moe_budget": {**GLOBAL_CFG["moe_budget"], "enabled": False}}
    disabled_cb = middleware.build_llm_request_middleware(disabled_bundle)
    disabled_request = dict(BASE_REQUEST)
    assert disabled_cb(disabled_request, **GATED_CONTEXT) is None
    assert "kv_overrides" not in json.dumps(disabled_request)

    # P2c omit-mode sample: gated provider, feature enabled, nothing configured.
    unconfigured_request = dict(BASE_REQUEST)
    unconfigured_before = json.dumps(unconfigured_request, sort_keys=True)
    unconfigured_cb = middleware.build_llm_request_middleware(make_unconfigured_bundle())
    unconfigured_out = unconfigured_cb(unconfigured_request, **GATED_CONTEXT)
    assert unconfigured_out is None
    assert json.dumps(unconfigured_request, sort_keys=True) == unconfigured_before

    return {
        "gated_provider_request": {
            "context": {k: GATED_CONTEXT[k] for k in ("provider", "base_url", "model")},
            "returned_by_middleware": {
                "source": gated_out.get("source"),
                "reason": gated_out.get("reason"),
                "request_extra_body": gated_out["request"].get("extra_body"),
                "full_request_keys": sorted(gated_out["request"].keys()),
            },
        },
        "gated_provider_with_preexisting_extra_body": {
            "before_extra_body": existing_eb_request["extra_body"],
            "after_extra_body": gated_existing["request"]["extra_body"],
        },
        "non_gated_provider_request": {
            "context": {k: NON_GATED_CONTEXT[k] for k in ("provider", "base_url")},
            "middleware_return": None,
            "request_unchanged": plain_request,
            "note": "byte-identical traffic: field never attached",
        },
        "feature_disabled_request": {
            "middleware_return": None,
            "note": "moe_budget.enabled false => fully inert even on a gated provider",
        },
        "unconfigured_gated_provider_request": {
            "context": {k: GATED_CONTEXT[k] for k in ("provider", "base_url", "model")},
            "config_note": "P2c omit mode: moe_budget enabled + optium gate present, but NO k "
                           "configured anywhere (no default / profiles sections / delegates / "
                           "aux_models / session override)",
            "middleware_return": None,
            "request_unchanged": unconfigured_request,
            "note": "expert_used_count OMITTED entirely — server applies load-time hparams from "
                    "the model preset's override-kv (BF16 preset pins int:16); preset = fallback",
        },
    }


def test_sample_written(samples):
    EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVIDENCE_PATH.write_text(json.dumps(samples, indent=2) + "\n", encoding="utf-8")
    assert EVIDENCE_PATH.is_file()


def test_gated_shape(samples):
    extra_body = samples["gated_provider_request"]["returned_by_middleware"]["request_extra_body"]
    assert extra_body == {"kv_overrides": {"expert_used_count": 8}}


def test_preexisting_extra_body_preserved(samples):
    after = samples["gated_provider_with_preexisting_extra_body"]["after_extra_body"]
    assert after["reasoning"] == {"enabled": True}
    assert after["service_tier"] == "default"
    assert after["kv_overrides"] == {"expert_used_count": 8}


def test_session_override_flows_to_wire():
    state = FakeState()
    bundle = make_bundle(state=state)
    bundle.store.set("sess-evidence-1", 32)
    cb = middleware.build_llm_request_middleware(bundle)
    out = cb(dict(BASE_REQUEST), **GATED_CONTEXT)
    assert out["request"]["extra_body"]["kv_overrides"]["expert_used_count"] == 32


def test_delegate_identity_from_env():
    bundle = make_bundle(env={"HERMES_MOE_BUDGET_DELEGATE": "code-worker"})
    cb = middleware.build_llm_request_middleware(bundle)
    out = cb(dict(BASE_REQUEST), **GATED_CONTEXT)
    assert out["request"]["extra_body"]["kv_overrides"]["expert_used_count"] == 18
    assert "delegate:code-worker" in out["reason"]


def test_qwen4_clamp_on_wire():
    bundle = make_bundle()
    bundle.store.set("sess-evidence-1", 999)
    cb = middleware.build_llm_request_middleware(bundle)
    out = cb(dict(BASE_REQUEST), **GATED_CONTEXT)
    assert out["request"]["extra_body"]["kv_overrides"]["expert_used_count"] == 256


def test_url_only_gate_match():
    bundle = make_bundle()
    cb = middleware.build_llm_request_middleware(bundle)
    context = dict(GATED_CONTEXT)
    context["provider"] = "some-runtime-label"
    out = cb(dict(BASE_REQUEST), **context)
    assert out is not None


class TestPresetFallbackOmission:
    """P2c (card t_292c84bd): no k configured anywhere => the field is OMITTED
    from gated traffic entirely; an explicit session override still injects."""

    def test_unconfigured_gated_request_returns_none(self):
        request = dict(BASE_REQUEST)
        before = json.dumps(request, sort_keys=True)
        cb = middleware.build_llm_request_middleware(make_unconfigured_bundle())
        out = cb(request, **GATED_CONTEXT)
        assert out is None
        assert json.dumps(request, sort_keys=True) == before
        assert "kv_overrides" not in json.dumps(request)
        assert "expert_used_count" not in json.dumps(request)

    def test_evidence_sample_records_omit_mode(self, samples):
        sample = samples["unconfigured_gated_provider_request"]
        assert sample["middleware_return"] is None
        assert "kv_overrides" not in json.dumps(sample["request_unchanged"])

    def test_session_override_still_injects_without_configured_default(self):
        bundle = make_unconfigured_bundle(state=FakeState())
        bundle.store.set("sess-evidence-1", 16)
        cb = middleware.build_llm_request_middleware(bundle)
        out = cb(dict(BASE_REQUEST), **GATED_CONTEXT)
        assert out is not None
        assert out["request"]["extra_body"]["kv_overrides"] == {"expert_used_count": 16}
        assert "session_override" in out["reason"]

    def test_aux_unmatched_unconfigured_not_injected(self):
        from dyn_expert_moe import aux_wrap

        class FakeAuxModule:
            def __init__(self):
                self.calls = []

            def call_llm(self, task=None, *, provider=None, model=None, base_url=None,
                         main_runtime=None, messages=None, extra_body=None, **kwargs):
                self.calls.append({"extra_body": extra_body})
                return "ok"

        module = FakeAuxModule()
        bundle = make_unconfigured_bundle()
        uninstall = aux_wrap.install_aux_wrappers(module, bundle, model_resolver=lambda task: None)
        module.call_llm(task="title", provider="optium-local",
                        base_url="http://127.0.0.1:8025/v1", model="Unlisted-Aux", messages=[])
        uninstall()
        assert module.calls[0]["extra_body"] is None

    def test_aux_pin_still_injects_without_any_default(self):
        cfg = json.loads(json.dumps(UNCONFIGURED_CFG))
        cfg["moe_budget"]["aux_models"] = {"Pinned-Vision": 4}
        bundle = bundle_mod.Bundle(state=FakeState(), effective_config=lambda: cfg, env={})
        pinned = bundle.resolve_aux(model="Pinned-Vision", config={})
        assert pinned is not None and pinned["k"] == 4 and pinned["source"] == "aux_pin"
        loose = bundle.resolve_aux(model="Unlisted-Aux", config={})
        assert loose is None, "unmatched aux with nothing configured must omit, not fall back to 8"