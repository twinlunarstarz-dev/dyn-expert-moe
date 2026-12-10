"""Per-profile budget sections in the shared config (orchestrator decide A,
card t_8fa194bb, 2026-12-09): moe_budget.profiles sections keyed by
HERMES_PROFILE inside ONE shared document — symlink topology untouched.

Covers the card's five required areas:
1. profiles-section precedence over top-level default/max;
2. unknown-profile fallthrough to top-level;
3. HERMES_PROFILE missing => top-level only;
4. per-profile max intersecting model_caps unchanged;
5. aux absolute pins immune to the profiles section (incl. nested-aux discard).
Plus merge normalization, tool preset overlay, and the wire-shape evidence
writer for evidence/profile_section_samples.json.
"""

import json
from pathlib import Path

import pytest

from dyn_expert_moe import budget, config_source, middleware, tools_impl
from dyn_expert_moe.bundle import Bundle
from dyn_expert_moe.session_state import FakeState

EVIDENCE_PATH = Path(__file__).resolve().parents[1] / "evidence" / "profile_section_samples.json"

PINNED_MODEL = "Qwen3-VL-8B-Q4_K_M"
UNLISTED_MODEL = "Summarizer-Y-7B"
QWEN4_MODEL = "Qwen4Exp-30B-A3B-Instruct"


def base_config():
    return {
        "providers": {"optium-local": {"base_url": "http://127.0.0.1:8025/v1", "optium_fork": True}},
        "moe_budget": {
            "enabled": True,
            "default": 8,
            "presets": {"research": 4, "standard": 8, "coding": 16, "deep": 18},
            "model_caps": {"qwen4": 256, "default": 64},
            "delegates": {"code-worker": 18},
            "aux_models": {PINNED_MODEL: 4},
            "profiles": {
                "code": {"default": 16, "max": 32},
                "research": {"default": 4, "presets": {"coding": 24}},
            },
        },
    }


BASE_CFG = base_config()

GATED_CTX = {
    "provider": "optium-local",
    "base_url": "http://127.0.0.1:8025/v1",
    "model": QWEN4_MODEL,
    "session_id": "sess-prof-1",
}
REQUEST = {"model": QWEN4_MODEL, "messages": [{"role": "user", "content": "hi"}]}


def make_bundle(env=None, mutate=None):
    cfg = json.loads(json.dumps(BASE_CFG))
    if mutate is not None:
        mutate(cfg)
    return Bundle(state=FakeState(), effective_config=lambda: cfg, env=dict(env or {}))


def wire_k(bundle, context=None):
    cb = middleware.build_llm_request_middleware(bundle)
    out = cb(dict(REQUEST), **(context or GATED_CTX))
    assert out is not None, "gated request produced no rewrite"
    return out


class TestProfilesMergeNormalization:
    def test_well_formed_sections_normalized(self):
        merged, warnings = budget.merge_moe_budget(base_config()["moe_budget"], {})
        assert merged["profiles"]["code"] == {"default": 16, "max": 32}
        assert merged["profiles"]["research"] == {"default": 4, "presets": {"coding": 24}}
        assert warnings == []

    def test_cross_doc_profiles_merge_per_key(self):
        glob_block = {"profiles": {"code": {"default": 16, "max": 32}}}
        prof_block = {"profiles": {"code": {"default": 24}, "extra": {"default": 2}}}
        merged, warnings = budget.merge_moe_budget(glob_block, prof_block)
        assert merged["profiles"]["code"] == {"default": 24, "max": 32}
        assert merged["profiles"]["extra"] == {"default": 2}
        assert warnings == []

    def test_non_mapping_profiles_map_dropped_with_warning(self):
        merged, warnings = budget.merge_moe_budget({"profiles": "code"}, {})
        assert "profiles" not in merged
        assert any("must be a mapping" in w for w in warnings)

    def test_entry_validation_aux_immune_and_unknown_keys(self):
        raw = {"profiles": {
            "ok": {"default": 12},
            5: {"default": 8},
            "shadow": {"default": 8, "aux_models": {PINNED_MODEL: 99}},
            "junk": {"max": "big", "speed": 4, "presets": {"fast": 2}},
        }}
        merged, warnings = budget.merge_moe_budget(raw, {})
        assert merged["profiles"]["ok"] == {"default": 12}
        assert 5 not in merged["profiles"] and "5" not in merged["profiles"]
        assert merged["profiles"]["shadow"] == {"default": 8}
        assert any("GLOBAL-ONLY" in w for w in warnings)
        assert merged["profiles"]["junk"] == {"presets": {"fast": 2}}
        assert any("unsupported" in w for w in warnings)
        assert any("malformed" in w for w in warnings)
        assert any("non-empty string" in w for w in warnings)

    def test_malformed_scalars_and_presets_dropped_per_key(self):
        raw = {"profiles": {"half": {"default": "sixteen", "max": 0, "presets": {"good": 4, "bad": "x"}}}}
        merged, warnings = budget.merge_moe_budget(raw, {})
        assert merged["profiles"]["half"] == {"presets": {"good": 4}}
        assert sum(1 for w in warnings if "malformed" in w) >= 3

    def test_absent_profiles_leaves_merged_unchanged(self):
        merged, warnings = budget.merge_moe_budget({"default": 8}, None)
        assert "profiles" not in merged
        assert warnings == []

    def test_empty_entry_dropped_with_warning(self):
        merged, warnings = budget.merge_moe_budget({"profiles": {"ghost": {"speed": 4}}}, {})
        assert "profiles" not in merged
        assert any("unsupported" in w for w in warnings)


class TestProfileOverridesView:
    @pytest.fixture()
    def merged_block(self):
        block, _warnings = budget.merge_moe_budget(base_config()["moe_budget"], {})
        return block

    def test_section_beats_top_level_scalars(self, merged_block):
        view = budget.resolve_profile_overrides(merged_block, "code")
        assert view["default"] == 16 and view["max"] == 32
        assert view["presets"]["coding"] == 16

    def test_presets_overlay_per_key(self, merged_block):
        view = budget.resolve_profile_overrides(merged_block, "research")
        assert view["default"] == 4 and view["max"] is None
        assert view["presets"] == {"research": 4, "standard": 8, "coding": 24, "deep": 18}

    def test_unknown_profile_returns_top_level_only(self, merged_block):
        view = budget.resolve_profile_overrides(merged_block, "ghost")
        assert view == {"default": None, "max": None,
                        "presets": {"research": 4, "standard": 8, "coding": 16, "deep": 18}}

    def test_missing_or_blank_profile_name(self, merged_block):
        for name in (None, "", "   ", 42, True):
            view = budget.resolve_profile_overrides(merged_block, name)
            assert view["default"] is None and view["max"] is None

    def test_case_insensitive_lookup(self):
        block, _warnings = budget.merge_moe_budget({"profiles": {"Code": {"default": 16}}}, {})
        assert budget.resolve_profile_overrides(block, "code")["default"] == 16


class TestSectionChainInResolver:
    CAPS = {"qwen4": 256, "default": 64}

    def test_section_default_tagged_profile_section(self):
        res = budget.resolve_k(kind="agent", profile_section_default=16,
                               profile_default=8, global_default=8, model_caps=self.CAPS)
        assert res["k"] == 16 and res["source"] == budget.SOURCE_PROFILE_SECTION

    def test_session_override_beats_section(self):
        res = budget.resolve_k(kind="agent", session_override=64, profile_section_default=16,
                               profile_default=8, global_default=8, model_caps=self.CAPS)
        assert res["k"] == 64 and res["source"] == "session_override"

    def test_section_max_intersects_model_caps(self):
        tighter = budget.resolve_k(kind="agent", session_override=999, profile_max=32,
                                   model="Qwen4Exp-30B", model_caps=self.CAPS)
        assert tighter["k"] == 32 and tighter["clamped"] is True
        larger = budget.resolve_k(kind="agent", session_override=999, profile_max=512,
                                  model="qwen4", model_caps=self.CAPS)
        assert larger["k"] == 256 and larger["clamped"] is True
        floor_tightening = budget.resolve_k(kind="agent", session_override=999, profile_max=32,
                                            model="llama-x", model_caps=self.CAPS)
        assert floor_tightening["k"] == 32

    def test_malformed_section_default_falls_through(self):
        res = budget.resolve_k(kind="agent", profile_section_default="sixteen",
                               profile_default=8, global_default=8, model_caps=self.CAPS)
        assert res["k"] == 8 and res["source"] == "profile_default"


class TestBundledSectionsEndToEnd:
    def test_section_drives_wire_k(self):
        out = wire_k(make_bundle({"HERMES_PROFILE": "code"}))
        assert out["request"]["extra_body"]["kv_overrides"] == {"expert_used_count": 16}
        assert "profile_section" in out["reason"]

    def test_two_profiles_distinct_ks_same_config(self):
        code_out = wire_k(make_bundle({"HERMES_PROFILE": "code"}))
        research_out = wire_k(make_bundle({"HERMES_PROFILE": "research"}))
        assert code_out["request"]["extra_body"]["kv_overrides"] == {"expert_used_count": 16}
        assert research_out["request"]["extra_body"]["kv_overrides"] == {"expert_used_count": 4}

    def test_unknown_profile_falls_through_to_top_level(self):
        out = wire_k(make_bundle({"HERMES_PROFILE": "ghost"}))
        assert out["request"]["extra_body"]["kv_overrides"] == {"expert_used_count": 8}
        assert "profile_section" not in out["reason"]

    def test_missing_hermes_profile_top_level_only(self):
        for env in ({}, {"HERMES_PROFILE": ""}, {"HERMES_PROFILE": "   "}):
            out = wire_k(make_bundle(env))
            assert out["request"]["extra_body"]["kv_overrides"] == {"expert_used_count": 8}

    def test_session_override_beats_section_on_wire(self):
        bundle = make_bundle({"HERMES_PROFILE": "code"})
        bundle.store.set("sess-prof-1", 24)
        out = wire_k(bundle)
        assert out["request"]["extra_body"]["kv_overrides"] == {"expert_used_count": 24}
        assert "session_override" in out["reason"]

    def test_section_max_clamps_wire_k(self):
        bundle = make_bundle({"HERMES_PROFILE": "code"})
        bundle.store.set("sess-prof-1", 999)
        out = wire_k(bundle)
        assert out["request"]["extra_body"]["kv_overrides"] == {"expert_used_count": 32}

    def test_delegate_pin_still_wins_over_section(self):
        bundle = make_bundle({"HERMES_PROFILE": "code", "HERMES_MOE_BUDGET_DELEGATE": "code-worker"})
        out = wire_k(bundle)
        assert out["request"]["extra_body"]["kv_overrides"] == {"expert_used_count": 18}
        assert "delegate:code-worker" in out["reason"]


class TestAuxImmunity:
    def test_pin_beats_section_default(self):
        bundle = make_bundle({"HERMES_PROFILE": "code"})
        res = bundle.resolve_aux(model=PINNED_MODEL, config={})
        assert res["k"] == 4 and res["source"] == "aux_pin"

    def test_unmatched_aux_uses_section_default_of_calling_profile(self):
        code_res = make_bundle({"HERMES_PROFILE": "code"}).resolve_aux(model=UNLISTED_MODEL, config={})
        assert code_res["k"] == 16 and code_res["source"] == budget.SOURCE_PROFILE_SECTION
        research_res = make_bundle({"HERMES_PROFILE": "research"}).resolve_aux(model=UNLISTED_MODEL, config={})
        assert research_res["k"] == 4

    def test_nested_aux_models_in_section_discarded_end_to_end(self):
        def mutate(cfg):
            cfg["moe_budget"]["profiles"]["research"]["aux_models"] = {PINNED_MODEL: 99}
            cfg["moe_budget"]["profiles"]["research"]["default"] = 6

        cfg = json.loads(json.dumps(BASE_CFG))
        mutate(cfg)
        policy = config_source.build_policy(cfg, cfg, same_document=True)
        assert any("GLOBAL-ONLY" in w for w in policy.warnings)
        assert "aux_models" not in policy.merged["profiles"]["research"]
        bundle = Bundle(state=FakeState(), effective_config=lambda: cfg, env={"HERMES_PROFILE": "research"})
        pin_res = bundle.resolve_aux(model=PINNED_MODEL, config={})
        assert pin_res["k"] == 4, "global pin must survive the discarded section shadow"
        loose_res = bundle.resolve_aux(model=UNLISTED_MODEL, config={})
        assert loose_res["k"] == 6, "unmatched aux uses the mutated section default"


class TestToolWithSections:
    @staticmethod
    def handler_for(env):
        return tools_impl.build_handler(make_bundle(env))

    def test_preset_resolution_uses_section_overlay(self):
        handler = self.handler_for({"HERMES_PROFILE": "research"})
        out = json.loads(handler({"preset": "coding"}, session_id="s1"))
        assert out["ok"] is True and out["k"] == 24

    def test_global_presets_when_profile_has_no_overlay(self):
        handler = self.handler_for({"HERMES_PROFILE": "code"})
        out = json.loads(handler({"preset": "coding"}, session_id="s2"))
        assert out["k"] == 16

    def test_unknown_preset_error_lists_overlay_keys(self):
        handler = self.handler_for({"HERMES_PROFILE": "research"})
        out = json.loads(handler({"preset": "turbo"}, session_id="s3"))
        assert out["ok"] is False
        for name in ("research", "standard", "coding", "deep"):
            assert name in out["error"]

    def test_effective_cap_bounds_reflect_section_max(self):
        code_out = json.loads(self.handler_for({"HERMES_PROFILE": "code"})({"k": 8}, session_id="s4"))
        assert code_out["effective_cap_bounds"] == 32
        research_out = json.loads(self.handler_for({"HERMES_PROFILE": "research"})({"k": 8}, session_id="s5"))
        assert research_out["effective_cap_bounds"] == 64


class TestPolicySummaryAndEvidence:
    def test_summary_lists_profiles(self):
        policy = config_source.build_policy(BASE_CFG, BASE_CFG, same_document=True)
        assert policy.summary()["profiles"] == ["code", "research"]

    def test_profile_wire_evidence_written(self):
        section_out = wire_k(make_bundle({"HERMES_PROFILE": "code"}))
        top_out = wire_k(make_bundle({}))
        ghost_out = wire_k(make_bundle({"HERMES_PROFILE": "ghost"}))
        clamp_bundle = make_bundle({"HERMES_PROFILE": "code"})
        clamp_bundle.store.set("sess-prof-1", 999)
        clamp_out = wire_k(clamp_bundle)
        aux_res = make_bundle({"HERMES_PROFILE": "code"}).resolve_aux(model=PINNED_MODEL, config={})

        samples = {
            "note": "decide A (t_8fa194bb): moe_budget.profiles sections in the shared config "
                    "drive k; top-level scalars remain the in-plugin fallback (P2c: with NOTHING "
                    "configured the field is omitted and the server preset's override-kv applies). "
                    "All values below come from real middleware/resolver runs over the base fixture config.",
            "config_profiles_block": BASE_CFG["moe_budget"]["profiles"],
            "profile_section_request": {
                "env": {"HERMES_PROFILE": "code"},
                "wire_extra_body": section_out["request"]["extra_body"],
                "middleware_reason": section_out["reason"],
            },
            "top_level_default_request": {
                "env": {},
                "wire_extra_body": top_out["request"]["extra_body"],
                "middleware_reason": top_out["reason"],
            },
            "unknown_profile_request": {
                "env": {"HERMES_PROFILE": "ghost"},
                "wire_extra_body": ghost_out["request"]["extra_body"],
            },
            "section_max_clamp_request": {
                "env": {"HERMES_PROFILE": "code"},
                "session_override": 999,
                "wire_extra_body": clamp_out["request"]["extra_body"],
                "bound": "min(qwen4 cap 256, profiles.code.max 32) = 32",
            },
            "aux_pin_under_section_profile": {
                "env": {"HERMES_PROFILE": "code"},
                "model": PINNED_MODEL,
                "wire_k": aux_res["k"],
                "source": aux_res["source"],
                "note": "absolute global pin unaffected by the profiles section",
            },
        }
        EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
        nl = chr(10)
        EVIDENCE_PATH.write_text(json.dumps(samples, indent=2) + nl, encoding="utf-8")
        assert EVIDENCE_PATH.is_file()
        assert samples["profile_section_request"]["wire_extra_body"] == {"kv_overrides": {"expert_used_count": 16}}
        assert samples["top_level_default_request"]["wire_extra_body"] == {"kv_overrides": {"expert_used_count": 8}}
        assert samples["section_max_clamp_request"]["wire_extra_body"] == {"kv_overrides": {"expert_used_count": 32}}
        assert samples["aux_pin_under_section_profile"]["wire_k"] == 4
