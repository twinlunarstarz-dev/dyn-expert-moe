"""Resolver matrix: gate-independent pure logic — precedence, pins, delegate map,
clamps (incl. qwen4=256), merge rules (incl. aux_models global-only)."""

import pytest

from dyn_expert_moe import budget

QWEN4_CAPS = {"qwen4": 256, "default": 64}


class TestCoerce:
    def test_integers_and_rejects(self):
        assert budget.coerce_positive_int(8) == 8
        assert budget.coerce_positive_int(16.0) == 16
        assert budget.coerce_positive_int(0) is None
        assert budget.coerce_positive_int(-3) is None
        assert budget.coerce_positive_int(True) is None
        assert budget.coerce_positive_int("8") is None
        assert budget.coerce_positive_int(None) is None
        assert budget.coerce_positive_int(8.5) is None


class TestCaps:
    def test_qwen4_cap_256_exact_and_substring(self):
        assert budget.cap_for_model("qwen4", QWEN4_CAPS) == 256
        assert budget.cap_for_model("Qwen4Exp-30B-A3B-Instruct", QWEN4_CAPS) == 256
        assert budget.cap_for_model("qwen4exp.gguf", QWEN4_CAPS) == 256

    def test_default_cap_for_unknown_model(self):
        assert budget.cap_for_model("llama-3-70b", QWEN4_CAPS) == 64
        assert budget.cap_for_model(None, QWEN4_CAPS) == 64
        assert budget.cap_for_model("anything", {}) == 64

    def test_longest_key_wins(self):
        caps = {"qw": 32, "qwen4": 256}
        assert budget.cap_for_model("qwen4x-model", caps) == 256

    def test_profile_max_intersection(self):
        assert budget.effective_cap("qwen4", QWEN4_CAPS, 32) == 32
        assert budget.effective_cap("qwen4", QWEN4_CAPS, None) == 256
        assert budget.effective_cap("unknown-model", QWEN4_CAPS, 8) == 8

    def test_clamp_bounds(self):
        assert budget.clamp_k(512, 256) == 256
        assert budget.clamp_k(0, 256) == 1
        assert budget.clamp_k(-5, 64) == 1
        assert budget.clamp_k(18, 256) == 18
        assert budget.clamp_k("nope", 64) == 1


class TestAgentChain:
    def test_profile_default_beats_global(self):
        res = budget.resolve_k(kind="agent", profile_default=16, global_default=8, model_caps=QWEN4_CAPS)
        assert res["k"] == 16 and res["source"] == "profile_default"

    def test_global_default_when_explicitly_written(self):
        res = budget.resolve_k(kind="agent", profile_default=None, global_default=8, model_caps=QWEN4_CAPS)
        assert res["k"] == 8 and res["source"] == "global_default"

    def test_unset_everywhere_omits_field(self):
        # P2c (card t_292c84bd): no hidden constant anymore — nothing written
        # anywhere means resolve_k returns None and the field is omitted.
        res = budget.resolve_k(kind="agent", profile_default=None, global_default=None, model_caps=QWEN4_CAPS)
        assert res is None

    def test_session_override_beats_profile(self):
        res = budget.resolve_k(kind="agent", session_override=32, profile_default=16,
                               global_default=8, model_caps=QWEN4_CAPS)
        assert res["k"] == 32 and res["source"] == "session_override"

    def test_session_override_clamped_to_cap(self):
        res = budget.resolve_k(kind="agent", session_override=999, profile_default=16,
                               global_default=8, model_caps=QWEN4_CAPS, model="qwen4x")
        assert res["k"] == 256 and res["clamped"] is True and res["requested"] == 999

    def test_malformed_defaults_treated_as_unset(self):
        # P2c: a malformed explicit value is NOT SET — it must not resurrect a
        # hidden fallback; with nothing valid anywhere the field is omitted.
        res = budget.resolve_k(kind="agent", profile_default=0, global_default="eight", model_caps=QWEN4_CAPS)
        assert res is None


class TestPresetFallbackOmission:
    """P2c (card t_292c84bd, USER DIRECTIVE 2026-12-09): the model preset's
    load-time override-kv IS the fallback. With NO k configured anywhere every
    miss path returns None and the adapters OMIT ``expert_used_count`` from the
    wire entirely; the field is sent ONLY when explicitly set at one of the
    five tiers (session override, delegate pin, profiles.<name> section,
    profile-document default, explicit top-level moe_budget.default)."""

    def test_agent_nothing_configured_omits(self):
        assert budget.resolve_k(kind="agent", model_caps=QWEN4_CAPS) is None

    def test_explicit_top_level_default_still_injected(self):
        res = budget.resolve_k(kind="agent", global_default=8, model_caps=QWEN4_CAPS)
        assert res["k"] == 8 and res["source"] == "global_default"

    def test_session_override_alone_injected(self):
        res = budget.resolve_k(kind="agent", session_override=12, model_caps=QWEN4_CAPS)
        assert res["k"] == 12 and res["source"] == "session_override"

    def test_profile_section_default_alone_injected(self):
        res = budget.resolve_k(kind="agent", profile_section_default=16, model_caps=QWEN4_CAPS)
        assert res["k"] == 16 and res["source"] == budget.SOURCE_PROFILE_SECTION

    def test_profile_document_default_alone_injected(self):
        res = budget.resolve_k(kind="agent", profile_default=4, model_caps=QWEN4_CAPS)
        assert res["k"] == 4 and res["source"] == "profile_default"

    def test_delegate_pin_alone_injected(self):
        res = budget.resolve_k(kind="delegate", delegate_names=("code-worker",),
                               delegates={"code-worker": 18}, model_caps=QWEN4_CAPS)
        assert res["k"] == 18 and res["source"] == "delegate:code-worker"

    def test_delegate_miss_nothing_configured_omits(self):
        res = budget.resolve_k(kind="delegate", delegate_names=("nobody",),
                               delegates={"code-worker": 18}, model_caps=QWEN4_CAPS)
        assert res is None

    def test_aux_pin_unaffected_by_omission_semantics(self):
        res = budget.resolve_k(kind="aux", model="Vision-X", aux_models={"Vision-X": 4},
                               model_caps=QWEN4_CAPS)
        assert res["k"] == 4 and res["source"] == "aux_pin"

    def test_aux_unmatched_nothing_configured_omits(self):
        res = budget.resolve_k(kind="aux", model="Vision-Y", aux_models={"Vision-X": 4},
                               model_caps=QWEN4_CAPS)
        assert res is None

    def test_clamp_still_applies_to_explicit_default(self):
        res = budget.resolve_k(kind="agent", global_default=999, model_caps=QWEN4_CAPS,
                               model="qwen4")
        assert res["k"] == 256 and res["clamped"] is True and res["requested"] == 999


class TestDelegateChain:
    def test_delegate_pin_hit(self):
        delegates = {"code-worker": 18, "research-worker": 4}
        res = budget.resolve_k(kind="delegate", delegate_names=("code-worker",), delegates=delegates,
                               profile_default=8, global_default=8, model_caps=QWEN4_CAPS)
        assert res["k"] == 18 and res["source"] == "delegate:code-worker"

    def test_first_matching_identity_wins(self):
        delegates = {"alpha": 12, "beta": 20}
        res = budget.resolve_k(kind="delegate", delegate_names=("alpha", "beta"), delegates=delegates,
                               profile_default=8, global_default=8, model_caps=QWEN4_CAPS)
        assert res["k"] == 12 and res["source"] == "delegate:alpha"

    def test_delegate_miss_falls_to_chain(self):
        res = budget.resolve_k(kind="delegate", delegate_names=("nobody",), delegates={"code-worker": 18},
                               session_override=None, profile_default=16, global_default=8, model_caps=QWEN4_CAPS)
        assert res["k"] == 16 and res["source"] == "profile_default"

    def test_case_insensitive_delegate_key(self):
        res = budget.resolve_k(kind="delegate", delegate_names=("Code-Worker",), delegates={"code-worker": 18},
                               profile_default=8, global_default=8, model_caps=QWEN4_CAPS)
        assert res["k"] == 18

    def test_session_override_beats_delegate_pin(self):
        res = budget.resolve_k(kind="delegate", delegate_names=("code-worker",),
                               delegates={"code-worker": 18}, session_override=24,
                               profile_default=8, global_default=8, model_caps=QWEN4_CAPS)
        assert res["k"] == 24 and res["source"] == "session_override"

    def test_delegate_pin_clamped(self):
        res = budget.resolve_k(kind="delegate", delegate_names=("w",), delegates={"w": 512},
                               profile_default=8, global_default=8, model_caps=QWEN4_CAPS, model="qwen4")
        assert res["k"] == 256 and res["clamped"] is True


class TestAuxPins:
    AUX = {"Qwen3-VL-8B-Q4_K_M": 4}

    def test_absolute_pin_exact_match(self):
        res = budget.resolve_k(kind="aux", model="Qwen3-VL-8B-Q4_K_M", aux_models=self.AUX,
                               profile_default=16, global_default=8, model_caps=QWEN4_CAPS)
        assert res["k"] == 4 and res["source"] == "aux_pin"

    def test_pin_beats_everything_including_session_override_argument(self):
        res = budget.resolve_k(kind="aux", model="Qwen3-VL-8B-Q4_K_M", aux_models=self.AUX,
                               session_override=64, profile_default=16, global_default=8, model_caps=QWEN4_CAPS)
        assert res["k"] == 4 and res["source"] == "aux_pin"

    def test_pin_case_insensitive_fallback_only(self):
        res = budget.resolve_k(kind="aux", model="qwen3-vl-8b-q4_k_m", aux_models=self.AUX,
                               profile_default=16, global_default=8, model_caps=QWEN4_CAPS)
        assert res["k"] == 4
        loose = budget.resolve_k(kind="aux", model="Qwen3-VL-8B-Q4_K_M-extra", aux_models=self.AUX,
                                 profile_default=16, global_default=8, model_caps=QWEN4_CAPS)
        assert loose["source"] == "profile_default"

    def test_unmatched_aux_falls_to_profile_default(self):
        res = budget.resolve_k(kind="aux", model="SomeOther-Vision", aux_models=self.AUX,
                               profile_default=4, global_default=8, model_caps=QWEN4_CAPS)
        assert res["k"] == 4 and res["source"] == "profile_default"

    def test_pin_clamped_to_cap(self):
        res = budget.resolve_k(kind="aux", model="VisionMax", aux_models={"VisionMax": 999},
                               profile_default=8, global_default=8, model_caps={"default": 64})
        assert res["k"] == 64 and res["clamped"] is True

    def test_no_model_no_pin(self):
        res = budget.resolve_k(kind="aux", model=None, aux_models=self.AUX,
                               profile_default=8, global_default=8, model_caps=QWEN4_CAPS)
        assert res["source"] == "profile_default"


class TestPresetsAndCeiling:
    PRESETS = {"research": 4, "standard": 8, "coding": 16, "deep": 18}

    def test_preset_lookup_case_insensitive(self):
        assert budget.resolve_preset("Coding", self.PRESETS) == 16
        assert budget.resolve_preset("nope", self.PRESETS) is None
        assert budget.resolve_preset(None, self.PRESETS) is None

    def test_configured_ceiling_includes_default_entry(self):
        assert budget.configured_ceiling({"qwen4": 256, "default": 64}) == 256
        assert budget.configured_ceiling({}) == 64


class TestMerge:
    GLOBAL = {
        "enabled": True, "default": 8,
        "presets": {"research": 4, "standard": 8},
        "model_caps": {"qwen4": 256, "default": 64},
        "delegates": {"code-worker": 18},
        "aux_models": {"Qwen3-VL-8B-Q4_K_M": 4},
    }

    def test_scalar_profile_wins_one_to_one(self):
        merged, warnings = budget.merge_moe_budget(self.GLOBAL, {"default": 16, "max": 32})
        assert merged["default"] == 16 and merged["max"] == 32
        assert merged["enabled"] is True
        assert warnings == []

    def test_maps_merge_per_key_profile_priority(self):
        merged, _ = budget.merge_moe_budget(
            self.GLOBAL,
            {"presets": {"research": 2, "ultra": 32}, "delegates": {"code-worker": 24}},
        )
        assert merged["presets"] == {"research": 2, "standard": 8, "ultra": 32}
        assert merged["delegates"] == {"code-worker": 24}
        assert merged["model_caps"] == {"qwen4": 256, "default": 64}

    def test_profile_aux_models_discarded_with_warning(self):
        merged, warnings = budget.merge_moe_budget(
            self.GLOBAL, {"aux_models": {"Qwen3-VL-8B-Q4_K_M": 99, "Other": 2}}
        )
        assert merged["aux_models"] == {"Qwen3-VL-8B-Q4_K_M": 4}
        assert any("GLOBAL-ONLY" in w for w in warnings)

    def test_enabled_false_from_profile_overrides_global_true(self):
        merged, _ = budget.merge_moe_budget(self.GLOBAL, {"enabled": False})
        assert merged["enabled"] is False

    def test_malformed_entries_dropped_with_warnings(self):
        merged, warnings = budget.merge_moe_budget(
            {"default": "eight", "presets": {"good": 4, "bad": "x"}, "aux_models": {"m": -1}},
            {"max": None},
        )
        assert "default" not in merged
        assert merged["presets"] == {"good": 4}
        assert "aux_models" not in merged or merged.get("aux_models") == {}
        assert len(warnings) >= 2

    def test_empty_blocks(self):
        merged, warnings = budget.merge_moe_budget({}, None)
        assert merged == {"aux_models": {}}
        assert warnings == []