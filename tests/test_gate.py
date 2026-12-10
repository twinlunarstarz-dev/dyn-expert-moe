"""Gate matching: optium_fork entry detection, name/URL matching, feature flag."""

from dyn_expert_moe import gate

CONFIG = {
    "providers": {
        "optium-local": {"base_url": "http://127.0.0.1:8025/v1", "optium_fork": True},
        "plain-local": {"base_url": "http://127.0.0.1:9999/v1"},
        "string-flag": {"base_url": "http://10.0.0.5:8025/v1", "optium_fork": "true"},
    },
    "moe_budget": {"enabled": True},
}


class TestEntryDetection:
    def test_only_flagged_entries_listed(self):
        keys = [k for k, _ in gate.optium_provider_entries(CONFIG)]
        assert keys == ["optium-local", "string-flag"]

    def test_no_providers_block(self):
        assert gate.optium_provider_entries({}) == []
        assert gate.optium_provider_entries({"providers": "nope"}) == []


class TestNameMatching:
    def test_exact_key(self):
        gated, key = gate.is_optium_gated("optium-local", "", CONFIG)
        assert gated and key == "optium-local"

    def test_case_insensitive_and_custom_prefix(self):
        gated, key = gate.is_optium_gated("custom:OPTIUM-Local", "", CONFIG)
        assert gated and key == "optium-local"

    def test_unflagged_provider_not_gated(self):
        gated, _ = gate.is_optium_gated("plain-local", "", CONFIG)
        assert not gated

    def test_unknown_provider_no_url_not_gated(self):
        gated, _ = gate.is_optium_gated("openrouter", "https://openrouter.ai/api/v1", CONFIG)
        assert not gated


class TestUrlMatching:
    def test_exact_url(self):
        gated, key = gate.is_optium_gated("whatever", "http://127.0.0.1:8025/v1", CONFIG)
        assert gated and key == "optium-local"

    def test_host_port_match_ignores_path_difference(self):
        gated, key = gate.is_optium_gated("", "http://127.0.0.1:8025", CONFIG)
        assert gated and key == "optium-local"

    def test_different_port_not_gated(self):
        gated, _ = gate.is_optium_gated("", "http://127.0.0.1:9025/v1", CONFIG)
        assert not gated

    def test_trailing_slash_normalized(self):
        assert gate.norm_url("http://A.B:8025/v1/") == gate.norm_url("http://a.b:8025/v1")

    def test_string_flag_entry_matches(self):
        gated, key = gate.is_optium_gated("", "http://10.0.0.5:8025/v1", CONFIG)
        assert gated and key == "string-flag"


class TestFeatureFlag:
    def test_enabled_requires_explicit_truthy(self):
        assert gate.feature_enabled(CONFIG) is True
        assert gate.feature_enabled({"moe_budget": {"enabled": False}}) is False
        assert gate.feature_enabled({"moe_budget": {}}) is False
        assert gate.feature_enabled({}) is False

    def test_moe_budget_block_type_guard(self):
        assert gate.moe_budget_block({"moe_budget": "x"}) == {}
        assert gate.moe_budget_block({}) == {}
