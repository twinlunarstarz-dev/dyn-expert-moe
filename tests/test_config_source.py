"""Config discovery + policy assembly over fake filesystems (tmp_path)."""

import textwrap

import pytest

from dyn_expert_moe import config_source, session_state


@pytest.fixture(autouse=True)
def _clear_cache():
    config_source.clear_file_cache()
    yield
    config_source.clear_file_cache()


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


class TestDiscovery:
    def test_profiles_convention(self, tmp_path):
        root = tmp_path / ".hermes"
        (_write(root / "config.yaml", "a: 1"))
        profile_home = root / "profiles" / "code"
        profile_home.mkdir(parents=True)
        found = config_source.discover_global_config_path(profile_home=profile_home, env={})
        assert found == root / "config.yaml"

    def test_explicit_setting_wins(self, tmp_path):
        root = tmp_path / ".hermes"
        explicit = _write(root / "custom-global.yaml", "a: 1")
        profile_home = root / "profiles" / "code"
        profile_home.mkdir(parents=True)
        _write(root / "config.yaml", "b: 2")
        found = config_source.discover_global_config_path(
            profile_home=profile_home, env={}, explicit=explicit)
        assert found == explicit

    def test_delegated_child_context_env(self, tmp_path):
        ctx_dir = tmp_path / "ctx"
        _write(ctx_dir / "config.yaml", "a: 1")
        found = config_source.discover_global_config_path(env={"HERMES_DELEGATED_CHILD_CONTEXT": str(ctx_dir)})
        assert found == ctx_dir / "config.yaml"

    def test_single_home_fallback(self, tmp_path):
        home = tmp_path / "solo"
        _write(home / "config.yaml", "a: 1")
        found = config_source.discover_global_config_path(profile_home=home, env={})
        assert found == home / "config.yaml"

    def test_nothing_found(self, tmp_path):
        empty = tmp_path / "nowhere"
        empty.mkdir()
        assert config_source.discover_global_config_path(profile_home=empty, env={}) is None


class TestFileReads:
    def test_missing_and_non_mapping(self, tmp_path):
        assert config_source.read_config_file(tmp_path / "missing.yaml") is None
        bad = _write(tmp_path / "list.yaml", "- 1\n- 2\n")
        assert config_source.read_config_file(bad) is None

    def test_cache_invalidates_on_mtime_size(self, tmp_path):
        path = _write(tmp_path / "cfg.yaml", "v: 1")
        first = config_source.read_config_file(path)
        assert first == {"v": 1}
        path.write_text("v: 2\n# longer comment padding xx")
        second = config_source.read_config_file(path)
        assert second == {"v": 2}


class TestPolicyAssembly:
    GLOBAL_DOC = {
        "providers": {"optium-local": {"base_url": "http://h:8025/v1", "optium_fork": True}},
        "moe_budget": {
            "enabled": True, "default": 8,
            "presets": {"research": 4}, "model_caps": {"qwen4": 256, "default": 64},
            "delegates": {"code-worker": 18},
            "aux_models": {"Vision-X": 4},
        },
    }
    PROFILE_DOC = {"moe_budget": {"default": 16, "max": 32, "aux_models": {"Vision-X": 99}}}

    def test_distinct_documents_merge_with_aux_global_only(self):
        policy = config_source.build_policy(self.PROFILE_DOC, self.GLOBAL_DOC)
        assert policy.enabled is True
        assert policy.merged["default"] == 16
        assert policy.merged["max"] == 32
        assert policy.merged["aux_models"] == {"Vision-X": 4}
        assert any("GLOBAL-ONLY" in w for w in policy.warnings)
        assert policy.providers.get("optium-local", {}).get("optium_fork") is True

    def test_same_document_skips_profile_shadowing(self):
        policy = config_source.build_policy(self.GLOBAL_DOC, self.GLOBAL_DOC, same_document=True)
        assert policy.merged["aux_models"] == {"Vision-X": 4}
        assert policy.warnings == ()

    def test_profile_disables_globally_enabled_feature(self):
        policy = config_source.build_policy({"moe_budget": {"enabled": False}}, self.GLOBAL_DOC)
        assert policy.enabled is False

    def test_no_config_anywhere_is_inert(self):
        policy = config_source.build_policy({}, {})
        assert policy.enabled is False

    def test_summary_shape(self):
        policy = config_source.build_policy(self.PROFILE_DOC, self.GLOBAL_DOC)
        summary = policy.summary()
        assert summary["aux_models"] == ["Vision-X"]
        assert summary["global_config_found"] is True


class TestStore:
    def test_set_get_clear_roundtrip(self):
        state = session_state.FakeState()
        store = session_state.BudgetStore(state)
        assert store.get("s1") is None
        assert store.set("s1", 12) is True
        assert store.get("s1") == 12
        assert store.clear("s1") is True
        assert store.get("s1") is None
        assert store.clear("s1") is False

    def test_rejects_bad_input(self):
        store = session_state.BudgetStore(session_state.FakeState())
        assert store.set("", 4) is False
        assert store.set("s", True) is False
        assert store.set("s", 0) is False
        assert store.get(None) is None

    def test_ttl_pruning_on_write(self):
        state = session_state.FakeState()
        clock = {"t": 1000.0}
        store = session_state.BudgetStore(state, ttl_days=1, now=lambda: clock["t"])
        store.set("old-session", 8)
        clock["t"] += 2 * 86400
        store.set("fresh-session", 16)
        table = state.get("overrides")
        assert "old-session" not in table
        assert table["fresh-session"]["k"] == 16
