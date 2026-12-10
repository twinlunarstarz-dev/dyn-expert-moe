"""set_moe_budget tool handler: validation bounds, preset resolution, clear,
session scoping, and the stored override flowing into request resolution."""

import json

import pytest

from dyn_expert_moe import tools_impl
from dyn_expert_moe.session_state import FakeState

from test_wire_shape import make_bundle


@pytest.fixture()
def handler_bundle():
    return make_bundle(state=FakeState())


def call(handler, args, session_id="sess-tool-1"):
    return json.loads(handler(args, session_id=session_id))


class TestSetPath:
    def test_set_k_roundtrip(self, handler_bundle):
        handler = tools_impl.build_handler(handler_bundle)
        out = call(handler, {"k": 24})
        assert out["ok"] is True and out["k"] == 24 and out["scope"] == "session"
        assert handler_bundle.store.get("sess-tool-1") == 24

    def test_set_via_preset(self, handler_bundle):
        handler = tools_impl.build_handler(handler_bundle)
        out = call(handler, {"preset": "coding"})
        assert out["ok"] is True and out["k"] == 16 and out["source"] == "preset:coding"

    def test_preset_case_insensitive(self, handler_bundle):
        handler = tools_impl.build_handler(handler_bundle)
        out = call(handler, {"preset": "CODING"})
        assert out["ok"] is True and out["k"] == 16

    def test_unknown_preset_lists_known(self, handler_bundle):
        handler = tools_impl.build_handler(handler_bundle)
        out = call(handler, {"preset": "turbo"})
        assert out["ok"] is False
        for name in ("research", "standard", "coding", "deep"):
            assert name in out["error"]

    def test_k_above_configured_ceiling_rejected(self, handler_bundle):
        handler = tools_impl.build_handler(handler_bundle)
        out = call(handler, {"k": 9999})
        assert out["ok"] is False and "256" in out["error"]

    def test_k_floor_and_type_validation(self, handler_bundle):
        handler = tools_impl.build_handler(handler_bundle)
        assert call(handler, {"k": 0})["ok"] is False
        assert call(handler, {"k": -4})["ok"] is False
        assert call(handler, {"k": "sixteen"})["ok"] is False

    def test_exactly_one_argument_required(self, handler_bundle):
        handler = tools_impl.build_handler(handler_bundle)
        assert call(handler, {})["ok"] is False
        assert call(handler, {"k": 8, "preset": "coding"})["ok"] is False
        assert call(handler, {"clear": True, "k": 8})["ok"] is False

    def test_missing_session_context_rejected(self, handler_bundle):
        handler = tools_impl.build_handler(handler_bundle)
        out = json.loads(handler({"k": 8}, session_id=""))
        assert out["ok"] is False and "session" in out["error"]


class TestClearPath:
    def test_clear_removes_override(self, handler_bundle):
        handler = tools_impl.build_handler(handler_bundle)
        call(handler, {"k": 24})
        out = call(handler, {"clear": True})
        assert out["ok"] is True and out["cleared"] is True
        assert handler_bundle.store.get("sess-tool-1") is None

    def test_clear_without_override_reports_none(self, handler_bundle):
        handler = tools_impl.build_handler(handler_bundle)
        out = call(handler, {"clear": True})
        assert out["ok"] is True and out["cleared"] is False


class TestEndToEnd:
    def test_stored_override_changes_next_request_resolution(self, handler_bundle):
        from dyn_expert_moe import middleware

        handler = tools_impl.build_handler(handler_bundle)
        context = {
            "provider": "optium-local",
            "base_url": "http://127.0.0.1:8025/v1",
            "model": "Qwen4Exp-30B-A3B-Instruct",
            "session_id": "sess-tool-1",
        }
        cb = middleware.build_llm_request_middleware(handler_bundle)
        before = cb({"model": "m", "messages": []}, **context)
        assert before["request"]["extra_body"]["kv_overrides"]["expert_used_count"] == 8
        call(handler, {"preset": "deep"})
        after = cb({"model": "m", "messages": []}, **context)
        assert after["request"]["extra_body"]["kv_overrides"]["expert_used_count"] == 18
        call(handler, {"clear": True})
        restored = cb({"model": "m", "messages": []}, **context)
        assert restored["request"]["extra_body"]["kv_overrides"]["expert_used_count"] == 8

    def test_sessions_isolated(self, handler_bundle):
        handler = tools_impl.build_handler(handler_bundle)
        call(handler, {"k": 32}, session_id="sess-A")
        call(handler, {"k": 4}, session_id="sess-B")
        assert handler_bundle.store.get("sess-A") == 32
        assert handler_bundle.store.get("sess-B") == 4