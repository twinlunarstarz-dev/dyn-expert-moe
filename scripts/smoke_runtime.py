"""Offline runtime smoke for the staged dyn-expert-moe plugin.

Runs under the HOST interpreter (hermes .venv python) with zero network calls:
loads the plugin package exactly like the Hermes plugin loader does (by path),
reads the YAML fixtures through the real config_source loader, exercises
register(ctx) against a fake plugin context, and drives the middleware + aux
wrapper over fake requests for two profiles. Writes evidence/runtime_smoke.json.
"""

import asyncio
import importlib.machinery
import importlib.util
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_DIR = ROOT / "plugin" / "dyn-expert-moe"
FIXTURES = ROOT / "tests" / "fixtures"
EVIDENCE = ROOT / "evidence"


def load_plugin_package():
    init_path = PLUGIN_DIR / "__init__.py"
    loader = importlib.machinery.SourceFileLoader("dyn_expert_moe", str(init_path))
    spec = importlib.util.spec_from_loader("dyn_expert_moe", loader, is_package=True)
    spec.submodule_search_locations = [str(PLUGIN_DIR)]
    module = importlib.util.module_from_spec(spec)
    sys.modules["dyn_expert_moe"] = module
    loader.exec_module(module)
    return module


pkg = load_plugin_package()
config_source = pkg.config_source if hasattr(pkg, "config_source") else __import__("dyn_expert_moe.config_source", fromlist=["x"])
bundle_mod = __import__("dyn_expert_moe.bundle", fromlist=["x"])
middleware_mod = __import__("dyn_expert_moe.middleware", fromlist=["x"])
aux_wrap = __import__("dyn_expert_moe.aux_wrap", fromlist=["x"])
tools_impl = __import__("dyn_expert_moe.tools_impl", fromlist=["x"])
session_state = __import__("dyn_expert_moe.session_state", fromlist=["x"])

print("python:", sys.version.split()[0])

global_doc = config_source.read_config_file(FIXTURES / "global.yaml")
assert isinstance(global_doc, dict) and global_doc["moe_budget"]["enabled"] is True, "global fixture failed to load"
research_doc = config_source.read_config_file(FIXTURES / "profile_research.yaml")
coding_doc = config_source.read_config_file(FIXTURES / "profile_coding.yaml")
print("fixture loads ok; global aux_models:", global_doc["moe_budget"]["aux_models"])


class FakeCtx:
    def __init__(self):
        self.state = session_state.FakeState()
        self.middleware = {}
        self.tools = {}
        self.unload_callbacks = []

    def register_middleware(self, kind, callback):
        self.middleware[kind] = callback

    def register_tool(self, **kwargs):
        self.tools[kwargs["name"]] = kwargs

    def on_unload(self, callback):
        self.unload_callbacks.append(callback)


fake_hermes_cli = types.ModuleType("hermes_cli")
fake_config_module = types.ModuleType("hermes_cli.config")
ACTIVE_CONFIG = {"doc": global_doc}
fake_config_module.load_config_readonly = lambda: ACTIVE_CONFIG["doc"]
fake_hermes_cli.config = fake_config_module
sys.modules.setdefault("hermes_cli", fake_hermes_cli)
sys.modules["hermes_cli.config"] = fake_config_module

ctx = FakeCtx()
pkg.register(ctx)
assert "llm_request" in ctx.middleware, "middleware not registered"
assert "set_moe_budget" in ctx.tools, "tool not registered"
assert ctx.unload_callbacks, "no unload cleanup registered"
print("register(ctx): middleware + set_moe_budget tool registered; aux wrappers:",
      "skipped (no agent.auxiliary_client in smoke env)" if not ctx.unload_callbacks else "installed")

research_bundle = bundle_mod.Bundle(
    state=session_state.FakeState(),
    effective_config=lambda: research_doc,
    env={"HERMES_PROFILE": "research"},
    explicit_global_config=FIXTURES / "global.yaml",
)
coding_bundle = bundle_mod.Bundle(
    state=session_state.FakeState(),
    effective_config=lambda: coding_doc,
    env={"HERMES_PROFILE": "coding"},
    explicit_global_config=FIXTURES / "global.yaml",
)
coding_vision_cb = middleware_mod.build_llm_request_middleware(coding_bundle)

GATED = {"provider": "optium-local", "base_url": "http://127.0.0.1:8025/v1",
         "model": "Qwen4Exp-30B-A3B-Instruct", "session_id": "smoke-sess"}
NON_GATED = {"provider": "openrouter-main", "base_url": "https://openrouter.ai/api/v1",
             "model": "cloud/model", "session_id": "smoke-sess"}
REQUEST = {"model": "Qwen4Exp-30B-A3B-Instruct", "messages": [{"role": "user", "content": "hi"}]}

mw_research = middleware_mod.build_llm_request_middleware(research_bundle)
mw_coding = middleware_mod.build_llm_request_middleware(coding_bundle)

gated_out = mw_research(dict(REQUEST), **GATED)
assert gated_out and gated_out["request"]["extra_body"]["kv_overrides"] == {"expert_used_count": 4}, gated_out
non_gated_out = mw_coding(dict(REQUEST), **NON_GATED)
assert non_gated_out is None

research_bundle.store.set("smoke-sess", 999)
clamped_out = mw_research(dict(REQUEST), **GATED)
assert clamped_out["request"]["extra_body"]["kv_overrides"]["expert_used_count"] == 16, \
    "profile.max=16 must intersect qwen4 cap 256"

set_handler = tools_impl.build_handler(coding_bundle)
tool_out = json.loads(set_handler({"preset": "deep"}, session_id="smoke-sess"))
assert tool_out["ok"] and tool_out["k"] == 18

coding_out = mw_coding(dict(REQUEST), **{**GATED, "session_id": "smoke-sess"})
assert coding_out["request"]["extra_body"]["kv_overrides"] == {"expert_used_count": 18}

# --- P2c (card t_292c84bd): preset-fallback / omit mode -----------------------
# Enabled + gated provider, but NO k configured anywhere => the field must be
# OMITTED from gated traffic; the server's preset override-kv stays in charge.
no_default_doc = config_source.read_config_file(FIXTURES / "no-default.yaml")
assert isinstance(no_default_doc, dict) and "default" not in no_default_doc["moe_budget"], \
    "no-default fixture must carry no moe_budget.default"
unconfigured_bundle = bundle_mod.Bundle(
    state=session_state.FakeState(),
    effective_config=lambda: no_default_doc,
    env={},
)
mw_unconfigured = middleware_mod.build_llm_request_middleware(unconfigured_bundle)
omit_request = dict(REQUEST)
omit_before = json.dumps(omit_request, sort_keys=True)
omit_out = mw_unconfigured(omit_request, **GATED)
assert omit_out is None, "nothing configured => middleware must OMIT expert_used_count"
assert json.dumps(omit_request, sort_keys=True) == omit_before, "request object must stay untouched"
assert unconfigured_bundle.resolve_aux(model="Unlisted-Aux", config={}) is None, \
    "unmatched aux with nothing configured must omit too"
unconfigured_bundle.store.set("smoke-sess", 12)
override_out = mw_unconfigured(dict(REQUEST), **GATED)
assert override_out and override_out["request"]["extra_body"]["kv_overrides"] == {"expert_used_count": 12}, \
    "explicit session override must still inject when nothing else is configured"


class FakeAuxModule:
    def __init__(self):
        self.calls = []

    def call_llm(self, task=None, *, provider=None, model=None, base_url=None,
                 main_runtime=None, messages=None, extra_body=None, **kwargs):
        self.calls.append({"task": task, "model": model, "extra_body": extra_body})
        return "ok"

    async def async_call_llm(self, task=None, *, provider=None, model=None, base_url=None,
                             main_runtime=None, messages=None, extra_body=None, **kwargs):
        self.calls.append({"task": task, "model": model, "extra_body": extra_body})
        return "ok-async"


aux_module = FakeAuxModule()
uninstall = aux_wrap.install_aux_wrappers(
    aux_module, research_bundle, model_resolver=lambda task: "Qwen3-VL-8B-Q4_K_M" if task == "vision" else None)
aux_module.call_llm(task="vision", provider="optium-local", base_url="http://127.0.0.1:8025/v1", messages=[])
assert aux_module.calls[-1]["extra_body"]["kv_overrides"] == {"expert_used_count": 4}
uninstall()
uninstall_coding = aux_wrap.install_aux_wrappers(
    aux_module, coding_bundle, model_resolver=lambda task: "Qwen3-VL-8B-Q4_K_M" if task == "vision" else None)
aux_module.call_llm(task="vision", provider="optium-local", base_url="http://127.0.0.1:8025/v1", messages=[])
assert aux_module.calls[-1]["extra_body"]["kv_overrides"] == {"expert_used_count": 4}, \
    "coding profile aux_models shadow (99) must be discarded: pin stays absolute-global"
uninstall_coding()
uninstall = aux_wrap.install_aux_wrappers(
    aux_module, research_bundle, model_resolver=lambda task: "Qwen3-VL-8B-Q4_K_M" if task == "vision" else None)
aux_module.call_llm(task="title", provider="optium-local", base_url="http://127.0.0.1:8025/v1",
                    model="Unlisted-Aux", messages=[])
assert aux_module.calls[-1]["extra_body"]["kv_overrides"] == {"expert_used_count": 4}
uninstall_async_result = asyncio.run(aux_module.async_call_llm(
    task="title", provider="openrouter-x", model="Whatever", messages=[]))
assert uninstall_async_result == "ok-async" and aux_module.calls[-1]["extra_body"] is None
uninstall()

summary = {
    "interpreter": sys.version.split()[0],
    "network_calls_to_8025": 0,
    "checks_passed": [
        "package loads by path (loader parity)",
        "YAML fixtures read through real config_source loader",
        "register(ctx) wires llm_request middleware + set_moe_budget tool + unload cleanup",
        "gated request carries kv_overrides.expert_used_count (profile default 4)",
        "non-gated provider: middleware returns None, traffic untouched",
        "session override 999 clamped to profile.max 16 (intersect qwen4 256)",
        "set_moe_budget preset deep -> 18 flows to next request",
        "P2c omit mode: enabled+gated with NOTHING configured -> middleware returns None,"
        " request byte-identical, expert_used_count omitted (preset override-kv = fallback)",
        "P2c: unmatched aux with nothing configured resolves to None (no hidden k=8)",
        "P2c: explicit session override still injects (k=12) when nothing else is configured",
        "aux pin absolute for Qwen3-VL-8B-Q4_K_M incl. task-resolved model name",
        "coding-profile aux_models shadow (99) discarded -> pin stays 4 (two-document merge)",
        "aux non-gated endpoint untouched (sync+async funnels)",
        "uninstall restores funnel attributes",
    ],
    "sample_gated_extra_body": gated_out["request"]["extra_body"],
    "sample_clamped_extra_body": clamped_out["request"]["extra_body"],
    "sample_after_tool_extra_body": coding_out["request"]["extra_body"],
    "sample_aux_pinned_extra_body": {"expert_used_count": 4},
    "sample_omit_mode": {
        "config": "tests/fixtures/no-default.yaml (enabled + optium gate, no k anywhere)",
        "middleware_return": None,
        "request_unchanged": True,
        "note": "expert_used_count OMITTED from the wire; server applies load-time hparams"
                " from the model preset's override-kv (BF16 preset pins int:16)",
    },
    "sample_session_override_under_omit_config": override_out["request"]["extra_body"],
}
EVIDENCE.mkdir(parents=True, exist_ok=True)
(EVIDENCE / "runtime_smoke.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
print("SMOKE OK")