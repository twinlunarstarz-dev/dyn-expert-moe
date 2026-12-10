"""set_moe_budget native tool — session-scoped self-adjustment (plan requirement 7).

Validation bounds at store time are deliberately coarse (the request path applies
the exact per-model clamp on every send, so nothing unclamped can ever reach the
wire): integer >= 1, and for raw ``k`` no larger than the largest configured cap
(including the model_caps default entry). Presets resolve through the merged
presets map overlaid with the active profile's ``moe_budget.profiles.<name>.presets``
section (decide A, t_8fa194bb). ``clear`` removes the session override and returns
the session to the configured chain.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict

from . import budget

logger = logging.getLogger("dyn-expert-moe")

TOOL_NAME = "set_moe_budget"
TOOLSET = "dyn-expert-moe"

SCHEMA: Dict[str, Any] = {
    "name": TOOL_NAME,
    "description": "Set or clear this session's MoE expert budget (expert_used_count) for optium-fork providers.",
    "parameters": {
    "type": "object",
    "properties": {
        "k": {
            "type": "integer",
            "description": "Expert budget (expert_used_count) to pin for THIS session from the next request on. Clamped to the active model's cap at send time.",
        },
        "preset": {
            "type": "string",
            "description": "Named preset from moe_budget.presets (e.g. research/standard/coding/deep). Mutually exclusive with k.",
        },
        "clear": {
            "type": "boolean",
            "description": "Remove this session's override; fall back to the profile/global chain.",
        },
    },
    "additionalProperties": False,
    },
}


def _err(message: str) -> str:
    return json.dumps({"ok": False, "error": message})


def build_handler(bundle: Any):
    def handler(args: Dict[str, Any], session_id: str = "", **_kwargs: Any) -> str:
        args = args if isinstance(args, dict) else {}
        wants_clear = bool(args.get("clear"))
        has_k = args.get("k") is not None
        has_preset = isinstance(args.get("preset"), str) and bool(args.get("preset").strip())

        if sum([wants_clear, has_k, has_preset]) != 1:
            return _err("provide exactly one of: k (integer), preset (string), clear (true)")
        if not session_id:
            return _err("no session context available; set_moe_budget is session-scoped")

        merged = bundle.policy.merged
        overrides = budget.resolve_profile_overrides(merged, bundle.profile_identity())
        presets = overrides["presets"]

        if wants_clear:
            cleared = bundle.store.clear(session_id)
            return json.dumps({
                "ok": True, "cleared": cleared, "scope": "session",
                "note": "session override removed; requests follow the profile/global chain again" if cleared
                        else "no session override was set",
            })

        if has_preset:
            value = budget.resolve_preset(args.get("preset"), presets)
            source = f"preset:{str(args.get('preset')).strip()}"
            if value is None:
                known = ", ".join(sorted(str(p) for p in presets)) or "(none configured)"
                return _err(f"unknown preset {args.get('preset')!r}; configured presets: {known}")
        else:
            raw = args.get("k")
            value = budget.coerce_positive_int(raw)
            source = "k"
            if value is None:
                return _err(f"k must be an integer >= 1 (got {raw!r})")
            ceiling = budget.configured_ceiling(merged.get("model_caps") or {})
            if value > ceiling:
                return _err(
                    f"k={value} exceeds the largest configured cap ({ceiling}); "
                    "per-model caps clamp at send time anyway — pick a value within range"
                )

        if not bundle.store.set(session_id, value):
            return _err("failed to persist session override")

        model_note = ("applies to every request of this session until cleared; "
                      "clamped per model at send time (aux pins for other models are absolute)")
        logger.info("dyn-expert-moe: session %s budget set to %s via %s", session_id, value, source)
        return json.dumps({
            "ok": True, "scope": "session", "k": value, "source": source,
            "effective_cap_bounds": budget.effective_cap(
                None, merged.get("model_caps") or {},
                overrides["max"] if overrides["max"] is not None else merged.get("max"),
            ),
            "note": model_note,
        })

    return handler
