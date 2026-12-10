"""llm_request middleware adapter — the turn-path injection point.

Registered as ``llm_request`` middleware (the sanctioned payload-rewrite surface:
website/docs/developer-guide/plugins — "Return {\"request\": {...}} to replace
the effective provider kwargs before Hermes sends them"). Fires for every main
turn request and off-turn side requests built through ``build_request_payload``;
auxiliary funnel traffic is handled by :mod:`aux_wrap` instead.

Behavior contract:
* policy disabled or provider not optium-gated -> return None, payload untouched
  (byte-identical traffic for non-optium providers);
* gated BUT no budget configured anywhere (P2c, card t_292c84bd: resolve_k
  returns None) -> return None and OMIT ``expert_used_count`` entirely; the
  server then applies its load-time hparams from the model preset's
  override-kv (preset = fallback, USER DIRECTIVE 2026-12-09);
* gated with an explicitly configured k -> merge
  ``{"kv_overrides": {"expert_used_count": k}}`` into a COPY of
  ``extra_body``, preserving any other extra_body / kv_overrides keys already
  present (our resolved k wins the ``expert_used_count`` slot only);
* any internal error fails open (log + None) so a bug here can never break a
  live request.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Mapping, Optional

logger = logging.getLogger("dyn-expert-moe")

MIDDLEWARE_SOURCE = "dyn-expert-moe"


def merge_kv_overrides(request: Mapping[str, Any], k: int) -> Dict[str, Any]:
    """Copy-on-write merge of the wire envelope into a request kwargs dict."""
    new_request = dict(request)
    extra_body = dict(new_request.get("extra_body") or {})
    kv_overrides = dict(extra_body.get("kv_overrides") or {})
    kv_overrides["expert_used_count"] = k
    extra_body["kv_overrides"] = kv_overrides
    new_request["extra_body"] = extra_body
    return new_request


def build_llm_request_middleware(bundle: Any) -> Callable[..., Optional[Dict[str, Any]]]:
    """Factory producing the registered middleware callback bound to ``bundle``."""

    def middleware(request: Any, **context: Any) -> Optional[Dict[str, Any]]:
        try:
            if not bundle.policy_enabled():
                return None
            config = bundle.config_view()
            gated, entry_key = bundle.gate_check(context.get("provider"), context.get("base_url"), config)
            if not gated:
                return None
            resolution = bundle.resolve_for_context(
                context,
                model=context.get("model"),
                session_id=context.get("session_id") or "",
            )
            if resolution is None:
                return None
            new_request = merge_kv_overrides(request if isinstance(request, Mapping) else {}, resolution["k"])
            logger.debug(
                "dyn-expert-moe: injected expert_used_count=%s (source=%s cap=%s%s)",
                resolution["k"], resolution["source"], resolution["cap"],
                f" clamped<-{resolution['requested']}" if resolution["clamped"] else "",
            )
            return {
                "request": new_request,
                "source": MIDDLEWARE_SOURCE,
                "reason": "k=%s via %s (provider=%s)" % (resolution["k"], resolution["source"], entry_key),
            }
        except Exception:
            logger.warning("dyn-expert-moe middleware failed open", exc_info=True)
            return None

    return middleware