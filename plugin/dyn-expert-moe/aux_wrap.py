"""Auxiliary-funnel injection wrapper (titling / compression / vision / MoA / learner ...).

Why a wrapper instead of a hook: ``pre_auxiliary_call`` / ``post_auxiliary_call``
are observer-only (returns ignored) and auxiliary traffic never passes through
the ``llm_request`` middleware — ``agent.auxiliary_client.call_llm`` /
``async_call_llm`` are the documented shared funnels ("the funnel every
auxiliary task shares", agent/auxiliary_hooks.py module docstring). This module
installs narrow, idempotent, unload-restorable wrappers around those two module
attributes. Precedent for plugin-side patching of host objects exists in the
wild (e.g. hermes-lcm bypass setattr patterns); the wrappers fail open and
restore exactly on unload.

Resolution semantics (operator clarification 2026-12-09; task-name keys
added by operator directive 2026-12-10, authoritative):
* Task-name keys (``aux_models.vision`` etc.) are the primary pins: keyed by aux funnel/task identity.
* ``aux_models.<model-name>`` exact match remains supported (fallback when no name key hits) and is ABSOLUTE for that model: applies
  from ANY profile/session/delegate; nothing may shadow it.
* Unmatched aux model -> the CALLING PROFILE's default (its section default if
  present, else an explicitly written top-level ``moe_budget.default``); with
  NOTHING configured anywhere the field is OMITTED and the server preset's
  load-time override-kv applies (P2c, card t_292c84bd — no hidden constant).
  The turn-path session override is deliberately NOT consulted here: the aux
  funnel boundary does not expose turn identity, and the spec sentence for
  unmatched aux names the profile default explicitly.
* Gate: the resolved endpoint (explicit provider/base_url kwargs, else the
  ``main_runtime`` dict fields) must be optium-gated, else no injection.
* Model name for pin lookup: explicit ``model`` kwarg, else best-effort
  ``_get_auxiliary_task_config(task).get("model")`` (injected resolver in tests).
"""

from __future__ import annotations

import inspect
import logging
from typing import Any, Callable, Dict, Optional, Tuple

logger = logging.getLogger("dyn-expert-moe")

WRAPPED_MARKER = "_dyn_expert_moe_wrapped"
FUNNEL_NAMES = ("call_llm", "async_call_llm")


def _extract_endpoint(kwargs: Dict[str, Any]) -> Tuple[Any, Any]:
    provider = kwargs.get("provider")
    base_url = kwargs.get("base_url")
    if (not provider or not base_url):
        runtime = kwargs.get("main_runtime")
        if isinstance(runtime, dict):
            provider = provider or runtime.get("provider")
            base_url = base_url or runtime.get("base_url")
    return provider, base_url


def default_aux_model_resolver(task: Any) -> Optional[str]:
    """Best-effort actual-model lookup for a task-scoped aux call."""
    try:
        from agent.auxiliary_client import _get_auxiliary_task_config

        cfg = _get_auxiliary_task_config(str(task)) if task else {}
        model = cfg.get("model") if isinstance(cfg, dict) else None
        return str(model) if isinstance(model, str) and model.strip() else None
    except Exception:
        return None


def inject_aux_kwargs(kwargs: Dict[str, Any], bundle: Any,
                      model_resolver: Callable[[Any], Optional[str]],
                      task: Optional[str] = None) -> Optional[Dict[str, int]]:
    """Pure-ish injection step shared by sync/async wrappers. Returns resolution info or None.

    Mutates nothing owned by the caller: builds a NEW extra_body dict and stores
    it back into the (already copy-on-write) kwargs mapping the wrapper owns.
    """
    if not bundle.policy_enabled():
        return None
    config = bundle.config_view()
    provider, base_url = _extract_endpoint(kwargs)
    gated, entry_key = bundle.gate_check(provider, base_url, config)
    if not gated:
        return None
    task_name = task if isinstance(task, str) else kwargs.get("task")
    if isinstance(task_name, str):
        task_name = task_name.strip() or None
    model = kwargs.get("model")
    if not (isinstance(model, str) and model.strip()):
        model = model_resolver(task_name)
    resolution = bundle.resolve_aux(model=model, aux_name=task_name, config=config)
    if resolution is None:
        return None
    extra_body = dict(kwargs.get("extra_body") or {})
    kv_overrides = dict(extra_body.get("kv_overrides") or {})
    kv_overrides["expert_used_count"] = resolution["k"]
    extra_body["kv_overrides"] = kv_overrides
    kwargs["extra_body"] = extra_body
    logger.debug(
        "dyn-expert-moe(aux): injected expert_used_count=%s (source=%s cap=%s%s model=%s)",
        resolution["k"], resolution["source"], resolution["cap"],
        f" clamped<-{resolution['requested']}" if resolution["clamped"] else "",
        model or "?",
    )
    return {"k": resolution["k"], "source": resolution["source"], "entry": entry_key}


def _positional_task(args: Tuple[Any, ...]) -> Optional[str]:
    """Host funnels may pass ``task`` positionally; recover it read-only."""
    if args and isinstance(args[0], str) and args[0].strip():
        return args[0]
    return None


def _make_wrapper(name: str, original: Callable[..., Any], bundle: Any,
                  model_resolver: Callable[[Any], Optional[str]]) -> Callable[..., Any]:
    if inspect.iscoroutinefunction(original):

        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                inject_aux_kwargs(kwargs, bundle, model_resolver, task=_positional_task(args))
            except Exception:
                logger.warning("dyn-expert-moe aux wrapper (%s) failed open", name, exc_info=True)
            return await original(*args, **kwargs)

        async_wrapper.__name__ = getattr(original, "__name__", name)
        async_wrapper.__doc__ = original.__doc__
        setattr(async_wrapper, WRAPPED_MARKER, True)
        return async_wrapper

    def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            inject_aux_kwargs(kwargs, bundle, model_resolver, task=_positional_task(args))
        except Exception:
            logger.warning("dyn-expert-moe aux wrapper (%s) failed open", name, exc_info=True)
        return original(*args, **kwargs)

    sync_wrapper.__name__ = getattr(original, "__name__", name)
    sync_wrapper.__doc__ = original.__doc__
    setattr(sync_wrapper, WRAPPED_MARKER, True)
    return sync_wrapper


def install_aux_wrappers(module: Any, bundle: Any,
                         model_resolver: Optional[Callable[[Any], Optional[str]]] = None) -> Callable[[], None]:
    """Wrap the aux funnel functions on ``module``; return the uninstall callable.

    Idempotent: already-wrapped attributes are skipped. Uninstall restores an
    attribute only when it is still OUR wrapper (someone else replaced it -> leave alone).
    """
    resolver = model_resolver or default_aux_model_resolver
    installed: Dict[str, Callable[..., Any]] = {}

    for name in FUNNEL_NAMES:
        original = getattr(module, name, None)
        if original is None or getattr(original, WRAPPED_MARKER, False):
            continue
        wrapper = _make_wrapper(name, original, bundle, resolver)
        setattr(module, name, wrapper)
        installed[name] = original
        logger.info("dyn-expert-moe: wrapped agent.auxiliary_client.%s", name)

    def uninstall() -> None:
        for name, original in installed.items():
            current = getattr(module, name, None)
            if current is not None and getattr(current, WRAPPED_MARKER, False):
                setattr(module, name, original)
        installed.clear()
        logger.info("dyn-expert-moe: aux wrappers removed")

    return uninstall