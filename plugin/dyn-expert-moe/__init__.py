"""dyn-expert-moe — gated per-request MoE expert-budget control for Hermes.

Staged plugin implementing Phase 2 of dynamic-expert-count-plan-2026-12-09:
every completion request whose resolved provider entry carries ``optium_fork:
true`` gets ``{"kv_overrides": {"expert_used_count": k}}`` merged into its
extra_body; non-optium providers keep byte-identical traffic. Resolution chain,
merge rules, clamps and the aux_models absolute-pin semantics live in pure
modules (budget/gate/config_source) and are unit-tested offline. Per-profile
budgets ship as ``moe_budget.profiles.<HERMES_PROFILE>`` sections inside the
shared config (orchestrator decide A, card t_8fa194bb): session override beats
the section, the section beats top-level scalars; aux pins stay global-only.

Registration is inert-unless-configured: without an explicit truthy
``moe_budget.enabled`` the plugin registers NOTHING (no middleware, no tool, no
wrappers) so unrelated deployments see zero behavioral change.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger("dyn-expert-moe")


def register(ctx):
    from . import aux_wrap, bundle as bundle_mod, middleware, tools_impl

    try:
        from hermes_cli.config import load_config_readonly
    except Exception:
        logger.warning("dyn-expert-moe: host config loader unavailable; staying inert")
        return

    profile_home = os.environ.get("HERMES_HOME")

    plugin_bundle = bundle_mod.Bundle(
        state=ctx.state,
        effective_config=load_config_readonly,
        profile_home=profile_home,
        env=os.environ,
        explicit_global_config=None,
    )

    policy = plugin_bundle.policy
    if not policy.enabled:
        logger.debug("dyn-expert-moe inert: no enabled moe_budget config for this profile")
        return
    for warning in policy.warnings:
        logger.warning("dyn-expert-moe config: %s", warning)
    logger.info("dyn-expert-moe active: %s", policy.summary())

    cleanup_callbacks = []

    ctx.register_middleware(
        "llm_request",
        middleware.build_llm_request_middleware(plugin_bundle),
    )

    ctx.register_tool(
        name=tools_impl.TOOL_NAME,
        toolset=tools_impl.TOOLSET,
        schema=tools_impl.SCHEMA,
        handler=tools_impl.build_handler(plugin_bundle),
        description="Set or clear this session's MoE expert budget (expert_used_count) for optium-fork providers.",
        emoji="\U0001F9EE",
    )

    try:
        import agent.auxiliary_client as auxiliary_client

        uninstall_aux = aux_wrap.install_aux_wrappers(auxiliary_client, plugin_bundle)
        cleanup_callbacks.append(uninstall_aux)
    except Exception:
        logger.warning("dyn-expert-moe: auxiliary funnel unavailable; turn-path injection only", exc_info=True)

    def unload():
        for callback in cleanup_callbacks:
            try:
                callback()
            except Exception:
                logger.warning("dyn-expert-moe unload step failed", exc_info=True)

    ctx.on_unload(unload)
    logger.info("dyn-expert-moe registered: llm_request middleware + set_moe_budget tool (+ aux wrappers when available)")
