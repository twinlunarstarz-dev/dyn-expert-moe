"""Runtime bundle: wires config discovery, the session store, and pure resolvers
into the small API surface the adapters (middleware / aux wrappers / tool) call.

All host interactions are injected for offline tests:
* ``effective_config`` callable — production binds ``hermes_cli.config.load_config_readonly``;
* global config discovery — config_source conventions over ``profile_home``/env/explicit setting;
* ``state`` — ``ctx.state`` (PluginState) or FakeState.

The policy is rebuilt per request from cached file reads (a stat + a merge over
tiny dicts; ``load_config_readonly`` is itself signature-cached core-side), so
config edits take effect without a gateway restart and no stale-object cache is
ever consulted.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from . import budget, config_source, gate

logger = logging.getLogger("dyn-expert-moe")

DELEGATE_ENV_VARS = ("HERMES_MOE_BUDGET_DELEGATE", "HERMES_PROFILE")


class Bundle:
    def __init__(
        self,
        state: Any,
        effective_config: Callable[[], Optional[Mapping[str, Any]]],
        profile_home: Optional[Any] = None,
        env: Optional[Mapping[str, str]] = None,
        explicit_global_config: Any = None,
        store_ttl_days: float = 7.0,
    ) -> None:
        from .session_state import BudgetStore

        self._state = state
        self._effective_config = effective_config
        self._profile_home = profile_home
        self._env = os.environ if env is None else env
        self._explicit_global = explicit_global_config
        self.store = BudgetStore(state, ttl_days=store_ttl_days)

    @property
    def policy(self):
        try:
            eff = self._effective_config() or {}
        except Exception:
            logger.warning("dyn-expert-moe: effective config read failed", exc_info=True)
            eff = {}
        if not isinstance(eff, Mapping):
            eff = {}
        global_path = config_source.discover_global_config_path(
            profile_home=self._profile_home, env=self._env, explicit=self._explicit_global
        )
        glob = config_source.read_config_file(global_path) or {}
        same_document = False
        if global_path is not None:
            try:
                home = str(self._env.get("HERMES_HOME") or "").strip()
                if home:
                    same_document = Path(str(global_path)).resolve() == (Path(home) / "config.yaml").resolve()
            except OSError:
                same_document = False
        return config_source.build_policy(eff, glob, same_document=same_document)

    def policy_enabled(self) -> bool:
        return bool(self.policy.enabled)

    def config_view(self) -> Mapping[str, Any]:
        return {"providers": self.policy.providers}

    def gate_check(self, provider_name: Any, base_url: Any, config: Mapping[str, Any]) -> Tuple[bool, Optional[str]]:
        providers = (config or {}).get("providers")
        if not isinstance(providers, Mapping):
            providers = self.policy.providers
        return gate.is_optium_gated(provider_name, base_url, {"providers": providers})

    def profile_identity(self) -> Optional[str]:
        """HERMES_PROFILE for ``moe_budget.profiles.<name>`` lookups (decide A).

        Blank/missing => None => no section can match => top-level values only.
        Distinct from :meth:`delegate_identities`: worker identities may also come
        from HERMES_MOE_BUDGET_DELEGATE, but profile SECTIONS are keyed strictly
        by HERMES_PROFILE (orchestrator decision, card t_8fa194bb).
        """
        value = str(self._env.get("HERMES_PROFILE") or "").strip()
        return value or None

    def _profile_overrides(self, merged: Mapping[str, Any]) -> Dict[str, Any]:
        return budget.resolve_profile_overrides(merged, self.profile_identity())

    def delegate_identities(self) -> Sequence[str]:
        names: list = []
        for var in DELEGATE_ENV_VARS:
            value = str(self._env.get(var) or "").strip()
            if value and value not in names:
                names.append(value)
        return names

    def resolve_for_context(self, context: Mapping[str, Any], *, model: Any, session_id: str) -> Optional[budget.Resolution]:
        session_override = self.store.get(session_id) if session_id else None
        merged = self.policy.merged
        overrides = self._profile_overrides(merged)
        section_max = overrides["max"]
        return budget.resolve_k(
            kind=budget.REQUEST_KIND_DELEGATE,
            model=model,
            session_override=session_override,
            delegate_names=self.delegate_identities(),
            delegates=merged.get("delegates") or {},
            aux_models=merged.get("aux_models") or {},
            profile_default=merged.get("default"),
            profile_section_default=overrides["default"],
            global_default=merged.get("default"),
            profile_max=section_max if section_max is not None else merged.get("max"),
            model_caps=merged.get("model_caps") or {},
            model_floors=merged.get("model_floors") or {},
        )

    def resolve_aux(self, *, model: Any, config: Mapping[str, Any], aux_name: Any = None) -> Optional[budget.Resolution]:
        merged = self.policy.merged
        overrides = self._profile_overrides(merged)
        section_max = overrides["max"]
        return budget.resolve_k(
            kind=budget.REQUEST_KIND_AUX,
            model=model,
            aux_name=aux_name if isinstance(aux_name, str) else None,
            session_override=None,
            aux_models=merged.get("aux_models") or {},
            profile_default=merged.get("default"),
            profile_section_default=overrides["default"],
            global_default=merged.get("default"),
            profile_max=section_max if section_max is not None else merged.get("max"),
            model_caps=merged.get("model_caps") or {},
            model_floors=merged.get("model_floors") or {},
        )