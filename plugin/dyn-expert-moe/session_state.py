"""Session-scoped set_moe_budget override store.

Backed by the plugin's durable profile-scoped state (``ctx.state`` JSON facade)
so overrides survive restarts within a profile but never leak across profiles.
Keys: ``{"overrides": {<session_id>: {"k": int, "updated_at": float}}}``.

Entries older than ``ttl_days`` are pruned on every write so an abandoned
session can never pin a budget forever. All logic is injectable (state object +
clock) for offline tests; the production adapter wraps ``hermes_cli.PluginState``.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, Optional

OVERRIDES_KEY = "overrides"
DEFAULT_TTL_DAYS = 7.0


class BudgetStore:
    def __init__(self, state: Any, ttl_days: float = DEFAULT_TTL_DAYS,
                 now: Optional[Callable[[], float]] = None) -> None:
        self._state = state
        self._ttl_seconds = max(0.0, float(ttl_days)) * 86400.0
        self._now = now or time.time

    def _read(self) -> Dict[str, Any]:
        raw = self._state.get(OVERRIDES_KEY, {})
        return dict(raw) if isinstance(raw, dict) else {}

    def _prune(self, table: Dict[str, Any]) -> Dict[str, Any]:
        cutoff = self._now() - self._ttl_seconds
        kept: Dict[str, Any] = {}
        for sid, entry in table.items():
            if not isinstance(entry, dict):
                continue
            try:
                updated = float(entry.get("updated_at", 0))
            except (TypeError, ValueError):
                continue
            if updated >= cutoff:
                kept[str(sid)] = entry
        return kept

    def get(self, session_id: Any) -> Optional[int]:
        if not session_id:
            return None
        entry = self._read().get(str(session_id))
        if not isinstance(entry, dict):
            return None
        value = entry.get("k")
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            return None
        return value

    def set(self, session_id: Any, k: int) -> bool:
        if not session_id or not isinstance(k, int) or isinstance(k, bool) or k < 1:
            return False
        table = self._prune(self._read())
        table[str(session_id)] = {"k": k, "updated_at": self._now()}
        self._state.set(OVERRIDES_KEY, table)
        return True

    def clear(self, session_id: Any) -> bool:
        if not session_id:
            return False
        table = self._read()
        if str(session_id) not in table:
            return False
        table.pop(str(session_id))
        self._state.set(OVERRIDES_KEY, table)
        return True


class FakeState:
    """Dict-backed stand-in for hermes_cli.PluginState in offline tests."""

    def __init__(self) -> None:
        self.data: Dict[str, Any] = {}

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value
