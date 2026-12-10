"""optium-fork provider gate — pure matching over the parsed config dict.

Gate rule (plan requirement 3): a completion request carries
``kv_overrides`` only when the RESOLVED provider entry has ``optium_fork: true``.
Absent/false/missing => the whole feature is inert for that provider and its
traffic stays byte-identical.

Matching is deliberately two-keyed because the runtime label and the config key
of a custom provider can differ (``custom:<name>`` prefixes, aliases):

1. name match: config ``providers:`` entry key (case-insensitive, ``custom:``
   prefix stripped) equals the resolved provider label;
2. URL match: normalized base_url equality, else host:port equality (covers a
   config ``base_url`` without ``/v1`` vs a runtime URL with it).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

OPTIUM_FORK_KEY = "optium_fork"


def _norm_name(name: Any) -> str:
    if not isinstance(name, str):
        return ""
    cleaned = name.strip().lower()
    if cleaned.startswith("custom:"):
        cleaned = cleaned[len("custom:"):].strip()
    return cleaned


def _truthy_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "on")
    return False


def norm_url(url: Any) -> str:
    """Normalize a base URL for comparison: lowercase scheme+host, keep port,
    strip trailing slashes from the path. Unparseable input folds to a stripped
    lowercase string so two odd values still compare equal."""
    if not isinstance(url, str) or not url.strip():
        return ""
    raw = url.strip()
    try:
        parts = urlsplit(raw)
    except ValueError:
        return raw.lower().rstrip("/")
    if not parts.scheme or not parts.netloc:
        return raw.lower().rstrip("/")
    host = (parts.hostname or "").lower()
    port = f":{parts.port}" if parts.port is not None else ""
    path = (parts.path or "").rstrip("/")
    return f"{parts.scheme.lower()}://{host}{port}{path}"


def _host_port(url: Any) -> str:
    if not isinstance(url, str) or not url.strip():
        return ""
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return ""
    if not parts.hostname:
        return ""
    host = parts.hostname.lower()
    port = f":{parts.port}" if parts.port is not None else ""
    return f"{host}{port}"


def optium_provider_entries(config: Mapping[str, Any]) -> List[Tuple[str, Mapping[str, Any]]]:
    """``[(entry_key, entry)]`` for every ``providers:`` entry flagged optium_fork."""
    providers = config.get("providers") if isinstance(config, Mapping) else None
    if not isinstance(providers, Mapping):
        return []
    out: List[Tuple[str, Mapping[str, Any]]] = []
    for key, entry in providers.items():
        if isinstance(entry, Mapping) and _truthy_flag(entry.get(OPTIUM_FORK_KEY)):
            out.append((str(key), entry))
    return out


def is_optium_gated(
    provider_name: Any, base_url: Any, config: Mapping[str, Any]
) -> Tuple[bool, Optional[str]]:
    """Return ``(gated, matched_entry_key_or_None)`` for a resolved request's
    provider label + base URL against the configured ``providers:`` block."""
    entries = optium_provider_entries(config)
    if not entries:
        return False, None
    wanted = _norm_name(provider_name)
    wanted_url = norm_url(base_url)
    wanted_hp = _host_port(base_url)
    for key, entry in entries:
        if wanted and _norm_name(key) == wanted:
            return True, key
        if wanted and _norm_name(entry.get("name")) == wanted:
            return True, key
        entry_url = norm_url(entry.get("base_url"))
        if wanted_url and entry_url and entry_url == wanted_url:
            return True, key
        entry_hp = _host_port(entry.get("base_url"))
        if wanted_hp and entry_hp and entry_hp == wanted_hp:
            return True, key
    return False, None


def truthy_enabled(value: Any) -> bool:
    """Public truthiness check for ``moe_budget.enabled``-style flags."""
    return _truthy_flag(value)


def moe_budget_block(config: Mapping[str, Any]) -> Mapping[str, Any]:
    block = config.get("moe_budget") if isinstance(config, Mapping) else None
    return block if isinstance(block, Mapping) else {}


def feature_enabled(config: Mapping[str, Any]) -> bool:
    """Plugin acts only when an explicit ``moe_budget.enabled`` is truthy.
    Missing block / missing key => fully inert (silent, zero traffic change)."""
    return _truthy_flag(moe_budget_block(config).get("enabled"))
