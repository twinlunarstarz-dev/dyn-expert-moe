"""Config discovery + policy assembly for the dyn-expert-moe plugin.

Reads TWO sources and keeps them apart, because the merge rule treats
``aux_models`` as global-only:

* the EFFECTIVE config of the running profile (whatever ``load_config_readonly()``
  resolves — in deployments where ``profiles/<name>/config.yaml`` symlinks to the
  global file these are the same document);
* the GLOBAL config document, discovered from the profile home by convention
  (``<root>/profiles/<name>`` -> ``<root>``), an explicit plugin setting, or the
  ``HERMES_DELEGATED_CHILD_CONTEXT`` marker.

When both documents exist and differ, the profile block overrides the global one
per :func:`budget.merge_moe_budget`; identical documents (the symlink case) merge
to themselves. Neither document is ever mutated. Reads are cached on a cheap
(mtime_ns, size) signature per path.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

logger = logging.getLogger("dyn-expert-moe")

_FILE_CACHE: Dict[str, Tuple[Any, int, int]] = {}


def default_yaml_loader(text: str) -> Any:
    """YAML loader shared with the host process when available (PyYAML first,
    ruamel second). Raises RuntimeError when neither exists — callers degrade
    to inert rather than guessing."""
    try:
        import yaml  # type: ignore

        return yaml.safe_load(text)
    except ImportError:
        pass
    try:
        from ruamel.yaml import YAML  # type: ignore

        parser = YAML(typ="safe")
        import io

        return parser.parse(io.StringIO(text))
    except ImportError:
        raise RuntimeError("no YAML parser available (need PyYAML or ruamel.yaml)")


def read_config_file(path: Any, loader: Optional[Callable[[str], Any]] = None) -> Optional[Dict[str, Any]]:
    """Cached whole-file read; returns None for missing/unreadable/non-mapping docs."""
    if path is None:
        return None
    try:
        candidate = Path(path)
        stat = candidate.stat()
    except OSError:
        return None
    key = str(candidate)
    hit = _FILE_CACHE.get(key)
    if hit is not None and hit[1] == stat.st_mtime_ns and hit[2] == stat.st_size:
        return hit[0]
    try:
        text = candidate.read_text(encoding="utf-8")
        data = (loader or default_yaml_loader)(text)
    except Exception as exc:
        logger.warning("dyn-expert-moe: cannot read config %s (%s)", candidate, exc)
        return None
    if not isinstance(data, dict):
        return None
    _FILE_CACHE[key] = (data, stat.st_mtime_ns, stat.st_size)
    return data


def clear_file_cache() -> None:
    _FILE_CACHE.clear()


def discover_global_config_path(
    profile_home: Any = None,
    env: Optional[Mapping[str, str]] = None,
    explicit: Any = None,
) -> Optional[Path]:
    """Locate the GLOBAL config.yaml for a profile process.

    Priority:
    1. ``explicit`` — operator-set absolute path (plugin setting escape hatch);
    2. ``HERMES_DELEGATED_CHILD_CONTEXT`` directory when it holds a config.yaml;
    3. profile-home convention: ``.../<root>/profiles/<name>`` -> ``<root>/config.yaml``;
    4. the profile home itself when it holds a config.yaml (single-home
       deployments, or a profile home whose root global document is missing).
    Returns None when nothing plausible exists (feature then runs effective-only).
    """
    env = os.environ if env is None else env
    if explicit:
        try:
            candidate = Path(str(explicit)).expanduser()
        except TypeError:
            return None
        if candidate.is_file():
            return candidate
        logger.warning("dyn-expert-moe: configured global config path %s missing", candidate)
        return None

    delegated = str(env.get("HERMES_DELEGATED_CHILD_CONTEXT") or "").strip()
    if delegated:
        candidate = Path(delegated).expanduser() / "config.yaml"
        if candidate.is_file():
            return candidate

    if profile_home is not None:
        try:
            home = Path(str(profile_home)).resolve()
        except OSError:
            home = None
        if home is not None:
            parts = home.parts
            if len(parts) >= 2 and parts[-2] == "profiles":
                root_candidate = home.parent.parent / "config.yaml"
                if root_candidate.is_file():
                    return root_candidate
            own = home / "config.yaml"
            if own.is_file():
                return own
    return None


class Policy:
    """Immutable assembled view used by every request-path adapter."""

    def __init__(
        self,
        enabled: bool,
        merged: Mapping[str, Any],
        warnings: Tuple[str, ...],
        providers: Mapping[str, Any],
        global_found: bool,
    ) -> None:
        self.enabled = enabled
        self.merged = dict(merged)
        self.warnings = tuple(warnings)
        self.providers = dict(providers) if isinstance(providers, Mapping) else {}
        self.global_found = global_found

    def summary(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "default": self.merged.get("default"),
            "presets": sorted((self.merged.get("presets") or {}).keys()),
            "model_caps": dict(self.merged.get("model_caps") or {}),
            "delegates": sorted((self.merged.get("delegates") or {}).keys()),
            "profiles": sorted(str(p) for p in (self.merged.get("profiles") or {})),
            "aux_models": sorted((self.merged.get("aux_models") or {}).keys()),
            "warnings": list(self.warnings),
            "global_config_found": self.global_found,
        }


def build_policy(
    effective_config: Optional[Mapping[str, Any]],
    global_document: Optional[Mapping[str, Any]],
    *,
    same_document: bool = False,
) -> Policy:
    """Assemble the policy from the effective (profile-scoped) and global docs.

    ``moe_budget`` merge follows budget.merge_moe_budget (aux_models global-only;
    ``profiles`` sections normalized/validated there per decide A, t_8fa194bb).
    The provider gate table comes from the EFFECTIVE config's ``providers:`` when
    present, else the global document's (a profile doc without providers still
    inherits the gate flags from global when the two documents are distinct).
    """
    from . import budget, gate  # local import: package context provided by loader

    eff = effective_config if isinstance(effective_config, Mapping) else {}
    glob = global_document if isinstance(global_document, Mapping) else {}

    eff_block = gate.moe_budget_block(eff)
    glob_block = gate.moe_budget_block(glob)

    if same_document or not glob:
        merged, warnings = budget.merge_moe_budget(eff_block, {})
    else:
        merged, warnings = budget.merge_moe_budget(glob_block, eff_block)

    providers = eff.get("providers") if isinstance(eff.get("providers"), Mapping) else glob.get("providers")
    enabled = gate.truthy_enabled(merged.get("enabled"))
    return Policy(enabled=enabled, merged=merged, warnings=tuple(warnings),
                  providers=providers or {}, global_found=bool(glob))