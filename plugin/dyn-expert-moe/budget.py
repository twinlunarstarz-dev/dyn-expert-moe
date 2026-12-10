"""Pure MoE expert-budget resolution logic — zero Hermes imports, zero I/O.

Everything in this module is deterministic function-over-dict so the whole
resolution matrix can be unit-tested offline against fake config fixtures.

Wire contract (plan doc 2026-12-09, Q3 resolved):
    {"kv_overrides": {"expert_used_count": k}}
merged into ``extra_body`` of every completion request whose resolved provider
entry carries ``optium_fork: true``. Non-gated providers never see the field.

Config blocks (both optional; see ACTIVATION.md templates):

    moe_budget:                 # global config.yaml
      enabled: true
      default: 8                # OPTIONAL explicit k — sent BECAUSE it is written
                                # here; absent key => field OMITTED (see below)
      presets: {research: 4, quick: 4, standard: 8, coding: 16, deep: 18}
      model_caps: {qwen4: 256, default: 64}
      delegates: {code-worker: 18, research-worker: 4}
      aux_models:               # GLOBAL-ONLY, task-scoped absolute pins
        Qwen3-VL-8B-Q4_K_M: 4

    moe_budget:                 # per-profile config.yaml (legacy two-doc path)
      default: 8
      max: 32

    moe_budget:                 # shared config.yaml — PER-PROFILE SECTIONS
      profiles:                 # (orchestrator decide A, card t_8fa194bb,
        code:                   #  2026-12-09). Keyed by HERMES_PROFILE; beats
          default: 16           # top-level scalars for that profile only.
          max: 32               # optional tighter ceiling (intersect model_caps)
        research:               # optional presets overlay global presets per key
          default: 4
          presets: {coding: 24}

Merge rule (plan Phase 2 item 1 + operator clarification 2026-12-09):
  * scalar keys (enabled/default/max): profile overrides global 1:1.
  * map keys (presets/delegates/model_caps): per-key merge, profile wins.
  * aux_models: GLOBAL-ONLY and authoritative — a profile-level aux_models
    block is discarded with a warning; profiles can never redefine or shadow
    a listed model's pin. An unmatched aux model falls through to the calling
    profile's default (normal chain).
  * profiles (decide A): validated+normalized at merge time; each entry may
    carry ONLY default/max/presets — anything else (including a nested
    aux_models) is dropped with a warning. Resolution order per request:
    session override -> profiles.<HERMES_PROFILE>.default -> merged top-level
    default -> NOTHING CONFIGURED ANYWHERE => field OMITTED (see below).
    Missing/unknown HERMES_PROFILE => top-level only.

Preset-fallback semantics (P2c, card t_292c84bd, USER DIRECTIVE 2026-12-09):
    The model preset's load-time ``override-kv`` IS the fallback (the BF16
    preset pins ``expert_used_count=int:16`` via /models/models.ini).
    ``expert_used_count`` goes on the wire ONLY when a k is explicitly set
    somewhere: session override, delegate pin, ``profiles.<name>`` section,
    profile-document default, or an explicit top-level ``moe_budget.default``.
    With no configuration anywhere, resolve_k returns None and every adapter
    omits the field entirely — there is NO hidden constant fallback any more.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

K_FLOOR = 1
FALLBACK_MODEL_CAP = 64
REQUEST_KIND_AGENT = "agent"
REQUEST_KIND_DELEGATE = "delegate"
REQUEST_KIND_AUX = "aux"
SOURCE_PROFILE_SECTION = "profile_section"


def coerce_positive_int(value: Any) -> Optional[int]:
    """Return value as an int >= K_FLOOR when it is a real integer, else None.

    Booleans are rejected explicitly (True is not a budget). Floats that carry
    an exact integer value are accepted (YAML ``16.0``); anything else None.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= K_FLOOR else None
    if isinstance(value, float) and value.is_integer():
        as_int = int(value)
        return as_int if as_int >= K_FLOOR else None
    return None


def _coerce_map(raw: Any) -> Dict[str, Any]:
    return dict(raw) if isinstance(raw, Mapping) else {}


def _positive_int_map(raw: Any) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for key, value in _coerce_map(raw).items():
        number = coerce_positive_int(value)
        if number is not None and isinstance(key, str) and key.strip():
            out[key.strip()] = number
    return out


def cap_for_model(model: Optional[str], model_caps: Mapping[str, Any]) -> int:
    """Configured cap for ``model``: exact key (case-insensitive), then the
    longest case-insensitive substring key contained in the model name
    (``qwen4`` matches ``Qwen4Exp-30B-A3B-GGUF``), then ``model_caps['default']``
    (fallback :data:`FALLBACK_MODEL_CAP`). Never returns < K_FLOOR."""
    caps = _positive_int_map(model_caps)
    default_cap = caps.pop("default", None) or FALLBACK_MODEL_CAP
    if not model or not isinstance(model, str):
        return max(K_FLOOR, default_cap)
    exact = caps.get(model)
    if exact is not None:
        return max(K_FLOOR, exact)
    lowered = model.lower()
    best_key = ""
    best_cap: Optional[int] = None
    for key, cap in caps.items():
        candidate = key.lower()
        if candidate and candidate in lowered and len(candidate) > len(best_key):
            best_key, best_cap = candidate, cap
    if best_cap is not None:
        return max(K_FLOOR, best_cap)
    return max(K_FLOOR, default_cap)


def floor_for_model(model, model_floors):
    """Configured MINIMUM safe k for a model - same matcher as caps.
    Unconfigured => K_FLOOR. Guards quality cliffs where low expert
    counts make generation degenerate (Qwen4-35B-A3B garbage below
    16 experts, live test 2026-12-09)."""
    floors = _positive_int_map(model_floors)
    default_floor = floors.pop("default", None) or K_FLOOR
    if not model or not isinstance(model, str):
        return max(K_FLOOR, default_floor)
    exact = floors.get(model)
    if exact is not None:
        return max(K_FLOOR, exact)
    lowered = model.lower()
    best_key = ""
    best_floor = None
    for key, val in floors.items():
        candidate = key.lower()
        if candidate and candidate in lowered and len(candidate) > len(best_key):
            best_key, best_floor = candidate, val
    if best_floor is not None:
        return max(K_FLOOR, best_floor)
    return max(K_FLOOR, default_floor)


def effective_cap(
    model: Optional[str],
    model_caps: Mapping[str, Any],
    profile_max: Any = None,
) -> int:
    """min(model cap, profile.max) clamped to >= K_FLOOR.

    The server applies the final ``n_expert`` intersect at admission (Phase 1);
    the client only knows configured caps, which is what this returns.
    """
    cap = cap_for_model(model, model_caps)
    profile_ceiling = coerce_positive_int(profile_max)
    if profile_ceiling is not None:
        cap = min(cap, profile_ceiling)
    return max(K_FLOOR, cap)


def clamp_k(k: Any, cap: int, floor: Optional[int] = None) -> int:
    """Clamp to [max(K_FLOOR, floor), max(cap, floor)]; floor beats cap when higher."""
    lo = max(K_FLOOR, coerce_positive_int(floor) or K_FLOOR)
    number = coerce_positive_int(k)
    if number is None:
        return lo
    return max(lo, min(number, max(lo, cap)))


class Resolution(dict):
    """Outcome of one resolution: exactly what goes on the wire plus provenance.

    Keys: ``k`` (clamped wire value), ``requested`` (raw pre-clamp), ``clamped``
    (bool), ``cap``, ``source`` (provenance tag), ``kind``.
    """

    @property
    def wire_value(self) -> Dict[str, Any]:
        return {"kv_overrides": {"expert_used_count": self["k"]}}


def _pick_map_entry(table: Mapping[str, Any], name: Optional[str]) -> Optional[int]:
    if not name or not isinstance(name, str):
        return None
    direct = table.get(name)
    if direct is not None:
        return coerce_positive_int(direct)
    lowered = name.lower()
    for key, value in table.items():
        if isinstance(key, str) and key.lower() == lowered:
            return coerce_positive_int(value)
    return None


def _pick_map_value(table: Mapping[str, Any], name: Any) -> Optional[Mapping[str, Any]]:
    """Exact key first, then case-insensitive; returns the mapping entry or None."""
    if not name or not isinstance(name, str):
        return None
    cleaned = name.strip()
    direct = table.get(cleaned)
    if isinstance(direct, Mapping):
        return direct
    lowered = cleaned.lower()
    for key, value in table.items():
        if isinstance(key, str) and key.strip().lower() == lowered and isinstance(value, Mapping):
            return value
    return None


def _normalize_profile_section(name: Any, raw: Any, source: str) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Validate one ``moe_budget.profiles.<name>`` entry (decide A, t_8fa194bb).

    Allowed keys ONLY: ``default``/``max`` (positive ints) and ``presets``
    (positive-int map). Anything else — including a nested ``aux_models``, which
    would violate the global-only absolute-pin rule — is dropped with a warning.
    Returns ``(normalized_entry_or_None, warnings)``. Never raises.
    """
    warnings: List[str] = []
    cleaned = name.strip() if isinstance(name, str) else ""
    if not cleaned:
        return None, [f"{source} moe_budget.profiles entry name must be a non-empty string; ignoring {raw!r}"]
    if not isinstance(raw, Mapping):
        return None, [f"{source} moe_budget.profiles.{cleaned} must be a mapping; ignoring entry"]
    section: Dict[str, Any] = {}
    for scalar in ("default", "max"):
        if raw.get(scalar) is None:
            continue
        number = coerce_positive_int(raw.get(scalar))
        if number is None:
            warnings.append(
                f"{source} moe_budget.profiles.{cleaned}.{scalar}={raw.get(scalar)!r} malformed; ignoring"
            )
        else:
            section[scalar] = number
    presets_raw = raw.get("presets")
    if presets_raw not in (None, {}):
        presets = _positive_int_map(presets_raw)
        for preset_key in _coerce_map(presets_raw):
            if preset_key not in presets:
                warnings.append(f"{source} moe_budget.profiles.{cleaned}.presets.{preset_key} malformed; ignoring")
        if presets:
            section["presets"] = presets
    for extra_key in raw:
        if extra_key in ("default", "max", "presets"):
            continue
        if extra_key == "aux_models":
            warnings.append(
                f"{source} moe_budget.profiles.{cleaned}.aux_models ignored — aux_models is GLOBAL-ONLY "
                "and absolute for listed models (operator clarification 2026-12-09)"
            )
        else:
            warnings.append(
                f"{source} moe_budget.profiles.{cleaned}.{extra_key} unsupported "
                "(allowed: default, max, presets); ignoring"
            )
    if not section:
        return None, warnings
    return section, warnings


def resolve_profile_overrides(
    merged: Mapping[str, Any], profile_name: Any
) -> Dict[str, Any]:
    """Profile-section view over a merged policy block (orchestrator decide A).

    ``moe_budget.profiles.<profile_name>`` beats the top-level scalars:
    ``default``/``max`` when present and valid, ``presets`` overlaid per key on
    the global presets map. Missing/unknown/blank profile name (e.g. unset
    ``HERMES_PROFILE``) => pure top-level values. Pure; never raises.
    """
    block = _coerce_map(merged)
    section = _pick_map_value(_coerce_map(block.get("profiles")), profile_name) or {}
    top_presets = _positive_int_map(block.get("presets"))
    out: Dict[str, Any] = {"default": None, "max": None, "presets": top_presets}
    default_number = coerce_positive_int(section.get("default"))
    if default_number is not None:
        out["default"] = default_number
    max_number = coerce_positive_int(section.get("max"))
    if max_number is not None:
        out["max"] = max_number
    section_presets = _positive_int_map(section.get("presets"))
    if section_presets:
        presets = dict(top_presets)
        presets.update(section_presets)
        out["presets"] = presets
    return out


def merged_presets(global_presets: Mapping[str, Any], profile_presets: Mapping[str, Any]) -> Dict[str, int]:
    """Per-key overlay of profile-section presets onto the global presets map."""
    combined = _positive_int_map(global_presets)
    combined.update(_positive_int_map(profile_presets))
    return combined


def merge_moe_budget(
    global_block: Any, profile_block: Any
) -> Tuple[Dict[str, Any], List[str]]:
    """Merge global + profile ``moe_budget`` blocks per the plan's merge rule.

    Returns ``(merged, warnings)``. Malformed entries are dropped with a warning
    rather than propagating bad config into the wire path. ``aux_models`` is
    global-only: any profile-level block is discarded (warning emitted).
    """
    warnings: list = []
    glob = _coerce_map(global_block)
    prof = _coerce_map(profile_block)

    if prof.get("aux_models") not in (None, {}):
        warnings.append(
            "profile-level moe_budget.aux_models ignored — aux_models is GLOBAL-ONLY "
            "and absolute for listed models (operator clarification 2026-12-09)"
        )

    merged: Dict[str, Any] = {}

    for scalar in ("enabled", "default", "max"):
        if scalar in prof and prof[scalar] is not None:
            if scalar == "enabled":
                merged[scalar] = prof[scalar]
            else:
                number = coerce_positive_int(prof[scalar])
                if number is None:
                    warnings.append(f"profile moe_budget.{scalar}={prof[scalar]!r} malformed; using global")
                    if scalar in glob:
                        merged[scalar] = glob[scalar]
                else:
                    merged[scalar] = number
        elif scalar in glob:
            if scalar == "enabled":
                merged[scalar] = glob[scalar]
            else:
                number = coerce_positive_int(glob[scalar])
                if number is None:
                    warnings.append(f"global moe_budget.{scalar}={glob[scalar]!r} malformed; ignoring")
                else:
                    merged[scalar] = number

    for map_key in ("presets", "delegates", "model_caps", "model_floors"):
        glob_map_raw = _coerce_map(glob.get(map_key))
        combined = _positive_int_map(glob_map_raw)
        for key in glob_map_raw:
            if key not in combined:
                warnings.append(f"global moe_budget.{map_key}.{key} malformed; ignoring")
        profile_map_raw = _coerce_map(prof.get(map_key))
        profile_map = _positive_int_map(profile_map_raw)
        for key in profile_map_raw:
            if key not in profile_map:
                warnings.append(f"profile moe_budget.{map_key}.{key} malformed; ignoring")
        combined.update(profile_map)  # profile wins per key
        if combined:
            merged[map_key] = combined

    combined_profiles: Dict[str, Any] = {}
    for source_label, block in (("global", glob), ("profile", prof)):
        raw_profiles = block.get("profiles")
        if raw_profiles is None:
            continue
        if not isinstance(raw_profiles, Mapping):
            warnings.append(f"{source_label} moe_budget.profiles must be a mapping; ignoring")
            continue
        for profile_name, raw_section in raw_profiles.items():
            section, section_warnings = _normalize_profile_section(profile_name, raw_section, source_label)
            warnings.extend(section_warnings)
            if section is not None:
                key = profile_name.strip() if isinstance(profile_name, str) else str(profile_name)
                combined_profiles[key] = {**combined_profiles.get(key, {}), **section}
    if combined_profiles:
        merged["profiles"] = combined_profiles

    merged["aux_models"] = _positive_int_map(glob.get("aux_models"))
    return merged, warnings


def resolve_aux_pin(
    model: Optional[str], aux_models: Mapping[str, Any],
    name: Optional[str] = None,
) -> Optional[int]:
    """ABSOLUTE aux pin lookup (operator clarification 2026-12-09; task-name
    keys added by operator directive 2026-12-10).

    Lookup order: exact TASK-NAME key first (``aux_models.vision`` style --
    the funnel/task identity), then exact model-name match, then a
    case-insensitive exact match of either. Prefix/substring matching is
    deliberately NOT used here: a loose match could hijack an unrelated task
    or model. Returns the configured k unclamped (caller clamps), or None.
    """
    pins = _positive_int_map(aux_models)

    def _lookup(candidate):
        if not candidate or not isinstance(candidate, str):
            return None
        hit = pins.get(candidate)
        if hit is not None:
            return hit
        lowered = candidate.lower()
        for key, value in pins.items():
            if key.lower() == lowered:
                return value
        return None

    hit = _lookup(name)
    if hit is not None:
        return hit
    return _lookup(model)


def resolve_k(
    *,
    kind: str,
    model: Optional[str] = None,
    session_override: Any = None,
    delegate_names: Sequence[str] = (),
    delegates: Mapping[str, Any] | None = None,
    aux_models: Mapping[str, Any] | None = None,
    aux_name: Optional[str] = None,
    profile_default: Any = None,
    profile_section_default: Any = None,
    global_default: Any = None,
    profile_max: Any = None,
    model_caps: Mapping[str, Any] | None = None,
    model_floors: Mapping[str, Any] | None = None,
) -> Optional[Resolution]:
    """Resolve the wire k for one request. Pure; never raises on bad input.

    Returns ``None`` when NO budget is configured anywhere (P2c semantics,
    card t_292c84bd / USER DIRECTIVE 2026-12-09): the caller must then OMIT
    ``expert_used_count`` from the wire entirely so the server applies its
    load-time hparams from the model preset's ``override-kv`` (BF16 preset:
    ``expert_used_count=int:16``). The field is sent ONLY when explicitly set:
    session override, delegate pin, ``profiles.<name>`` section default,
    profile-document default, or an explicit top-level ``moe_budget.default``.

    Chains (plan Phase 2 item 2, post-clarification):
      * ``aux``: ABSOLUTE aux_models pin for the model wins over EVERYTHING
        (any profile/session/delegate); unmatched model falls through to the
        normal chain (session override -> profile default -> explicit top-level
        default -> None/omit).
      * ``delegate``: session override -> delegates.<name> pin (first matching
        identity) -> profile default -> explicit top-level default -> None/omit.
      * ``agent``: session override -> profiles.<HERMES_PROFILE>.default
        (decide A section; beats top-level scalars) -> profile default ->
        explicit top-level default -> None/omit.

    Every result is clamped to ``effective_cap(model, model_caps, profile_max)``;
    the raw requested value is preserved on the Resolution for logging. A
    ``profile_section_default`` that drives the result is tagged
    ``profile_section``; the section's ``max`` participates in the cap exactly
    like a legacy profile-document max (intersection unchanged). Malformed
    (non-positive-int) values are treated as NOT SET at every tier — they can
    never resurrect a hidden constant fallback.
    """
    caps = _coerce_map(model_caps)
    cap = effective_cap(model, caps, profile_max)
    floor = floor_for_model(model, _coerce_map(model_floors))

    def _clamp(value):
        return clamp_k(value, max(cap, floor), floor)

    session_k = coerce_positive_int(session_override)
    profile_k = coerce_positive_int(profile_default)
    global_k = coerce_positive_int(global_default)

    if kind == REQUEST_KIND_AUX:
        pin = resolve_aux_pin(model, _coerce_map(aux_models), name=aux_name)
        if pin is not None:
            return Resolution(
                k=_clamp(pin), requested=pin, clamped=_clamp(pin) != pin,
                cap=cap, source="aux_pin", kind=kind,
            )
    elif kind == REQUEST_KIND_DELEGATE:
        for name in delegate_names:
            hit = _pick_map_entry(_coerce_map(delegates), name)
            if hit is not None:
                if session_k is not None:
                    return Resolution(
                        k=_clamp(session_k), requested=session_k,
                        clamped=_clamp(session_k) != session_k,
                        cap=cap, source="session_override", kind=kind,
                    )
                return Resolution(
                    k=_clamp(hit), requested=hit, clamped=_clamp(hit) != hit,
                    cap=cap, source=f"delegate:{name}", kind=kind,
                )

    if session_k is not None:
        return Resolution(
            k=_clamp(session_k), requested=session_k,
            clamped=_clamp(session_k) != session_k,
            cap=cap, source="session_override", kind=kind,
        )
    section_k = coerce_positive_int(profile_section_default)
    if section_k is not None:
        return Resolution(
            k=_clamp(section_k), requested=section_k,
            clamped=_clamp(section_k) != section_k,
            cap=cap, source=SOURCE_PROFILE_SECTION, kind=kind,
        )
    if profile_k is not None:
        return Resolution(
            k=_clamp(profile_k), requested=profile_k,
            clamped=_clamp(profile_k) != profile_k,
            cap=cap, source="profile_default", kind=kind,
        )
    if global_k is None:
        # P2c (card t_292c84bd): nothing configured anywhere => OMIT the field.
        # The server falls back to load-time hparams from the model preset's
        # override-kv; a hidden constant must never override the preset.
        return None
    return Resolution(
        k=_clamp(global_k), requested=global_k,
        clamped=_clamp(global_k) != global_k,
        cap=cap, source="global_default", kind=kind,
    )


def resolve_preset(name: Any, presets: Mapping[str, Any]) -> Optional[int]:
    """Preset lookup (case-insensitive) for the set_moe_budget tool."""
    return _pick_map_entry(_positive_int_map(presets), name if isinstance(name, str) else None)


def configured_ceiling(model_caps: Mapping[str, Any]) -> int:
    """Largest configured cap (including the 'default' entry) — the sanity bound
    the set_moe_budget tool validates a raw k against before storing it."""
    caps = _positive_int_map(model_caps)
    if not caps:
        return FALLBACK_MODEL_CAP
    return max(caps.values())
