# dyn-expert-moe — Activation Guide (staged P2c deliverable)

Cards: t_67d79ec5 (P2 base) + t_8fa194bb (P2b — per-profile budget sections,
orchestrator decide A) + **t_292c84bd (P2c — preset = fallback: the plugin must
NOT inject expert_used_count when nothing is configured)** · DynExpert Phase 2
(Hermes gated per-profile plumbing)
Spec: `wiki/projects/llama-cpp-optium/dynamic-expert-count-plan-2026-12-09.md` → Phase 2
Status: **STAGED ONLY** — nothing here is live. No live config, plugins dir, profile
memories/skills/cron, or gateway process was touched while building this. (The
orchestrator separately applied `providers.local-llama.optium_fork: true` to the
LIVE config on 2026-12-09 via `hermes config set`; the plugin stays fully INERT
until it is installed + enabled — see Activation steps.) This p2c tree is an
evolved copy of the reviewed p2b deliverable (`../p2b` left untouched); the
only behavioral change vs p2b is the preset-fallback semantics below.

## What it is

A Hermes user plugin that attaches `{"kv_overrides": {"expert_used_count": k}}` to
completion requests whose **resolved provider entry** carries `optium_fork: true`
in `config.yaml` — **but only when a budget k is explicitly configured somewhere**
(P2c, card t_292c84bd, USER DIRECTIVE 2026-12-09). Non-optium providers keep
byte-identical traffic — the field is never attached, no middleware rewrite
happens for them, and with no enabled `moe_budget` config block the plugin
registers *nothing at all* (fully inert).

**Preset = fallback (P2c).** The model preset's load-time `override-kv` (the BF16
preset pins `expert_used_count=int:16` via `/models/models.ini`) is the fallback
for every request that does not carry an explicit budget. `expert_used_count`
goes on the wire ONLY when explicitly set at one of five tiers: session override
(`set_moe_budget`), `delegates.<name>` pin, `moe_budget.profiles.<name>.default`
section, legacy profile-document `default`, or an explicit top-level
`moe_budget.default`. With NOTHING configured anywhere the resolver returns
`None`, every adapter omits the field entirely, and gated traffic is
byte-identical. There is **no hidden constant fallback** (the old
`FALLBACK_GLOBAL_DEFAULT_K=8` is deleted — a hardcoded 8 would override model
presets, which is exactly what the user directive forbids). Explicit
`moe_budget.default: 8` written in config remains valid — it is simply no longer
invisible.

Resolution chain per request type (all clamped, never sent raw/unclamped; the
chain terminates in OMIT when nothing is configured):

| Request kind | Chain |
|---|---|
| Agent's own (turn path) | session override (`set_moe_budget`) → `delegates.<name>` pin (if a worker identity matches) → **`moe_budget.profiles.<HERMES_PROFILE>.default`** (shared-config section, decide A) → explicit top-level `default` → **NOTHING CONFIGURED ⇒ FIELD OMITTED** (server preset override-kv applies) |
| Delegate/worker | same as above; worker identities come from `HERMES_MOE_BUDGET_DELEGATE` then `HERMES_PROFILE` env (first match against the `delegates` map wins) |
| Aux (vision/compression/title/MoA/learner…) | `aux_models.<actual-model-name>` exact pin is **ABSOLUTE** for that model from ANY profile/session/delegate/profile-section (operator clarification 2026-12-09; profiles sections cannot shadow it either); unmatched model → calling profile's default (its `profiles.<me>` section if present, else explicit top-level `default`) → **OMITTED when nothing configured** |

Clamps: `k = clamp(k, 1, min(model_caps[match], profile.max))` — applied to every
explicitly configured value on its way to the wire. Model-cap matching:
exact key (case-insensitive) → longest case-insensitive substring key contained in
the model name (`qwen4` matches `Qwen4Exp-30B-…`) → `model_caps.default` (fallback 64).
The server applies the final `n_expert` intersect at admission (Phase 1 scope).

Merge rule (global ↔ profile `moe_budget`, legacy two-doc path): scalars
(`enabled`/`default`/`max`) profile-wins 1:1; `presets`/`delegates`/`model_caps`
merge per key with profile priority; **`aux_models` is global-only** — a
profile-level block is discarded with a warning. When the profile document IS the
global document (this deployment's symlink setup), the plugin detects it and merges
with itself — no spurious warnings.

## Per-profile budgets — DECIDE A (P2b, card t_8fa194bb, adopted 2026-12-09)

Per-profile budgets ship as a **plugin-owned `profiles:` section INSIDE the shared
`config.yaml`**, keyed by `HERMES_PROFILE` — the symlink topology is untouched and
`profiles/<name>/config.yaml` keeps pointing at the global document (the two-doc
merge path above remains supported for non-symlink deployments, unused here):

```yaml
moe_budget:
  # ... top-level scalars/maps as fallback ...
  profiles:
    code:      {default: 16}          # this profile's own starting budget
    architect: {default: 8, max: 32}  # optional tighter ceiling (∩ model_caps)
    research:  {default: 4, presets: {coding: 24}}  # optional presets overlay
```

* Allowed entry keys ONLY: `default`, `max`, `presets`. Anything else — including a
  nested `aux_models`, which would violate the global-only absolute-pin rule — is
  **discarded with a warning** at config-load time.
* Resolution order per request: session override (`set_moe_budget`) →
  `profiles.<me>.default` → explicit top-level `default` → **OMIT when nothing
  configured** (P2c). Section `max`
  participates in the clamp exactly like a legacy profile-document max:
  `k = clamp(k, 1, min(model_caps[match], profiles.<me>.max))`.
* Missing/blank `HERMES_PROFILE` or a name with no matching section ⇒ top-level
  values only (lookup is exact-first, then case-insensitive).
* `profiles` entries in two documents merge per profile name (profile doc wins per
  key), consistent with the other map rules.

## File tree

```
p2c/
├── ACTIVATION.md                  ← this file
├── plugin/dyn-expert-moe/         ← staged plugin (install source)
│   ├── plugin.yaml                # manifest: name/version(0.3.0)/description/provides_tools
│   ├── __init__.py                # register(ctx): inert-unless-configured wiring
│   ├── budget.py                  # PURE resolver/clamp/merge logic (zero I/O); resolve_k -> None
│   │                              #   when nothing configured (P2c: no hidden constant)
│   ├── gate.py                    # pure optium_fork gate matching (name + URL)
│   ├── config_source.py           # global/profile config discovery, cached reads, policy assembly
│   ├── bundle.py                  # runtime wiring shared by all adapters
│   ├── session_state.py           # session-scoped override store (TTL-pruned)
│   ├── middleware.py              # llm_request middleware adapter (turn path; None => omit)
│   ├── aux_wrap.py                # call_llm/async_call_llm funnel wrappers (aux path)
│   └── tools_impl.py              # set_moe_budget tool schema + handler
├── tests/                         # 140 offline pytest cases (no network, fake configs)
│   ├── conftest.py                # loads the hyphenated dir as package `dyn_expert_moe`
│   ├── fixtures/{global,profile_research,profile_coding,no-default}.yaml
│   │                              # no-default.yaml = P2c omit-mode fixture (enabled+gate, no k)
│   ├── test_budget_matrix.py      # precedence/pins/delegate/clamp(qwen4=256)/merge matrix
│   │                              # + TestPresetFallbackOmission (P2c: every tier or OMIT)
│   ├── test_gate.py               # gate matching incl. string flag + URL fallbacks
│   ├── test_config_source.py      # discovery conventions, caching, policy assembly, store TTL
│   ├── test_wire_shape.py         # outbound JSON shape gated vs non-gated (+evidence writer,
│   │                              # incl. P2c unconfigured omit-mode sample)
│   ├── test_aux_semantics.py      # operator clarification cases + wrapper mechanics (+omit)
│   ├── test_tool_handler.py       # set_moe_budget validation + end-to-end flows
│   └── test_profile_sections.py   # P2b: profiles-section precedence/fallthrough/aux immunity (+evidence writer)
├── scripts/smoke_runtime.py       # host-interpreter (3.14) end-to-end smoke, zero network
│                                  # (P2c: omit-mode checks over tests/fixtures/no-default.yaml)
├── config-templates/
│   ├── global-snippet.yaml        # providers.optium_fork + moe_budget template; `default:` now
│   │                              # COMMENTED OUT by default so presets stay in charge (P2c)
│   └── profile-snippet.yaml       # LEGACY two-doc template (supported, superseded by decide A)
└── evidence/
    ├── sample_requests.json       # card evidence item 3 (gated vs non-gated vs OMIT wire shapes)
    ├── profile_section_samples.json # P2b wire-shape sample: section-driven k vs top-level default
    └── runtime_smoke.json         # 3.14 smoke results incl. P2c omit mode + two-doc aux-shadow discard
```

## Activation steps (for orchestrator review — do NOT run during staging)

Prereq: Phase 1 fork build deployed behind an approved window (server must accept
`kv_overrides`; until then the field would be logged+ignored server-side, which is
harmless but pointless).

1. **Copy the plugin** into the user plugins dir:
   ```bash
   cp -r /home/twinfinz/.hermes/workspace/dyn-expert-count/p2c/plugin/dyn-expert-moe \
         /home/twinfinz/.hermes/plugins/dyn-expert-moe
   ```
2. **Config**: merge `config-templates/global-snippet.yaml` into the SHARED
   `~/.hermes/config.yaml` (one document — do NOT touch the profile symlinks):
   - `optium_fork: true` on the optium provider entry is ALREADY APPLIED live for
     `local-llama` (orchestrator, 2026-12-09, via `hermes config set`); verify it
     is still present rather than re-applying blindly.
   - Add the `moe_budget:` block (edit caps/presets/delegates/aux pins as needed).
   - **Preset = fallback (P2c, card t_292c84bd):** the template ships
     `default:` COMMENTED OUT on purpose. For the Qwen4-35B-A3B BF16 deployment
     the model preset pins `expert_used_count=int:16` via `/models/models.ini`
     override-kv, so with nothing written the plugin omits the field and the
     preset decides. Write `default: <k>` (or a `profiles.<name>.default`,
     delegate pin, aux pin, or use `set_moe_budget`) ONLY where you want an
     explicit per-tier injection — every written key injects, every absent key
     defers to the next tier down to the preset.
   - **Per-profile budgets (decide A):** add the `profiles:` subsection INSIDE the
     same `moe_budget:` block, keyed by `HERMES_PROFILE` — e.g.
     `profiles: {code: {default: 16}, research: {default: 4, max: 32}}`. Allowed
     keys per entry: `default`, `max`, `presets`; anything else (including nested
     `aux_models`) is discarded with a warning. The symlink topology stays
     untouched; the legacy two-doc path (`profiles/<name>/config.yaml` as a real
     per-profile file) remains supported for other deployments but is NOT used
     here — no symlink needs breaking.
3. **Enable the plugin**: user plugins are opt-in via the `plugins.enabled`
   allow-list (deny-list `plugins.disabled` wins). Add `dyn-expert-moe` to
   `plugins.enabled` in the effective config (or use the dashboard/`hermes`
   plugin management surfaces). Confirm it is not listed under `plugins.disabled`.
4. **Restart the gateway** (plugin registration happens at process start; config
   EDITS afterwards are picked up hot because the policy rebuilds per request from
   signature-cached reads — but code changes always need a restart).
5. **Verify**:
   - Gateway log shows `dyn-expert-moe active: {...}` summary and
     `registered: llm_request middleware + set_moe_budget tool` lines for opted-in
     profiles; profiles without the config stay silent (debug-level inert line).
   - With a gated provider configured, an agent turn produces a server-side lane at
     the resolved k (Phase 1 `/health` observability once deployed).
   - `set_moe_budget` tool available to agents; e.g. preset `coding` → next request
     carries k=16 (clamped per model).
6. **Rollback** (three tiers, least to most drastic):
   - **Preset-fallback mode (P2c, no uninstall, no restart):** remove every
     explicit k setting — top-level `moe_budget.default`, any
     `profiles.<name>.default`/`max`, `delegates`, `aux_models` entries — and run
     `set_moe_budget {"clear": true}` in any live session that holds an override.
     The policy rebuilds per request from cached reads, so gated traffic becomes
     byte-identical immediately and the model presets' load-time `override-kv`
     (BF16 ⇒ `expert_used_count=int:16`) is fully back in charge. This is the
     sanctioned "let the preset win again" path — no hidden constant can fight it.
   - **Inert:** removing the `moe_budget.enabled` flag (or the whole block) makes
     the plugin register nothing at next registration; restart the gateway.
   - **Full removal:** drop `dyn-expert-moe` from `plugins.enabled` (and/or delete
     `~/.hermes/plugins/dyn-expert-moe`), restart gateway. Session overrides live
     in the plugin's profile-scoped state JSON and expire via the 7-day TTL prune;
     they have no effect while the plugin is inactive.

## Deviations & decisions (recorded for review)

1. **Aux injection surface = narrow wrappers, not hooks.** `pre/post_auxiliary_call`
   are observer-only (returns ignored) and aux traffic never passes the `llm_request`
   middleware, so `agent.auxiliary_client.call_llm` / `async_call_llm` (the documented
   shared funnels for every auxiliary task) are wrapped idempotently at registration
   and restored exactly on unload; wrappers fail open. Plugin-side patching of host
   objects has precedent (hermes-lcm). If the core later grows a mutating aux hook,
   swap `aux_wrap` for it without touching resolver logic.
2. **Unmatched-aux chain stops at profile default.** The aux funnel boundary exposes
   no turn identity, so the turn-path *session* override is not consulted for aux
   calls; spec wording for unmatched aux is "the calling profile's default", which is
   what ships. Absolute pins beat everything regardless.
3. **Delegate/worker identity sources** are env-based (`HERMES_MOE_BUDGET_DELEGATE`,
   then `HERMES_PROFILE`) because the middleware context carries no worker-name
   field. Exact for per-profile processes (this deployment pins gateway profiles);
   in a multiplexed single-process gateway, set `HERMES_MOE_BUDGET_DELEGATE` per
   spawned worker if per-worker pins are needed there.
4. **Model-cap matching** uses longest-substring containment after exact match
   (config key `qwen4` must hit real model ids like `Qwen4Exp-…`); aux pins use
   exact-only matching deliberately (a loose match could hijack an unrelated model).
5. **`set_moe_budget` bounds**: raw `k` validated ≥1 and ≤ largest configured cap
   (including the `model_caps.default` entry); the precise per-model clamp happens
   at send time, so nothing unclamped can reach the wire. Overrides are session-
   scoped, durable (survive restart), TTL-pruned after 7 days, isolated per profile.
6. **Client-side caps only**: `n_expert` is unknown client-side; the final
   `min(…, n_expert)` intersect stays server-side (Phase 1 admission clamp).
7. **P2b (t_8fa194bb) — per-profile budgets via shared-config sections (decide A).**
   Orchestrator decision adopted 2026-12-09: `moe_budget.profiles.<HERMES_PROFILE>`
   sections live INSIDE the shared `config.yaml`; symlink topology untouched; the
   two-doc merge path remains supported but unused here. Implementation notes:
   sections are validated+normalized at config-load (`default`/`max`/`presets`
   only; nested `aux_models` or unknown keys discarded with warnings); a
   section-driven k is tagged `profile_section` in resolution provenance and the
   middleware reason string; profile identity reads `HERMES_PROFILE` strictly
   (worker-identity env fallbacks apply to `delegates:` pins only); `set_moe_budget`
   preset resolution overlays the active section's `presets` per key and reports
   `effective_cap_bounds` under the section `max` when present.
8. **P2c (t_292c84bd) — preset = fallback; NO injection when unconfigured.**
   USER DIRECTIVE 2026-12-09: "my preset for Qwen4-35B-A3B-+BF16 must not be messed
   up by the expert config; the preset setting is the fallback when a request does
   not include one." P2b violated this: `budget.FALLBACK_GLOBAL_DEFAULT_K=8` was
   applied on every miss path, so the middleware injected k=8 into EVERY gated
   request, overriding the model preset's `override-kv` (BF16 pins
   `expert_used_count=int:16` via `/models/models.ini`). Fix: the constant is
   DELETED; `resolve_k` returns `None` when no tier (session override, delegate
   pin, `profiles.<name>` section, profile-document default, explicit top-level
   `moe_budget.default`) supplies a value, and both adapters (turn-path
   middleware, aux funnel wrappers) already treat `None` as "return unchanged".
   Malformed explicit values coerce to NOT SET at every tier (a typo cannot
   resurrect a hidden fallback). Aux absolute pins, clamps/caps, merge rules and
   the wire envelope are byte-for-byte unchanged; an explicit
   `moe_budget.default: 8` still works — it is just visible in config now. The
   `global-snippet.yaml` template ships `default:` commented out so a fresh merge
   defaults to preset-controlled operation. Rollback gained a zero-restart
   "preset-fallback mode" tier (step 6 above).

## Test & evidence summary

- `tests/`: **140 passed** on BOTH interpreters — Python 3.11 venv (pytest 9.1.1,
  the original P2 environment) and system Python 3.14 (pytest 9.0.2). All 122 P2/P2b
  cases remain green EXCEPT the two that asserted the now-forbidden hidden-fallback
  behaviour itself (`test_global_default_when_no_profile` — nothing configured must
  NOT yield k=8 — and `test_malformed_defaults_fall_through`), replaced per the card
  with their P2c counterparts. The 18 net-new P2c cases cover:
  * `test_budget_matrix.py::TestPresetFallbackOmission` (10): every tier alone
    injects (session / delegate pin / profile section / profile-document default /
    explicit top-level default), every miss path with nothing configured returns
    `None` (agent, delegate-miss, unmatched-aux), aux pins unaffected, clamps still
    apply to explicit values; plus the two replaced chain cases
    (`test_global_default_when_explicitly_written`, `test_unset_everywhere_omits_field`,
    `test_malformed_defaults_treated_as_unset`).
  * `test_wire_shape.py::TestPresetFallbackOmission` (5): enabled+gated+unconfigured
    middleware returns None with the request object byte-identical (no `kv_overrides`,
    no `expert_used_count` anywhere); evidence sample records omit mode; session
    override still injects (k=16) under an otherwise-empty config; aux wrapper leaves
    `extra_body` untouched for an unmatched model; bundle-level aux pin still injects
    (k=4) while unmatched aux resolves to None.
  * `test_aux_semantics.py::TestPresetFallbackOmission` (2): unlisted aux model with
    no default written => funnel kwargs untouched; pinned aux model still injects.
- Acceptance grep: `grep -rn FALLBACK_GLOBAL_DEFAULT_K plugin/ scripts/ tests/` =>
  **zero hits** (constant deleted; the only remaining textual mention in the tree is
  the historical record in this file, Deviations item 8).
- `scripts/smoke_runtime.py`: **SMOKE OK** re-run after the P2c changes on the
  host-interpreter venv — all P2/P2b checks still pass (loader-parity package load,
  real YAML fixture reads, `register(ctx)` wiring, two-document merge with
  aux-shadow discard, sync+async aux funnels) PLUS three new P2c checks over the new
  `tests/fixtures/no-default.yaml` (enabled + gate, no k anywhere): gated request =>
  middleware None + request byte-identical, unmatched aux resolves to None, explicit
  session override still injects k=12. Zero network calls (nothing touches :8025).
- Evidence for the card: `evidence/sample_requests.json` now carries the
  `unconfigured_gated_provider_request` omit-mode sample (middleware null, request
  unchanged) alongside the gated/non-gated/disabled shapes;
  `evidence/runtime_smoke.json` carries `sample_omit_mode` +
  `sample_session_override_under_omit_config`; `evidence/profile_section_samples.json`
  unchanged in meaning (all its configs write explicit defaults, which still inject).
- Reproduce:
  ```bash
  cd /home/twinfinz/.hermes/workspace/dyn-expert-count/p2c
  /home/twinfinz/.hermes/hermes-agent/venv/bin/python -m pytest tests/ -q   # 3.11 / pytest 9.1.1
  /usr/bin/python3 -m pytest tests/ -q                                       # 3.14 / pytest 9.0.2
  /home/twinfinz/.hermes/hermes-agent/.venv/bin/python scripts/smoke_runtime.py
  ```