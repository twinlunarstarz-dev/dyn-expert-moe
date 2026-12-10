# dyn-expert-moe

Hermes plugin for **per-task MoE expert-count (`expert_used_count`, "k") control** against a forked llama.cpp server that supports runtime `kv_overrides`.

## What it does

- Injects `{"model":..., "messages":[...], "kv_overrides": {"expert_used_count": k}}` on completion requests **only** when a provider is gated in via `optium_fork: true` AND an explicit k is configured somewhere. Otherwise the field is omitted entirely so the server's load-time preset decides (preset-is-fallback rule).
- Resolution order per request: session override (`set_moe_budget` tool) → delegate pin → aux-model pin → provider static `extra_body` → profile default → global default. Nothing set anywhere ⇒ nothing sent.
- `set_moe_budget(k | preset | clear)` native tool: session-scoped self-adjustment with bounds validation and clamping.
- Clamping: `clamp(k, floor(model), min(cap(model), profile.max))`; out-of-range values clamp with a warning, never silently rejected.
- Aux budgets are keyed by **aux task/funnel name** (`aux_models.vision: 4`, `aux_models.compression: 2`, ...): task-scoped and absolute — a pin applies from any profile/session/caller. Exact model-name keys remain supported as a fallback. Unlisted tasks fall through to the calling profile's default (omitted when nothing is configured). All injection is gated on providers marked `optium_fork: true`; other providers' traffic is byte-identical.

## Install

See `ACTIVATION.md` for the full runbook (plugin dir copy, allowlist entry, config block, restart, rollback).

Quick version:
1. Copy `plugin/dyn-expert-moe/` into `~/.hermes/plugins/`.
2. Add `dyn-expert-moe` to `plugins.enabled` in `~/.hermes/config.yaml`.
3. Set `providers.<your-local-provider>.optium_fork: true`.
4. Add a `moe_budget:` block (templates in `config-templates/`).
5. Restart the gateway.

## Tests

```
python -m pytest tests/ -q   # 140 tests
python scripts/smoke_runtime.py --help
```

## Requirements

Server side: a llama.cpp fork exposing `kv_overrides.expert_used_count` (twinlunarstarz-dev/llama.cpp-optium, branch `feat/dyn-expert-kv`, commit `d835ac83a` or newer).
