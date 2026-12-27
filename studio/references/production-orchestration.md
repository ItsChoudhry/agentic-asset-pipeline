# Production Orchestration

Coordinate single-asset runs and parallel multi-asset pack runs safely on disk.

## Pre-Dispatch Gate

Before dispatching `02_generate` for any asset:
1. Verify `assets/<id>/01_brief/check.md` exists and its first line is `pass`.
2. Verify `assets/<id>/CONTEXT.md` has valid `kind`, `category`, `profile`, and target dimensions.
3. For packs, verify `packs/<pack-id>/CONTEXT.md` lists the asset in `assets:` and defines `style_anchor`.

## Parallel Fan-Out Rules

- Dispatch at most one active Builder worker per `assets/<id>/` folder; workers MUST only write inside their assigned `assets/<id>/` folder.
- Never share mutable temp files across assets; Blender runs invoke `_tools/run_blender.sh` (pass `BypassSandbox: true` in agent tool calls because Blender links `/opt/rocm` and `/opt/intel/oneapi`).
- Vision Judge workers for `04_eval` MUST run in a **fresh context** with zero access to Builder generation logs (`require_fresh_judge_context = true`).

## Status & Export Hand-off

- Inspect live progress anytime with `python3 -I _tools/status.py`.
- Rebuild catalog indexes only with `python3 -I _tools/index.py assets` and `python3 -I _tools/index.py packs`.
- Only assets with `04_eval/check.md` starting with `pass` may proceed to `05_export` and `_tools/export_asset.py`.
