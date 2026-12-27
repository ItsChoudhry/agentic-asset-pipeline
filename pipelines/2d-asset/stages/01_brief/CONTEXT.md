# 01_brief - lock 2D asset brief

One job: verify `assets/{id}/01_brief/` contains a complete, unambiguous 2D brief ready for generation.

## Inputs
- Working (this run): `../../../../assets/{id}/CONTEXT.md`
- Working (this run): `../../../../assets/{id}/01_brief/prompt.md`
- Working (this run): `../../../../assets/{id}/01_brief/inspos/`
- Reference (every run): `references/brief-guide.md`
- Reference (every run): `../../../../_shared/profiles/default-lowpoly.toml`
- Reference (every run): `../../../../_shared/profiles/raylib-retro.toml`

Do NOT load: `02_generate/`, `03_process/`, `04_eval/`, `_shared/schemas/`, or files outside this repository.

## Process
1. Confirm `assets/<id>/CONTEXT.md` sets `kind: 2d`, valid `category` (`sprite|tile|ui`), `profile`, and `target_size_px`.
2. Ensure `01_brief/prompt.md` follows `references/brief-guide.md` (silhouette, style, palette, transparency/tiling).
3. Place reference images in `01_brief/inspos/` and optional `01_brief/concept.png`.

## Outputs
- `assets/<id>/01_brief/prompt.md`
- `assets/<id>/01_brief/check.md`

## Check
Human reviews `prompt.md`, `inspos/`, and `CONTEXT.md` budgets, then writes `pass` (or `fail: <why>`) as line 1 of `assets/<id>/01_brief/check.md`.
