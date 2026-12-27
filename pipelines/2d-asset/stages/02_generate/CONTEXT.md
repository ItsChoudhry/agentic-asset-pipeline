# 02_generate - produce raw 2D image

One job: generate or capture `assets/{id}/02_generate/raw.png` locally from the approved brief.

## Inputs
- Working (this run): `../../../../assets/{id}/CONTEXT.md`
- Working (this run): `../../../../assets/{id}/01_brief/prompt.md`
- Working (this run): `../../../../assets/{id}/01_brief/check.md`
- Reference (every run): `references/generation-lanes.md`
- Reference (every run): `../../../../_shared/specs/2d-raylib-rules.md`

Do NOT load: `03_process/`, `04_eval/`, `_shared/evals/`, or files outside this repository.

## Process
1. Confirm `assets/<id>/01_brief/check.md` starts with `pass`; if not, stop.
2. Generate `assets/<id>/02_generate/raw.png` using an approved local lane from `references/generation-lanes.md`.
3. Verify `raw.png` exists, is non-empty, opens as a valid PNG, and write `pass` (or `fail: <why>`) to `assets/<id>/02_generate/check.md`.

## Outputs
- `assets/<id>/02_generate/raw.png`
- `assets/<id>/02_generate/check.md`

## Check
`assets/<id>/02_generate/raw.png` is a valid non-empty PNG and `assets/<id>/02_generate/check.md` starts with `pass`.
