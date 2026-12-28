# 05_export - sign off and export 3D deliverable

One job: verify human sign-off and publish the validated `.glb`, `preview.png`, and `manifest.json` under `exports/<profile>/<id>/`.

## Inputs
- Working (this run): `../../../../assets/{id}/CONTEXT.md`
- Working (this run): `../../../../assets/{id}/03_normalize/normalized.glb`
- Working (this run): `../../../../assets/{id}/04_eval/metrics.json`
- Working (this run): `../../../../assets/{id}/04_eval/preview.png`
- Working (this run): `../../../../assets/{id}/04_eval/check.md`
- Reference (every run): `references/export-checklist.md`
- Reference (every run): `../../../../_shared/specs/manifest-contract.md`

Do NOT load: `02_generate/`, `01_brief/inspos/`, or files outside this repository.

## Process
1. Confirm `assets/<id>/04_eval/check.md` starts with `pass`.
2. Verify `references/export-checklist.md` items and record `pass` in `assets/<id>/05_export/check.md` (human sign-off).
3. Run `python3 -I _tools/export_asset.py assets/<id>` (creates `exports/<profile>/<id>/<id>.glb`, `preview.png`, and `manifest.json` with `extensions.rig` & `extensions.sockets`, applying profile `socket_storage` rules).
4. Rebuild catalog index via `python3 -I _tools/index.py assets`.

## Outputs
- `assets/<id>/05_export/check.md`
- `exports/<profile>/<id>/<id>.glb`, `preview.png`, `manifest.json`

## Check
`assets/<id>/05_export/check.md` starts with `pass` and `python3 -I _tools/export_asset.py assets/<id>` exits `0` with a schema-valid `manifest.json`.
