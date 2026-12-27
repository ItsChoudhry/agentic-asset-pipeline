# Evaluation Gate & Iteration Policy

Enforced by `_tools/eval_gate.py` using thresholds from the asset's profile (`[eval_thresholds]`).

## Gate Conditions

1. **Tier 1 (Deterministic)**: `04_eval/metrics.json` MUST have `passed == true` (`100%` of rules passing).
2. **Tier 2 (Visual Judge)**: `04_eval/visual_eval.md` MUST be authored in a fresh judge context (`require_fresh_judge_context = true`) with `verdict == "pass"`, `route_on_fail == "none"`, and every criterion in `criteria` set to `"pass"`.
3. **Human Override (`--override-pass`)**: Allowed only when Tier 1 passes and a human explicitly overrides a Tier 2 visual failure; appends `"override": true` to `04_eval/history.jsonl` and logs a calibration record to `evals/calibration_log.jsonl`.

## Failure Routing (`attempt < max_iterations`, default `max_iterations = 3`)

| Failure Source | `route_on_fail` | Fix Scope |
|---|---|---|
| Silhouette, proportions, style, base material/texture generation, or `MESH_NON_EMPTY` / missing topology | `02_generate` | Regenerate `raw.glb` / `raw.png` |
| 3D scale, pivot, transforms, normals, UVs, poly budget, POT texture resize, GLB flags | `03_normalize` | Re-normalize `raw.glb` → `normalized.glb` |
| 2D dimensions, POT padding, trim/margin, pixel-art resample, alpha fringe cleanup | `03_process` | Re-process `raw.png` → `processed.png` |

- If **both** Tier 1 and Tier 2 pass, `04_eval/check.md` starts with `pass` (exit `0`).
- If any check fails and `attempt < max_iterations`, `04_eval/check.md` starts with `fail: <route_on_fail> - <summary>` (exit `1`).
- If `attempt >= max_iterations` (default `3`), `04_eval/check.md` starts with `fail: escalate - max iterations (<N>) reached` (exit `1`) and halts for human intervention.
