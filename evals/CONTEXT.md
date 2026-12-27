# Evals — Fixtures, Calibration, Studio Cases & Benchmarks

Evaluation suite verifying deterministic Raylib contracts, vision judge calibration, Studio routing invariants, and end-to-end pipeline quality.

## Components

- [fixtures/build_fixtures.py](fixtures/build_fixtures.py) — Deterministic pure-Python + Pillow generator for lightweight 3D `.glb`, 2D `.png`, and synthetic calibration contact sheets under `evals/fixtures/generated/`.
- [fixtures/expected_results.json](fixtures/expected_results.json) — Ground-truth expected rule outcomes for every generated 3D and 2D fixture.
- [judge_calibration/labels.json](judge_calibration/labels.json) — Gold-standard binary verdicts (`SILHOUETTE_MATCH`, `PROPORTIONS_AND_SCALE`, `STYLE_AND_INSPO_MATCH`, `MATERIAL_READABILITY`, `ZERO_VISUAL_DEFECTS`) for synthetic calibration sheets.
- [studio_cases/cases.json](studio_cases/cases.json) — Behavioral acceptance and boundary-guard cases for Studio intake and multi-asset pack kickoff.
- [benchmarks/suite.json](benchmarks/suite.json) — Fixed benchmark asset suite run by [_tools/run_benchmark.py](../_tools/run_benchmark.py) into `benchmarks/results/`.
- `calibration_log.jsonl` — Append-only local log (gitignored) of `--override-pass` disagreements between human sign-off and visual evals.

## Shared Policies

- [3d-rubric.md](../_shared/evals/3d-rubric.md) and [2d-rubric.md](../_shared/evals/2d-rubric.md) — Binary critique-first visual evaluation rubrics.
- [iteration-policy.md](../_shared/evals/iteration-policy.md) — Deterministic + visual gating, failure routing, and max-3 escalation policy.

## Commands

```bash
uv run python evals/fixtures/build_fixtures.py
uv run python _tools/run_benchmark.py --dry-run
uv run pytest -v
```
