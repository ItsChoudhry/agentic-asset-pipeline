# Asset Factory

Standalone local game-asset factory producing Raylib-ready 3D `.glb` models, 2D `.png` assets, and `manifest.json` exports. Stay strictly inside this repository; never read-for-edit or modify files outside it.

## Where things live

| Folder | Role |
|---|---|
| [studio](studio/CONTEXT.md) | Conversational Creative Director & multi-asset kickoff |
| [pipelines](CONTEXT.md) | Umbrella map, `3d-model`, `3d-animate` & `2d-asset` pipelines |
| [_shared](_shared/CONTEXT.md) | Factory: profiles, Raylib specs, rubrics, JSON schemas |
| `_templates/` | Blank `asset-3d`, `asset-2d`, `pack`, and `scene` starters |
| `_tools/` | ICM scripts, Blender 5.3 wrapper/tools, 2D tools, validators |
| [references](references/README.md) | User-supplied inspiration & reference images (gitignored) |
| [assets](assets/README.md) | Per-asset records (`assets/<id>/`, gitignored) |
| [packs](packs/README.md) | Multi-asset collections (`packs/<id>/`, gitignored) |
| [scenes](scenes/README.md) | Multi-asset choreographed scenes (`scenes/<id>/`, gitignored) |
| [exports](exports/README.md) | Verified deliverables (`exports/<profile>/<id>/`, gitignored) |
| [evals](evals/CONTEXT.md) | Golden fixtures, judge calibration, studio cases, benchmarks |

## Route by task

| If | Go to | Then stop at |
|---|---|---|
| starting from a prompt, inspo, or pack idea | [studio/CONTEXT.md](studio/CONTEXT.md) | `01_brief/check.md` = `pass` |
| running or resuming a 3D asset stage | [pipelines/3d-model/CONTEXT.md](pipelines/3d-model/CONTEXT.md) | the stage's `## Check` |
| authoring 3D animations or multi-asset scenes | [pipelines/3d-animate/CONTEXT.md](pipelines/3d-animate/CONTEXT.md) | the stage's `## Check` |
| running or resuming a 2D asset stage | [pipelines/2d-asset/CONTEXT.md](pipelines/2d-asset/CONTEXT.md) | the stage's `## Check` |
| checking disk state or indexing | `python3 -I _tools/status.py` | stdout report (`--scenes` for scenes) |
| checking links or context budgets | `python3 -I _tools/links.py` & `_tools/check_context_budget.py` | exit `0` |
| inspecting or updating factory rules/budgets | [_shared/CONTEXT.md](_shared/CONTEXT.md) | linked L3 spec |
| running fixtures, calibration, or benchmarks | [evals/CONTEXT.md](evals/CONTEXT.md) | `uv run pytest -v` |

## The one rule

Nothing advances past a stage until its `## Check` passes (`pass` in `check.md` or human gate sign-off).
