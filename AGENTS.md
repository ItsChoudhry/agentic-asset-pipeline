# agentic-asset-pipeline

Standalone local game-asset pipeline producing Raylib-ready **static 3D `.glb` models (mesh, sculpt, rig, skin, sockets)**, 2D `.png` assets, and `manifest.json` exports via profile-driven generation and a mandatory JSON eval-to-prompt feedback loop. The animation pipeline is **abandoned and out of scope** (archived in `abandoned-animation-pipeline/`). Stay strictly inside this repository; never read-for-edit or modify files outside it.

## Where things live

| Folder | Role |
|---|---|
| [studio](studio/CONTEXT.md) | Conversational Creative Director & multi-asset kickoff |
| [pipelines](CONTEXT.md) | Umbrella map, active `3d-model` (static mesh/rig/skin) & `2d-asset` pipelines |
| [_shared](_shared/CONTEXT.md) | Factory: profiles (`high-poly`, `modular-prop`, `default-lowpoly`, `raylib-retro`), Raylib specs, rubrics, JSON schemas |
| `_templates/` | Blank `asset-3d`, `asset-2d`, and `pack` starters |
| `_tools/` | ICM scripts, Blender 5.3 tools, static geometric RLVR oracle, JSON feedback loop, validators |
| `abandoned-animation-pipeline/` | Deprecated animation/motion/GRPO pipeline archive (**out of scope**) |
| [references](references/README.md) | User-supplied inspiration & reference images (gitignored) |
| [assets](assets/README.md) | Per-asset records (`assets/<id>/`, gitignored) |
| [packs](packs/README.md) | Multi-asset collections (`packs/<id>/`, gitignored) |
| [exports](exports/README.md) | Verified deliverables (`exports/<profile>/<id>/`, gitignored) |
| [evals](evals/CONTEXT.md) | Golden fixtures, judge calibration, studio cases, benchmarks |

## Route by task

| If | Go to | Then stop at |
|---|---|---|
| starting from a prompt, inspo, or pack idea | [studio/CONTEXT.md](studio/CONTEXT.md) | `01_brief/check.md` = `pass` |
| running or resuming a static 3D asset stage | [pipelines/3d-model/CONTEXT.md](pipelines/3d-model/CONTEXT.md) | the stage's `## Check` |
| consuming eval failures for the next 3D pass | `python3 -I _tools/eval_feedback.py apply` | `02_generate/applied_feedback.json` |
| running or resuming a 2D asset stage | [pipelines/2d-asset/CONTEXT.md](pipelines/2d-asset/CONTEXT.md) | the stage's `## Check` |
| checking disk state or indexing | `python3 -I _tools/status.py` | stdout report |
| checking links or context budgets | `python3 -I _tools/links.py` & `_tools/check_context_budget.py` | exit `0` |
| inspecting or updating factory rules/budgets | [_shared/CONTEXT.md](_shared/CONTEXT.md) | linked L3 spec |
| running fixtures, calibration, or benchmarks | [evals/CONTEXT.md](evals/CONTEXT.md) | `uv run pytest -v` |

## The one rule

Nothing advances past a stage until its `## Check` passes (`pass` in `check.md` or human gate sign-off), and every failed eval MUST log `04_eval/feedback_loop.json` and be consumed as prompt modifiers on the next generation pass.
