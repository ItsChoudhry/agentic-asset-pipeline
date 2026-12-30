# Abandoned Animation Pipeline

> **Status: DEPRECATED & OUT OF SCOPE.**
> Active development in `asset_factory` has pivoted exclusively to **static 3D mesh generation, sculpting, rigging, and skinning** (plus 2D assets) driven by generation profiles and a mandatory JSON eval-to-prompt feedback loop.

## Why This Was Archived

During our 3D RLVR & PyTorch `GRPO + LoRA` research study (`2.55 CU` on Google Colab T4), the neural animation stack (`MoMask` + `GRPO + LoRA` + `Soft-IK`) cleared `46/46` deterministic checks and reduced foot-skating metrics by up to `-77%`, yet produced visually unusable animations (sword poking at the floor, arm/prop clipping, distorted faces) compared to deterministic choreography.

Rather than mixing broken motion synthesis with static asset quality, all animation stages, motion-capture / text-to-motion workers, GRPO trainers, scene choreography scripts, schemas, rubrics, benchmarks, and tests are isolated here for historical reference.

## Archived Contents

- `pipelines/3d-animate/` — Former 4-stage `3d-animate` ICM pipeline (`01_anim_brief` → `04_anim_export`).
- `_templates/scene/` — Multi-asset choreographed scene template.
- `_tools/blender/` — `anim_actions.py`, `anim_dsl.py`, `anim_solvers.py`, `merge_anim_clips.py`, `render_anim_eval.py`, `render_research_scene.py`, `retarget_motion.py`, `scene_choreo.py`.
- `_tools/colab/` — `run_motion_job.py`, `train_momask_grpo.py`, `run_rlvr_ablation_suite.py`.
- `_tools/` — `motion_client.py`, `motion_presets.py`, `ingest_anim_ref.py`, `new_animation.py`, `new_scene.py`, `train_grpo_client.py`, `run_ablation_client.py`, `plot_rlvr_results.py`.
- `_shared/` — `specs/3d-anim-rules.md`, `evals/3d-anim-rubric.md`, `schemas/motion-plan.schema.json`, `schemas/scene-manifest.schema.json`.
- `evals/benchmarks/motion_rlvr_50.json` — 50-prompt zero-overlap motion generalization benchmark.
- `tests/` — `test_anim_dsl_and_export.py`, `test_anim_ref_and_scene.py`, `test_anim_validators.py`.
