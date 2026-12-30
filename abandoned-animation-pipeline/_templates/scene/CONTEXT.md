---
scene_id: {scene-id}
profile: default-lowpoly
duration_sec: 5.0
fps: 30
loop: false
assets: []
status: briefed
---

# {scene-id}

Multi-asset choreographed scene record. Run stages sequentially via [3d-animate pipeline](../../pipelines/3d-animate/CONTEXT.md).

## Stages

- `01_brief/` — `prompt.md`, `check.md`
- `02_choreo/` — `scene_plan.json`, `scene.blend`, `scene_manifest.json`
- `03_eval/` — `scene_eval_sheet.png`, `scene_preview.gif`, `scene_preview.mp4`, `visual_eval.md`, `history.jsonl`, `check.md`
- `04_export/` — `check.md` → `exports/<profile>/scenes/{scene-id}/`
