---
id: {id}
kind: 3d
category: prop
profile: default-lowpoly
target_game: ""
pack: ""
status: briefed
pivot: bottom-center
target_dimensions_m: [1.0, 1.0, 1.0]
rig_archetype: none
rest_pose: a_pose
secondary_chains: []
sockets: []
---

# {id}

3D asset production record. Run stages sequentially via [3d-model pipeline](../../pipelines/3d-model/CONTEXT.md).

## Stages

- `01_brief/` — `prompt.md`, `inspos/`, optional `concept.png`, `check.md`
- `02_generate/` — `raw.glb`, `check.md`
- `03_normalize/` — `normalized.glb`, `check.md`
- `04_eval/` — `metrics.json`, `preview.png`, `contact_sheet.png`, `visual_eval.md`, `history.jsonl`, `check.md`
- `05_export/` — `check.md` → `exports/<profile>/{id}/`
