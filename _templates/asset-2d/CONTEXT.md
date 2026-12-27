---
id: {id}
kind: 2d
category: sprite
profile: default-lowpoly
target_game: ""
pack: ""
status: briefed
target_size_px: [128, 128]
---

# {id}

2D asset production record. Run stages sequentially via [2d-asset pipeline](../../pipelines/2d-asset/CONTEXT.md).

## Stages

- `01_brief/` — `prompt.md`, `inspos/`, optional `concept.png`, `check.md`
- `02_generate/` — `raw.png`, `check.md`
- `03_process/` — `processed.png`, `check.md`
- `04_eval/` — `metrics.json`, `preview.png`, `contact_sheet.png`, `visual_eval.md`, `history.jsonl`, `check.md`
- `05_export/` — `check.md` → `exports/<profile>/{id}/`
