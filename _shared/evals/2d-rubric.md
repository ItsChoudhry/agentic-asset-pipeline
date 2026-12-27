# 2D Vision Rubric (Binary Critique-First)

Evaluate `04_eval/contact_sheet.png` (checkerboard, dark `#1e1e1e`, light `#f5f5f5`, mid-gray `#808080` tiles) against `01_brief/prompt.md`, `01_brief/inspos/`, optional `01_brief/concept.png`, and `04_eval/metrics.json` inside a **fresh judge context** (zero access to Builder transcripts).

## Critique-First Rule

Write concrete observations across all background swatches **before** assigning any `pass` / `fail` verdict. Every required criterion is binary and must pass.

## Criteria

1. `SILHOUETTE_MATCH`: Clear, readable silhouette at target resolution on both dark and light backgrounds.
2. `PROPORTIONS_AND_SCALE`: Internal proportions, framing margin (or tile edge continuity), and focal hierarchy match the brief.
3. `STYLE_AND_INSPO_MATCH`: Line weight, shading/pixel grid, and color palette match the target profile and inspos.
4. `MATERIAL_READABILITY`: Surface materials, highlights, and contrast separate cleanly without muddy midtones.
5. `ZERO_VISUAL_DEFECTS`: Zero alpha halos/fringing on dark and light swatches, no stray pixels, no cropped edges, no tile seams.
6. `PACK_COHESION` *(optional, required only when asset `pack` is non-empty)*: Value range, pixel density/stroke weight, and palette harmonize with sibling pack assets.

## Output Contract (`04_eval/visual_eval.md`)

```yaml
---
verdict: pass             # pass | fail
route_on_fail: none       # none | 02_generate | 03_process
checks_passed: 5
checks_total: 5
criteria:
  SILHOUETTE_MATCH: pass
  PROPORTIONS_AND_SCALE: pass
  STYLE_AND_INSPO_MATCH: pass
  MATERIAL_READABILITY: pass
  ZERO_VISUAL_DEFECTS: pass
---
```
Follow frontmatter with concise per-criterion observations and, on failure, concrete fix instructions for the routed stage.
