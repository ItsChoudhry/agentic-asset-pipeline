# 3D Vision Rubric (Binary Critique-First)

Evaluate `04_eval/contact_sheet.png` against `01_brief/prompt.md`, `01_brief/inspos/`, optional `01_brief/concept.png`, and `04_eval/metrics.json` inside a **fresh judge context** (zero access to Builder transcripts).

## Critique-First Rule

Write concrete visual observations (referencing specific views: front, back, left, right, top, 3/4 hero, clay/matcap normal, wireframe) **before** assigning any `pass` / `fail` verdict. Never average scores or use 1–5 scales; every required criterion is binary and must pass.

## Criteria

1. `SILHOUETTE_MATCH`: Recognizable primary and secondary forms matching the brief/concept from front, side, top, and 3/4 views.
2. `PROPORTIONS_AND_SCALE`: Limb/part ratios match references and read coherently against the 1-meter floor grid.
3. `STYLE_AND_INSPO_MATCH`: Shape language, bevels, and detail density match the target profile and inspos (or pack `style_anchor`).
4. `MATERIAL_READABILITY`: Roughness, metallic contrast, albedo value range, and UVs read clearly without smeared/stretched textures.
5. `ZERO_VISUAL_DEFECTS`: Clay/matcap and wireframe views show clean shading, no inverted faces, z-fighting, floating disconnected parts, or missing backfaces.
6. `PACK_COHESION` *(optional, required only when asset `pack` is non-empty)*: Scale, palette, and detail density harmonize with sibling pack assets.

## Output Contract (`04_eval/visual_eval.md`)

```yaml
---
verdict: pass             # pass | fail (fail if ANY criterion fails)
route_on_fail: none       # none | 02_generate | 03_normalize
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
