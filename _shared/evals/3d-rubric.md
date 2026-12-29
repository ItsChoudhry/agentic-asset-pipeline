# 3D Vision Rubric (Binary Critique-First)

Evaluate `04_eval/contact_sheet.png` (and `04_eval/rig_eval_sheet.png` when rigged, `foliage_vertex_wind`, or socketed) against `01_brief/prompt.md`, `01_brief/inspos/`, optional `01_brief/concept.png`, and `04_eval/metrics.json` inside a **fresh judge context** (zero access to Builder transcripts).

## Critique-First Rule

Write concrete visual observations (referencing specific views: front, back, left, right, top, 3/4 hero, clay/matcap normal, wireframe, **Row 4 1:1 Face/Hair close-ups** when present, and rig/socket/stress-pose tiles when applicable) **before** assigning any `pass` / `fail` verdict. Never average scores or use 1–5 scales; every required criterion is binary and must pass. Following `AR3D-R1` (`Hi-GRPO`), evaluate coarse global silhouette/topology (`02_generate`) separately from fine textures/UVs/shading (`03_normalize`) so `route_on_fail` targets the true defect origin.

## Criteria

1. `SILHOUETTE_MATCH`: Recognizable primary and secondary forms matching the brief/concept/inspos from front, side, back, top, and 3/4 views. **For `high-poly` organic characters**: FAIL immediately if limbs, torso, head, or hands read as primitive blobs, if inner thighs fuse into a crotch web, if capes fuse into arms/torso, or if hair reads as a smooth helmet instead of separated sculpted strands/silhouette.
2. `PROPORTIONS_AND_SCALE`: Limb/part ratios (head-to-body ratio, shoulder-to-waist V-taper, leg length, outfit drape/hem heights) match references closely and read coherently against the 1-meter floor grid.
3. `STYLE_AND_INSPO_MATCH`: Shape language, **1:1 zoomed facial likeness** (eyes, brows, nose, jawline, expression), hair silhouette, costume construction, bevels, and detail density genuinely match the target profile and supplied `01_brief/inspos/` images side-by-side (never grade on a curve from a distant full-body shot).
4. `MATERIAL_READABILITY`: Roughness, metallic contrast, delighted albedo value range (no harsh baked directional shadows), crisp facial/emblem linework (zero blurry 38px-starved face textures), and UVs read clearly without smeared seams or uniform plastic sheen across skin/hair/cloth/metal.
5. `ZERO_VISUAL_DEFECTS`: Clay/matcap, wireframe, and 1:1 close-up face/hair/hand inspection views show clean shading (smooth anime face shading without harsh nose/cheek blotches), smooth organic transitions, no inverted faces, z-fighting, poking under-meshes, floating disconnected parts, or missing backfaces.
6. `PACK_COHESION` *(required only when asset `pack` is non-empty)*: Scale, palette, and detail density harmonize with sibling pack assets.
7. `RIG_ALIGNMENT` *(required when bone-bearing rig: `len(skins) > 0` or `rig_archetype` not in `none` / `foliage_vertex_wind`)*: X-ray skeleton joints in `rig_eval_sheet.png` stay contained inside limb/hinge centers (`SkinTokens` $R_{vk}$/$R_{vj}$) without offsets, protruding/floating bones, missing hand/limb coverage, or asymmetry errors.
8. `DEFORMATION_CLEANLINESS` *(required when bone-bearing rig OR `foliage_vertex_wind`)*: Stress poses show smooth joint bending (`SkinTokens` $R_{sc}$/$R_{mo}$) and zero volume collapse, armpit/crotch webbing spikes, candy-wrapper twisting, or bilateral leg/cloth bleed; for `foliage_vertex_wind`, `COLOR_0` R/G/B/A wind-weight heatmaps show anchored bases (`0`) and smooth gradients toward tips (`1`).
9. `SOCKET_PLACEMENT_AND_ORIENTATION` *(required when asset has `>= 1` socket)*: RGB gizmos (`+X` Red, `+Y` Green, `+Z` Blue) and semantic proxies sit cleanly on contact surfaces with `+Y` up / `+Z` forward (`+Z` outward normal for `snap_*`).

## Output Contract (`04_eval/visual_eval.md`)

```yaml
---
verdict: pass             # pass | fail (fail if ANY required criterion fails)
route_on_fail: none       # none | 02_generate | 03_normalize
checks_passed: 5          # include only applicable criteria (5..9)
checks_total: 5
criteria:
  SILHOUETTE_MATCH: pass
  PROPORTIONS_AND_SCALE: pass
  STYLE_AND_INSPO_MATCH: pass
  MATERIAL_READABILITY: pass
  ZERO_VISUAL_DEFECTS: pass
---
```
Include `PACK_COHESION`, `RIG_ALIGNMENT`, `DEFORMATION_CLEANLINESS`, and `SOCKET_PLACEMENT_AND_ORIENTATION` in `criteria` (and update `checks_passed`/`checks_total`) whenever their condition applies. Follow frontmatter with concise per-criterion observations and, on failure, concrete fix instructions for the routed stage.
