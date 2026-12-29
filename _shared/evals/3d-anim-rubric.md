# 3D Animation & Scene Vision Rubric (Binary Critique-First)

Evaluate `anim_<clip>_sheet.png` and `anim_<clip>.gif` (or `03_eval/scene_sheet.png` and `scene_preview.gif` for multi-asset scenes, plus optional `anim_<clip>.mp4`) against the clip/scene brief, optional `ref/ref_strip.png`, and `metrics.json` inside a **fresh judge context** (zero access to Builder transcripts). Complements [3d-rubric.md](3d-rubric.md) and [3d-anim-rules.md](../specs/3d-anim-rules.md).

## Critique-First Rule

Write concrete visual observations referencing specific views and rows—**Row 1** (8-frame 3/4 Hero & 2D motion-arc trails), **Row 2** (8-frame locked orthographic Side profile & red `y = 0` ground datum line), **Row 3** (`ref_strip.png` vs. generated beat comparison, when present), **Footer** (event timeline & Start-Blue vs. End-Orange Loop Ghost Overlay), and animated GIF/MP4 playback—**before** assigning any `pass` / `fail` verdict. Never average scores or use 1–5 scales; every required criterion is binary and must pass.

## Criteria

1. `ANIM_INTENT_AND_REF_MATCH` *(HY-Motion `SSAE` beat-by-beat check)*: Verify every numbered action beat in `brief.md` (and Row 3 `ref_strip.png`, when provided) appears in order with matching pose silhouettes, weapon arcs, and energy across Row 1 and Row 2.
2. `ANIM_SILHOUETTE_AND_ARCS`: Key poses read clearly at every sampled beat, and 2D color-coded motion-arc trails (hips/root, hands, feet, or active chain tips) trace smooth, physically coherent curves without erratic jerk pops or robotic linear snapping.
3. `ANIM_WEIGHT_AND_CONTACT` *(HY-Motion / GVHMR physics check)*: Clear anticipation, hip/spine weight transfer, and follow-through; in Row 2, grounded feet/bases respect the red `y = 0` ground datum line with zero floating, zero floor penetration ($v_{\text{gpen}}$), and zero foot skating ($v_{\text{slip}}$) during planted stances.
4. `ANIM_DEFORMATION_AND_SOCKETS`: Skinning preserves volume without pinching, candy-wrapper twisting, cloth/limb clipping, or coplanar **z-fighting** flicker throughout the motion; mated props (`--attach`), two-handed off-hand weapon grips (`socket_grip_2`), and RGB socket gizmos stay solidly anchored to their parent joints without drift or misalignment.
5. `ANIM_LOOP_AND_TIMING`: Pacing, spacing, and beat timing feel natural in animated playback with **zero GIF shimmer/flicker** (uniform frame cadence, no palette/cavity oscillation), **smooth clip transitions**, and **zero 1-frame pose pops**; for `loop: true` clips/scenes, the Footer Start (Blue) vs. End (Orange) Loop Ghost Overlay aligns cleanly without seam jumps; Footer event markers align with visual beats (footfalls, impacts, hinges).
6. `SCENE_CHOREOGRAPHY_COHESION` *(optional for single clips; required for multi-asset scenes)*: Cast proportions, ground placement, mated props, camera framing, and cross-actor timing harmonize across the scene without actor interpenetration, floating props, or clipped subjects.

## Output Contract (`visual_eval.md`)

```yaml
---
verdict: pass             # pass | fail (fail if ANY required criterion fails)
route_on_fail: none       # none | 01_anim_brief | 02_author | 02_choreo | 02_generate
checks_passed: 5          # 5 for single clip; 6 when SCENE_CHOREOGRAPHY_COHESION applies
checks_total: 5
criteria:
  ANIM_INTENT_AND_REF_MATCH: pass
  ANIM_SILHOUETTE_AND_ARCS: pass
  ANIM_WEIGHT_AND_CONTACT: pass
  ANIM_DEFORMATION_AND_SOCKETS: pass
  ANIM_LOOP_AND_TIMING: pass
---
```
Include `SCENE_CHOREOGRAPHY_COHESION` in `criteria` (and set `checks_passed`/`checks_total` to `6` for multi-asset scenes). Follow frontmatter with concise per-criterion observations and, on failure, concrete fix instructions for the routed stage (`01_anim_brief`, `02_author`, `02_choreo`, or `02_generate`).
