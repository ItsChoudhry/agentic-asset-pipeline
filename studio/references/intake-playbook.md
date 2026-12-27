# Studio Intake Playbook

Turn loose creative requests into crisp, bounded production briefs without over-questioning.

## Smart Defaults vs. Clarifying Questions

| Input Style | Action |
|---|---|
| Crisp 1-liner (e.g., "low-poly samurai katana prop, 1.1m") | Infer `kind=3d`, `category=prop`, `profile=default-lowpoly`, `target_dimensions_m=[0.1, 0.1, 1.1]`, `pivot=bottom-center`; summarize defaults and confirm before generating. |
| Multi-asset pack request (e.g., "gladiator arena pack") | Propose pack `id`, shared `profile`, shared `style_anchor`, and member asset list (`3d` props/env + `2d` sprites/ui) before stamping. |
| Ambiguous request (missing dimensions, 2d vs 3d, or style) | Ask at most 3 focused questions: kind/category, style/profile (`default-lowpoly` vs `raylib-retro`), and physical scale (`m`) or pixel size (`px`). |

## Required Brief Fields

1. **Asset Identity**: `kebab-case` `id` (`^[a-z0-9][a-z0-9-]*$`), `kind` (`3d|2d`), `category` (`prop|character|environment` or `sprite|tile|ui`), `profile`.
2. **Dimensions & Anchor**:
   - 3D: `pivot` (`bottom-center` default) and `target_dimensions_m` (`[x, y, z]`) or `target_height_m`.
   - 2D: `target_size_px` (`[w, h]`), pixel-art vs painted, transparency requirement (`sprite`/`ui` = alpha, `tile` = opaque/POT).
3. **Visual & Material Spec** (`01_brief/prompt.md`): silhouette cues, part breakdown, material/roughness/metallic palette, and any `01_brief/inspos/` filenames.

## Guardrails

- **Local-only v1**: Use local generation lanes only (`local-bpy` procedural `bpy` or local 2D generator / provided `raw.png`). Never configure or invoke remote/cloud offload.
- **Workspace boundary**: Never read-for-edit, write, or reference files outside this repository.
- **Pack cohesion**: When `--pack <pack-id>` is used, populate `packs/<pack-id>/CONTEXT.md` with a shared `style_anchor` so every member asset references the same palette and detail density.
