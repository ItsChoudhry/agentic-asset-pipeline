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
4. **Rigging & Sockets** (`3d` only, in `CONTEXT.md` + `01_brief/prompt.md`): `rig_archetype`, `rest_pose`, `secondary_chains`, and `sockets`.

## Rig & Socket Inference (3D)

Infer rig & socket defaults from the prompt and `01_brief/inspos/` without over-asking; confirm in the brief summary:

| Prompt / Inspo Cues | `rig_archetype` | `rest_pose` / `secondary_chains` | Inferred `sockets` |
|---|---|---|---|
| Biped hero, knight, NPC, enemy | `humanoid_core` (or `humanoid_fingers` if close-up hands) | `a_pose` (or `t_pose`); add `cape`/`tail`/`hair` if shown | `hand_r`, `hand_l`, `head_top`, `back_weapon` |
| Quadruped, bird/dragon, mech, slime | `quadruped`, `winged_biped`, `mech`, `squash_stretch` | `rest` (`wings`/`tail` chains if present) | `mount_saddle` / `fx_*` / `aim_*` as needed |
| Handheld weapon, tool, shield | `none` | `rest` | `grip_primary` (+ `fx_blade_tip`, `holster_anchor`) |
| Chest, door, lever, wagon | `articulated_rigid` / `vehicle` | `rest` | `interact_front`, `fx_loot` / `seat_driver` |
| Windmill, waterwheel, drawbridge | `kinetic_structure` | `rest` | `interact_door`, `snap_*` / `fx_*` |
| Grass, shrubs, standard trees | `foliage_vertex_wind` *(default `COLOR_0` wind)* | `rest`, `[]` | `mount_base` |
| Hero / choppable / interactive tree | `foliage_bones` | `rest`, `[]` | `mount_base`, `interact_trunk` |
| Modular wall, floor tile, fence | `none` | `rest` | `snap_east`, `snap_west` (`snap_north`/`south`, `mount_*`) |

**Cross-asset pack mating**: Align socket names and types across pack members—e.g. character `hand_r` (`equip`, `aligned`) ↔ weapon `grip_primary` (`grip`, `aligned`), and modular kit `snap_east` ↔ `snap_west` (`snap`, `opposing` with `+Z` outward normal and matching grid width). Pass `--rig`, `--rest-pose`, `--chains`, and `--sockets` to `new_asset.py` to pre-populate `CONTEXT.md`.

## Optional Animation Clips & Multi-Asset Scenes

- **Animation clips (`3d` rigged assets)**: When the user requests animations (e.g., `idle`, `walk`, `attack_heavy`, `open`, `spin_loop`), stamp each clip after `03_normalize` via `python3 -I _tools/new_animation.py <id> --clip <name> [--ref <path>] [--loop] [--fps 30] [--duration 1.0] [--preset <preset>]`. Keep clip names ASCII `snake_case` (`1..31` bytes).
- **Multi-asset scenes**: When the user asks to stage/choreograph multiple exported assets together (e.g., knight holding sword next to opening chest and spinning windmill), stamp a scene via `python3 -I _tools/new_scene.py <scene-id> --profile <profile> --assets a,b,c --duration 5.0 --fps 30 [--loop]` and lock the cast/camera/timeline in `scenes/<scene-id>/01_brief/prompt.md`.

## Guardrails

- **Local-only v1**: Use local generation lanes only (`local-bpy` procedural `bpy` or local 2D generator / provided `raw.png`). Never configure or invoke remote/cloud offload.
- **Workspace boundary**: Never read-for-edit, write, or reference files outside this repository.
- **Pack cohesion**: When `--pack <pack-id>` is used, populate `packs/<pack-id>/CONTEXT.md` with a shared `style_anchor` so every member asset references the same palette and detail density.
