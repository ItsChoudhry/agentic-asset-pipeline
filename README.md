# Asset Factory — Static 3D Asset Generation (`mid-poly` North Star & Kitchen Send-Back Loop)

> **Scope & Direction:** Active development focuses exclusively on **static 3D mesh generation, sculpting, rigging, skinning, and sockets** across **characters**, **environments**, and **objects** (plus 2D assets), targeting chunky, readable **stylized `mid-poly` PBR** quality inspired by *Fat Goblins* (castle warfare diorama style) for **Raylib (C/C++)**. The former animation and motion-RLVR pipeline is **abandoned and out of scope** — archived in [`abandoned-animation-pipeline/`](abandoned-animation-pipeline/README.md).

---

## Active Pipeline: Profile-Driven Static 3D + Upstream Root-Cause Send-Back Loop

There is **no separate "repair stage"**. Whenever a failure is found at `04_eval` (or mid-pipeline during `03_normalize`), the **Root-Cause Stage Decision Engine** (`_tools/eval_feedback.py`) decides **which pipeline stage actually owns the root cause** — including sending late-discovered issues back to an earlier stage (`03_normalize → 02_generate → 01_brief`) — and feeds `(the existing asset + feedback_loop.json / kitchen_ticket.json)` straight back into that stage to redo its step before flowing down the normal 5-stage line again:

```text
01_brief ──► 02_generate ──► 03_normalize ──► 04_eval ──► 05_export
   ▲              ▲               ▲              │
   └──────────────┴───────────────┴──────────────┘
     Send back (asset + feedback_loop.json + kitchen_ticket.json)
     to the root-cause stage to redo, then flow forward again
```

**How the Root-Cause Decision Engine decides which stage gets the ticket (`routing_decision` in `feedback_loop.json`):**
1. **Upstream-First Precedence (`01_brief` < `02_generate` < `03_normalize`)**: When multiple stages have failures, always route to the earliest upstream stage so downstream fixes aren't wasted.
2. **Cross-Stage Root-Cause Inference**: Late symptoms found in `03_normalize` or `04_eval` are traced back upstream (e.g., limb-separation / bilateral skin bleed + silhouette/likeness drift traces to `01_brief` concept A-pose; broken raw mesh/multi-armature discovered in `03_normalize` sends a ticket straight back to `02_generate`).
3. **Repeat-Failure Upstream Escalation**: If a stage repeats the same failure across consecutive attempts (`feedback_history.jsonl`), it escalates one stage upstream (`03_normalize` repeat → `02_generate`; `02_generate` repeat on clipping/feature/silhouette/likeness → `01_brief`).
4. **Native Stage Consumption & Auto-Cleanup**: `03_normalize` (`normalize_3d.py`) and `02_generate` (`gen3d_client.py` / `eval_feedback.py apply`) natively read their `kitchen_ticket.json` when redoing work, and `eval_gate.py` clears all stale tickets automatically once `04_eval` passes.

---

## Generation Profiles (`_shared/profiles/`)

Every profile configures explicit `[budgets_3d.*]` and `[generation_profiles.{character,environment,object}]` sections for consistent fidelity across asset types while retaining distinct tiers:

| Profile | Tier | Default Lane | Char / Env / Obj Budgets | Key Fidelity & Gate Controls |
| :--- | :--- | :--- | :--- | :--- |
| [**`mid-poly.toml`**](_shared/profiles/mid-poly.toml) *(North Star)* | `mid-poly-stylized` | `local-bpy` | `8.5k` / `8k` / `4k` tris, `1024px` POT | Chunky beveled stylized PBR (*Fat Goblins* target), `0.5m` grid snap, full geometric precision + rig + visual likeness gates |
| [`high-poly.toml`](_shared/profiles/high-poly.toml) | `high-poly-hero` | `colab-gen3d` (chars/obj), `local-bpy` (env) | `35k` / `20k` / `12k` tris, `2048px` POT | Hero neural sculpt/rig/skin (`octree 384`), strict `[rlvr_gates]` |
| [`modular-prop.toml`](_shared/profiles/modular-prop.toml) | `modular-prop` | `local-bpy` | `8k` / `6k` / `3k` tris, `1024px` POT | `0.25m` grid snap, `2%` dim tolerance, zero non-manifold edges, `snap_*` sockets |
| [`default-lowpoly.toml`](_shared/profiles/default-lowpoly.toml) | `stylized-lowpoly` | `local-bpy` | `5k` / `3k` / `1.5k` tris, `512–1024px` POT | Lightweight Raylib stylized PBR + continuous geometric telemetry |
| [`raylib-retro.toml`](_shared/profiles/raylib-retro.toml) | `retro-lowpoly` | `local-bpy` | `1.8k` / `1.2k` / `600` tris, `128–256px` POT | PS1/retro crisp silhouettes & watertight checks |

---

## Static 3D Verification Evals

1. **Geometric Precision Evals (`_tools/rlvr_rewards.py` + `_tools/blender/validate_3d.py`)**:
   - `MESH_CLIPPING_INTERPENETRATION` — spatial-hashed exact Möller–Trumbore triangle-triangle intersection check penalizing hair/ear-into-helmet/face clipping, cross-part clipping, and self-intersection.
   - `MESH_GEOMETRIC_DISTORTION_MANIFOLD` — welded-topology non-manifold edge (`>2` faces), open boundary seam/hole, degenerate face, and stretched sliver aspect-ratio penalties.
   - `MESH_ORIENTATION_ALIGNMENT` — canonical Raylib `+Y` up, `+Z` forward facing, upright mass alignment, and bilateral `+X` symmetry.
   - `MESH_FEATURE_PROMINENCE` — global & character head/face dihedral relief and silhouette complexity checks penalizing melted/featureless meshes.
2. **Rigging & Skinning (`SkinTokens` — `_tools/rlvr_rewards.py`)**:
   - `RIG_BONE_CONTAINMENT` ($R_{vk}$), `RIG_VOLUMETRIC_COVERAGE` ($R_{vj}$), `RIG_BILATERAL_BLEED` ($R_{sc}$), and `RIG_STRESS_DEFORMATION` ($R_{mo}$).
3. **Multi-View Perceptual Visual Likeness (`_tools/visual_likeness.py`)**:
   - `VISUAL_LIKENESS_MATCH` — compares `01_brief/concept.png` against rendered Front (`+Z`) and 3/4 Hero tiles of `04_eval/contact_sheet.png` via foreground Silhouette IoU, multi-scale HOG contour cosine, and HSV color-palette similarity.
4. **Shared Local Geometry/Rig Helpers (`_tools/blender/repair_3d.py` & `normalize_3d.py`)**:
   - Consumed natively inside `02_generate` and `03_normalize` when redoing a ticketed asset (`remesh_watertight`, `recalculate_outward_normals`, `carve_clipping_clearance`, `reorient_plus_z`, `center_bottom_pivot`, `canonicalize_rig_axes`).

---

## `mid-poly` Benchmark Pack (`fat-goblins-midpoly` — 3 Categories End-to-End)

Validated end-to-end through the kitchen send-back loop (`01_brief` → `02_generate` → `03_normalize` → `04_eval` → `kitchen_ticket.json` → fix pass → `pass`):

| Asset | Category | Tris | Checks Passed | Geometric Precision | Visual Likeness | Rigging (`SkinTokens`) | Sheets |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`goblin-knight`** | `character` | `3,088` | **`39 / 39`** | `0.938` (`R_manifold=1.0`, `face_clip=0`) | **`0.555`** | **`0.907`** (`22` bones, `R_vk=1.0`, `R_vj=1.0`) | [contact](docs/media/mid-poly-showcase/goblin_knight_contact_sheet.jpg) · [rig](docs/media/mid-poly-showcase/goblin_knight_rig_eval.jpg) |
| **`goblin-siege-catapult`** | `object` | `3,276` | **`26 / 26`** | **`0.967`** (`R_clipping=1.0`, `0` clipping pairs) | **`0.568`** | — (`2` sockets) | [contact](docs/media/mid-poly-showcase/goblin_siege_catapult_contact_sheet.jpg) |
| **`castle-gatehouse-wall`** | `environment` | `3,256` | **`26 / 26`** | **`0.885`** (`4.0×3.5×2.0m`, `0` non-manifold) | **`0.697`** | — (`3` sockets) | [contact](docs/media/mid-poly-showcase/castle_gatehouse_wall_contact_sheet.jpg) |

![Goblin Knight Contact Sheet](docs/media/mid-poly-showcase/goblin_knight_contact_sheet.jpg)
![Goblin Siege Catapult Contact Sheet](docs/media/mid-poly-showcase/goblin_siege_catapult_contact_sheet.jpg)
![Castle Gatehouse Wall Contact Sheet](docs/media/mid-poly-showcase/castle_gatehouse_wall_contact_sheet.jpg)

---

## Quick Start & Repository Layout

Prerequisites: Python `3.12+`, [`uv`](https://docs.astral.sh/uv/), and **Blender 5.3+** on `PATH`.

```bash
git clone https://github.com/ItsChoudhry/asset_factory.git
cd asset_factory
uv sync
uv run pytest -v
```

Create a new static 3D asset using `mid-poly` (or `high-poly` / `modular-prop`):
```bash
python3 -I _tools/new_asset.py goblin-archer --kind 3d --category character --profile mid-poly --rig humanoid_core --sockets hand_r,hand_l,head_top
python3 -I _tools/new_asset.py siege-ram --kind 3d --category object --profile mid-poly --sockets mount_base,fx_impact
python3 -I _tools/new_asset.py castle-tower --kind 3d --category environment --profile mid-poly --sockets snap_east,snap_west,mount_top
```

| Path | Purpose |
|---|---|
| [AGENTS.md](AGENTS.md) | Agent entry point, static 3D routing & JSON feedback mandate |
| [studio/CONTEXT.md](studio/CONTEXT.md) | Conversational Creative Director & multi-asset pack kickoff |
| [CONTEXT.md](CONTEXT.md) | Umbrella map for active `3d-model` (static mesh/rig/skin) & `2d-asset` pipelines |
| [_shared/CONTEXT.md](_shared/CONTEXT.md) | Profiles (`mid-poly`, `high-poly`, `modular-prop`, `default-lowpoly`, `raylib-retro`), specs, rubrics & JSON schemas |
| `_templates/` | Blank `asset-3d`, `asset-2d`, and `pack` scaffolds |
| `_tools/` | Blender 5.3 tools, geometric precision oracle (`rlvr_rewards.py`), kitchen feedback loop (`eval_feedback.py`), automated repair (`blender/repair_3d.py`), visual likeness (`visual_likeness.py`), validators |
| `abandoned-animation-pipeline/` | Deprecated animation, motion-capture, GRPO motion training & scene choreography archive (**out of scope**) |
| [evals/CONTEXT.md](evals/CONTEXT.md) | Golden fixtures, judge calibration sheets, studio acceptance cases & benchmarks |
| [references/README.md](references/README.md) | Drop-in folder for reference/inspiration images *(contents gitignored)* |
| [assets/README.md](assets/README.md) | Per-asset working production folders *(contents gitignored)* |
| [packs/README.md](packs/README.md) | Multi-asset pack records *(contents gitignored)* |
| [exports/README.md](exports/README.md) | Verified Raylib-ready deliverables (`<id>.glb`/`.png`, `preview.png`, `manifest.json`) *(contents gitignored)* |
| [TODO.md](TODO.md) | Static 3D & studio backlog |
