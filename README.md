# Asset Factory

A standalone, profile-driven **static 3D game-asset factory** producing Raylib-ready `.glb` models (mesh, sculpt, rig, skin, and sockets), 2D `.png` assets, and `manifest.json` exports — built locally in **Blender 5.3** and driven to quality by deterministic geometric/rigging evals, a fresh-context Vision Judge, and an automatic upstream send-back loop.

---

## Showcase (`mid-poly` Stylized Pack — Built Locally in Blender 5.3)

All three assets below were generated locally (`0` cloud GPU credits), evaluated against `01_brief/concept.png` by strict deterministic RLVR checks + an isolated binary Vision Judge, and iterated through the pipeline's send-back loop until every check passed:

| Asset | Category | Tris / Budget | Likeness | Deterministic Evals | Vision Judge | Iterations |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`goblin-siege-catapult`** | `object` | `3,832 / 4,000` | `0.595` | **26 / 26** (`0` clip, `0` slivers, `1.000` reward) | **7 / 7** | 2 *(1 fail → pass)* |
| **`goblin-knight`** | `character` (`22` bones) | `8,136 / 8,500` | `0.675` | **41 / 41** (`face_clip=0`, `head_span=0.415`, `posed_clip=0.0029`) | **9 / 9** | 5 *(4 fails → pass)* |
| **`castle-gatehouse-wall`** | `environment` (`4×3.5×2m`) | `6,216 / 8,000` | `0.707` | **26 / 26** (`0` clip, `0` non-manifold) | **7 / 7** | 2 *(1 fail → pass)* |

### Siege Catapult (`object` — beveled timber, open 6-spoke wheels, satin iron, `mount_base` & `fx_launch` sockets)
![Goblin Siege Catapult Contact Sheet](docs/media/mid-poly-showcase/goblin-siege-catapult_contact.jpg)

### Goblin Knight (`character` — 22-bone `humanoid_core` rig, 1:1 face/helmet close-ups, stress-pose deformation & sockets)
![Goblin Knight Contact Sheet](docs/media/mid-poly-showcase/goblin-knight_contact.jpg)
![Goblin Knight Rig, Sockets & Stress Poses](docs/media/mid-poly-showcase/goblin-knight_rig.jpg)

### Modular Castle Gatehouse Wall (`environment` — `0.5m` grid-snapped kit with `snap_east`, `snap_west`, `mount_top` sockets)
![Castle Gatehouse Wall Contact Sheet](docs/media/mid-poly-showcase/castle-gatehouse-wall_contact.jpg)

---

## What This Pipeline Is

Asset Factory is an **Interpretable Context Methodology (ICM)** repository where each stage has its own small contract (`CONTEXT.md`), strict disk artifacts, and a hard verification gate (`check.md`):

```text
01_brief ──► 02_generate ──► 03_normalize ──► 04_eval ──► 05_export
   ▲              ▲               ▲              │
   └──────────────┴───────────────┴──────────────┘
     On fail: send (asset + feedback_loop.json + kitchen_ticket.json)
     back to the owning stage to redo, then flow forward again
```

- **No separate "repair" hack stage:** When `04_eval` (or `03_normalize`) finds a defect, it writes `04_eval/feedback_loop.json` and dispatches a `kitchen_ticket.json` directly to the stage that actually owns the root cause (`01_brief`, `02_generate`, or `03_normalize`). That stage fixes the asset and sends it back down the normal 5-stage line.
- **No rubber-stamping:** Nothing exports until **100% of deterministic checks** AND **100% of binary Vision Judge criteria** (evaluated in a fresh context with zero access to the builder's transcript) pass.
- **Profile-driven fidelity:** Every profile defines explicit `[budgets_3d.*]` and `[generation_profiles.{character,environment,object}]` rules so characters, props, and modular environments stay cohesive across a game pack.

| Profile | Tier | Default Lane | Char / Env / Obj Budgets | Best For |
| :--- | :--- | :--- | :--- | :--- |
| [**`mid-poly.toml`**](_shared/profiles/mid-poly.toml) *(North Star)* | `mid-poly-stylized` | `local-bpy` | `8.5k` / `8k` / `4k` tris, `1024px` POT | Chunky stylized PBR diorama games (*Fat Goblins* style), `0.5m` grid snap |
| [`high-poly.toml`](_shared/profiles/high-poly.toml) | `high-poly-hero` | `colab-gen3d` (char/obj), `local-bpy` (env) | `35k` / `20k` / `12k` tris, `2048px` POT | Hero neural sculpts (`Hunyuan3D-2.1`) + strict RLVR gates |
| [`modular-prop.toml`](_shared/profiles/modular-prop.toml) | `modular-prop` | `local-bpy` | `8k` / `6k` / `3k` tris, `1024px` POT | `0.25m` snapped kits, `2%` scale tolerance, `snap_*` ports |
| [`default-lowpoly.toml`](_shared/profiles/default-lowpoly.toml) | `stylized-lowpoly` | `local-bpy` | `5k` / `3k` / `1.5k` tris, `512–1024px` POT | Lightweight stylized Raylib assets |
| [`raylib-retro.toml`](_shared/profiles/raylib-retro.toml) | `retro-lowpoly` | `local-bpy` | `1.8k` / `1.2k` / `600` tris, `128–256px` POT | PS1/retro silhouettes |

---

## How to Use It

### 1. Setup
Requires **Python 3.12+**, [`uv`](https://docs.astral.sh/uv/), and **Blender 5.3+** on `PATH`.

```bash
git clone https://github.com/ItsChoudhry/asset_factory.git
cd asset_factory
uv sync
uv run pytest -v
```

### 2. Scaffold an Asset (or Start via the Creative Director)
Start conversationally with an agent at [studio/CONTEXT.md](studio/CONTEXT.md), or scaffold directly from the CLI:

```bash
# Rigged mid-poly character with equipment & mount sockets
python3 -I _tools/new_asset.py goblin-archer --kind 3d --category character --profile mid-poly --rig humanoid_core --sockets hand_r,hand_l,head_top

# Stylized siege prop / battlefield object
python3 -I _tools/new_asset.py siege-ram --kind 3d --category object --profile mid-poly --sockets mount_base,fx_impact

# Modular grid-snapped environment piece
python3 -I _tools/new_asset.py castle-tower --kind 3d --category environment --profile mid-poly --sockets snap_east,snap_west,mount_top
```

### 3. Run the 5 Stages
Each asset lives in `assets/<id>/` and advances strictly through [pipelines/3d-model/CONTEXT.md](pipelines/3d-model/CONTEXT.md):

1. **`01_brief/`** — Lock `prompt.md`, reference images (`inspos/` / `concept.png`), scale/pivot, and write `pass` to `01_brief/check.md`.
2. **`02_generate/`** — Build `raw.glb` (via local `bpy` script or optional Colab `gen3d_client.py`), consuming `02_generate/kitchen_ticket.json` on retries via `python3 -I _tools/eval_feedback.py apply`, and verify with `_tools/blender/inspect_raw.py`.
3. **`03_normalize/`** — Run `_tools/blender/normalize_3d.py` to enforce Raylib `+Y` up / `+Z` forward, bottom-center pivot, exact meter scale, outward normals, UVs, and POT embedded textures into `normalized.glb`.
4. **`04_eval/`** — Run deterministic validation (`validate_3d.py --strict-rlvr`), turntable + 1:1 close-up renders (`render_turntable.py`), rig/socket stress-pose sheet (`render_rig_eval.py`), perceptual likeness (`visual_likeness.py`), fresh-context Vision Judge (`visual_eval.md`), and `python3 -I _tools/eval_gate.py assets/<id>`.
5. **`05_export/`** — Sign off in `05_export/check.md` and publish `exports/<profile>/<id>/{<id>.glb, preview.png, manifest.json}` via `python3 -I _tools/export_asset.py assets/<id>`.

Check workspace health and asset progress anytime:
```bash
python3 -I _tools/status.py
python3 -I _tools/links.py && python3 -I _tools/check_context_budget.py
```

---

## Research & How It Works Under the Hood

The evaluation and routing engine combines verifiable geometry/rigging checks inspired by recent 3D/rigging RLVR literature with hard lessons learned from real asset failures:

### Verifiable Oracles (`_tools/rlvr_rewards.py` & `_tools/visual_likeness.py`)
1. **Static Geometric Precision Oracle** (`validate_3d.py --strict-rlvr`):
   - `MESH_CLIPPING_INTERPENETRATION` — spatial-hashed exact Möller–Trumbore triangle-triangle intersection checks with dedicated head/face-zone coverage (`0.60×` height band for chibi proportions, `0.76×` for humanoids) so hair/ear-into-helmet clipping is caught automatically.
   - `MESH_GEOMETRIC_DISTORTION_MANIFOLD` — welded-topology checks for non-manifold edges (`>2` faces), open seams/holes, degenerate faces, and stretched sliver triangles.
   - `MESH_ORIENTATION_ALIGNMENT` & `MESH_FEATURE_PROMINENCE` — canonical `+Y` up / `+Z` forward alignment, bilateral symmetry, and dihedral surface relief so melted blobs fail deterministically.
2. **Geometric Rigging & Stress-Pose Oracle** (*SkinTokens*, `arXiv:2602.04805` + live-run hardenings):
   - `RIG_BONE_CONTAINMENT` ($R_{vk}$), `RIG_VOLUMETRIC_COVERAGE` ($R_{vj}$), `RIG_BILATERAL_BLEED` ($R_{sc}$), and `RIG_STRESS_DEFORMATION` ($R_{mo}$ via vectorized LBS).
   - `RIG_HEAD_BONE_SPAN` — catches glTF 2.0 leaf-bone collapse where a short `neck` shrinks the re-imported `head` bone to a chin stub.
   - `RIG_STRESS_CLIPPING` — runs cross-part triangle clipping on **posed** meshes across `arm_raise`, `stride_bend`, `deep_squat`, and `torso_twist`, catching thigh-through-skirt and inner-tunic-through-breastplate poke-through that bind-pose checks miss.
3. **Coarse-vs-Fine Separation & Perceptual Likeness** (*AR3D-R1 / Hi-GRPO* & *TRELLIS.2*):
   - Separates coarse silhouette/topology defects (`02_generate`) from fine PBR/UV/normalization issues (`03_normalize`).
   - Checks `TEX_ALBEDO_DELIGHT`, `MAT_ROUGHNESS_SPREAD`, and `VISUAL_LIKENESS_MATCH` (foreground Silhouette IoU + multi-scale HOG contour cosine + HSV color-palette similarity between `concept.png` and Front / 3/4 Hero turntable views).
4. **Fresh-Context Binary Vision Judge (`_shared/evals/3d-rubric.md`)**:
   - Evaluates `contact_sheet.png` (including mandatory **Row 4 `1:1 Face/Hair` close-ups** for characters) and `rig_eval_sheet.png` in an isolated context with critique-first binary pass/fail criteria (no 1–5 score averaging).

### Upstream Root-Cause Decision Engine (`_tools/eval_feedback.py`)
Every failed check emits `04_eval/feedback_loop.json` (schema v1.2.0) and routes a `kitchen_ticket.json` using three deterministic rules:
1. **Upstream-First Precedence (`01_brief` < `02_generate` < `03_normalize`)** — fixes the earliest broken stage first.
2. **Cross-Stage Root-Cause Inference** — late defects found in `03_normalize` or `04_eval` (such as broken raw topology or multi-armature skins) route directly back upstream.
3. **Repeat-Failure Escalation** — consecutive failures tracked in `04_eval/feedback_history.jsonl` automatically escalate one stage upstream (`03_normalize` repeat → `02_generate`; `02_generate` repeat on silhouette/clipping/likeness → `01_brief`), and all tickets auto-clear on `pass`.

> **Note on Animation Scope:** Earlier experiments with neural animation/motion capture (`MoMask`, PyTorch `GRPO+LoRA`, `Soft-IK`, and scene choreography) were formally deprecated after revealing visual clipping and sword/pose regression despite passing numeric checks. Those scripts, configs, and write-ups are archived in [`abandoned-animation-pipeline/`](abandoned-animation-pipeline/README.md) and are out of scope for active development.

---

## Repository Layout

| Path | Purpose |
|---|---|
| [AGENTS.md](AGENTS.md) | Agent entry point, stage routing & JSON feedback mandate |
| [studio/CONTEXT.md](studio/CONTEXT.md) | Conversational Creative Director & multi-asset pack kickoff |
| [CONTEXT.md](CONTEXT.md) | Umbrella map for active `3d-model` and `2d-asset` pipelines |
| [_shared/CONTEXT.md](_shared/CONTEXT.md) | Generation profiles, Raylib specs, Vision Judge rubrics & JSON schemas |
| `_templates/` | Blank `asset-3d`, `asset-2d`, and `pack` scaffolds |
| `_tools/` | Blender 5.3 pipeline tools, RLVR oracle (`rlvr_rewards.py`), feedback router (`eval_feedback.py`), likeness evaluator (`visual_likeness.py`), validators |
| [evals/CONTEXT.md](evals/CONTEXT.md) | Golden fixtures, judge calibration sheets, studio cases & benchmarks |
| `tests/` | Automated pytest suite for validators, schemas, routing, and RLVR oracles |
| `abandoned-animation-pipeline/` | Archived animation/motion/GRPO pipeline *(out of scope)* |
| `references/`, `assets/`, `packs/`, `exports/` | Working directories & verified deliverables *(gitignored)* |
