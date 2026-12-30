![agentic-asset-pipeline — robots assembling and verifying 3D game assets into a GAME build](docs/media/banner.jpg)

# agentic-asset-pipeline `v0.1.0` *(Alpha)*

> [!WARNING]
> **Alpha Software (`v0.1.0`):** Expect rough edges, ongoing repo cleanup, and breaking CLI/schema changes before `v1.0.0`. The local Blender 5.3 **`mid-poly`** and **`low-poly`** static 3D pipelines + eval loop are working well, while the Colab **`high-poly`** neural lane is still experimental and the old animation pipeline is deprecated/archived.

**An autonomous, eval-gated local 3D & 2D game-asset pipeline** that turns prompts and reference images into verified, rigged, engine-ready `.glb` characters, props, and modular environments (plus 2D `.png` assets and `manifest.json`) in **Blender 5.3** — automatically catching and fixing geometry, rigging, and visual defects before export.

### Why use agentic-asset-pipeline?
Use this pipeline when you want **cohesive, game-ready stylized assets** (for Raylib, Godot, Bevy, or custom C/C++ engines) instead of raw, unrigged AI meshes that clip, float, or break in-engine:
- **Verified before export:** Every asset must pass deterministic geometry, manifold, PBR, rig, stress-pose clipping, and perceptual likeness checks **plus** an isolated binary Vision Judge.
- **Self-correcting send-back loop:** Failed checks write structured JSON feedback (`feedback_loop.json` + `kitchen_ticket.json`) straight back to the stage that owns the root cause (`01_brief`, `02_generate`, or `03_normalize`) so it fixes the asset and re-runs cleanly.
- **Runs locally in Blender 5.3:** Built for stylized `mid-poly` and `low-poly` PBR locally, with an experimental Colab lane (`Hunyuan3D-2.1`) for `high-poly` sculpts.

---

## Showcase (`mid-poly` Stylized Pack — Built Locally in Blender 5.3)

All three assets below were generated locally from `01_brief/concept.png` sheets and iterated automatically through the send-back loop until 100% of deterministic RLVR checks and fresh Vision Judge criteria passed.

> *Art-style inspiration note:* The `mid-poly` profile was tuned using public YouTube gameplay footage of *Fat Goblins* purely as visual reference for its crisp, readable, not-too-high-poly medieval diorama aesthetic. All geometry and textures in this repository were created from scratch in Blender — no game assets were taken or reused, and this project is unaffiliated.

| Asset | Category | Tris / Budget | Likeness | Deterministic Evals | Vision Judge | Iterations |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`goblin-siege-catapult`** | `object` | `3,832 / 4,000` | `0.595` | **26 / 26** (`0` clip, `0` slivers, `1.000` reward) | **7 / 7** | 2 *(1 fail → pass)* |
| **`goblin-knight`** | `character` (`22` bones) | `8,136 / 8,500` | `0.675` | **41 / 41** (`face_clip=0`, `head_span=0.415`, `posed_clip=0.0029`) | **9 / 9** | 5 *(4 fails → pass)* |
| **`castle-gatehouse-wall`** | `environment` (`4×3.5×2m`) | `6,216 / 8,000` | `0.707` | **26 / 26** (`0` clip, `0` non-manifold) | **7 / 7** | 2 *(1 fail → pass)* |

### Siege Catapult (`object` — beveled timber, open 6-spoke wheels, satin iron, `mount_base` & `fx_launch` sockets)
![Goblin Siege Catapult Contact Sheet](docs/media/mid-poly-showcase/goblin-siege-catapult_contact.jpg)

### Goblin Knight (`character` — 22-bone `humanoid_core` rig, zoomed head/face inspection row, stress-pose deformation & sockets)
![Goblin Knight Contact Sheet](docs/media/mid-poly-showcase/goblin-knight_contact.jpg)
![Goblin Knight Rig, Sockets & Stress Poses](docs/media/mid-poly-showcase/goblin-knight_rig.jpg)

### Modular Castle Gatehouse Wall (`environment` — `0.5m` grid-snapped kit with `snap_east`, `snap_west`, `mount_top` sockets)
![Castle Gatehouse Wall Contact Sheet](docs/media/mid-poly-showcase/castle-gatehouse-wall_contact.jpg)

---

## Quick Start

### 1. Install
Requires **Python 3.12+**, [`uv`](https://docs.astral.sh/uv/), and **Blender 5.3+** on `PATH`.

```bash
git clone https://github.com/ItsChoudhry/agentic-asset-pipeline.git
cd agentic-asset-pipeline
uv sync
uv run pytest -v
```

### 2. Use With an AI Coding Agent (Recommended)
Open this repo in your coding agent (Antigravity, Claude Code, Codex, Cursor, etc.). The root [AGENTS.md](AGENTS.md) and [studio/CONTEXT.md](studio/CONTEXT.md) automatically route the agent through the full pipeline:

1. Drop any reference screenshots or art into `references/` (gitignored).
2. Prompt your agent: *"Use `studio/CONTEXT.md` to create a `mid-poly` medieval siege ram and a rigged goblin archer matching `references/`."*
3. Approve the brief (`01_brief/check.md` = `pass`). The agent then runs `02_generate → 03_normalize → 04_eval` (looping via `kitchen_ticket.json` on any failed eval) and exports validated `.glb` + `manifest.json` packages into `exports/<profile>/<id>/`.

### 3. Or Scaffold & Run Manually via CLI
Create an asset record with any profile (`mid-poly`, `modular-prop`, `high-poly`, `default-lowpoly`, `raylib-retro`):

```bash
# Rigged character with equipment & mount sockets
python3 -I _tools/new_asset.py goblin-archer --kind 3d --category character --profile mid-poly --rig humanoid_core --sockets hand_r,hand_l,head_top

# Stylized prop / battlefield object
python3 -I _tools/new_asset.py siege-ram --kind 3d --category object --profile mid-poly --sockets mount_base,fx_impact

# Modular grid-snapped environment piece
python3 -I _tools/new_asset.py castle-tower --kind 3d --category environment --profile mid-poly --sockets snap_east,snap_west,mount_top
```

Run through the 5 stages in `assets/<id>/` (full commands in [pipelines/3d-model/CONTEXT.md](pipelines/3d-model/CONTEXT.md)):
1. **`01_brief/`** — Fill `prompt.md`, add `concept.png` / `inspos/`, set `01_brief/check.md` to `pass`.
2. **`02_generate/`** — Build `raw.glb` (`local-bpy` or optional Colab `gen3d_client.py`), consume `kitchen_ticket.json` on retries via `python3 -I _tools/eval_feedback.py apply`, and run `_tools/blender/inspect_raw.py`.
3. **`03_normalize/`** — Run `_tools/blender/normalize_3d.py` to enforce Raylib `+Y` up / `+Z` forward, bottom-center pivot, exact meter scale, outward normals, UVs, and POT embedded textures.
4. **`04_eval/`** — Run `validate_3d.py --strict-rlvr`, `render_turntable.py`, `render_rig_eval.py`, `visual_likeness.py`, fresh Vision Judge (`visual_eval.md`), and `python3 -I _tools/eval_gate.py assets/<id>`.
5. **`05_export/`** — Sign off in `05_export/check.md` and run `python3 -I _tools/export_asset.py assets/<id>` → `exports/<profile>/<id>/{<id>.glb, preview.png, manifest.json}`.

Check progress and repo health anytime:
```bash
python3 -I _tools/status.py
python3 -I _tools/links.py && python3 -I _tools/check_context_budget.py
```

---

## How the Pipeline Works

This pipeline is organized with **Interpretable Context Methodology (ICM)**: every stage has a tight `CONTEXT.md` contract, explicit disk artifacts, and a hard verification gate (`check.md`).

```text
01_brief ──► 02_generate ──► 03_normalize ──► 04_eval ──► 05_export
   ▲              ▲               ▲              │
   └──────────────┴───────────────┴──────────────┘
     On fail: send (asset + feedback_loop.json + kitchen_ticket.json)
     back to the owning stage to redo, then flow forward again
```

- **No separate "repair" hack stage:** Failures route directly back to whichever stage owns the root cause (`01_brief`, `02_generate`, or `03_normalize`), which redoes its own step and flows back down the normal 5-stage line.
- **Profile-driven budgets & lanes:** Every profile defines `[budgets_3d.*]` and `[generation_profiles.{character,environment,object}]` rules so characters, props, and environments stay cohesive across a pack:

| Profile | Tier | Default Lane | Char / Env / Obj Budgets | Best For |
| :--- | :--- | :--- | :--- | :--- |
| [**`mid-poly.toml`**](_shared/profiles/mid-poly.toml) *(default)* | `mid-poly-stylized` | `local-bpy` | `8.5k` / `8k` / `4k` tris, `1024px` POT | Chunky stylized medieval/diorama PBR games, `0.5m` grid snap |
| [`high-poly.toml`](_shared/profiles/high-poly.toml) *(experimental)* | `high-poly-hero` | `colab-gen3d` (char/obj), `local-bpy` (env) | `35k` / `20k` / `12k` tris, `2048px` POT | Experimental Colab `Hunyuan3D-2.1` neural sculpt lane (capacity & seam sensitive) |
| [`modular-prop.toml`](_shared/profiles/modular-prop.toml) | `modular-prop` | `local-bpy` | `8k` / `6k` / `3k` tris, `1024px` POT | `0.25m` snapped kits, `2%` scale tolerance, `snap_*` ports |
| [`default-lowpoly.toml`](_shared/profiles/default-lowpoly.toml) | `stylized-lowpoly` | `local-bpy` | `5k` / `3k` / `1.5k` tris, `512–1024px` POT | Lightweight stylized Raylib assets |
| [`raylib-retro.toml`](_shared/profiles/raylib-retro.toml) | `retro-lowpoly` | `local-bpy` | `1.8k` / `1.2k` / `600` tris, `128–256px` POT | PS1/retro silhouettes |

---

## Research & How It Works Under the Hood

The verification stack combines verifiable geometry/rigging checks inspired by recent 3D/rigging RLVR papers with hard lessons learned from real asset failures:

### Verifiable Oracles (`_tools/rlvr_rewards.py` & `_tools/visual_likeness.py`)
1. **Static Geometric Precision Oracle** (`validate_3d.py --strict-rlvr`):
   - `MESH_CLIPPING_INTERPENETRATION` — spatial-hashed exact Möller–Trumbore triangle-triangle intersection checks with dedicated head/face-zone coverage (`0.60×` height band for chibi proportions, `0.76×` for humanoids) so hair/ear-into-helmet clipping fails automatically.
   - `MESH_GEOMETRIC_DISTORTION_MANIFOLD` — welded-topology checks for non-manifold edges (`>2` faces), open seams/holes, degenerate faces, and stretched sliver triangles.
   - `MESH_ORIENTATION_ALIGNMENT` & `MESH_FEATURE_PROMINENCE` — canonical `+Y` up / `+Z` forward alignment, bilateral symmetry, and dihedral relief checks so melted blobs fail deterministically.
2. **Geometric Rigging & Stress-Pose Oracle** (*SkinTokens*, `arXiv:2602.04805` + live-run hardenings):
   - `RIG_BONE_CONTAINMENT` ($R_{vk}$), `RIG_VOLUMETRIC_COVERAGE` ($R_{vj}$), `RIG_BILATERAL_BLEED` ($R_{sc}$), and `RIG_STRESS_DEFORMATION` ($R_{mo}$ via vectorized LBS).
   - `RIG_HEAD_BONE_SPAN` — catches glTF 2.0 leaf-bone collapse where a short `neck` shrinks the re-imported `head` bone to a chin stub.
   - `RIG_STRESS_CLIPPING` — runs cross-part triangle clipping on **posed** meshes across `arm_raise`, `stride_bend`, `deep_squat`, and `torso_twist`, catching thigh-through-skirt and inner-tunic-through-breastplate poke-through that rest-pose checks miss.
3. **Coarse-vs-Fine Routing & Perceptual Likeness** (*AR3D-R1 / Hi-GRPO* & *TRELLIS.2*):
   - Separates coarse silhouette/topology defects (`02_generate`) from fine PBR/UV/normalization issues (`03_normalize`).
   - Enforces `TEX_ALBEDO_DELIGHT`, `MAT_ROUGHNESS_SPREAD`, and `VISUAL_LIKENESS_MATCH` (foreground Silhouette IoU + multi-scale HOG contour cosine + HSV color-palette similarity between `concept.png` and Front / 3/4 Hero turntable tiles).
4. **Fresh-Context Binary Vision Judge (`_shared/evals/3d-rubric.md`)**:
   - Inspects `contact_sheet.png` (including a dedicated zoomed head/face close-up row for characters so fine defects don't hide in full-body views) and `rig_eval_sheet.png` in an isolated context with critique-first binary pass/fail criteria (never 1–5 score averaging).

### Upstream Root-Cause Decision Engine (`_tools/eval_feedback.py`)
Every failure emits `04_eval/feedback_loop.json` (schema v1.2.0) and dispatches `kitchen_ticket.json` using three deterministic rules:
1. **Upstream-First Precedence (`01_brief` < `02_generate` < `03_normalize`)** — fixes the earliest broken stage first.
2. **Cross-Stage Root-Cause Inference** — late defects discovered in `03_normalize` or `04_eval` (such as broken raw topology or multi-armature skins) route straight back upstream.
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

---

## TODO & Cleanup Roadmap

### Repo Cleanup & Hygiene
- [ ] Scrub remaining legacy `asset_factory` / `Asset Factory` names across internal `CONTEXT.md` files, tool docstrings, and stale `PLAN.md`.
- [ ] Strip leftover animation/scene code paths from active tools (`validate_3d.py`, `rlvr_rewards.py`, `eval_gate.py`) and remove the legacy `scenes/` folder.
- [ ] Clean up Blender 5.3 deprecation warnings (`Material.use_nodes`) for Blender 6.0 compatibility.
- [ ] Add GitHub Actions CI running `_tools/links.py`, `_tools/check_context_budget.py`, and pure-Python `pytest` on every push.

### Pipeline & Eval Roadmap (`v0.2.0+`)
- [ ] Enforce per-axis aspect-ratio bounds in `MESH_SCALE_MATCH` when `target_dimensions_m` is declared (catching overly wide/flat silhouettes deterministically).
- [ ] Enforce automatic logging on every single eval attempt in `04_eval/history.jsonl` and `04_eval/feedback_history.jsonl` with per-rule diffs.
- [ ] Stabilize or decouple the experimental `high-poly` Colab (`Hunyuan3D-2.1`) lane — better neck-seam repair, delighted face textures, and automatic GPU fallback on `503`.
- [ ] Add deterministic LOD generation (`LOD0` / `LOD1` / `LOD2`) exported into `manifest.json -> extensions.lods`.
- [ ] Add `pipelines/audio/` for verified Raylib-ready `.wav`/`.ogg` SFX and ambience.

---

## License

Released under the [MIT License](LICENSE).
