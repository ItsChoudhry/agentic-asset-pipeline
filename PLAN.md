# Asset Factory — Design & Implementation Plan

> **Entry point for resuming this project.** This document is self-contained and git-trackable inside `~/projects/asset_factory/`. To resume later, open this directory and run `/teamwork` with: *"Build out `asset_factory` following `PLAN.md` (Phase 0 coordinator -> parallel lighter-model Workers A–D -> Phase 2 strong-model reviewer)."*

---

## Quick Resume & Locked Decisions

- **Status**: Standalone local v1 built & verified (`48/48` tests passing, `0` broken links, all 11 contracts `< 8k` tokens). Colab GPU offload deferred to v2 enhancement. Open `AGENTS.md` to start using the studio!
- **Target Repo**: `<repo-root>/asset_factory` (standalone repo, strictly isolated from game code).
- **Strict Boundary**: All files, docs, scripts, evals, and exports stay inside this repository. **Never modify files outside this repository.**
- **Locked Architecture Choices**:
  1. **Turnkey "Design Studio" Front-Door (`AGENTS.md` + `studio/CONTEXT.md`)**: Opening `asset_factory` with `agy` (or any agent) immediately turns it into an interactive game asset design team—zero manual CLI scaffolding required. You can start with anything from a 1-liner (*"give me a katana like Elden Ring's samurai starting class"*) to moodboards/existing assets or a whole environment/character pack. The agent co-designs with you (adaptive questioning + sensible defaults + `concept.png` mockups) and, once you say **"go / kick it off"**, fans out multi-agent Builders + Vision Reviewers to build and validate the assets.
  2. **ICM Style**: Hybrid **Studio Front-Door** (`studio/`) + **Umbrella Pipelines** (`pipelines/3d-model/`, `pipelines/2d-asset/`) + **Record Library** (`assets/<asset-id>/`) + optional **Packs** (`packs/<pack-id>/`) sharing a single **Factory** (`_shared/`). Folder structure *is* the orchestration.
  3. **3D Generation & Offload Split (v1 — Hybrid)**:
     - **Target Fidelity Scope**: Low-to-medium res indie Raylib games at most (e.g., `<= 1.5k` tris props, `<= 5k` tris characters, `512–1024px` textures)—do not over-engineer AAA high-res baking/render farms.
     - **Local Laptop (RTX 2060 6GB + Blender 5.3)**: Fast procedural `bpy` modeling (using reusable `_tools/blender/kit.py`), deterministic normalization, Raylib validation, fast Workbench/Eevee 6-view previews, and 2D processing.
     - **Colab GPU Offload (via Google Ultra)**: VRAM-heavy neural Image-to-3D generation (`cloud/colab_3d_gen.ipynb`: Hunyuan3D-2 / TRELLIS / TripoSR) for organic shapes that exceed 6GB VRAM, connected via `_tools/colab_bridge.py`.
     - **Stage `01_brief` Concept Target**: Produces an isolated `concept.png` (via Antigravity's built-in `image-generator` from inspos + prompt) for `colab-gpu` assets (and optionally `local-bpy`), giving human approval, Colab Image-to-3D, and `04_eval` Vision-LLM a single clean visual target.
  4. **2D Scope (v1)**: Sibling `2d-asset` pipeline scaffolded cleanly alongside `3d-model`, sharing `_shared/` profiles, unified `manifest.json` schema, and eval gates.
  5. **Check Gates (U-Curve)**: **Human gates** at `01_brief` (co-design + mockup kickoff) and `05_export` (final sign-off); **automated deterministic + vision-LLM eval loop** in `02_generate` → `04_eval`.
  6. **Profiles**: Multi-profile factory (`_shared/profiles/<profile>.toml`) so different Raylib games can declare separate art styles and poly/texture budgets.
  7. **Future-Proofing**: v1 delivers static 3D `.glb` models and 2D `.png` assets + `manifest.json`; manifest schema includes `extensions: { rig, animations, lods, sockets }` so rigging/animations plug in later without breaking C++/Raylib loaders.
- **Host Environment Notes (Arch Linux / Omarchy, RTX 2060 6GB, Blender 5.3.0, `uv`, Python 3.14)**:
  - **Blender 5.3.0 Quirk**: `~/.local/bin/python3.14` (`uv`) shadows Arch's `/usr/bin/python` and crashes Blender's embedded CPython. Always invoke Blender via `_tools/run_blender.sh`, which pins `PATH="/usr/bin:/bin"`.
  - **Raylib Validation Without System `raylib`**: Enforce Raylib's `cgltf` constraints directly in Python + Blender (glTF 2.0 binary `.glb`, no `KHR_draco_mesh_compression` / `EXT_meshopt_compression` / `KHR_mesh_quantization`, `+Y` up, applied transforms, embedded POT textures).

---

## System Architecture

### 1. High-Level Studio Flow: Conversational Co-Design → Multi-Agent Production

```mermaid
flowchart LR
    subgraph FrontDoor["00_studio: Conversational Creative Director"]
        U["User opens dir with agy<br/>1-liner, inspos, or pack idea"]
        CD["Adaptive Co-Design:<br/>scope assets, pick profile/lane,<br/>iterate concept.png mockups"]
        STAMP["Agent stamps assets/<id>/<br/>(+ packs/<pack>/ if multi-asset)"]
        G1{{"HUMAN KICKOFF GATE<br/>01_brief/check.md = pass"}}
    end

    subgraph Prod["Production Multi-Agent Loop (per asset, parallel for packs)"]
        S2["02_generate (Builder Worker)<br/>Lane A: Local Blender bpy + kit.py<br/>Lane B: Colab GPU Bridge"]
        G2{{"SCRIPT GATE<br/>valid raw.glb/png"}}
        S3["03_normalize / 03_process<br/>Axes, scale, pivot, UV/mesh, POT"]
        G3{{"SCRIPT GATE<br/>normalize ok"}}
        S4["04_eval (Tier 1 + Vision Reviewer)<br/>Hard Raylib Rules + 6-View Rubric<br/>(+ Cross-Pack Consistency)"]
        G4{{"EVAL GATE<br/>100% hard + 100% binary visual checks"}}
    end

    subgraph Ship["05_export"]
        EX["Package .glb/.png +<br/>manifest.json + sha256"]
        G5{{"HUMAN SIGN-OFF<br/>review contact_sheet.png"}}
        OUT["exports/<profile>/<id>/"]
    end

    U --> CD --> STAMP --> G1
    G1 -- "kick off" --> S2 --> G2
    G2 -- pass --> S3 --> G3
    G3 -- pass --> S4 --> G4
    G4 -- "fail: shape/style<br/>(attempt < max)" --> S2
    G4 -- "fail: scale/pivot/UV/budget<br/>(attempt < max)" --> S3
    G4 -- pass --> EX --> G5 -- pass --> OUT
```

#### Interactive Design Team Workflow (Runtime)
1. **Open & Talk Naturally**: Drop anything from a 1-liner (*"give me a katana like Elden Ring's samurai start class"*) to moodboards, existing assets, or a full environment/character pack request.
2. **Adaptive Creative Director (`studio/CONTEXT.md`)**: Proposes sensible defaults immediately (proportions, style, Raylib profile/budget, generation lane), asks only the 2–3 creative questions that change the asset, and breaks multi-asset ideas into a cohesive `packs/<pack-id>/`.
3. **Visual Mockup Loop**: Saves your inspos into `01_brief/inspos/` and generates `01_brief/concept.png` mockups via `image-generator` so you visually lock direction before any 3D/2D production starts.
4. **Multi-Agent Production Kickoff**: On your **"go"**, the agent stamps the records, writes `pass` to `01_brief/check.md`, and fans out **parallel Builder workers** (one per `assets/<id>/`, zero file conflicts) + a **strong Vision Reviewer** checking individual rubrics and cross-pack cohesion, returning verified `contact_sheet.png` sheets at `05_export` for final sign-off.

### 2. ICM Five-Layer Context Hierarchy (L0–L4)

| Layer | Location | Role | Token Target |
|---|---|---|---|
| **L0** | `AGENTS.md` | Identity + task routing table only (< 60 lines, no payload) | ~350–600 |
| **L1** | `CONTEXT.md`, `pipelines/3d-model/CONTEXT.md`, `pipelines/2d-asset/CONTEXT.md` | Pipeline maps, record schema, status rules | ~300–500 |
| **L2** | `pipelines/<kind>/stages/0N_<stage>/CONTEXT.md` | **The control surface**: exact working inputs, reference inputs, `Do NOT load`, numbered process, single check | ~300–500 |
| **L3** | `_shared/profiles/*.toml`, `_shared/specs/*.md`, `_shared/evals/*.md`, `_shared/schemas/*.json`, `stages/*/references/*.md` | Stable factory rules, style budgets, rubrics, schemas | ~500–2,000 |
| **L4** | `assets/<asset-id>/0N_*/...` | Per-asset run artifacts, renders, metrics, `check.md` | Varies (bounded per stage) |

Every stage's combined loaded context (`AGENTS.md` + stage `CONTEXT.md` + declared L3 references) is verified by `_tools/check_context_budget.py` to stay strictly under **8,000 tokens**.

### 3. Target Workspace Directory Tree

```text
asset_factory/
├── PLAN.md                                # This design & resume entry point
├── AGENTS.md                              # L0: identity + routing (< 60 lines)
├── CONTEXT.md                             # L1: umbrella map, record layout, invariant notes
├── pyproject.toml                         # uv-managed Python env (Pillow, pytest, jsonschema)
├── .gitignore
│
├── _shared/                               # L3 FACTORY (stable across runs)
│   ├── CONTEXT.md                         # Internal L1 router for _shared/
│   ├── profiles/
│   │   ├── default-lowpoly.toml           # Default stylized low-poly PBR profile for Raylib
│   │   └── raylib-retro.toml              # Low-res / PS1-style crisp profile (2D + 3D)
│   ├── specs/
│   │   ├── 3d-raylib-rules.md             # Axes (+Y up), meters, pivot, cgltf/Raylib hard rules
│   │   ├── 2d-raylib-rules.md             # Alpha, POT/atlas sizing, pixel vs painted rules
│   │   └── manifest-contract.md           # C++ Raylib loading contract + future anim hooks
│   ├── evals/
│   │   ├── 3d-rubric.md                   # Vision-LLM 5-axis 3D rubric
│   │   ├── 2d-rubric.md                   # Vision-LLM 5-axis 2D rubric
│   │   └── iteration-policy.md            # Retry routing rules (max 3 attempts -> human escalation)
│   └── schemas/
│       ├── asset-manifest.schema.json     # Unified v1.0.0 manifest schema (3D + 2D + future anim/LOD hooks)
│       ├── colab-job.schema.json          # Contract between local factory & cloud GPU notebook
│       └── eval-metrics.schema.json       # Deterministic validator output schema
│
├── studio/                                # Front-door Creative Director & Production Orchestrator playbook
│   ├── CONTEXT.md                         # Conversational intake (1-liner -> pack), mockup loop, kickoff routing
│   └── references/
│       ├── intake-playbook.md             # Adaptive questioning, proposing defaults, concept.png mockup guide
│       └── production-orchestration.md    # Multi-agent Builder + Vision Reviewer fan-out & cross-pack cohesion
│
├── pipelines/                             # L1/L2 METHOD (stateless stage contracts)
│   ├── 3d-model/
│   │   ├── CONTEXT.md
│   │   └── stages/
│   │       ├── 01_brief/                  {CONTEXT.md, references/brief-guide.md}
│   │       ├── 02_generate/               {CONTEXT.md, references/lane-bpy.md, references/lane-colab.md}
│   │       ├── 03_normalize/              {CONTEXT.md, references/normalization-rules.md}
│   │       ├── 04_eval/                   {CONTEXT.md, references/eval-loop.md}
│   │       └── 05_export/                 {CONTEXT.md, references/export-checklist.md}
│   └── 2d-asset/
│       ├── CONTEXT.md
│       └── stages/
│           ├── 01_brief/                  {CONTEXT.md, references/brief-guide.md}
│           ├── 02_generate/               {CONTEXT.md, references/generation-lanes.md}
│           ├── 03_process/                {CONTEXT.md, references/processing-rules.md}
│           ├── 04_eval/                   {CONTEXT.md, references/eval-loop.md}
│           └── 05_export/                 {CONTEXT.md, references/export-checklist.md}
│
├── _templates/                            # Blank stamps copied by _tools/new_asset.py
│   ├── pack/
│   │   └── CONTEXT.md                     # Multi-asset pack sheet (shared style anchor, palette, member asset links)
│   ├── asset-3d/
│   │   ├── CONTEXT.md                     # Frontmatter: id, kind, category, profile, target_game, status
│   │   ├── 01_brief/                      {prompt.md, inspos/.gitkeep}
│   │   ├── 02_generate/.gitkeep
│   │   ├── 03_normalize/.gitkeep
│   │   ├── 04_eval/.gitkeep
│   │   └── 05_export/.gitkeep
│   └── asset-2d/
│       ├── CONTEXT.md
│       ├── 01_brief/                      {prompt.md, inspos/.gitkeep}
│       ├── 02_generate/.gitkeep
│       ├── 03_process/.gitkeep
│       ├── 04_eval/.gitkeep
│       └── 05_export/.gitkeep
│
├── _tools/                                # Pure-stdlib ICM scripts + Blender/2D/eval runners
│   ├── links.py                           # Copied from icm-architect skill scripts
│   ├── index.py                           # Copied from icm-architect skill scripts
│   ├── viz.py                             # Copied from icm-architect skill scripts
│   ├── run_blender.sh                     # Safe Blender 5.3 wrapper (PATH="/usr/bin:/bin")
│   ├── new_asset.py                       # Stamps _templates/asset-{3d,2d} -> assets/<id> + updates _index.md
│   ├── status.py                          # Disk-only state scanner (stage verdicts, scores, attempts)
│   ├── check_context_budget.py            # Verifies every stage contract + refs < 8,000 tokens
│   ├── validate_gltf.py                   # Pure-Python GLB/glTF 2.0 + Raylib cgltf compatibility checker
│   ├── eval_gate.py                       # Combines metrics.json + visual_eval.md -> check.md & history.jsonl
│   ├── export_asset.py                    # Packages verified asset + manifest.json + sha256 -> exports/
│   ├── colab_bridge.py                    # Packs colab_job.json + inspos zip / ingests raw.glb + meta
│   ├── process_2d.py                      # Deterministic 2D resize/trim/pad/palette normalization
│   ├── validate_2d.py                     # Deterministic 2D validator + multi-background contact sheet
│   ├── run_benchmark.py                   # Runs golden benchmark suite & compares scorecards
│   └── blender/
│       ├── kit.py                         # Reusable Blender 5.3 modeling/material/UV helpers for Lane A bpy scripts
│       ├── inspect_raw.py                 # Stage 02 raw.glb smoke check -> 02_generate/check.md
│       ├── normalize_3d.py                # Stage 03 axes, scale, pivot, normals, UV, texture pack
│       ├── validate_3d.py                 # Stage 04 Blender geometry/UV/pivot/transform metrics -> metrics.json
│       └── render_turntable.py            # Stage 04 6-view + wireframe + 1m scale grid -> contact_sheet.png
│
├── cloud/                                 # Offloaded GPU generation (Colab via Google Ultra)
│   ├── CONTEXT.md                         # Local laptop vs. Colab GPU offload rules (Image-to-3D)
│   └── colab_3d_gen.ipynb                 # Parameterized notebook (Hunyuan3D-2 / TRELLIS / TripoSR backends)
│
├── packs/                                 # Optional multi-asset collections (environment kits, character sets)
│   └── _index.md                          # Auto-generated by _tools/index.py
│
├── assets/                                # L4 PRODUCT: active & completed asset records
│   └── _index.md                          # Auto-generated by _tools/index.py (never hand-edited)
│
├── exports/                               # Game-ready versioned deliverables for C++ & Raylib games
│   └── README.md                          # Consumption contract (symlink/copy/pack rules)
│
├── evals/                                 # SYSTEM-LEVEL EVALS, CALIBRATION & BENCHMARKS
│   ├── CONTEXT.md                         # Eval philosophy, binary judge calibration, capability vs regression
│   ├── calibration_log.jsonl              # Logs human overrides at 05_export vs Vision Judge verdicts (flywheel)
│   ├── fixtures/                          # Deterministic good & intentionally broken 3D/2D fixtures
│   │   ├── build_fixtures.py              # Reproducibly generates all golden .glb & .png test cases
│   │   └── expected_results.json          # Exact expected pass/fail rule IDs per fixture
│   ├── judge_calibration/                 # Labeled good/bad contact sheets to verify VLM Judge TP/FP/TN/FN
│   │   └── labels.json                    # Human gold-standard binary verdicts per calibration sheet
│   ├── studio_cases/                      # Behavioral evals for the conversational studio/ front-door
│   │   └── cases.json                     # 1-liner katana, multi-asset gladiator pack, vault-boundary guard
│   └── benchmarks/
│       ├── suite.json                     # Fixed prompts (wooden-crate, boulder-sword, stone-pillar, gladiator-shield-2d)
│       └── results/.gitkeep               # Timestamped scorecards: pass@1, pass@3, pass^3, mean iterations, override rate
│
└── tests/                                 # Automated pytest suite (validators, contracts, E2E)
    ├── test_icm_walk.py                   # Runs links.py, index.py, check_context_budget.py, template parity
    ├── test_3d_validators.py              # Runs validate_3d.py + validate_gltf.py on all golden fixtures
    ├── test_2d_validators.py              # Runs process_2d.py + validate_2d.py on all 2D fixtures
    ├── test_manifest_and_export.py        # Schema validation + sha256 + idempotent export
    └── test_e2e_pipeline.py               # Full stamp -> bpy gen -> normalize -> render -> eval -> export E2E
```

---

## Core Contracts & Technical Specifications

### 1. Default Profile (`_shared/profiles/default-lowpoly.toml`)

```toml
[profile]
name = "default-lowpoly"
description = "Stylized low-poly PBR profile tuned for C++ & Raylib 3D/2D games"

[coordinate_system]
up_axis = "+Y"
forward_axis = "+Z"
units = "meters"
default_pivot = "bottom-center"   # bottom-center | center | custom

[budgets_3d.prop]
max_triangles = 1500
max_materials = 2
max_texture_size = 512
require_power_of_two_textures = true
dimension_tolerance_pct = 5.0

[budgets_3d.character]
max_triangles = 5000
max_materials = 3
max_texture_size = 1024
require_power_of_two_textures = true
dimension_tolerance_pct = 5.0

[budgets_3d.environment]
max_triangles = 3000
max_materials = 3
max_texture_size = 1024
require_power_of_two_textures = true
dimension_tolerance_pct = 5.0

[raylib_gltf]
format = "glb"
max_vertices_per_primitive = 65535   # Raylib truncates u32 indices to u16
disallow_extensions = [
  "KHR_draco_mesh_compression",
  "EXT_meshopt_compression",
  "KHR_mesh_quantization",
  "KHR_texture_transform",
  "KHR_texture_basisu",
  "KHR_materials_pbrSpecularGlossiness"
]
disallow_morph_targets = true
require_applied_transforms = true
require_embedded_textures = true
allow_non_manifold = false
max_degenerate_face_ratio = 0.005

[budgets_2d.sprite]
max_width = 512
max_height = 512
require_power_of_two = false
require_alpha_channel = true
max_alpha_fringe_ratio = 0.02

[eval_thresholds]
deterministic_must_pass_all = true
visual_binary_checks_must_pass_all = true   # Binary pass/fail criteria (no Likert 1-5 averaging)
require_fresh_judge_context = true          # Vision reviewer never sees builder's transcript
max_iterations = 3
```

### 2. Unified Raylib `manifest.json` Schema (`v1.0.0`)

```json
{
  "schema_version": "1.0.0",
  "id": "boulder-sword",
  "kind": "3d",
  "category": "prop",
  "profile": "default-lowpoly",
  "version": "0.1.0",
  "file": "boulder-sword.glb",
  "sha256": "<hex>",
  "preview": "preview.png",
  "coordinate_system": {
    "up": "+Y",
    "forward": "+Z",
    "units": "meters",
    "pivot": "bottom-center"
  },
  "bounds": {
    "min": [-0.32, 0.0, -0.28],
    "max": [0.32, 1.45, 0.28],
    "size": [0.64, 1.45, 0.56]
  },
  "stats": {
    "triangles": 1142,
    "vertices": 684,
    "meshes": 2,
    "materials": 2,
    "max_texture_px": 512,
    "file_bytes": 184320
  },
  "eval": {
    "deterministic_pass": true,
    "visual_checks_passed": 5,
    "visual_checks_total": 5,
    "attempts": 2,
    "human_approved": true
  },
  "tags": ["weapon", "hero-prop"],
  "extensions": {
    "rig": null,
    "animations": [],
    "lods": [],
    "sockets": []
  }
}
```

### 3. Deterministic Validation Rule IDs

| Rule ID | Domain | What It Checks |
|---|---|---|
| `GLTF_VALID_BINARY` | 3D GLB | Valid glTF 2.0 binary header, JSON chunk parses cleanly |
| `GLTF_RAYLIB_EXTENSIONS` | 3D GLB | Zero disallowed extensions (`KHR_draco_mesh_compression`, `EXT_meshopt_compression`, `KHR_mesh_quantization`, `KHR_texture_transform`, `KHR_texture_basisu`, `KHR_materials_pbrSpecularGlossiness`) |
| `GLTF_U16_VERTEX_LIMIT` | 3D GLB | Every mesh primitive has `<= 65,535` vertices (avoids Raylib `u32 -> u16` truncation corruption) |
| `GLTF_NO_MORPH_TARGETS` | 3D GLB | No morph targets / blend shape `targets` or `weights` (ignored by Raylib) |
| `GLTF_EMBEDDED_RESOURCES` | 3D GLB | No external `.bin`/image URIs left unembedded; images are PNG/JPEG (no KTX2) |
| `MESH_NON_EMPTY` | 3D Mesh | >= 1 mesh object with > 0 faces & finite coordinates |
| `MESH_POLY_BUDGET` | 3D Mesh | Post-triangulation faces <= `profile.budgets_3d.<category>.max_triangles` |
| `MESH_TRANSFORMS_APPLIED` | 3D Mesh | All mesh nodes have scale `(1,1,1)` and rotation `(0,0,0)` (within `1e-4`) |
| `MESH_SCALE_MATCH` | 3D Mesh | Primary dimension matches `brief.md` within `dimension_tolerance_pct` |
| `MESH_PIVOT_ANCHOR` | 3D Mesh | Bounding box satisfies declared pivot (`bottom-center`: `abs(min_y) < 0.01`, `abs(center_x/z) < 0.02`) |
| `MESH_HYGIENE_DEGENERATE` | 3D Mesh | Degenerate zero-area faces <= `max_degenerate_face_ratio`, 0 loose vertices |
| `MESH_HYGIENE_NORMALS` | 3D Mesh | Consistent outward face normals |
| `MESH_UV_HYGIENE` | 3D UV | Textured meshes have `UVMap`, valid finite UVs, in-bounds `[0,1]` check |
| `TEX_BUDGET_AND_POT` | 3D Tex | Texture dimensions <= `max_texture_size` and power-of-two if required |
| `MAT_COUNT_BUDGET` | 3D Mat | Unique material slots <= `max_materials` |
| `IMG_VALID_PNG` | 2D | Readable PNG with expected color mode |
| `IMG_DIMENSIONS` | 2D | Within profile max width/height and POT constraint if enabled |
| `IMG_ALPHA_CLEAN` | 2D | Alpha channel present (when required) & edge fringe noise <= threshold |
| `IMG_CONTENT_COVERAGE` | 2D | Non-empty subject with sane framing margin |

### 4. Two-Tier Eval, Binary Critique-First Judge & Calibration Flywheel

- **Stage `04_eval` Preview Renders** (`_tools/blender/render_turntable.py`): Headless Blender renders 6 views (`front`, `back`, `left`, `right`, `top`, `3/4 hero`) + **1 clay/matcap normal hero view** (catches shading/normal/surface flaws) + **1 wireframe overlay** + a 1-meter floor scale grid, composited into a labeled `04_eval/contact_sheet.png` alongside `concept.png` / primary inspo and poly/dimension stats.
- **Binary Critique-First Vision Judge (`_shared/evals/3d-rubric.md`)**: Runs in a **fresh context with zero access to the Builder's transcript** (prevents self-grading bias). Writes concrete observations *before* emitting binary `pass`/`fail` verdicts (no Likert 1–5 averaging) across 5 criteria (`SILHOUETTE_MATCH`, `PROPORTIONS_AND_SCALE`, `STYLE_AND_INSPO_MATCH`, `MATERIAL_READABILITY`, `ZERO_VISUAL_DEFECTS`, plus `PACK_COHESION` for packs) -> writes `04_eval/visual_eval.md` with `route_on_fail: 02_generate | 03_normalize | none`.
- **Gate, Ledger & Calibration Flywheel (`_tools/eval_gate.py`)**: Requires 100% Tier-1 deterministic pass AND 100% binary visual pass. Appends every attempt to `04_eval/history.jsonl` (max 3 attempts before human escalation). Human rejections/overrides at `05_export` append to `evals/calibration_log.jsonl` to calibrate the judge over time, alongside `evals/judge_calibration/` gold sheets, `evals/studio_cases/` front-door behavioral tests, and multi-trial benchmark metrics (`pass@1`, `pass@3`, `pass^3`, override rate).

---

## `/teamwork` Execution Blueprint (Lighter Workers + Strong Reviewer)

```mermaid
flowchart TD
    P0["Phase 0: Coordinator (Serial Foundation)<br/>AGENTS.md, CONTEXT.md, pyproject.toml,<br/>_shared/schemas + profiles + specs, _tools/run_blender.sh + ICM scripts"]

    W1["Worker A (Lighter Model)<br/>studio/, pipelines/, _templates/, new_asset.py,<br/>status.py, check_context_budget.py, eval_gate.py"]
    W2["Worker B (Lighter Model)<br/>_tools/blender/*, validate_gltf.py, export_asset.py"]
    W3["Worker C (Lighter Model)<br/>process_2d.py, validate_2d.py,<br/>colab_bridge.py, cloud/colab_3d_gen.ipynb"]
    W4["Worker D (Lighter Model)<br/>evals/fixtures, evals/benchmarks,<br/>run_benchmark.py, tests/*"]

    REV["Phase 2: Strong Reviewer Model<br/>Full Pytest + Golden Fixtures + Cold ICM Walk Test +<br/>Visual Render Inspection + Raylib Contract Audit"]

    P0 --> W1 & W2 & W3 & W4
    W1 & W2 & W3 & W4 --> REV
    REV -- "file-scoped defect list (if any)" --> W1 & W2 & W3 & W4
```

### Disjoint Ownership Map

| Role | Model Tier | Exclusive File Ownership | Key Deliverables |
|---|---|---|---|
| **Coordinator (Phase 0)** | Strong / Main | `AGENTS.md`, `CONTEXT.md`, `pyproject.toml`, `.gitignore`, `_shared/**`, `_tools/{links,index,viz}.py`, `_tools/run_blender.sh` | Freeze all schemas, profiles, rubrics, and base ICM tooling before fan-out |
| **Worker A** | Lighter | `studio/**`, `pipelines/**`, `_templates/**`, `_tools/{new_asset,status,check_context_budget,eval_gate}.py`, `exports/README.md`, `assets/_index.md`, `packs/_index.md` | Conversational Design Studio playbook, all L2 stage contracts (3D + 2D), asset/pack templates, and pure-stdlib CLI tools |
| **Worker B** | Lighter | `_tools/blender/**`, `_tools/{validate_gltf,export_asset}.py` | Reusable `kit.py` modeling helpers + headless Blender 5.3 inspect, normalize, validate, turntable render, GLB check, manifest export |
| **Worker C** | Lighter | `_tools/{process_2d,validate_2d,colab_bridge}.py`, `cloud/**` | 2D processor/validator/contact-sheet + Colab GPU Image-to-3D notebook & pack/ingest CLI |
| **Worker D** | Lighter | `evals/**`, `tests/**`, `_tools/run_benchmark.py` | Golden good/broken `.glb` & `.png` fixtures (from frozen Phase 0 schemas), judge calibration & studio behavioral evals, `pass@k`/`pass^k` benchmark runner, full pytest & E2E suite |
| **Reviewer (Phase 2)** | Strong | Read-only audit + fix routing (fresh context) | Cold ICM walk-test, full test run, adversarial negative mutation check (verify failures really halt), visual + clay-normal render & judge calibration audit, Raylib GLB/manifest audit |

---

## Verification Plan

Run from the repository root:

```bash
# 1. ICM structure, link integrity & <8k token context budgets
python3 -I _tools/links.py
python3 -I _tools/check_context_budget.py

# 2. Deterministically build golden good & broken 3D/2D fixtures
uv run python evals/fixtures/build_fixtures.py

# 3. Full automated unit, golden-fixture, schema, walk-test & E2E pipeline suite
uv run pytest -v

# 4. Index & disk-state status smoke check
python3 -I _tools/index.py assets
python3 -I _tools/status.py
```

### Manual Checks After Build
1. Inspect the E2E-rendered 3D and 2D `contact_sheet.png` files to confirm lighting, scale grid, wireframe overlay, and labels look sharp for human review at Stage `05_export`.
2. Run a real U-curve dry run (`new_asset.py` -> drop inspos + prompt -> `01_brief`..`05_export`) and confirm the human check gates feel smooth.
3. Optionally test `colab_bridge.py pack` -> `cloud/colab_3d_gen.ipynb` on a T4 GPU -> `colab_bridge.py ingest`.
