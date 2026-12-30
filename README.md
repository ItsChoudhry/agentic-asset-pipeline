# Asset Factory — Static 3D Asset Generation & JSON Eval Feedback Loop

> **Scope Pivot & Deprecation Notice:** The **3D animation and multi-asset scene choreography pipeline is abandoned and out of scope**, isolated under [`abandoned-animation-pipeline/`](abandoned-animation-pipeline/README.md). Active development focuses exclusively on **static 3D mesh generation, sculpting, rigging, and skinning** across **characters**, **environments**, and **objects** (plus 2D assets), governed by strict generation profiles and a **mandatory JSON eval-to-prompt feedback loop**.

---

## Active Architecture: Profile-Driven Static 3D + JSON Feedback Loop

### 1. Distinct Generation Profiles (`characters`, `environments`, `objects`)

Every profile under `_shared/profiles/` defines explicit `[budgets_3d.*]` and `[generation_profiles.{character,environment,object}]` sections while separating **high-poly hero assets** from **modular prop generation**:

| Profile | Tier | Default Lane | Character / Env / Object Budgets | Key Fidelity Controls |
| :--- | :--- | :--- | :--- | :--- |
| [`high-poly.toml`](_shared/profiles/high-poly.toml) | `high-poly-hero` | `colab-gen3d` (chars/objects), `local-bpy` (env) | `35k` / `20k` / `12k` tris, `2048px` POT | Sculpt res `384`, strict static geometric precision + `SkinTokens` rig/skin `[rlvr_gates]` |
| [`modular-prop.toml`](_shared/profiles/modular-prop.toml) | `modular-prop` | `local-bpy` | `8k` / `6k` / `3k` tris, `1024px` POT | `0.25m` grid snap, `2%` dim tolerance, zero non-manifold edges, zero clipping, `snap_*` sockets |
| [`default-lowpoly.toml`](_shared/profiles/default-lowpoly.toml) | `stylized-lowpoly` | `local-bpy` | `5k` / `3k` / `1.5k` tris, `512–1024px` POT | Stylized Raylib PBR budgets + continuous geometric telemetry & JSON feedback |
| [`raylib-retro.toml`](_shared/profiles/raylib-retro.toml) | `retro-lowpoly` | `local-bpy` | `1.8k` / `1.2k` / `600` tris, `128–256px` POT | PS1/retro crisp silhouettes + watertight manifold checks |

### 2. Static 3D Geometric Precision Evals (`_tools/rlvr_rewards.py` & `validate_3d.py`)

Directly usable inside both headless Blender 5.3 QA (`_tools/blender/validate_3d.py`) and standalone Python/PyTorch training or generation loops (`rlvr_rewards.evaluate_geometric_precision_rewards`), penalizing:

1. **`MESH_CLIPPING_INTERPENETRATION`**: Spatial-hashed exact Möller–Trumbore triangle-triangle intersection detector penalizing hair intersecting face geometry (`face_region_clipping_pairs`), cross-part clipping, and self-intersecting surfaces.
2. **`MESH_GEOMETRIC_DISTORTION_MANIFOLD`**: Welded-topology non-manifold edge (`>2` incident faces), open boundary seam/hole, degenerate triangle, and extreme sliver aspect-ratio (`>12×`) penalties.
3. **`MESH_ORIENTATION_ALIGNMENT`**: Canonical Raylib `+Y` up, `+Z` forward facing consistency, upright mass alignment, and bilateral `+X` symmetry checks.
4. **`MESH_FEATURE_PROMINENCE`**: Global and character head/face-band dihedral angle relief & silhouette radial-variation checks penalizing melted, featureless, or blobby meshes.
5. **Rigging & Skinning (`SkinTokens`)**: `RIG_BONE_CONTAINMENT` ($R_{vk}$), `RIG_VOLUMETRIC_COVERAGE` ($R_{vj}$), `RIG_BILATERAL_BLEED` ($R_{sc}$), and `RIG_STRESS_DEFORMATION` ($R_{mo}$).

### 3. Mandatory JSON Eval-to-Prompt Feedback Loop (`_tools/eval_feedback.py`)

Every evaluation run is **mandated** to emit a structured JSON feedback log (`assets/<id>/04_eval/feedback_loop.json`, validated by [`eval-feedback.schema.json`](_shared/schemas/eval-feedback.schema.json)) and programmatically consume it as prompt modifiers on the subsequent generation pass:

```text
04_eval/metrics.json + visual_eval.md
   │
   ▼  _tools/eval_gate.py  (automatic emission)
04_eval/feedback_loop.json  (failed_rules + positive/negative prompt_modifiers + generation_overrides)
   │
   ▼  _tools/eval_feedback.py apply  (or _tools/gen3d_client.py --feedback-json)
02_generate/applied_feedback.json  →  Next static 3D sculpt / mesh / rig generation pass
```

---

## Why the Animation Pipeline Was Abandoned (Negative Research Report)

Prior to pivoting to static 3D generation, we tested whether embedding verifiable 3D/motion RL rewards (**`3D RLVR`** + PyTorch **`GRPO + LoRA`**) and open-weights neural models (`Hunyuan3D-2.1`, `Make-It-Animatable`, `MoMask`) could outperform hand-authored choreography across a `2.55 CU` Google Colab (`NVIDIA T4`) research run.

**Short answer: it failed visually.** Even after clearing **`36/36`** rig checks, **`46/46`** animated glTF checks, cutting foot skating up to **`-77%`**, and showing **zero OOD forgetting** on a 50-prompt zero-overlap ablation, the neural animation stack looked objectively worse than our pre-research procedural scene: broken neck/collar seams, distorted close-up faces, severe arm/prop clipping, and a sword swing that never hit the target. All animation scripts, motion workers, GRPO trainers, benchmarks, and tests were therefore moved to [`abandoned-animation-pipeline/`](abandoned-animation-pipeline/README.md).

### The Negative Result at a Glance

| Pipeline Variant | Automated Gate Score | Measured Metrics | Actual Visual Outcome (Unfiltered) |
| :--- | :---: | :--- | :--- |
| **1. Pre-Research Procedural (`v1`)** *(Hand-built Blender mesh + DSL choreo)* | `33 / 35` (**FAIL** on high-poly UV/gap rules) | Zero neural 3D / zero RL spend | **Works as a scene:** katana aligned in hand, cuts bamboo #1–#2, sticks on #3, dark-magic flare, diagonal screen split, clean silhouette. |
| **2. Neural Mesh + Auto-Rig in Same Scene (`v2`)** *(`Hunyuan3D-2.1` + `Make-It-Animatable`)* | **`36 / 36` (PASS)** | Face/Body UV `4.98×`, `0.0%` leg bleed, LBS `R_mo = 0.928`, `gated = 0.970` | **Higher mesh density, broken seams:** same aligned katana & bamboo cut, but exposed brown neck-collar hole, head folds backward on authored rigs, splotchy shoulder seams, blocky hands. |
| **3. Full Neural Stack + GRPO RLVR** *(`MoMask` + PyTorch `GRPO+LoRA` + 2-Bone Soft-IK — archived)* | **`46 / 46` (PASS)** | `v_slip` **`-77%`** target / **`-15%`** unseen combat, `0` OOD forgetting, `gated = 0.973` | **Best numbers, worst visual:** pokes sword toward the floor instead of slicing bamboo, clips arms/weapon through torso, rough neural face texture. |

![Honest Visual Reality Check: Reference vs Choreo vs Neural RLVR](docs/media/honest_visual_comparison.jpg)

### Quantitative Archive (Colab `T4`, `2.55 CU` Total Spend)

| Stage | Checks Passed | `gated_reward` | Measured Metrics |
| :--- | :---: | :---: | :--- |
| **v1 Monolithic + Heuristic Rig** | `33 / 35` (**FAIL**) | `0.000` | Thigh gap `0.009H` (FAIL), Face/Body UV `1.01×` (FAIL), LBS stress `R_mo = 0.724` |
| **v2 Modular Head+Hair + Body** | `21 / 21` (**PASS**) | `0.990` | Face/Body UV **`4.98×`**, thigh gap **`0.051H`**, skin delta `0.007` *(visible neck seam & blocky hands remained)* |
| **v2 `Make-It-Animatable` Rig (`0.96s` T4)** | `36 / 36` (**PASS**) | `0.970` | `52` Raylib bones + `4` sockets, `0.0%` leg bleed, LBS stress **`R_mo = 0.928`** (`p99 = 1.34×`) |

| Archived Motion GRPO+LoRA Ablation (50 Held-Out Prompts, Mean ± Std) | Combat (25) `v_slip` | Combat (25) `p98_jerk` | Combat `lat_cos` | OOD (25) `v_slip` | OOD (25) `lat_cos` | `span_ratio` (50) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`base` (Pretrained `MoMask`, Step 0)** | `0.235 ± 0.097` | `753.3 ± 304.5` | `1.000` | `0.194 ± 0.138` | `1.000` | `0.98 ± 0.10` |
| **`phys_only_kl002` (Physics only, $\beta=0.02$)** | **`0.200 ± 0.092`** (**-15%**) | **`653.9 ± 225.5`** (**-13%**) | `0.818` *(drift)* | **`0.186 ± 0.129`** | `0.975` | `0.93 ± 0.25` |
| **`phys_sem_kl005_s42` (Phys + Sem, $\beta=0.05$, seed 42)** | `0.222 ± 0.102` (-6%) | `703.5 ± 223.9` (-7%) | **`0.892`** | `0.190 ± 0.137` | `0.970` | `0.93 ± 0.24` |
| **`phys_sem_kl005_s2025` (Phys + Sem, $\beta=0.05$, seed 2025)** | `0.212 ± 0.091` (-10%) | `819.7 ± 314.3` *(+9%)* | `0.876` | **`0.185 ± 0.130`** | `0.977` | `0.93 ± 0.21` |
| **`phys_sem_kl020_s42` (Phys + Sem, $\beta=0.20$, high KL)** | `0.255 ± 0.121` | `762.7 ± 297.1` | `0.852` | `0.209 ± 0.148` | **`0.989`** | **`0.99 ± 0.18`** |

![GRPO+LoRA Training Curves](docs/media/grpo_training_curves.png)
![4-Way GRPO+LoRA Ablation Pareto & Generalization](docs/media/rlvr_ablation_pareto.png)

### Archived Test Models & Scene Media (`docs/media/test-case/`)

| Artifact | Video (`.mp4`) | Storyboard / Sheet | Notes |
| :--- | :---: | :---: | :--- |
| **3-Way Side-by-Side Comparison** | [yami_3way_comparison.mp4](docs/media/test-case/scenes/yami_3way_comparison.mp4) | [honest_visual_comparison.jpg](docs/media/honest_visual_comparison.jpg) | Procedural `v1` vs. Neural Mesh `v2` vs. Abandoned Neural RLVR |
| **1. Pre-Research Procedural (`v1`)** | [scene_v1_procedural_choreo.mp4](docs/media/test-case/scenes/scene_v1_procedural_choreo.mp4) | [storyboard_v1_procedural.jpg](docs/media/test-case/scenes/storyboard_v1_procedural.jpg) | Hand-built mesh + DSL choreo |
| **2. Neural Mesh + Choreo (`v2`)** | [scene_v2_neural_choreo.mp4](docs/media/test-case/scenes/scene_v2_neural_choreo.mp4) | [storyboard_v2_neural_choreo.jpg](docs/media/test-case/scenes/storyboard_v2_neural_choreo.jpg) | `Hunyuan3D-2.1` + `Make-It-Animatable` |
| **3. Abandoned RLVR Motion Clips** | [before](docs/media/test-case/scenes/scene_rlvr_before_base.mp4) · [run1](docs/media/test-case/scenes/scene_rlvr_after_run1.mp4) · [phys_sem](docs/media/test-case/scenes/scene_rlvr_after_phys_sem.mp4) | [before](docs/media/test-case/scenes/storyboard_rlvr_before_base.png) · [run1](docs/media/test-case/scenes/storyboard_rlvr_after_run1.png) · [phys_sem](docs/media/test-case/scenes/storyboard_rlvr_after_phys_sem.png) | Archived motion RLVR runs (`abandoned-animation-pipeline/`) |
| **Test Model Turntables & Rigs** | — | [yami v1](docs/media/test-case/models/yami_v1_contact_sheet.jpg) ([rig](docs/media/test-case/models/yami_v1_rig_eval.png)) · [yami v2](docs/media/test-case/models/yami_v2_contact_sheet.jpg) ([rig](docs/media/test-case/models/yami_v2_rig_eval.png)) · [katana](docs/media/test-case/models/yami_katana_contact_sheet.png) · [bamboo](docs/media/test-case/models/bamboo_stand_contact_sheet.png) · [dojo](docs/media/test-case/models/dojo_courtyard_contact_sheet.png) | Static 3D model, rig, and prop inspection sheets |

---

## Quick Start & Repository Layout

Prerequisites: Python `3.12+`, [`uv`](https://docs.astral.sh/uv/), and **Blender 5.3+** on `PATH`.

```bash
git clone https://github.com/ItsChoudhry/asset_factory.git
cd asset_factory
uv sync
uv run pytest -v
```

Create a new static 3D asset (hero character, environment, or modular object):
```bash
python3 -I _tools/new_asset.py hero-knight --kind 3d --category character --profile high-poly --rig humanoid --sockets hand_r,hand_l
python3 -I _tools/new_asset.py stone-wall-2m --kind 3d --category object --profile modular-prop --sockets snap_east,snap_west
```

| Path | Purpose |
|---|---|
| [AGENTS.md](AGENTS.md) | Agent entry point, static 3D routing & JSON feedback mandate |
| [studio/CONTEXT.md](studio/CONTEXT.md) | Conversational Creative Director & multi-asset pack kickoff |
| [CONTEXT.md](CONTEXT.md) | Umbrella map for active `3d-model` (static mesh/rig/skin) & `2d-asset` pipelines |
| [_shared/CONTEXT.md](_shared/CONTEXT.md) | Profiles (`high-poly`, `modular-prop`, `default-lowpoly`, `raylib-retro`), specs, rubrics & JSON schemas |
| `_templates/` | Blank `asset-3d`, `asset-2d`, and `pack` scaffolds |
| `_tools/` | Blender 5.3 tools, geometric precision RLVR oracle (`rlvr_rewards.py`), JSON feedback loop (`eval_feedback.py`), Colab sculpt/rig clients, validators |
| `abandoned-animation-pipeline/` | Deprecated animation, motion-capture, GRPO motion training & scene choreography archive (**out of scope**) |
| [evals/CONTEXT.md](evals/CONTEXT.md) | Golden fixtures, judge calibration sheets, studio acceptance cases & benchmarks |
| [references/README.md](references/README.md) | Drop-in folder for reference/inspiration images *(contents gitignored)* |
| [assets/README.md](assets/README.md) | Per-asset working production folders *(contents gitignored)* |
| [packs/README.md](packs/README.md) | Multi-asset pack records *(contents gitignored)* |
| [exports/README.md](exports/README.md) | Verified Raylib-ready deliverables (`<id>.glb`/`.png`, `preview.png`, `manifest.json`) *(contents gitignored)* |
| [TODO.md](TODO.md) | Static 3D & studio backlog |
