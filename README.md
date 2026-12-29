# Asset Factory

**An open research project** investigating **Eval-First ICM (Interpretable Context Methodology) + Verifiable 3D Rewards (`3D RLVR`)** — turning AI coding agents and open-weights neural models into a custom, engine-ready game-asset studio.

Instead of ripping, buying mismatched packs, or accepting raw, broken neural 3D outputs, describe what your game needs (and drop inspiration images in `references/`) and run a gated, verifiable pipeline that designs, generates, rigs, animates, evaluates, and exports **original, cohesive, engine-ready assets** tailored to your game's exact scale, palette, and polygon/texture budgets.

Built with **Raylib (C/C++)** first (`+Y` up, `+Z` forward, meters, embedded POT textures, zero disallowed glTF extensions), using local **Blender 5.3** as a headless geometry/physics verification oracle alongside optional Google Colab GPU lanes.

---

## How It Works

Every asset moves through a strict 5-stage gated pipeline — nothing advances until its stage check passes:

```
Prompt / References
   │
   ▼
01_brief      → Creative direction, target dimensions/scale, palette & optional concept art (human kickoff gate)
   │
   ▼
02_generate   → Local generation (`local-bpy` procedural Blender 5.3 for 3D; local generator / raw PNG for 2D)
   │
   ▼
03_normalize  → Scale, pivot (`bottom-center`), applied transforms, normals, UVs, POT textures (`03_process` for 2D)
   │
   ▼
04_eval       → Deterministic Raylib/glTF rules (15 3D / 4 2D checks) + fresh-context Vision Judge turntable critique
   │
   ▼
05_export     → Verified package in `exports/<profile>/<id>/` (`<id>.glb`/`.png`, `preview.png`, `manifest.json`)
```

- **Multi-asset packs**: Ask for a single prop or a full game scene (characters, weapons, environment modules, props, sprites, tiles, UI) and Studio groups them under a shared `pack` with a unified `style_anchor` and cross-asset `PACK_COHESION` evaluation.
- **Clean git/jj separation**: Your personal inputs (`references/`, `inputs/`), working production records (`assets/`, `packs/`), and deliverables (`exports/`) are all gitignored by default — you can freely generate assets and still push clean updates to the factory itself.

---

## Research Thesis: Eval-First ICM & Verifiable 3D Rewards (`3D RLVR`)

Most AI 3D and animation pipelines break at production seams — melted faces, fused hair/capes, protruding bones, cross-limb skinning bleed, foot skating, and shadow-baked textures — because stages are judged with weak heuristics or uncalibrated eyeballing.

Our core research bet is **embedding frontier RL reward functions and benchmarks directly into the ICM** (`_shared/evals/`, `_tools/validate_*.py`, `evals/`), turning headless Blender + deterministic validators + calibrated multimodal judges into a single **Verifiable 3D Reward Oracle** that compounds **all three** use cases at once:

1. **Stronger Generic Agents (Gemini Neon, Carbon, etc.)**: Strict binary gates, mandatory 1:1 close-up face/hair/rig inspection tiles, and calibrated pass/fail golden fixtures stop generic agents from grading on a curve and route every failure straight to the exact ICM stage and fix recipe.
2. **Stronger Colab Neural Production (`Best-of-N` + Self-Repair)**: When generating assets on remote GPU lanes (Google Colab running open-weights 3D, auto-rigging, and motion models), the exact same eval oracle scores $N$ rollouts, rejects defective meshes/rigs/motions, and triggers surgical repair passes (modular head/body/cape assembly, quad retopology, neural skinning, IK foot/weapon locks, delighting, custom anime face normals).
3. **Model Post-Training & Distillation (`GRPO` / `Hi-GRPO` / `Flow-GRPO` / `DPO` / `LoRA`)**: Because every deterministic rule emits **both** a hard production gate (`pass`/`fail`) **and** a continuous scalar reward (`0.0–1.0`) alongside logged pass/fail traces (`history.jsonl`, `calibration_log.jsonl`), the same ICM harness doubles as a **reward oracle and preference-pair generator** for training/fine-tuning specialist models on Colab or hill-climbing ICM prompts against `evals/benchmarks/suite.json`.

### Key Research Papers & Exact Techniques Used

| Paper | Exact Technique Borrowed | How & Where We Apply It in `asset_factory` |
| :--- | :--- | :--- |
| ***Are We Ready for RL in Text-to-3D Generation? A Progressive Investigation*** (`AR3D-R1` / `Hi-GRPO`, Zhang et al., CVPR 2026 — [arXiv:2512.10949](https://arxiv.org/abs/2512.10949)) | **Hierarchical Coarse-to-Fine RL (`Hi-GRPO`) + Stage-Specific Reward Ensembles + Multimodal LMM Feedback** | Decouples global silhouette/geometry scoring (`02_generate`) from fine texture/material scoring (`03_normalize`/`04_eval`), pairs deterministic reward ensembles with our fresh-context Vision Judge (`_shared/evals/3d-rubric.md`), and drives group-relative (`Best-of-N` / `GRPO`) rollout ranking. |
| ***Skin Tokens: A Learned Compact Representation for Unified Autoregressive Rigging*** (`TokenRig`, Zhang et al., 2026 — [arXiv:2602.04805](https://arxiv.org/abs/2602.04805)) | **4-Term GRPO Geometric Rigging Rewards ($R_{vj}, R_{vk}, R_{sc}, R_{mo}$)** | Implements **volumetric joint coverage ($R_{vj}$)**, **bone-mesh containment ($R_{vk}$)**, **skinning coverage & sparsity ($R_{sc}$)**, and **stress-pose deformation smoothness ($R_{mo}$)** directly inside `_tools/validate_3d.py` as both binary gates and scalar rewards — and integrates `TokenRig` as an open-weights neural rigger on Colab. |
| ***HY-Motion 1.0: Scaling Flow Matching Models for Text-To-Motion Generation*** (Wen et al., 2025 — [arXiv:2512.23464](https://arxiv.org/abs/2512.23464)) | **Structured Semantic Alignment Evaluation (`SSAE`) + Flow-GRPO Physical Plausibility Penalties** | Ported into `_tools/validate_anim.py` and `_shared/evals/3d-anim-rubric.md`: beat-by-beat VLM alignment against `brief.md` (`SSAE`), plus deterministic **foot skating ($v_{\text{slip}}$)**, **ground penetration ($v_{\text{gpen}}$)**, jerk smoothness, and joint-limit penalties — alongside `HY-Motion 1.0` (and MIT/Apache alternatives `DART`/`MoMask`) as a Colab text-to-motion lane. |
| ***Native and Compact Structured Latents for 3D Generation*** (`TRELLIS.2` / `O-Voxel`, Xiang et al., 2025 — [arXiv:2512.14692](https://arxiv.org/abs/2512.14692)) | **Field-Free Open-Surface Topology + Native Multi-Channel PBR + Multi-View Feature/Material Eval (`DINOv2`, `CLIP`, `LPIPS`)** | Sets our `high-poly` character generation bar (separate open surfaces for thin capes/spiky hair + BaseColor/Roughness/Metallic/Opacity maps on Colab `L4`/`A100`) and guides our multi-view `DINOv2`/`CLIP` likeness, delighted-albedo `LPIPS`, and `>= 2.5x` face-to-body UV texel density checks. |
| ***Make-It-Animatable: An Efficient Framework for Authoring Animation-Ready 3D Characters*** (Guo et al., CVPR 2025 Highlight — [arXiv:2411.18197](https://arxiv.org/abs/2411.18197)) | **Canonical Pose Reset + Standardized Humanoid Skeleton & Finger Skinning (`MIT`)** | Used as our primary `<1s` Colab humanoid auto-rigger for cape-free body + head + finger meshes (`_tools/colab/`) and defines our canonical rest-pose normalization check so SMPL/Mixamo animations retarget cleanly without shoulder twisting. |
| ***World-Grounded Human Motion Recovery via Gravity-View Coordinates*** (`GVHMR`, Yang et al., SIGGRAPH Asia 2024 — [arXiv:2409.06662](https://arxiv.org/abs/2409.06662)) | **Gravity-View World-Space Trajectory Recovery + Root-Trajectory Stability (`RTE`)** | Used as our Colab video-to-3D mocap extractor (`pipelines/3d-animate/`) for 3D gameplay / martial arts reference videos and defines our drift-free root-trajectory & ground-contact lock checks during headless Blender retargeting. |

> **Current status:** Tier-1 deterministic Raylib/rig/socket/animation contracts, Tier-2 fresh-context Vision Judge rubrics, continuous SOTA RLVR reward functions (`_tools/rlvr_rewards.py`), automated headless Colab GPU lanes (`Hunyuan3D-2.1`, `TRELLIS.2`, `Make-It-Animatable`, `MoMask`, `GVHMR`, `HY-Motion 1.0`), analytical 2-bone Soft-IK retargeting (`_tools/blender/retarget_motion.py`), and Phase 2 PyTorch **GRPO + LoRA** post-training (`_tools/colab/train_momask_grpo.py`) are all live and benchmarked below.

---

## Empirical Case Study: End-to-End 3D RLVR & PyTorch GRPO+LoRA

To test whether embedding verifiable 3D/physics rewards directly into the ICM improves both **inference pipelines** and **model weights**, we benchmarked a full `high-poly` anime swordsman (`Yami Sukehiro` + katana + samurai bamboo stand + dojo) on Google AI Ultra Colab (`NVIDIA T4 --high-mem`, **`2.26 CU` total spend** = `2.14 CU` modular generation/rig/motion + `0.12 CU` PyTorch GRPO+LoRA training).

### 1. Asset & Neural Rigging Progression (`v1` → `v2`)

| Stage | Checks Passed | `gated_reward` | Key Measured Metrics (Honest / Unfiltered) |
| :--- | :---: | :---: | :--- |
| **v1 Monolithic + Heuristic Rig** | `33 / 35` (**FAIL**) | `0.000` | Thigh gap `0.009H` (FAIL), Face/Body UV `1.01×` (FAIL), LBS stress `R_mo = 0.724` |
| **v2 Modular Head+Hair + Body** | `21 / 21` (**PASS**) | `0.990` | Face/Body UV **`4.98×`**, thigh gap **`0.051H`**, skin delta `0.007` *(minor neck seam & blocky hands remain)* |
| **v2 `Make-It-Animatable` Rig (`0.96s` T4)** | `36 / 36` (**PASS**) | `0.970` | `52` Raylib bones + `4` sockets, `0.0%` leg bleed, LBS stress **`R_mo = 0.928`** (`p99 = 1.34×`) |

### 2. Phase 2 PyTorch GRPO + LoRA Motion Post-Training (`MoMask`)

We froze `MoMask`'s VQ-VAE, CLIP encoder, and Residual Transformer, injected **27 LoRA layers (`r=8, alpha=16`, `249,856 / 163.6M = 0.15%` trainable)** into `MaskTransformer`, and optimized discrete masked token log-probabilities with **GRPO** ($G=8$, exact dropout-free KL vs. frozen base policy) driven directly by `_tools/rlvr_rewards.py`.

| Policy (Raw 20fps Neural Output, Held-Out Seeds `42/108/777`) | Target `v_slip` (`<=0.35`) | Target `p98_jerk` (`<=180`) | Target `hand_span` | Unseen `v_slip` | Unseen `p98_jerk` | Unseen Hard Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BEFORE: Base `MoMask` (Step 0)** | `0.401 m/s` (FAIL) | `459.7 m/s³` (FAIL) | `2.47 m` | `0.186 m/s` | `656.4 m/s³` (FAIL) | `0 / 3` (`0%`) |
| **AFTER: GRPO+LoRA Run 1 (`30` steps, `0.05 CU`)** | **`0.152 m/s`** (**-62%**) | **`343.1 m/s³`** (**-25%**) | **`1.19 m`** | `0.179 m/s` | `738.2 m/s³` | `0 / 3` (`0%`) |
| **AFTER: GRPO+LoRA Run 2 (`80` steps, `0.07 CU`)** | **`0.094 m/s`** (**-77%**) | **`254.0 m/s³`** (**-45%**) | `0.52 m`* | **`0.061 m/s`** (**-68%**) | **`252.6 m/s³`** (**-62%**) | **`1 / 3` (`33%`)** |

| Retargeted Blender 5.3 Clip (30fps Cubic + 2-Bone Soft-IK, Seed `42`) | Checks | `v_slip` | `p98_jerk` | `min_y` | `motion_reward` | **`gated_reward`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BEFORE (Base `MoMask` s42 + 2-Bone Soft-IK)** | `46 / 46` | `0.228 m/s` | `119.6 m/s³` | `+0.010 m` | `0.777` | `0.928` |
| **AFTER Run 1 (GRPO+LoRA Target s42 + 2-Bone Soft-IK)** | `46 / 46` | **`0.204 m/s`** | **`62.9 m/s³`** (**-47%**) | `+0.013 m` | **`0.831`** | **`0.940`** |
| **AFTER Run 2 (GRPO+LoRA Unseen s108 + 2-Bone Soft-IK)** | `46 / 46` | **`0.000 m/s`** | **`34.2 m/s³`** (**-71%**) | `+0.043 m` | **`0.985`** | **`0.973`** |

![GRPO+LoRA Training Curves](docs/media/grpo_training_curves.png)

### 3. Visual BEFORE vs. AFTER Dojo Scene (Identical Locked Camera)

| BEFORE: Base `MoMask` (Pre-RLVR) + 2-Bone Soft-IK | AFTER: GRPO+LoRA (30-Step Pareto) + 2-Bone Soft-IK |
| :---: | :---: |
| ![BEFORE Scene GIF](docs/media/scene_before.gif) | ![AFTER Scene GIF](docs/media/scene_after.gif) |

![BEFORE vs AFTER Keyframe Strip](docs/media/before_vs_after_scene.jpg)

### Key Research Takeaways (Including Honest Failure Modes)

1. **Binary-Gated GRPO Zero-Gradient Plateau:** All 3 raw base `MoMask` seeds failed the `180 m/s³` jerk gate (`gated_reward = 0.0`, `std = 0` → `grpo_advantage = 0.0`). Training required a continuous soft-curriculum physics reward plus a hard-pass bonus so early rollouts carried useful gradients.
2. **20fps Linear Resampling Amplifies Jerk `3.375×`:** Resampling 20fps linear glTF keyframes at 30fps creates corners amplified by $(30/20)^3$ in 3rd-derivative jerk. Switching `_tools/blender/retarget_motion.py` to 30fps Catmull-Rom cubic resampling + $C^\infty$ Soft-IK leg foot-locking dropped retargeted jerk from `659.6 → 119.6 m/s³` (base) and `62.9 / 34.2 m/s³` (GRPO+LoRA).
3. **Physics-vs-Amplitude Specification Gaming (`*`):** By step 80, pure physics rewards (`v_slip` + `jerk`) generalized cleanly to an unseen samurai prompt (`-68%` skating, `-62%` jerk, first raw hard-gate pass), **but compressed swing amplitude (`hand_span: 2.47m → 0.52m`, right at our `0.55m` energy floor)** — visibly seen in the tighter guard follow-through in `AFTER`. **Next milestone:** add a semantic CLIP/TMR text-motion alignment term (`SSAE`) alongside physics rewards so GRPO preserves full dramatic sword arcs while eliminating skating and jerk.

---

## Quick Start

### Prerequisites
- Python `3.12+` and [`uv`](https://docs.astral.sh/uv/)
- **Blender 5.3+** on `PATH` (for 3D generation, normalization, validation, and turntable rendering)

### Setup
```bash
git clone <your-repo-url>
cd asset_factory
uv sync
```

Verify your environment and factory checks:
```bash
uv run pytest -v
```

### Using It With an AI Agent
1. Open this repository with your AI coding agent (it reads [AGENTS.md](AGENTS.md) automatically).
2. *(Optional)* Drop inspiration or reference images into `references/`.
3. Ask the agent what you want to build, for example:
   - *"Create a low-poly heavy-plate knight character and a separate curved greatsword weapon based on `references/my-sword.webp`."*
   - *"Here is a screenshot in `references/dungeon.png` — break this scene into a full pack of modular environment pieces, props, items, and enemies."*
   - *"Explain how `asset_factory` works and what profiles are available."*
4. Review and approve the generated brief(s) at the `01_brief` kickoff gate, then let the agent build, iterate, validate, and export your Raylib-ready packages under `exports/<profile>/<id>/`.

---

## Repository Layout

| Path | Purpose |
|---|---|
| [AGENTS.md](AGENTS.md) | Agent entry point and task routing rules |
| [studio/CONTEXT.md](studio/CONTEXT.md) | Conversational Creative Director & multi-asset pack orchestration |
| [CONTEXT.md](CONTEXT.md) | Umbrella map for `3d-model` and `2d-asset` pipelines |
| [_shared/CONTEXT.md](_shared/CONTEXT.md) | Target profiles (`default-lowpoly`, `raylib-retro`), Raylib specs, rubrics & JSON schemas |
| `_templates/` | Blank `asset-3d`, `asset-2d`, and `pack` scaffolds |
| `_tools/` | Blender 5.3 wrapper/tools, 2D processor, GLTF/3D/2D validators, eval gate, exporter |
| [evals/CONTEXT.md](evals/CONTEXT.md) | Golden fixtures, judge calibration sheets, studio acceptance cases & benchmarks |
| [references/README.md](references/README.md) | Drop-in folder for your reference/inspiration images *(contents gitignored)* |
| [assets/README.md](assets/README.md) | Per-asset working production folders *(contents gitignored)* |
| [packs/README.md](packs/README.md) | Multi-asset pack records *(contents gitignored)* |
| [exports/README.md](exports/README.md) | Verified Raylib-ready deliverables (`<id>.glb`/`.png`, `preview.png`, `manifest.json`) *(contents gitignored)* |
| [TODO.md](TODO.md) | Roadmap for v2+ capabilities |

---

## Profiles

- **`default-lowpoly`** ([_shared/profiles/default-lowpoly.toml](_shared/profiles/default-lowpoly.toml)): Stylized low-poly PBR (`<= 1,500` tris props, `<= 5,000` tris characters, `<= 3,000` tris environment, POT textures up to `512px`/`1024px`).
- **`high-poly`** ([_shared/profiles/high-poly.toml](_shared/profiles/high-poly.toml)): High-fidelity game PBR (`<= 35,000` tris characters, `<= 2048px` POT textures, full `[rlvr_gates]` mesh/rig/motion physics oracle).
- **`raylib-retro`** ([_shared/profiles/raylib-retro.toml](_shared/profiles/raylib-retro.toml)): PS1/retro crisp budgets (`<= 600` tris props, `<= 1,800` tris characters, `128px`/`256px` textures, POT sprites).

---

## Roadmap

See [TODO.md](TODO.md) for upcoming studio capabilities:
1. **Rigging & Sockets** (`extensions.rig`, `extensions.sockets`)
2. **Animations** (`extensions.animations`)
3. **Levels of Detail — LODs** (`extensions.lods`)
4. **Colab Offloading** (optional remote GPU generation lane)
5. **Audio & Sound Effects** (3rd pipeline for cohesive game SFX & ambience)
