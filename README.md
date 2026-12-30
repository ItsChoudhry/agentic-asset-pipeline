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
02_generate   → Local procedural Blender 5.3 (`local-bpy`) OR headless Colab GPU (`Hunyuan3D-2.1` / `TRELLIS.2` / `Make-It-Animatable` / `MoMask`)
   │
   ▼
03_normalize  → Scale, pivot (`bottom-center`), applied transforms, normals, UVs, POT textures (`03_process` for 2D)
   │
   ▼
04_eval       → Deterministic Raylib/glTF + RLVR physics oracle (up to 46 3D/rig/anim checks; 4 2D checks) + fresh-context Vision Judge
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
| ***Skin Tokens: A Learned Compact Representation for Unified Autoregressive Rigging*** (`TokenRig`, Zhang et al., 2026 — [arXiv:2602.04805](https://arxiv.org/abs/2602.04805)) | **4-Term GRPO Geometric Rigging Rewards ($R_{vj}, R_{vk}, R_{sc}, R_{mo}$)** | Implemented in `_tools/rlvr_rewards.py` + `_tools/blender/validate_3d.py` as both binary gates and scalar rewards (`R_vk`, `R_vj`, `R_sc` bleed, vectorized NumPy LBS `R_mo`). |
| ***HY-Motion 1.0: Scaling Flow Matching Models for Text-To-Motion Generation*** (Wen et al., 2025 — [arXiv:2512.23464](https://arxiv.org/abs/2512.23464)) | **Structured Semantic Alignment Evaluation (`SSAE`) + Flow-GRPO Physical Plausibility Penalties** | Implemented in `_tools/rlvr_rewards.py`, `_shared/evals/3d-anim-rubric.md`, and `_tools/colab/train_momask_grpo.py`: deterministic **foot skating ($v_{\text{slip}}$)**, **ground penetration ($v_{\text{gpen}}$)**, jerk smoothness, and joint-limit rewards driving both QA and PyTorch GRPO. |
| ***Native and Compact Structured Latents for 3D Generation*** (`TRELLIS.2` / `O-Voxel`, Xiang et al., 2025 — [arXiv:2512.14692](https://arxiv.org/abs/2512.14692)) | **Field-Free Open-Surface Topology + Native Multi-Channel PBR + Multi-View Feature/Material Eval (`DINOv2`, `CLIP`, `LPIPS`)** | Sets our `high-poly` character generation bar (separate open surfaces for thin capes/spiky hair + BaseColor/Roughness/Metallic/Opacity maps on Colab `L4`/`A100`) and guides our multi-view `DINOv2`/`CLIP` likeness, delighted-albedo `LPIPS`, and `>= 2.5x` face-to-body UV texel density checks. |
| ***Make-It-Animatable: An Efficient Framework for Authoring Animation-Ready 3D Characters*** (Guo et al., CVPR 2025 Highlight — [arXiv:2411.18197](https://arxiv.org/abs/2411.18197)) | **Canonical Pose Reset + Standardized Humanoid Skeleton & Finger Skinning (`MIT`)** | Used as our primary `<1s` Colab humanoid auto-rigger for cape-free body + head + finger meshes (`_tools/colab/`) and defines our canonical rest-pose normalization check so SMPL/Mixamo animations retarget cleanly without shoulder twisting. |
| ***World-Grounded Human Motion Recovery via Gravity-View Coordinates*** (`GVHMR`, Yang et al., SIGGRAPH Asia 2024 — [arXiv:2409.06662](https://arxiv.org/abs/2409.06662)) | **Gravity-View World-Space Trajectory Recovery + Root-Trajectory Stability (`RTE`)** | Used as our Colab video-to-3D mocap extractor (`pipelines/3d-animate/`) for 3D gameplay / martial arts reference videos and defines our drift-free root-trajectory & ground-contact lock checks during headless Blender retargeting. |

> **Current status:** Tier-1 deterministic Raylib/rig/socket/animation contracts, Tier-2 fresh-context Vision Judge rubrics, continuous SOTA RLVR reward functions (`_tools/rlvr_rewards.py`), automated headless Colab GPU lanes (`Hunyuan3D-2.1`, `TRELLIS.2`, `Make-It-Animatable`, `MoMask`, `GVHMR`, `HY-Motion 1.0`), analytical 2-bone Soft-IK retargeting (`_tools/blender/retarget_motion.py`), and Phase 2 PyTorch **GRPO + LoRA** post-training (`_tools/colab/train_momask_grpo.py`) are all live and benchmarked below.

---

## Empirical Case Study: End-to-End 3D RLVR & PyTorch GRPO+LoRA

To test whether embedding verifiable 3D/physics rewards directly into the ICM improves both **inference pipelines** and **model weights**, we benchmarked a full `high-poly` anime swordsman (`Yami Sukehiro` + katana + samurai bamboo stand + dojo) plus a **50-prompt zero-overlap generalization benchmark** ([motion_rlvr_50.json](evals/benchmarks/motion_rlvr_50.json)) on Google AI Ultra Colab (`NVIDIA T4 --high-mem`, **`2.55 CU` total spend** across the entire study).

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

### 3. Controlled 4-Way Ablation & 50-Prompt Generalization (`0.29 CU`, `264s` on T4)

To address statistical rigor, OOD forgetting, $\beta_{\text{KL}}$ sensitivity, multi-seed variance, and amplitude collapse, we trained 4 fresh LoRA policies (`60` steps × `G=8` = `480` rollouts each on 16 prompts) and evaluated on **50 strictly held-out prompts** (`25` unseen combat + `25` OOD general locomotion, zero train/eval overlap; Mean ± Std):

| Condition (`_tools/colab/run_rlvr_ablation_suite.py`) | Combat (25) `v_slip` | Combat (25) `p98_jerk` | Combat `lat_cos` | OOD (25) `v_slip` | OOD (25) `lat_cos` | `span_ratio` (50) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`base` (Pretrained `MoMask`, Step 0)** | `0.235 ± 0.097` | `753.3 ± 304.5` | `1.000` | `0.194 ± 0.138` | `1.000` | `0.98 ± 0.10` |
| **`phys_only_kl002` (Physics only, $\beta=0.02$)** | **`0.200 ± 0.092`** (**-15%**) | **`653.9 ± 225.5`** (**-13%**) | `0.818` *(drift)* | **`0.186 ± 0.129`** | `0.975` | `0.93 ± 0.25` |
| **`phys_sem_kl005_s42` (Phys + Sem, $\beta=0.05$, seed 42)** | `0.222 ± 0.102` (-6%) | `703.5 ± 223.9` (-7%) | **`0.892`** | `0.190 ± 0.137` | `0.970` | `0.93 ± 0.24` |
| **`phys_sem_kl005_s2025` (Phys + Sem, $\beta=0.05$, seed 2025)** | `0.212 ± 0.091` (-10%) | `819.7 ± 314.3` *(+9%)* | `0.876` | **`0.185 ± 0.130`** | `0.977` | `0.93 ± 0.21` |
| **`phys_sem_kl020_s42` (Phys + Sem, $\beta=0.20$, high KL)** | `0.255 ± 0.121` | `762.7 ± 297.1` | `0.852` | `0.209 ± 0.148` | **`0.989`** | **`0.99 ± 0.18`** |

![4-Way GRPO+LoRA Ablation Pareto & Generalization](docs/media/rlvr_ablation_pareto.png)

### 4. Honest Visual Reality Check (Why Passing Metrics != Good Assets)

> [!WARNING]
> **Negative Visual Result — Reported At Face Value:**
> Despite moving scalar physics metrics in the right direction (`v_slip: -15% to -77%`, `p98_jerk: -13% to -62%`) and passing `36/36` rig checks and `46/46` animated glTF checks, **the neural/RLVR pipeline did NOT yet produce a visually usable character or sword-slash animation**:
> - **Animation failure:** `MoMask` (trained on HumanML3D everyday motions) generated weak forward-thrust/guard poses rather than a clean diagonal sword slash that actually cuts the bamboo. Under physics-only GRPO, it compressed swing amplitude (`hand_span: 2.47 m → 0.52 m`), and retargeting thin-SMPL motions onto a muscular anime mesh caused severe **arm, torso, and weapon clipping**.
> - **Character likeness failure:** Even though our v2 modular `Hunyuan3D-2.1` character passed `36/36` automated mesh/texture/rig checks (`4.98×` face UV ratio, `gated_reward = 0.970`), **the face texture is still visibly distorted/unclean, the neck seam is rough, and the hands are blocky**.
> - **Takeaway:** Verifiable geometric/physics RLVR rewards (`R_vk`, `R_vj`, `R_sc`, `R_mo`, `v_slip`, `p98_jerk`) are **necessary but not sufficient** — an asset can clear every deterministic metric and improve GRPO reward curves while still looking broken visually compared to hand-authored choreography and target references.

![Honest Visual Reality Check: Reference vs Choreo vs Neural RLVR](docs/media/honest_visual_comparison.jpg)

### Key Research Takeaways

1. **Binary-Gated GRPO Zero-Gradient Plateau:** All 3 raw base `MoMask` seeds failed the `180 m/s³` jerk gate (`gated_reward = 0.0`, `std = 0` → `grpo_advantage = 0.0`). Training required a continuous soft-curriculum physics reward plus a hard-pass bonus so early rollouts carried useful gradients.
2. **Physics-vs-Semantic Tradeoff & Zero OOD Forgetting:** On 25 unseen combat prompts, `phys_only_kl002` achieved the largest broad physics gain (`-15%` skating, `-13%` jerk) with **no OOD degradation on 25 general locomotion prompts** (`lat_cos = 0.975`), while dropping combat latent similarity to `0.818`. Adding a reference-anchored semantic/kinetic reward (`phys_sem_kl005`) restored combat `lat_cos` to `0.892`, while $\beta_{\text{KL}}=0.20$ over-regularized back to base.
3. **Why Current Evals Missed Visual Failure (Next Oracle Upgrades):** Our deterministic suite had **no dense 3D self-collision (mesh-vs-mesh penetration) check**, **no 2D/3D facial-likeness (`DINOv2`/`ArcFace`) gate**, and **no task-level choreography check** (did the blade actually intersect the bamboo target cleanly?). Additionally, multi-seed GRPO showed real jerk variance (`703.5` vs `819.7 m/s³`) from single-step random-mask ELBO log-probs, and the frozen 20fps VQ-VAE puts a hard floor on raw neural smoothness (`hard_pass = 2–4%`).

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
| [CONTEXT.md](CONTEXT.md) | Umbrella map for `3d-model`, `3d-animate`, and `2d-asset` pipelines |
| [_shared/CONTEXT.md](_shared/CONTEXT.md) | Target profiles (`default-lowpoly`, `high-poly`, `raylib-retro`), Raylib specs, rubrics & JSON schemas |
| `_templates/` | Blank `asset-3d`, `asset-2d`, `pack`, and `scene` scaffolds |
| `_tools/` | Blender 5.3 tools, RLVR oracle (`rlvr_rewards.py`), Colab GPU & GRPO trainers, validators, exporter |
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

## Next Research & Studio Milestones

See [TODO.md](TODO.md) for the full backlog. Active next steps:
1. **Exact Trajectory-Level GRPO + Pretrained Semantic Alignment (`TMR`/`CLIP`)**: Replace single-step random-mask ELBO log-probs with full unmasking-trajectory gradients and add HumanML3D FID / R-Precision evaluation.
2. **Levels of Detail (`LODs`)**: Automated multi-LOD glTF chains (`extensions.lods`).
3. **Audio & Sound Effects**: 3rd pipeline for cohesive game SFX & ambience.
