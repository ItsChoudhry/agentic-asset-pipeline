# Asset Factory — A Negative Result in 3D RLVR & Neural Game-Asset Pipelines

**An honest failed-research report** investigating whether embedding verifiable 3D/physics RL rewards (**`3D RLVR`** + PyTorch **`GRPO + LoRA`**) and open-weights neural models (`Hunyuan3D-2.1`, `Make-It-Animatable`, `MoMask`) into an eval-gated game-asset pipeline can outperform hand-authored procedural 3D assets.

**Short answer: it failed visually.** Across a `2.55 CU` Google Colab (`NVIDIA T4`) research run, our deterministic reward oracle and PyTorch `GRPO + LoRA` post-training moved every scalar metric in the right direction — clearing **`36/36`** rig checks, **`46/46`** animated glTF checks, cutting foot skating up to **`-77%`**, and showing **zero OOD forgetting** on a 50-prompt zero-overlap ablation. Yet when rendered side by side against our pre-research procedural scene and game references, **the neural + RLVR pipeline looked objectively worse**: broken neck/collar seams, distorted close-up faces, severe arm/prop clipping, and a sword swing that never even hits the target.

This repository preserves the complete Raylib-first asset studio, deterministic Blender 5.3 oracle, Colab `GRPO + LoRA` training & ablation harnesses, and unfiltered negative results as a public post-mortem on **Goodhart's Law in 3D RLVR**.

---

## The Negative Result at a Glance

| Pipeline Variant | Automated Gate Score | Measured Metrics | Actual Visual Outcome (Unfiltered) |
| :--- | :---: | :--- | :--- |
| **1. Pre-Research Procedural (`v1`)** *(Hand-built Blender mesh + DSL choreo)* | `33 / 35` (**FAIL** on high-poly UV/gap rules) | Zero neural 3D / zero RL spend | **Works as a scene:** katana aligned in hand, cuts bamboo #1–#2, sticks on #3, dark-magic flare, diagonal screen split, clean silhouette. |
| **2. Neural Mesh + Auto-Rig in Same Scene (`v2`)** *(`Hunyuan3D-2.1` + `Make-It-Animatable`)* | **`36 / 36` (PASS)** | Face/Body UV `4.98×`, `0.0%` leg bleed, LBS `R_mo = 0.928`, `gated = 0.970` | **Higher mesh density, broken seams:** same aligned katana & bamboo cut, but exposed brown neck-collar hole, head folds backward on authored rigs, splotchy shoulder seams, blocky hands. |
| **3. Full Neural Stack + GRPO RLVR** *(`MoMask` + PyTorch `GRPO+LoRA` + 2-Bone Soft-IK)* | **`46 / 46` (PASS)** | `v_slip` **`-77%`** target / **`-15%`** unseen combat, `0` OOD forgetting, `gated = 0.973` | **Best numbers, worst visual:** pokes sword toward the floor instead of slicing bamboo, clips arms/weapon through torso, rough neural face texture. |

![Honest Visual Reality Check: Reference vs Choreo vs Neural RLVR](docs/media/honest_visual_comparison.jpg)

---

## Research Hypothesis & Techniques Tested

We hypothesized that embedding frontier RLVR rewards directly into an **Interpretable Context Methodology (ICM)** (`_shared/evals/`, `_tools/rlvr_rewards.py`, `_tools/blender/validate_3d.py`, `evals/`) would turn headless Blender 5.3 + deterministic validators into a **Verifiable 3D Reward Oracle** capable of (1) keeping AI coding agents honest, (2) driving `Best-of-N` neural generation on Colab, and (3) post-training motion models via PyTorch `GRPO + LoRA`.

### Papers & Exact Techniques Implemented

| Paper | Exact Technique Borrowed | Where Implemented in `asset_factory` |
| :--- | :--- | :--- |
| ***Are We Ready for RL in Text-to-3D Generation?*** (`AR3D-R1` / `Hi-GRPO`, Zhang et al., CVPR 2026 — [arXiv:2512.10949](https://arxiv.org/abs/2512.10949)) | Coarse-to-fine stage-specific reward ensembles + LMM feedback + group-relative rollout ranking | `_shared/evals/3d-rubric.md`, `_tools/rlvr_rewards.py`, `_tools/motion_client.py` |
| ***Skin Tokens: Unified Autoregressive Rigging*** (`TokenRig`, Zhang et al., 2026 — [arXiv:2602.04805](https://arxiv.org/abs/2602.04805)) | 4-term geometric rigging rewards ($R_{vj}, R_{vk}, R_{sc}, R_{mo}$ LBS stress) | `_tools/rlvr_rewards.py`, `_tools/blender/validate_3d.py` |
| ***HY-Motion 1.0: Scaling Flow Matching for Text-To-Motion*** (Wen et al., 2025 — [arXiv:2512.23464](https://arxiv.org/abs/2512.23464)) | Structured Semantic Alignment Eval (`SSAE`) + foot skating ($v_{\text{slip}}$), ground penetration ($v_{\text{gpen}}$), jerk & joint-limit penalties | `_tools/rlvr_rewards.py`, `_shared/evals/3d-anim-rubric.md`, `_tools/colab/train_momask_grpo.py` |
| ***Native and Compact Structured Latents for 3D Generation*** (`TRELLIS.2` / `O-Voxel`, Xiang et al., 2025 — [arXiv:2512.14692](https://arxiv.org/abs/2512.14692)) | Open-surface topology, multi-channel PBR, `>= 2.5x` face-to-body UV texel density checks | `_tools/colab/run_trellis2_job.py`, `_shared/profiles/high-poly.toml` |
| ***Make-It-Animatable*** (Guo et al., CVPR 2025 Highlight — [arXiv:2411.18197](https://arxiv.org/abs/2411.18197)) | `<1s` canonical-pose humanoid auto-rigging & finger skinning (`MIT`) | `_tools/colab/run_rig_job.py`, `_tools/blender/finalize_neural_rig.py` |
| ***World-Grounded Human Motion Recovery*** (`GVHMR`, Yang et al., SIGGRAPH Asia 2024 — [arXiv:2409.06662](https://arxiv.org/abs/2409.06662)) | Gravity-view root-trajectory stability & ground-contact locks during retargeting | `_tools/blender/retarget_motion.py` |

---

## Quantitative Results (Why the Charts Looked Green While the Visuals Failed)

Every experiment ran on Google AI Ultra Colab (`NVIDIA T4 --high-mem`) for **`2.55 CU` total spend** (`2.14 CU` 3D/rig/motion generation, `0.12 CU` GRPO Runs 1–2, `0.29 CU` 4-way 50-prompt ablation).

### 1. Static Mesh & Neural Rigging Progression (`v1` → `v2`)

| Stage | Checks Passed | `gated_reward` | Measured Metrics |
| :--- | :---: | :---: | :--- |
| **v1 Monolithic + Heuristic Rig** | `33 / 35` (**FAIL**) | `0.000` | Thigh gap `0.009H` (FAIL), Face/Body UV `1.01×` (FAIL), LBS stress `R_mo = 0.724` |
| **v2 Modular Head+Hair + Body** | `21 / 21` (**PASS**) | `0.990` | Face/Body UV **`4.98×`**, thigh gap **`0.051H`**, skin delta `0.007` *(visible neck seam & blocky hands remained)* |
| **v2 `Make-It-Animatable` Rig (`0.96s` T4)** | `36 / 36` (**PASS**) | `0.970` | `52` Raylib bones + `4` sockets, `0.0%` leg bleed, LBS stress **`R_mo = 0.928`** (`p99 = 1.34×`) |

### 2. Phase 2 PyTorch GRPO + LoRA Motion Post-Training (`MoMask`)

We froze `MoMask`'s VQ-VAE, CLIP encoder, and Residual Transformer, injected **27 LoRA layers (`r=8, alpha=16`, `249,856 / 163.6M = 0.15%` trainable)** into `MaskTransformer`, and optimized discrete masked token log-probabilities with **GRPO** ($G=8$, exact dropout-free KL vs. frozen base policy) driven directly by `_tools/rlvr_rewards.py`.

| Policy (Raw 20fps Neural Output, Held-Out Seeds `42/108/777`) | Target `v_slip` (`<=0.35`) | Target `p98_jerk` (`<=180`) | Target `hand_span` | Unseen `v_slip` | Unseen `p98_jerk` | Unseen Hard Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BEFORE: Base `MoMask` (Step 0)** | `0.401 m/s` (FAIL) | `459.7 m/s³` (FAIL) | `2.47 m` | `0.186 m/s` | `656.4 m/s³` (FAIL) | `0 / 3` (`0%`) |
| **AFTER: GRPO+LoRA Run 1 (`30` steps, `0.05 CU`)** | **`0.152 m/s`** (**-62%**) | **`343.1 m/s³`** (**-25%**) | `1.19 m` | `0.179 m/s` | `738.2 m/s³` | `0 / 3` (`0%`) |
| **AFTER: GRPO+LoRA Run 2 (`80` steps, `0.07 CU`)** | **`0.094 m/s`** (**-77%**) | **`254.0 m/s³`** (**-45%**) | `0.52 m`* | **`0.061 m/s`** (**-68%**) | **`252.6 m/s³`** (**-62%**) | **`1 / 3` (`33%`)** |

*\*Notice the classic reward-hacking signal in Run 2: cutting `v_slip` by 77% collapsed sword swing amplitude (`hand_span: 2.47 m → 0.52 m`).*

| Retargeted Blender 5.3 Clip (30fps Cubic + 2-Bone Soft-IK, Seed `42`) | Checks | `v_slip` | `p98_jerk` | `min_y` | `motion_reward` | **`gated_reward`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BEFORE (Base `MoMask` s42 + 2-Bone Soft-IK)** | `46 / 46` | `0.228 m/s` | `119.6 m/s³` | `+0.010 m` | `0.777` | `0.928` |
| **AFTER Run 1 (GRPO+LoRA Target s42 + 2-Bone Soft-IK)** | `46 / 46` | **`0.204 m/s`** | **`62.9 m/s³`** (**-47%**) | `+0.013 m` | **`0.831`** | **`0.940`** |
| **AFTER Run 2 (GRPO+LoRA Unseen s108 + 2-Bone Soft-IK)** | `46 / 46` | **`0.000 m/s`** | **`34.2 m/s³`** (**-71%**) | `+0.043 m` | **`0.985`** | **`0.973`** |

![GRPO+LoRA Training Curves](docs/media/grpo_training_curves.png)

### 3. Controlled 4-Way Ablation & 50-Prompt Generalization (`0.29 CU`, `264s` on T4)

To test $\beta_{\text{KL}}$ sensitivity, amplitude preservation, multi-seed variance, and OOD forgetting, we trained 4 fresh LoRA policies (`60` steps × `G=8` = `480` rollouts each on 16 train prompts) and evaluated on **50 strictly held-out prompts** ([motion_rlvr_50.json](evals/benchmarks/motion_rlvr_50.json): `25` unseen combat + `25` OOD general locomotion, zero train/eval overlap; Mean ± Std):

| Condition (`_tools/colab/run_rlvr_ablation_suite.py`) | Combat (25) `v_slip` | Combat (25) `p98_jerk` | Combat `lat_cos` | OOD (25) `v_slip` | OOD (25) `lat_cos` | `span_ratio` (50) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`base` (Pretrained `MoMask`, Step 0)** | `0.235 ± 0.097` | `753.3 ± 304.5` | `1.000` | `0.194 ± 0.138` | `1.000` | `0.98 ± 0.10` |
| **`phys_only_kl002` (Physics only, $\beta=0.02$)** | **`0.200 ± 0.092`** (**-15%**) | **`653.9 ± 225.5`** (**-13%**) | `0.818` *(drift)* | **`0.186 ± 0.129`** | `0.975` | `0.93 ± 0.25` |
| **`phys_sem_kl005_s42` (Phys + Sem, $\beta=0.05$, seed 42)** | `0.222 ± 0.102` (-6%) | `703.5 ± 223.9` (-7%) | **`0.892`** | `0.190 ± 0.137` | `0.970` | `0.93 ± 0.24` |
| **`phys_sem_kl005_s2025` (Phys + Sem, $\beta=0.05$, seed 2025)** | `0.212 ± 0.091` (-10%) | `819.7 ± 314.3` *(+9%)* | `0.876` | **`0.185 ± 0.130`** | `0.977` | `0.93 ± 0.21` |
| **`phys_sem_kl020_s42` (Phys + Sem, $\beta=0.20$, high KL)** | `0.255 ± 0.121` | `762.7 ± 297.1` | `0.852` | `0.209 ± 0.148` | **`0.989`** | **`0.99 ± 0.18`** |

![4-Way GRPO+LoRA Ablation Pareto & Generalization](docs/media/rlvr_ablation_pareto.png)

---

## Post-Mortem: 4 Concrete Reasons the Research Failed Visually

1. **Goodharting Kinematic Rewards Without Task Semantics:** Optimizing `v_slip`, `p98_jerk`, and `min_y` with GRPO works cleanly on paper (and binary-gated GRPO even needed a continuous soft curriculum to escape a `0.0` advantage plateau). But `MoMask` (trained on HumanML3D everyday locomotion) has no concept of *slicing a bamboo target cleanly* — GRPO simply made its weak guard/poke motions smoother and smaller (`hand_span: 2.47 m → 0.52 m`).
2. **Missing Visual & Contact Oracles (`36/36` and `46/46` Missed Obvious Defects):** Our deterministic validator had **no dense 3D mesh-vs-mesh self-collision gate** (arms/katana clipped freely through the muscular anime torso), **no 2D/3D facial-likeness (`DINOv2`/`ArcFace`) hard gate** (distorted neural faces passed `4.98×` UV density checks), and **no task-contact check** (did the blade actually pass through the bamboo?).
3. **Neural Auto-Rig Rest-Pose Axis Mismatch:** `Make-It-Animatable` passed every skin-weight and LBS stress metric (`R_mo = 0.928`, `0.0%` leg bleed), yet when dropped into our authored Dimension Slash choreography, its non-canonical head/neck rest-bone axes folded the head backward behind an exposed brown neck-collar seam.
4. **Frozen 20fps VQ-VAE Floor & Single-Step ELBO Variance:** Multi-seed GRPO runs (`s42` vs. `s2025`) showed real jerk variance (`703.5` vs. `819.7 m/s³`) from single-step random-mask ELBO log-probs, and the frozen 20fps discrete VQ-VAE capped raw neural smoothness (`hard_pass = 2–4%`) until Blender 30fps cubic + Soft-IK post-processing masked it.

---

## Test Models & Scene Media (`docs/media/test-case/`)

All rendered videos, storyboards, and model/rig inspection sheets from the training & evaluation runs are archived under [`docs/media/test-case/`](docs/media/test-case/):

### Scene Videos & Storyboards

| Artifact | Video (`.mp4`) | Storyboard | What It Shows |
| :--- | :---: | :---: | :--- |
| **3-Way Side-by-Side Comparison** | [yami_3way_comparison.mp4](docs/media/test-case/scenes/yami_3way_comparison.mp4) | [honest_visual_comparison.jpg](docs/media/honest_visual_comparison.jpg) | Procedural `v1` vs. Neural Mesh `v2` vs. Full Neural + GRPO RLVR side by side |
| **1. Pre-Research Procedural (`v1`)** | [scene_v1_procedural_choreo.mp4](docs/media/test-case/scenes/scene_v1_procedural_choreo.mp4) | [storyboard_v1_procedural.jpg](docs/media/test-case/scenes/storyboard_v1_procedural.jpg) | Hand-built mesh + DSL choreo (cuts bamboo #1–#2, stuck on #3, dark flare, screen split) |
| **2. Neural Mesh + Choreo (`v2`)** | [scene_v2_neural_choreo.mp4](docs/media/test-case/scenes/scene_v2_neural_choreo.mp4) | [storyboard_v2_neural_choreo.jpg](docs/media/test-case/scenes/storyboard_v2_neural_choreo.jpg) | `Hunyuan3D-2.1` + `Make-It-Animatable` rig in same scene (aligned katana, broken neck seam) |
| **3a. RLVR BEFORE (`MoMask` Base)** | [scene_rlvr_before_base.mp4](docs/media/test-case/scenes/scene_rlvr_before_base.mp4) | [storyboard_rlvr_before_base.png](docs/media/test-case/scenes/storyboard_rlvr_before_base.png) | Pretrained `MoMask` Step 0 + Soft-IK (`46/46` PASS, no bamboo cut) |
| **3b. RLVR AFTER (GRPO Run 1)** | [scene_rlvr_after_run1.mp4](docs/media/test-case/scenes/scene_rlvr_after_run1.mp4) | [storyboard_rlvr_after_run1.png](docs/media/test-case/scenes/storyboard_rlvr_after_run1.png) | PyTorch `GRPO+LoRA` Run 1 (`v_slip -62%`, `p98_jerk -47%`, compressed swing) |
| **3c. RLVR AFTER (50-Prompt `phys_sem`)** | [scene_rlvr_after_phys_sem.mp4](docs/media/test-case/scenes/scene_rlvr_after_phys_sem.mp4) | [storyboard_rlvr_after_phys_sem.png](docs/media/test-case/scenes/storyboard_rlvr_after_phys_sem.png) | 50-prompt ablation `phys_sem_kl005` policy (full span restored, still misses target & clips) |

### Test Models & Rig Sheets

| Asset | Turntable Contact Sheet | Rig Stress Sheet | Notes |
| :--- | :---: | :---: | :--- |
| **Yami Sukehiro (`v1` Monolithic)** | [yami_v1_contact_sheet.jpg](docs/media/test-case/models/yami_v1_contact_sheet.jpg) | [yami_v1_rig_eval.png](docs/media/test-case/models/yami_v1_rig_eval.png) | `33/35` FAIL (`1.01×` face UV, `0.009H` thigh gap, heuristic rig) |
| **Yami Sukehiro (`v2` Modular + MIA)** | [yami_v2_contact_sheet.jpg](docs/media/test-case/models/yami_v2_contact_sheet.jpg) | [yami_v2_rig_eval.png](docs/media/test-case/models/yami_v2_rig_eval.png) | `36/36` PASS (`4.98×` face UV, `R_mo = 0.928`), rough neck seam & close-up face |
| **Yami Katana** | [yami_katana_contact_sheet.png](docs/media/test-case/models/yami_katana_contact_sheet.png) | — | Procedural katana prop (`5,720` tris, `1.28 m`, `socket_grip` + `socket_tip`) |
| **Samurai Bamboo Stand** | [bamboo_stand_contact_sheet.png](docs/media/test-case/models/bamboo_stand_contact_sheet.png) | — | Procedural `tameshigiri` target (`7,740` tris, `1.68 m`) |
| **Dojo Courtyard Map** | [dojo_courtyard_contact_sheet.png](docs/media/test-case/models/dojo_courtyard_contact_sheet.png) | — | Procedural courtyard environment (`18,780` tris, `24 m × 24 m`) |

---

## What Still Works in This Repository

While the end-to-end neural + RLVR experiment failed visually, the underlying **deterministic Raylib-first asset factory & evaluation harness** remains intact and runnable locally:

- **5-stage gated studio** (`01_brief` → `02_generate` → `03_normalize` → `04_eval` → `05_export`) for procedural 3D `.glb` assets (`local-bpy`), deterministic Pose-DSL choreography (`scene_choreo.py`), and 2D `.png` sprites/tiles.
- **Target profiles:** [`default-lowpoly`](_shared/profiles/default-lowpoly.toml), [`high-poly`](_shared/profiles/high-poly.toml), and [`raylib-retro`](_shared/profiles/raylib-retro.toml) (`+Y` up, `+Z` forward, meters, embedded POT textures, zero disallowed glTF extensions).
- **Reproducible RLVR & GRPO code:** All reward functions (`_tools/rlvr_rewards.py`), Colab workers (`_tools/colab/`), the 50-prompt benchmark (`evals/benchmarks/motion_rlvr_50.json`), and plotting scripts (`_tools/plot_rlvr_results.py`).

### Quick Start

Prerequisites: Python `3.12+`, [`uv`](https://docs.astral.sh/uv/), and **Blender 5.3+** on `PATH`.

```bash
git clone https://github.com/ItsChoudhry/asset_factory.git
cd asset_factory
uv sync
uv run pytest -v
```

### Repository Layout

| Path | Purpose |
|---|---|
| [AGENTS.md](AGENTS.md) | Agent entry point and task routing rules |
| [studio/CONTEXT.md](studio/CONTEXT.md) | Conversational Creative Director & multi-asset pack orchestration |
| [CONTEXT.md](CONTEXT.md) | Umbrella map for `3d-model`, `3d-animate`, and `2d-asset` pipelines |
| [_shared/CONTEXT.md](_shared/CONTEXT.md) | Target profiles (`default-lowpoly`, `high-poly`, `raylib-retro`), Raylib specs, rubrics & JSON schemas |
| `_templates/` | Blank `asset-3d`, `asset-2d`, `pack`, and `scene` scaffolds |
| `_tools/` | Blender 5.3 tools, RLVR oracle (`rlvr_rewards.py`), Colab GPU & GRPO trainers, validators, exporter |
| [evals/CONTEXT.md](evals/CONTEXT.md) | Golden fixtures, judge calibration sheets, studio acceptance cases & 50-prompt motion benchmark |
| [references/README.md](references/README.md) | Drop-in folder for reference/inspiration images *(contents gitignored)* |
| [assets/README.md](assets/README.md) | Per-asset working production folders *(contents gitignored)* |
| [packs/README.md](packs/README.md) | Multi-asset pack records *(contents gitignored)* |
| [scenes/README.md](scenes/README.md) | Multi-asset choreographed scenes *(contents gitignored)* |
| [exports/README.md](exports/README.md) | Verified Raylib-ready deliverables (`<id>.glb`/`.png`, `preview.png`, `manifest.json`) *(contents gitignored)* |
| [TODO.md](TODO.md) | Future research & studio backlog |

### What Would Actually Fix This Next

See [TODO.md](TODO.md) for the broader backlog. To turn this negative result into a working neural pipeline would require:
1. **Dense 3D self-collision & target-contact reward terms** (penalizing mesh interpenetration and rewarding blade-through-target geometry directly, not just foot skating).
2. **2D/3D facial-likeness & seam gates** (`DINOv2`/`ArcFace` identity scoring + UV-seam visual rejection) before a mesh can pass `04_eval`.
3. **Trajectory-level GRPO on a combat-capable motion backbone** (`HY-Motion 1.0` / mocap-finetuned flow matching) rather than single-step ELBO updates on HumanML3D `MoMask`.
