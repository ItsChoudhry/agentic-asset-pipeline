# Google AI Ultra Colab Neural 3D Sculpt Lane (`colab-gen3d`)

Use this lane for **high-fidelity organic characters, creatures, and detailed sculpted props** (`high-poly` or detailed stylized profiles) where neural image-to-3D sculpting (`Hunyuan3D-2.1`) produces dramatically cleaner anatomy, faces, hands, and cloth folds than procedural `bpy` math. Use [lane-bpy.md](lane-bpy.md) for exact-dimension weapons, articulated props, modular environments, and low-poly assets.

## Prerequisites (100% Prompt-and-Go on Google AI Ultra — Zero Paid APIs)

1. Install Google's official headless Colab CLI once:
   ```bash
   uv tool install google-colab-cli
   ```
2. Complete one-time Google AI Ultra OAuth sign-in (`colab sessions`), then verify:
   ```bash
   uv run python _tools/gen3d_client.py --check
   ```
*(Optional interactive notebook fallback: open `_tools/colab/hunyuan3d_worker.ipynb` in a browser, run Cells 1–3, and save its tunnel via `--save-config <URL> <KEY>`.)*

## Input Reference Image Rules (Critical for Clean Rigging & Hands)

- Provide a **single clean front-facing neutral A-pose** PNG/JPG (`assets/<id>/01_brief/concept.png` or curated `01_brief/inspos/`):
  - Arms angled cleanly 30°–45° away from torso (no hands resting on hips or touching thighs).
  - Legs separated shoulder-width apart (clear gap between inner thighs/boots).
  - No held weapon/props intersecting the body or obscuring hands; clean solid/neutral background.

## Execution Steps

1. **Generate raw sculpted PBR mesh headlessly on Colab A100** (`BypassSandbox: true`; auto-provisions VM, uploads image, runs `_tools/colab/run_hunyuan3d_job.py`, downloads GLB, and auto-tears down VM to protect compute units):
   ```bash
   uv run python _tools/gen3d_client.py \
     --image assets/<id>/01_brief/concept.png \
     --out assets/<id>/02_generate/raw_unrigged.glb \
     --gpu A100 --face-count 32000 --octree-resolution 384
   ```
   *(Multi-asset packs: pass `--batch <manifest.json>` to sculpt an entire pack back-to-back on ONE warm A100; pass `--keep-alive` to keep a session warm across retries and `--teardown` when finished.)*
2. **Auto-retopo, landmark-fit auto-rig & socket locally in Blender 5.3** (`BypassSandbox: true`):
   ```bash
   _tools/run_blender.sh --python _tools/blender/autorig_3d.py -- \
     --input assets/<id>/02_generate/raw_unrigged.glb \
     --output assets/<id>/02_generate/raw.glb \
     --rig humanoid --target-height <m> --max-tris 33000 --yaw-deg 0 --sockets standard \
     --meta-out assets/<id>/02_generate/autorig_meta.json
   ```
   *(Use `--rig none --sockets none` for static props; adjust `--yaw-deg 90|-90|180` if the raw sculpt is not facing `+Z` forward.)*
3. **Inspect & gate `02_generate`** via `_tools/blender/inspect_raw.py` as usual, then continue directly into `03_normalize` -> `04_eval` (checking `rig_eval_sheet.png` joint alignment and stress poses!) -> `05_export`.
