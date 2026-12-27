# Asset Factory — TODO / Roadmap

Planned v2+ tasks building on the existing `manifest.json` (`1.0.0`) `extensions` hooks and local Raylib pipelines.

## 1. Rigging & Sockets (`extensions.rig`, `extensions.sockets`)
- [ ] Define Raylib-safe humanoid and prop armature conventions (standard bone naming, max bone count, `<= 4` bone weights per vertex, glTF `skins` rules).
- [ ] Add automated rigging and weight-painting support in the 3D pipeline so character assets export with clean skinned armatures.
- [ ] Author and export named attachment sockets (e.g., `hand_r`, `hand_l`, `back_weapon` parented to rig bones, plus `grip` sockets on weapons) from Blender Empties into `manifest.json -> extensions.sockets`.
- [ ] Extend `_tools/blender/validate_3d.py` and `_tools/validate_gltf.py` to verify skinning and socket transforms.

## 2. Animations (`extensions.animations`)
- [ ] Add a clip authoring / retargeting workflow for baseline game animations (`idle`, `walk`, `run`, `attack`) targeting rigged characters.
- [ ] Enable controlled glTF animation export for rigged characters while keeping static props/environments animation-free.
- [ ] Validate exported clips against Raylib's `LoadModelAnimations` constraints and populate `manifest.json -> extensions.animations` (clip name, duration, loop flag).

## 3. Levels of Detail — LODs (`extensions.lods`)
- [ ] Add profile-configured LOD budgets (e.g., `LOD0` full budget, `LOD1` ~50% tris, `LOD2` ~25% tris) in `_shared/profiles/*.toml`.
- [ ] Add deterministic decimation/baking in `03_normalize` (or a dedicated LOD pass) preserving silhouette, UVs, and manifold hygiene.
- [ ] Export `<id>_lod1.glb` / `<id>_lod2.glb` alongside `<id>.glb` and populate `manifest.json -> extensions.lods` with triangle counts and recommended switch distances.

## 4. Colab Offloading (Optional Remote GPU Generation Lane)
- [ ] Design an opt-in `colab` generation lane for `02_generate` (e.g., open-weights image-to-3D, text-to-3D, or high-res 2D diffusion on Google Colab GPUs).
- [ ] Add handoff tooling to bundle `01_brief/` inputs for Colab and pull generated `raw.glb` / `raw.png` back into `assets/<id>/02_generate/`.
- [ ] Keep `03_normalize` / `03_process`, `04_eval` (deterministic checks + fresh Vision Judge), and `05_export` strictly local so Raylib guarantees stay identical across lanes.

## 5. Audio & Sound Effects (`pipelines/audio`)
- [ ] Add a 3rd pipeline (`pipelines/audio/`) for Raylib-ready `.wav`/`.ogg` SFX and ambience sharing the same `packs/`, `studio/`, and `exports/<profile>/<id>/manifest.json` workflow.
- [ ] Define deterministic audio rules (`44.1kHz`/`48kHz`, mono SFX / stereo ambience, loudness normalization, zero clipping, trim silence, loop-seam checks) in `_shared/specs/audio-raylib-rules.md`.
- [ ] Add local synthesis/DSP lane (procedural Python/FFmpeg/SoX SFX) plus optional generative audio model support later.
