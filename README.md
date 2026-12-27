# Asset Factory

Turn AI coding agents into your own **custom local game-asset studio**.

Instead of ripping, buying mismatched packs, or reusing someone else's art, describe what your game needs (and drop inspiration images in `references/`) and let agents design, generate, normalize, inspect, and export **original, cohesive, engine-ready assets** tailored to your game's exact scale, palette, and polygon/texture budgets.

Built with **Raylib (C/C++)** first (`+Y` up, `+Z` forward, meters, embedded POT textures, zero disallowed glTF extensions), using local **Blender 5.3** and Python tooling.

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
- **`raylib-retro`** ([_shared/profiles/raylib-retro.toml](_shared/profiles/raylib-retro.toml)): PS1/retro crisp budgets (`<= 600` tris props, `<= 1,800` tris characters, `128px`/`256px` textures, POT sprites).

---

## Roadmap

See [TODO.md](TODO.md) for upcoming studio capabilities:
1. **Rigging & Sockets** (`extensions.rig`, `extensions.sockets`)
2. **Animations** (`extensions.animations`)
3. **Levels of Detail — LODs** (`extensions.lods`)
4. **Colab Offloading** (optional remote GPU generation lane)
5. **Audio & Sound Effects** (3rd pipeline for cohesive game SFX & ambience)
