# _shared — Factory Rules, Profiles, Evals & Schemas

Stable cross-pipeline L3 references. Load only the specific profile, spec, rubric, or schema declared by the active stage's `CONTEXT.md`.

## Profiles (`profiles/`)

- [default-lowpoly.toml](profiles/default-lowpoly.toml) — Stylized low-poly PBR budgets for Raylib 3D/2D (`<= 1,500` tris props, `512px` textures).
- [raylib-retro.toml](profiles/raylib-retro.toml) — Low-res / PS1-style crisp budgets (`<= 600` tris props, `128px` textures, POT 2D sprites).

## Specifications (`specs/`)

- [3d-raylib-rules.md](specs/3d-raylib-rules.md) — Coordinate system (`+Y` up, `+Z` forward, meters), GLB/cgltf constraints, and all 15 base 3D/GLTF rule IDs.
- [3d-rig-socket-rules.md](specs/3d-rig-socket-rules.md) — Rigging, vertex-wind, and socket constraints, archetypes, socket taxonomy, mating math, and 13 `RIG_*` / `SOCKET_*` rule IDs.
- [2d-raylib-rules.md](specs/2d-raylib-rules.md) — PNG color modes, POT/dimensions, alpha fringe, content coverage, and all 4 2D rule IDs.
- [manifest-contract.md](specs/manifest-contract.md) — C++/Raylib consumption contract for `exports/<profile>/<id>/manifest.json` and `extensions` (`rig`, `sockets`).

## Evaluation & Iteration (`evals/`)

- [3d-rubric.md](evals/3d-rubric.md) — Binary critique-first Vision Judge rubric and `visual_eval.md` frontmatter for 3D assets.
- [2d-rubric.md](evals/2d-rubric.md) — Binary critique-first Vision Judge rubric and `visual_eval.md` frontmatter for 2D assets.
- [iteration-policy.md](evals/iteration-policy.md) — Deterministic + visual gate rules, failure routing, and max-3 escalation policy.

## Schemas (`schemas/`)

- [asset-manifest.schema.json](schemas/asset-manifest.schema.json) — JSON Schema Draft 2020-12 for `manifest.json` (`1.0.0`).
- [eval-metrics.schema.json](schemas/eval-metrics.schema.json) — JSON Schema Draft 2020-12 for deterministic validator outputs (`3d`, `2d`, `gltf`).
