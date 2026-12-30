# _shared — Factory Rules, Profiles, Evals & Schemas

Stable cross-pipeline L3 references for **static 3D mesh, sculpting, rigging, skinning** and **2D asset** production. Load only the specific profile, spec, rubric, or schema declared by the active stage's `CONTEXT.md`. *(Deprecated animation specs/schemas live in `abandoned-animation-pipeline/`.)*

## Profiles (`profiles/`)

Every profile defines explicit `[budgets_3d.*]` and `[generation_profiles.{character,environment,object}]` sections for consistent type-specific fidelity, while separating high-poly hero assets from modular prop generation:

- [mid-poly.toml](profiles/mid-poly.toml) — **Stylized mid-poly North Star** (*Fat Goblins* diorama PBR: `<= 8,500` tris characters, `<= 8,000` tris environments, `<= 4,000` tris objects, `1024px` POT, strict geometric precision + visual likeness + kitchen send-back loop).
- [high-poly.toml](profiles/high-poly.toml) — **High-poly hero** static 3D PBR, sculpting, rigging & skinning (`<= 35,000` tris characters, `<= 20,000` tris environments, `<= 12,000` tris objects, `2048px` POT textures, strict `[rlvr_gates]`).
- [modular-prop.toml](profiles/modular-prop.toml) — **Modular prop / kit-piece** generation (`0.25m` grid snap, `2%` dimension tolerance, `<= 3,000` tris objects, `<= 6,000` tris environments, strict zero-clipping & manifold `[rlvr_gates]`).
- [default-lowpoly.toml](profiles/default-lowpoly.toml) — Stylized low-poly PBR budgets for Raylib 3D/2D (`<= 1,500` tris objects/props, `<= 5,000` tris characters, `512px`/`1024px` textures).
- [raylib-retro.toml](profiles/raylib-retro.toml) — Low-res / PS1-style crisp budgets (`<= 600` tris objects/props, `128px` textures, POT 2D sprites).

## Specifications (`specs/`)

- [3d-raylib-rules.md](specs/3d-raylib-rules.md) — Coordinate system (`+Y` up, `+Z` forward, meters), GLB/cgltf constraints, and base 3D/GLTF + geometric precision rule IDs.
- [3d-rig-socket-rules.md](specs/3d-rig-socket-rules.md) — Rigging, skinning, vertex-wind, and socket constraints, archetypes, socket taxonomy, mating math, and `RIG_*` / `SOCKET_*` rule IDs.
- [2d-raylib-rules.md](specs/2d-raylib-rules.md) — PNG color modes, POT/dimensions, alpha fringe, content coverage, and all 4 2D rule IDs.
- [manifest-contract.md](specs/manifest-contract.md) — C++/Raylib consumption contract for `exports/<profile>/<id>/manifest.json` and `extensions` (`rig`, `sockets`).

## Evaluation & Iteration (`evals/`)

- [3d-rubric.md](evals/3d-rubric.md) — Binary critique-first Vision Judge rubric and `visual_eval.md` frontmatter for static 3D assets, rigs, and skinning.
- [2d-rubric.md](evals/2d-rubric.md) — Binary critique-first Vision Judge rubric and `visual_eval.md` frontmatter for 2D assets.
- [iteration-policy.md](evals/iteration-policy.md) — Deterministic + visual gate rules, mandatory JSON feedback loop (`04_eval/feedback_loop.json`), failure routing, and max-3 escalation policy.

## Schemas (`schemas/`)

- [asset-manifest.schema.json](schemas/asset-manifest.schema.json) — JSON Schema Draft 2020-12 for `manifest.json` (`1.0.0`).
- [eval-metrics.schema.json](schemas/eval-metrics.schema.json) — JSON Schema Draft 2020-12 for deterministic validator outputs (`3d`, `2d`, `gltf`, geometric precision & `rlvr_rewards`).
- [eval-feedback.schema.json](schemas/eval-feedback.schema.json) — JSON Schema Draft 2020-12 for `04_eval/feedback_loop.json` structured eval-to-prompt modifiers.
