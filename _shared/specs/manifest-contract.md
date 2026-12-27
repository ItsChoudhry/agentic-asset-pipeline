# Manifest & C++/Raylib Consumption Contract

Every exported asset under `exports/<profile>/<id>/` ships:
- `<id>.glb` (3D) or `<id>.png` (2D)
- `preview.png`
- `manifest.json` conforming strictly to [asset-manifest.schema.json](../schemas/asset-manifest.schema.json) (`schema_version = "1.0.0"`).

## Required Top-Level Fields

| Field | 3D Value | 2D Value | Notes |
|---|---|---|---|
| `schema_version` | `"1.0.0"` | `"1.0.0"` | Exact schema version |
| `id`, `kind`, `category`, `profile`, `version` | `3d`, `prop\|character\|environment` | `2d`, `sprite\|tile\|ui` | Matches asset `CONTEXT.md` |
| `file`, `sha256`, `preview` | `<id>.glb`, hex64, `preview.png` | `<id>.png`, hex64, `preview.png` | `sha256` verified on export |
| `coordinate_system` | `{up:"+Y", forward:"+Z", units:"meters", pivot}` | `null` | Raylib world basis |
| `bounds` | `{min:[x,y,z], max:[x,y,z], size:[x,y,z]}` | `null` | World AABB in meters |
| `stats` | `triangles, vertices, meshes, materials, max_texture_px, file_bytes` | `width, height, channels, has_alpha, file_bytes` | Exact validated counts |
| `eval` | `{deterministic_pass, visual_checks_passed, visual_checks_total, attempts, human_approved}` | same | Audit summary |
| `tags` | `string[]` | `string[]` | Search/pack metadata |
| `extensions` | `{rig: null\|obj, animations: [], lods: [], sockets: []}` | same | Future-proof hooks |

## C++/Raylib Loader Expectations

- Load `<id>.glb` directly with Raylib `LoadModel(...)` (all textures embedded, transforms applied, indices `<= 65535`, zero Draco/Meshopt/KTX2).
- Load `<id>.png` directly with `LoadTexture(...)`.
- Games may copy or symlink `exports/<profile>/<id>/` into their own asset tree; never read back into the factory's working `assets/` folder.
- Future rigging, animations, LODs, and attachment sockets append under `extensions` without breaking v1.0.0 loaders.
