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
| `extensions` | `{rig: null\|obj, animations: [], lods: [], sockets: []}` | same | Rig, animation, socket & LOD hooks |

## `extensions.rig`, `extensions.animations[]` & `extensions.sockets[]`

See [3d-rig-socket-rules.md](3d-rig-socket-rules.md), [3d-anim-rules.md](3d-anim-rules.md), and [asset-manifest.schema.json](../schemas/asset-manifest.schema.json) for full field definitions, animation constraints, and Raylib socket mating math.

- **Static un-socketed assets**: keep `extensions.rig: null`, `extensions.animations: []`, and `extensions.sockets: []`.
- **Rigged assets**: `extensions.rig` records `archetype`, `rest_pose`, `bone_count`, `max_influences_per_vertex`, `root_bone`, `secondary_chains`, `foliage_mode`, `bake_socket_bones`, and `bones[]` (`name`, `index` matching `gltf.skins[0].joints` order, `parent`, `head_yup`, `tail_yup`). `foliage_vertex_wind` emits `bone_count: 0`, `root_bone: null`, `bones: []`, `max_influences_per_vertex: 0`.
- **Animated assets**: `extensions.animations[]` records ordered clip descriptors matching embedded `gltf.animations[0..K-1]`: `name` (`1..31` ASCII `snake_case`), `index`, `duration_sec`, `fps`, `frame_count`, `loop`, `root_motion`, `root_motion_bone`, `root_motion_delta`, `preview` (`"anim_<clip>.gif"` or `null`), and normalized `events[]` (`name`, `t_norm` in `[0, 1]`, optional `t_sec`, `socket`, `payload`). Non-animated assets keep `extensions.animations: []`.
- **Socketed assets**: `extensions.sockets[]` records each socket's `name`, `gltf_node` (`"socket_<name>"` or `null` when `socket_storage = "manifest_only"`), `type`, `mate_mode` (`"aligned"` | `"opposing"`), `handedness`, `parent_bone`, `model_bind` (`position`, `rotation_quat` `[x,y,z,w]`, `scale`), optional `bone_local`, `accepts`, `provides`, `snap_group`, `snap_roll_step_deg`, and `tags`.
- **Multi-asset scenes**: Choreographed scenes under `exports/<profile>/scenes/<scene-id>/` emit `scene_manifest.json` conforming to [scene-manifest.schema.json](../schemas/scene-manifest.schema.json).

## C++/Raylib Loader Expectations

- Load `<id>.glb` directly with Raylib `LoadModel(...)` (all textures embedded, transforms applied, single skin `<= max_bones`, indices `<= 65535`, zero Draco/Meshopt/KTX2).
- Load embedded animations via `LoadModelAnimations(...)` and drive playback using normalized time (`frame = (fmodf(t, duration_sec) / duration_sec) * (frameCount - 1)`) from `manifest.json` `extensions.animations[]` so Raylib's `17ms` `GLTF_ANIMDELAY` resampling cannot introduce timing drift or loop hitches.
- Load `<id>.png` directly with `LoadTexture(...)`.
- Games may copy or symlink `exports/<profile>/<id>/` into their own asset tree; never read back into the factory's working `assets/` folder.
- Resolve attachment sockets from `manifest.json` `extensions.sockets[]` (`model_bind` + `parent_bone` index into `extensions.rig.bones`) or matching `socket_*` glTF nodes without breaking v1.0.0 static loaders.
