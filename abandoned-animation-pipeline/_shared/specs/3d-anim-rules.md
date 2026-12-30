# 3D Animation Rules

Hard deterministic and structural rules for animated Raylib `.glb` assets and multi-asset choreographed scenes, configured via `[animations_3d]` in [default-lowpoly.toml](../profiles/default-lowpoly.toml) or [raylib-retro.toml](../profiles/raylib-retro.toml). Complements [3d-raylib-rules.md](3d-raylib-rules.md) and [3d-rig-socket-rules.md](3d-rig-socket-rules.md).

## Raylib 5.5 / 6.0-dev glTF 2.0 Animation Constraints

- **Clip name cap (`ModelAnimation.name[32]`)**: Every clip name must be unique, `1..31` ASCII bytes (`animations_3d.max_clip_name_len = 31`), and `snake_case` (`^[a-z0-9][a-z0-9_]*$`). Raylib's `snprintf(..., 32, ...)` truncates at 31 bytes + NUL.
- **Skin-joint-only targets**: Raylib's `LoadModelAnimationsGLTF()` returns `NULL` if `skins_count == 0` and ignores non-joint node channels and morph `weights`. Unless `allow_non_skinned_node_anims = true`, every animated asset (including articulated props and kinetic structures) must bind to a single skin (`len(skins) == 1`) with every animation channel targeting a node in `skins[0].joints`, zero `weights` targets.
- **Topological joint ordering**: Raylib's `BuildPoseFromParentJoints()` iterates `i = 0..boneCount-1` and skips any joint whose parent index `> i`. `skins[0].joints` must satisfy `joint_pos[parent_node] < joint_pos[child_node]` for every parented joint.
- **`LINEAR` / `STEP` samplers only**: Raylib 5.5 has broken `CUBICSPLINE` tangent indexing; always bake sampled poses (`export_force_sampling=True`) and emit `LINEAR` or `STEP` samplers only (`allowed_interpolations = ["LINEAR", "STEP"]`).
- **Unit bone scale rule**: Raylib 5.5 (`#4888`) misapplied animated bone scale relative to rotation. Animated `"scale"` channels must remain `(1, 1, 1) ± max_bone_scale_error` (`1e-3`) with positive determinant unless `rig_archetype == "squash_stretch"`.
- **`GLTF_ANIMDELAY = 17ms` & periodic loop closure**: Raylib's glTF loader resamples at `17ms` (~`58.8235 FPS`) and discards source FPS. Record true `duration_sec`, `fps`, `frame_count`, and normalized `events[].t_norm` in `manifest.json` (`extensions.animations[]`), author looping clips with exact periodic closure `pose(duration_sec) == pose(0.0)` (double-cover aware: `|dot(q0, qN)|`), and drive Raylib playback by normalized time:
  ```cpp
  float t = fmodf(elapsed, duration_sec);
  float frame = (t / duration_sec) * (float)(frameCount - 1);
  ```

## Blender 5.3 Slotted Actions & `io_scene_gltf2` Multi-Clip Export

- **Slotted Actions API** (`from bpy_extras import anim_utils`; legacy `action.fcurves` is removed):
  - Create clip action: `action = bpy.data.actions.new(name=clip_name)` with `use_frame_range = True`, `frame_start = 0`, `frame_end = n_frames`, `use_cyclic = loop`, `use_fake_user = True`.
  - Create slot & channelbag: `slot = action.slots.new(id_type="OBJECT", name=arm_obj.name)` and `cb = anim_utils.action_ensure_channelbag_for_slot(action, slot)`.
  - Ensure F-curves via `cb.fcurves.ensure(f'pose.bones["{escaped}"].rotation_quaternion', index=i, group_name=bone_name)` (`.location`, `.scale`).
  - Assign `arm_obj.animation_data_create()`, `arm_obj.animation_data.action = action`, `arm_obj.animation_data.action_slot = slot`.
  - **Mandatory NLA slot rule**: When stashing an action onto an NLA strip (`strip = track.strips.new(...)`), set `strip.action_slot = slot`; otherwise `io_scene_gltf2` silently skips the clip.
- **Exact `io_scene_gltf2` export flags** (`export_animations=True`):
  - `export_animation_mode='ACTIONS'` (single-armature multi-clip default; `'NLA_TRACKS'` for multi-object stacked scenes)
  - `export_anim_single_armature=True` (when `export_animation_mode == 'ACTIONS'`)
  - `export_frame_range=False` *(critical: prevents scene range from truncating heterogeneous clip durations)*
  - `export_anim_slide_to_zero=True`
  - `export_force_sampling=True` *(critical: required alongside `export_def_bones=True`)*
  - `export_frame_step=1`
  - `export_sampling_interpolation_fallback='LINEAR'`
  - `export_reset_pose_bones=True` and `export_rest_position_armature=True` *(zero cross-clip bleed)*
  - `export_optimize_animation_size=True` and `export_optimize_animation_keep_anim_armature=True` *(retains 2-key rest holds on un-animated bones)*
- **Scene import FPS rule**: Always set `bpy.context.scene.render.fps` and `fps_base = 1.0` **before** calling `kit.import_glb()` so Blender 5.3 maps glTF keyframe timestamps at the asset/scene's true FPS.

## Deterministic Animation Rules (`ANIM_*`)

GLB/sync checks run only when `len(gltf.animations) > 0` or `--expect-animations` is passed (zero behavior change on static or un-animated rigged assets).

**Metadata precedence**: `--clip-meta` / `--manifest` -> `animations[i].extras` -> default `{"loop": false, "root_motion": false, "fps": 30}`.  
**Expected `frame_count`**: `clip_meta` / `extras.frame_count` / `round(duration_sec * fps) + 1` (never `max(sampler.input.count)`, since `export_optimize_animation_size=True` drops collinear keys).

| Rule ID | Tool | Pass Condition |
|---|---|---|
| `ANIM_CLIPS_VALID` | `validate_gltf.py` | `1 <= len(animations) <= max_clips`; unique ASCII `snake_case` names `1..max_clip_name_len` (31) bytes; `>= 1` channel per clip; zero duplicate `(target.node, target.path)` channels within a clip. |
| `ANIM_TARGETS_VALID` | `validate_gltf.py` | Valid node indices; `target.path` in `{"translation", "rotation", "scale"}` (no `"weights"`); `len(skins) == 1` with all target nodes in `skins[0].joints` (unless `allow_non_skinned_node_anims`); topological joint order `joint_pos[parent] < joint_pos[child]`. |
| `ANIM_SAMPLERS_CLEAN` | `validate_gltf.py` | `interpolation` in `allowed_interpolations` (`["LINEAR", "STEP"]`); `SCALAR` `FLOAT` input `count >= 2`, strictly monotonic finite timestamps starting at `0.0s`, duration in `[min_duration_sec, max_duration_sec]`; finite outputs; `rotation` `VEC4` unit norm `1.0 ± max_quat_norm_error`; hemisphere continuity `dot(q[k], q[k+1]) >= -1e-4` on `LINEAR` samplers. |
| `ANIM_BONE_SCALE_CLEAN` | `validate_gltf.py` | All animated `"scale"` keys stay `(1, 1, 1) ± max_bone_scale_error` (`1e-3`) with positive determinant, unless `rig_archetype == "squash_stretch"`. |
| `ANIM_LOOP_CONTINUITY` | `validate_gltf.py` | For `loop: true` clips: start vs. end pose within `loop_pos_epsilon_m` (`0.005m`), `loop_rot_epsilon_deg` (`1.5°`, double-cover aware `|dot(q0, qN)|`), and `loop_scale_epsilon` (`0.001`), exempting root-motion XZ travel on `root_motion_bone`. |
| `ANIM_FLOOR_CONTACT_SANITY` | `validate_3d.py` | Blender depsgraph evaluation across sampled frames (`scene.frame_set(int(f), subframe=f - int(f))` spanning `t=0.0` to `t=duration_sec`): all world vertices finite, `anim_max_extent / rest_max_extent <= max_bounds_expansion_ratio` (`3.5`), and grounded `min_y_yup >= -floor_penetration_tolerance_m` (`-0.03m`) when `pivot == "bottom-center"`. |
| `ANIM_MANIFEST_SYNC` | `validate_gltf.py` / `export_asset.py` | 1:1 index, `name`, `duration_sec` (`±1e-3s`), `fps`, `frame_count` (`>= 2`), `loop`, `root_motion`, normalized `events[]` (`0 <= t_norm <= 1`), and `preview` file existence (when `export_dir` is checked and `preview` is non-null) between GLB and `manifest.json` `extensions.animations[]`. |

## Pose DSL (`motion_plan.json`) & Scene Choreography (`scene_manifest.json`)

- **Canonical coordinates**: All `motion_plan.json` and `scene_manifest.json` positions, offsets, directions, and character-space Euler rotations (`rot_x`, `rot_y`, `rot_z` in degrees) use Asset Factory `+Y` up, `+Z` forward, `+X` character-left, meters.
- **Pose DSL (`motion_plan.json`)**: Conforms to [motion-plan.schema.json](../schemas/motion-plan.schema.json). Supports `base_archetype` presets, `keyframes[]` (`t` in `[0, 1]`, `curve_out` in `ease_in_out | snappy_strike | overshoot | linear_loop | hold`), `mirror_second_half`, proportional `pelvis`/`spine`/`chest`/`neck`/`head`/`arm_{l,r}`/`leg_{l,r}` FK & 2-bone IK + foot-lock controls, generic `joints` overrides (`space`: `"character"` or `"bone_local"`), `secondary_dynamics` spring-damper chains `(f, zeta, r)` with 3-cycle periodic warm-start and seam blending, `events[]`, and extensible `motion_source` (`"dsl_keyframes"` | `"ml_smpl_import"` | `"ml_landmarks_ik"`).
- **Euler-first sampling**: Sample and interpolate DSL Euler angles, positions, and IK targets per frame `0..n_frames` (`frame_count = round(duration_sec * fps) + 1`) before converting each frame to `Quaternion` + `enforce_quaternion_continuity` so 360° spins and multi-turn loops preserve `-q[0]` at `t = 1.0` without shortest-arc collapse.
- **Intermediate metadata**: Per-clip outputs write `clip_meta.json` (mirrored into `animations[i].extras`); merged multi-clip GLBs write `clips_meta.json` ordered identically to `gltf.animations[0..K-1]`.
- **Scene Choreography (`scene_manifest.json`)**: Conforms to [scene-manifest.schema.json](../schemas/scene-manifest.schema.json). Declares `cast[]` (`actor_id`, `asset_id`, `glb`, `spawn_pos`, `spawn_rot_deg`, `spawn_scale`, optional socket `attach_to`), `timeline[]` (`actor_id`, `clip`, `start_sec`, `duration_sec`, `loop`, `speed`, `world_path`), `camera` (`static` | `orbit` | `keyframes`), `outputs`, and `eval`.
