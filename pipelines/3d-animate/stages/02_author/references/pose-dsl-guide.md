# Pose DSL (`motion_plan.json`) Guide

Author expressive clips in `+Y` up, `+Z` forward, `+X` character-left, meters, and degrees; `anim_dsl.py` converts to Blender Z-up and compiles Slotted Actions.

## Structure & Curves

- Required fields: `schema_version: "1.0.0"`, `clip_name`, `duration_sec`, `loop`, plus `keyframes[]` and/or `base_archetype`.
- `curve_out` per beat: `ease_in_out` (smooth cyclic/idle), `snappy_strike` (fast attack impact), `overshoot` (recoil/settle), `linear_loop` (constant angular velocity spins), `hold` (stepped beat).
- `mirror_second_half: true`: author `t in [0.0, 0.5]`; `anim_dsl.py` mirrors `_l` <-> `_r`, negates lateral pelvis shift/twist/tilt, and enforces exact `t = 1.0` closure.

## Humanoid FK/IK & Foot Lock

- `pelvis`: `height_ratio` (scales standing hip height), `offset`, `shift_x`, `lean_fwd`, `tilt_side`, `twist`.
- `spine` / `chest` / `neck` / `head`: `lean_fwd`, `tilt_side`, `twist` (or `pitch`/`yaw`/`roll` on neck/head).
- `arm_l` / `arm_r`: FK (`shoulder_raise`, `raise`, `swing`, `roll`, `elbow_bend`, `wrist_twist`) or IK (`mode: "ik"`, `target_pos` / `target_socket`, `pole_dir`).
- `leg_l` / `leg_r`: IK (`planted: true` locks ankle at `rest_ankle_height_yup` so mesh sole stays at `y=0`, `pos_rel_hips`, `heel_lift`, `toe_roll`) or FK (`hip_pitch`, `knee_bend`, `ankle_pitch`).

## Generic Joints, Secondary Chains & Events

- `joints.<bone_name>`: `{rot_x, rot_y, rot_z, pos, space: "character"|"bone_local"}` for props/structures (`lid`, `latch`, `rotor`, `tail_01`). Sampled in Euler degrees before quaternion conversion so 360° loops close cleanly.
- `secondary_dynamics.<prefix>`: `{f, zeta, r, gravity, wind, drag, max_angle_deg, min_back_z}` runs a 3-cycle warm-start spring-damper with periodic seam blending when `loop: true`.
- `events[]`: `{name, t, socket?, payload?}` emitted into `clip_meta.json` and `manifest.json`.

## Combat & Swordplay Best Practices

- **Athletic stances, never frog squats**: Keep casual/ready stances tall (`height_ratio ≈ 0.96–0.99`) and drive lunges off a **long, straight diagonal rear leg** (front knee flexed, rear knee ~165–175°), anchored from real gameplay/anime reference frames (`--ref`).
- **Wide sword arcs via FK + *tenouchi* wrist**: Prefer `arm_r` `"mode": "fk"` (`elbow_bend: 14°–28°`) over cross-body IK for wide slashes so elbows never collapse into the ribs or trigger 150° IK pole flips; extend the katana/blade smoothly along the forearm with `joints.hand_r` `bone_local` `rot_x ≈ +72°..+88°`.
- **Cape dynamics on lunges**: Avoid setting a rigid armature-space `min_back_z` plane on `secondary_dynamics` during deep forward lunges (it pins trailing capes horizontally like a plank); rely on `gravity: 9.81` + damped `wind`/`drag` so cloth billows on strike and settles downward naturally.
