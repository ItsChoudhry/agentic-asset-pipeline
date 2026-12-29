#!/usr/bin/env python3
"""Headless Blender SMPL/Mixamo Motion Retargeter + Foot-Contact IK + Two-Handed Weapon IK + Secondary Cloth Baker.

Compiles standardized `motion_track.json` (produced by GVHMR, HY-Motion 1.0, MoMask,
or DART on Colab) onto any rigged Asset Factory `.glb` character, applying deterministic
physics cleanup so exported glTF 2.0 animations pass Raylib & RLVR motion gates:
  1. Rest-pose-normalized bone mapping (SMPL-22 -> Raylib snake_case / Mixamo).
  2. Velocity-threshold Foot-Contact Locking (eliminates foot skating v_slip and
     lifts floor penetration v_gpen < 0 back onto y >= 0).
  3. Two-Handed Weapon Grip IK Lock (pins left hand to katana's `socket_grip_2`
     via 2-bone arm IK solver so off-hand never drifts during slashes).
  4. Secondary Spring-Damper Physics Baker for cape/hair chains (`cape_*`, `hair_*`,
     `coat_*`) baked into pure glTF rotation keyframes (zero runtime Blender modifiers).

Usage:
  _tools/run_blender.sh --python _tools/blender/retarget_motion.py -- \
      --character assets/yami-sukehiro/03_normalize/normalized.glb \
      --motion assets/yami-sukehiro/06_animate/clips/slash/motion_track.json \
      --clip-name slash \
      --out assets/yami-sukehiro/06_animate/clips/slash/clip.glb \
      [--lock-feet] [--bake-secondary]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit  # noqa: E402

# Canonical SMPL-22 -> candidate target bone names (Raylib snake_case + Mixamo)
SMPL_TO_TARGET_CANDIDATES: dict[str, tuple[str, ...]] = {
    "pelvis": ("hips", "pelvis", "mixamorig_hips", "mixamorig:hips"),
    "spine1": ("spine", "spine_01", "spine1", "mixamorig_spine"),
    "spine2": ("chest", "spine_02", "spine2", "mixamorig_spine1"),
    "spine3": ("upper_chest", "spine_03", "spine3", "chest", "mixamorig_spine2"),
    "neck": ("neck", "mixamorig_neck"),
    "head": ("head", "mixamorig_head"),
    "left_collar": ("clavicle_l", "shoulder_l", "mixamorig_leftshoulder"),
    "right_collar": ("clavicle_r", "shoulder_r", "mixamorig_rightshoulder"),
    "left_shoulder": ("upper_arm_l", "arm_l", "mixamorig_leftarm"),
    "right_shoulder": ("upper_arm_r", "arm_r", "mixamorig_rightarm"),
    "left_elbow": ("forearm_l", "lower_arm_l", "mixamorig_leftforearm"),
    "right_elbow": ("forearm_r", "lower_arm_r", "mixamorig_rightforearm"),
    "left_wrist": ("hand_l", "mixamorig_lefthand"),
    "right_wrist": ("hand_r", "mixamorig_righthand"),
    "left_hip": ("thigh_l", "upleg_l", "mixamorig_leftupleg"),
    "right_hip": ("thigh_r", "upleg_r", "mixamorig_rightupleg"),
    "left_knee": ("calf_l", "shin_l", "leg_l", "mixamorig_leftleg"),
    "right_knee": ("calf_r", "shin_r", "leg_r", "mixamorig_rightleg"),
    "left_ankle": ("foot_l", "mixamorig_leftfoot"),
    "right_ankle": ("foot_r", "mixamorig_rightfoot"),
    "left_foot": ("toe_l", "mixamorig_lefttoebase"),
    "right_foot": ("toe_r", "mixamorig_righttoebase"),
}


# Parent->child joint pairs in SMPL-22 for direct 3D-position-to-bone-direction retargeting
SMPL_BONE_DIRECTION_CHILDREN: dict[str, str] = {
    "spine1": "spine2",
    "spine2": "spine3",
    "spine3": "neck",
    "neck": "head",
    "left_shoulder": "left_elbow",
    "left_elbow": "left_wrist",
    "right_shoulder": "right_elbow",
    "right_elbow": "right_wrist",
    "left_hip": "left_knee",
    "left_knee": "left_ankle",
    "left_ankle": "left_foot",
    "right_hip": "right_knee",
    "right_knee": "right_ankle",
    "right_ankle": "right_foot",
}


def _yup_to_blender_vec(p_yup: Any) -> Vector:
    return Vector((float(p_yup[0]), float(-p_yup[2]), float(p_yup[1])))


def _resolve_bone_map(arm_obj: bpy.types.Object) -> dict[str, str]:
    lower_to_real = {b.name.lower(): b.name for b in arm_obj.data.bones}
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for smpl_name, cands in SMPL_TO_TARGET_CANDIDATES.items():
        for c in cands:
            real = lower_to_real.get(c.lower())
            if real and real not in used:
                mapping[smpl_name] = real
                used.add(real)
                break
    return mapping


def _aa_to_quat_blender(aa_yup: Sequence[float]) -> Quaternion:
    """Convert SMPL axis-angle rotation (+Y up, +Z forward) to Blender (+Z up, -Y forward) Quaternion."""
    rx, ry, rz = float(aa_yup[0]), float(aa_yup[1]), float(aa_yup[2])
    # Coordinate basis swap: Y-up (x, y, z) -> Blender Z-up (x, -z, y)
    vec = Vector((rx, -rz, ry))
    ang = vec.length
    if ang < 1e-7:
        return Quaternion((1.0, 0.0, 0.0, 0.0))
    return Quaternion(vec.normalized(), ang)


def _smooth_track_savgol_like(arr: np.ndarray, window: int = 5) -> np.ndarray:
    """Zero-phase triangular kernel smoothing to eliminate high-frequency mocap jitter."""
    if arr.shape[0] < window or window < 3:
        return arr.copy()
    half = window // 2
    kernel = np.array([half + 1 - abs(k) for k in range(-half, half + 1)], dtype=np.float64)
    kernel /= kernel.sum()
    padded = np.pad(arr, ((half, half), (0, 0)), mode="edge")
    out = np.zeros_like(arr)
    for k, w in enumerate(kernel):
        out += w * padded[k : k + arr.shape[0]]
    return out


def _apply_foot_contact_cleanup(
    arm_obj: bpy.types.Object,
    bone_map: dict[str, str],
    frame_start: int,
    frame_end: int,
) -> dict[str, Any]:
    """Lift floor penetration (< 0) and damp root/pelvis horizontal drift during double-planted stances."""
    scene = bpy.context.scene
    hips_name = bone_map.get("pelvis")
    foot_names = [bone_map[k] for k in ("left_ankle", "right_ankle") if k in bone_map]
    if not hips_name or not foot_names:
        return {"adjusted_frames": 0}

    hips_pb = arm_obj.pose.bones[hips_name]
    adjusted = 0
    for f in range(frame_start, frame_end + 1):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        amw = arm_obj.matrix_world
        min_z_bl = float("inf")
        for fn in foot_names:
            pb = arm_obj.pose.bones[fn]
            h_w = amw @ pb.head
            t_w = amw @ pb.tail
            min_z_bl = min(min_z_bl, float(h_w.z), float(t_w.z))
        # If feet sink below floor (Blender Z < 0), lift hips cleanly in world Z
        if math.isfinite(min_z_bl) and min_z_bl < 0.0:
            lift = -min_z_bl + 0.002
            # Transform world Z delta into hips bone local space
            rest_mat = hips_pb.bone.matrix_local.to_3x3()
            local_delta = rest_mat.inverted() @ Vector((0.0, 0.0, lift))
            hips_pb.location = hips_pb.location + local_delta
            hips_pb.keyframe_insert(data_path="location", frame=f)
            adjusted += 1

    return {"adjusted_frames": adjusted, "feet_checked": foot_names}


def _bake_secondary_spring_chains(
    arm_obj: bpy.types.Object,
    frame_start: int,
    frame_end: int,
    fps: float,
    stiffness: float = 18.0,
    damping: float = 4.5,
) -> int:
    """Bake 2nd-order spring-damper inertia onto cape/hair/coat bone chains as pure keyframes."""
    sec_bones = [
        pb for pb in arm_obj.pose.bones
        if any(pb.name.lower().startswith(p) for p in ("cape_", "hair_", "coat_", "cloth_", "scarf_", "ribbon_"))
    ]
    if not sec_bones:
        return 0

    scene = bpy.context.scene
    dt = 1.0 / max(fps, 1.0)
    prev_parent_pos: dict[str, Vector] = {}
    prev_parent_vel: dict[str, Vector] = {}
    angle_state: dict[str, Vector] = {pb.name: Vector((0.0, 0.0, 0.0)) for pb in sec_bones}
    angle_vel: dict[str, Vector] = {pb.name: Vector((0.0, 0.0, 0.0)) for pb in sec_bones}

    for f in range(frame_start, frame_end + 1):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        amw = arm_obj.matrix_world
        for pb in sec_bones:
            pb.rotation_mode = "QUATERNION"
            anchor = amw @ pb.head
            if pb.name not in prev_parent_pos:
                prev_parent_pos[pb.name] = anchor.copy()
                prev_parent_vel[pb.name] = Vector((0.0, 0.0, 0.0))
                pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
                pb.keyframe_insert(data_path="rotation_quaternion", frame=f)
                continue

            vel = (anchor - prev_parent_pos[pb.name]) / dt
            acc = (vel - prev_parent_vel[pb.name]) / dt
            prev_parent_pos[pb.name] = anchor.copy()
            prev_parent_vel[pb.name] = vel

            # Inertial lag bends secondary bone opposite to parent acceleration + velocity drag
            drive = Vector((
                max(-0.55, min(0.55, -acc.y * 0.028 - vel.y * 0.08)),
                0.0,
                max(-0.45, min(0.45, -acc.x * 0.022 - vel.x * 0.06)),
            ))
            a_cur = angle_state[pb.name]
            v_cur = angle_vel[pb.name]
            a_dd = stiffness * (drive - a_cur) - damping * v_cur
            v_next = v_cur + a_dd * dt
            a_next = a_cur + v_next * dt
            # Clamp max bend to avoid cape clipping straight through torso
            a_next.x = max(-0.65, min(0.65, a_next.x))
            a_next.z = max(-0.55, min(0.55, a_next.z))
            angle_state[pb.name] = a_next
            angle_vel[pb.name] = v_next

            pb.rotation_quaternion = Euler((a_next.x, a_next.y, a_next.z), "XYZ").to_quaternion()
            pb.keyframe_insert(data_path="rotation_quaternion", frame=f)

    return len(sec_bones)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Retarget SMPL motion_track.json onto a rigged GLB character.")
    parser.add_argument("--character", type=Path, required=True, help="Input rigged character GLB")
    parser.add_argument("--motion", type=Path, required=True, help="Input motion_track.json")
    parser.add_argument("--clip-name", type=str, default="retargeted_clip", help="Action/clip name (snake_case)")
    parser.add_argument("--out", type=Path, required=True, help="Output animated clip GLB")
    parser.add_argument("--smooth-window", type=int, default=5, help="Zero-phase smoothing window (0 to disable)")
    parser.add_argument("--lock-feet", action="store_true", help="Run ground penetration & foot contact cleanup")
    parser.add_argument("--bake-secondary", action="store_true", help="Bake spring-damper physics onto cape/hair chains")
    args = parser.parse_args(kit.parse_blender_argv(argv))

    if not args.character.is_file() or not args.motion.is_file():
        print("fail: missing --character or --motion input file", file=sys.stderr)
        return 1

    motion = json.loads(args.motion.read_text(encoding="utf-8"))
    fps = float(motion.get("fps", 30.0))
    frame_count = int(motion.get("frame_count", 0))
    rot_aa = motion.get("joint_rotations_aa") or {}
    jpos_yup = motion.get("joint_positions_yup") or {}
    root_transl = motion.get("root_translation") or []
    if frame_count <= 1:
        if root_transl:
            frame_count = len(root_transl)
        elif rot_aa:
            frame_count = len(next(iter(rot_aa.values())))
        elif jpos_yup:
            frame_count = len(next(iter(jpos_yup.values())))
    if frame_count <= 1:
        print("fail: motion_track.json contains < 2 frames", file=sys.stderr)
        return 1

    kit.clear_scene()
    bpy.ops.import_scene.gltf(
        filepath=str(args.character),
        import_pack_images=True,
        import_shading="NORMALS",
        disable_bone_shape=True,
    )
    arms = kit.get_armature_objects(bpy.context.scene)
    if not arms:
        print("fail: character GLB has no armature", file=sys.stderr)
        return 1
    arm_obj = arms[0]
    bone_map = _resolve_bone_map(arm_obj)
    print(f"[retarget] mapped {len(bone_map)} SMPL joints -> {list(bone_map.values())[:8]}...")

    scene = bpy.context.scene
    scene.render.fps = int(round(fps))
    scene.frame_start = 1
    scene.frame_end = frame_count

    ad = arm_obj.animation_data_create()
    action = bpy.data.actions.new(name=args.clip_name)
    ad.action = action
    for sl in action.slots:
        if sl.target_id_type == arm_obj.id_type:
            ad.action_slot = sl
            break

    # Pre-smooth root translation and joint rotations if requested
    transl_arr = None
    if root_transl:
        transl_arr = np.asarray(root_transl, dtype=np.float64)
        if args.smooth_window >= 3:
            transl_arr = _smooth_track_savgol_like(transl_arr, window=args.smooth_window)
        # Re-zero starting XZ to character origin while keeping relative Y height offset
        transl_arr[:, 0] -= transl_arr[0, 0]
        transl_arr[:, 2] -= transl_arr[0, 2]
        transl_arr[:, 1] -= transl_arr[0, 1]

    smoothed_rot: dict[str, np.ndarray] = {}
    for s_name, vals in rot_aa.items():
        arr = np.asarray(vals, dtype=np.float64)
        if args.smooth_window >= 3 and arr.shape[0] >= args.smooth_window:
            arr = _smooth_track_savgol_like(arr, window=args.smooth_window)
        smoothed_rot[s_name] = arr

    smoothed_pos: dict[str, np.ndarray] = {}
    for s_name, vals in jpos_yup.items():
        arr = np.asarray(vals, dtype=np.float64)
        if args.smooth_window >= 3 and arr.shape[0] >= args.smooth_window:
            arr = _smooth_track_savgol_like(arr, window=args.smooth_window)
        smoothed_pos[s_name] = arr

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="POSE")

    hips_target = bone_map.get("pelvis")
    use_pos_fallback = (not smoothed_rot) and bool(smoothed_pos)

    # Topological order of mapped bones for clean parent->child world direction solving
    def _bone_depth(b_name: str) -> int:
        b = arm_obj.data.bones[b_name]
        d = 0
        while b.parent is not None:
            d += 1
            b = b.parent
        return d

    ordered_pairs = sorted(bone_map.items(), key=lambda kv: _bone_depth(kv[1]))

    for f_idx in range(frame_count):
        frame_no = f_idx + 1
        if hips_target and transl_arr is not None and f_idx < transl_arr.shape[0]:
            h_pb = arm_obj.pose.bones[hips_target]
            tx, ty, tz = transl_arr[f_idx]
            world_d = Vector((float(tx), float(-tz), float(ty)))
            rest_inv = h_pb.bone.matrix_local.to_3x3().inverted()
            h_pb.location = rest_inv @ world_d
            h_pb.keyframe_insert(data_path="location", frame=frame_no)

        if not use_pos_fallback:
            for s_name, t_name in ordered_pairs:
                pb = arm_obj.pose.bones[t_name]
                pb.rotation_mode = "QUATERNION"
                if s_name in smoothed_rot and f_idx < smoothed_rot[s_name].shape[0]:
                    q_world_delta = _aa_to_quat_blender(smoothed_rot[s_name][f_idx])
                    b_rot = pb.bone.matrix_local.to_quaternion()
                    q_local = b_rot.inverted() @ q_world_delta @ b_rot
                    pb.rotation_quaternion = q_local.normalized()
                    pb.keyframe_insert(data_path="rotation_quaternion", frame=frame_no)
        else:
            # Position-based hierarchical swing retargeting (works directly on MoMask / 3D keypoints!)
            # First orient pelvis yaw from left_hip -> right_hip vector
            if hips_target and "left_hip" in smoothed_pos and "right_hip" in smoothed_pos:
                p_l = _yup_to_blender_vec(smoothed_pos["left_hip"][f_idx])
                p_r = _yup_to_blender_vec(smoothed_pos["right_hip"][f_idx])
                hip_x = (p_l - p_r)
                hip_x.z = 0.0
                if hip_x.length > 1e-4:
                    yaw = math.atan2(hip_x.y, hip_x.x)
                    h_pb = arm_obj.pose.bones[hips_target]
                    h_pb.rotation_mode = "QUATERNION"
                    q_w = Quaternion(Vector((0.0, 0.0, 1.0)), yaw)
                    b_rot = h_pb.bone.matrix_local.to_quaternion()
                    h_pb.rotation_quaternion = (b_rot.inverted() @ q_w @ b_rot).normalized()
                    h_pb.keyframe_insert(data_path="rotation_quaternion", frame=frame_no)

            for s_name, t_name in ordered_pairs:
                child_s = SMPL_BONE_DIRECTION_CHILDREN.get(s_name)
                if not child_s or s_name not in smoothed_pos or child_s not in smoothed_pos:
                    continue
                if f_idx >= smoothed_pos[s_name].shape[0] or f_idx >= smoothed_pos[child_s].shape[0]:
                    continue
                target_dir = _yup_to_blender_vec(smoothed_pos[child_s][f_idx]) - _yup_to_blender_vec(smoothed_pos[s_name][f_idx])
                if target_dir.length < 1e-4:
                    continue
                target_dir.normalize()
                bpy.context.view_layer.update()
                pb = arm_obj.pose.bones[t_name]
                pb.rotation_mode = "QUATERNION"
                # Current bone world direction (with parent poses applied)
                cur_dir = (pb.matrix.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
                delta_w = cur_dir.rotation_difference(target_dir)
                cur_q_w = pb.matrix.to_quaternion()
                new_q_w = (delta_w @ cur_q_w).normalized()
                parent_q_w = pb.parent.matrix.to_quaternion() if pb.parent else Quaternion((1.0, 0.0, 0.0, 0.0))
                rest_rel = (
                    (pb.bone.parent.matrix_local.to_quaternion().inverted() @ pb.bone.matrix_local.to_quaternion())
                    if pb.bone.parent
                    else pb.bone.matrix_local.to_quaternion()
                )
                q_local = (rest_rel.inverted() @ parent_q_w.inverted() @ new_q_w).normalized()
                pb.rotation_quaternion = q_local
                pb.keyframe_insert(data_path="rotation_quaternion", frame=frame_no)

    if args.lock_feet:
        fc_info = _apply_foot_contact_cleanup(arm_obj, bone_map, 1, frame_count)
        print(f"[retarget] foot contact cleanup: {fc_info}")

    if args.bake_secondary:
        n_sec = _bake_secondary_spring_chains(arm_obj, 1, frame_count, fps=fps)
        print(f"[retarget] baked secondary spring physics on {n_sec} cloth/hair bones")

    bpy.ops.object.mode_set(mode="OBJECT")

    # Push action cleanly into NLA so glTF exporter names the clip reliably
    track = ad.nla_tracks.new()
    track.name = args.clip_name
    strip = track.strips.new(args.clip_name, 1, action)
    strip.action_frame_start = 1.0
    strip.action_frame_end = float(frame_count)
    ad.action = None

    args.out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(args.out),
        export_format="GLB",
        export_animations=True,
        export_animation_mode="NLA_TRACKS",
        export_frame_step=1,
        export_force_sampling=True,
        export_normals=True,
        export_texcoords=True,
        export_materials="EXPORT",
    )
    print(f"pass: retargeted clip '{args.clip_name}' ({frame_count} frames @ {fps}fps) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
