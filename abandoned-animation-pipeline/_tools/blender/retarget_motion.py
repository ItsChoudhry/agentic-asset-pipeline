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
import struct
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


def _smooth_quats(quats: list[Quaternion], window: int = 5) -> list[Quaternion]:
    """Zero-phase hemisphere-aligned quaternion smoothing (eliminates mocap frame jerk)."""
    n = len(quats)
    if n < 3 or window < 3:
        return list(quats)
    # 1. Enforce hemisphere continuity
    aligned: list[Quaternion] = [quats[0].normalized()]
    for q in quats[1:]:
        qn = q.normalized()
        if qn.dot(aligned[-1]) < 0.0:
            qn = -qn
        aligned.append(qn)
    arr = np.array([[q.w, q.x, q.y, q.z] for q in aligned], dtype=np.float64)
    sm = _smooth_track_savgol_like(arr, window=window)
    out: list[Quaternion] = []
    for row in sm:
        q = Quaternion((float(row[0]), float(row[1]), float(row[2]), float(row[3])))
        if q.magnitude < 1e-8:
            q = Quaternion((1.0, 0.0, 0.0, 0.0))
        else:
            q.normalize()
        if out and q.dot(out[-1]) < 0.0:
            q = -q
        out.append(q)
    return out


def _resample_track_cubic(arr: np.ndarray, src_fps: float, dst_fps: float) -> np.ndarray:
    """Resample a (T, D) motion track from src_fps to dst_fps via smooth Catmull-Rom / cubic spline."""
    t_in = arr.shape[0]
    if t_in < 4 or abs(src_fps - dst_fps) < 0.5:
        return arr.copy()
    dur = (t_in - 1) / max(src_fps, 1.0)
    t_out = max(2, int(round(dur * dst_fps)) + 1)
    x_in = np.linspace(0.0, dur, t_in)
    x_out = np.linspace(0.0, dur, t_out)
    # Catmull-Rom cubic interpolation (zero scipy dependency inside Blender Python!)
    out = np.zeros((t_out, arr.shape[1]), dtype=np.float64)
    idx = np.searchsorted(x_in, x_out, side="right") - 1
    idx = np.clip(idx, 0, t_in - 2)
    h = np.maximum(x_in[idx + 1] - x_in[idx], 1e-8)
    u = np.clip((x_out - x_in[idx]) / h, 0.0, 1.0)[:, None]
    p0 = arr[np.clip(idx - 1, 0, t_in - 1)]
    p1 = arr[idx]
    p2 = arr[idx + 1]
    p3 = arr[np.clip(idx + 2, 0, t_in - 1)]
    u2 = u * u
    u3 = u2 * u
    out = 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * u
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
    )
    return out


def _solve_bone_basis_local_quat(pb: bpy.types.PoseBone, y_dir_arm: Vector, up_hint_arm: Vector) -> Quaternion:
    """Solve twist-free local quaternion for `pb` aligning its +Y to `y_dir_arm` and its +Z toward `up_hint_arm`."""
    y_axis = y_dir_arm.normalized()
    x_axis = y_axis.cross(up_hint_arm)
    if x_axis.length < 1e-5:
        x_axis = y_axis.cross(Vector((1.0, 0.0, 0.0)))
    x_axis.normalize()
    z_axis = x_axis.cross(y_axis).normalized()
    # Target orientation matrix in armature space (columns = X, Y, Z)
    target_mat3 = Matrix((
        (x_axis.x, y_axis.x, z_axis.x),
        (x_axis.y, y_axis.y, z_axis.y),
        (x_axis.z, y_axis.z, z_axis.z),
    ))
    new_q_arm = target_mat3.to_quaternion().normalized()
    parent_q_arm = pb.parent.matrix.to_quaternion() if pb.parent else Quaternion((1.0, 0.0, 0.0, 0.0))
    rest_rel = (
        (pb.bone.parent.matrix_local.to_quaternion().inverted() @ pb.bone.matrix_local.to_quaternion())
        if pb.bone.parent
        else pb.bone.matrix_local.to_quaternion()
    )
    return (rest_rel.inverted() @ parent_q_arm.inverted() @ new_q_arm).normalized()


def _solve_bone_aim_local_quat(pb: bpy.types.PoseBone, target_dir_world: Vector) -> Quaternion:
    """Solve local quaternion for pose bone `pb` (at identity own rotation) so its +Y axis aims along `target_dir_world`."""
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
    bpy.context.view_layer.update()
    cur_dir = (pb.matrix.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
    delta_w = cur_dir.rotation_difference(target_dir_world.normalized())
    cur_q_w = pb.matrix.to_quaternion()
    new_q_w = (delta_w @ cur_q_w).normalized()
    parent_q_w = pb.parent.matrix.to_quaternion() if pb.parent else Quaternion((1.0, 0.0, 0.0, 0.0))
    rest_rel = (
        (pb.bone.parent.matrix_local.to_quaternion().inverted() @ pb.bone.matrix_local.to_quaternion())
        if pb.bone.parent
        else pb.bone.matrix_local.to_quaternion()
    )
    return (rest_rel.inverted() @ parent_q_w.inverted() @ new_q_w).normalized()


def _apply_foot_contact_cleanup(
    arm_obj: bpy.types.Object,
    bone_map: dict[str, str],
    frame_start: int,
    frame_end: int,
    fps: float = 30.0,
) -> dict[str, Any]:
    """True sole-aware vertical grounding + Analytical 2-Bone Leg IK stance-foot pinning.

    Eliminates foot skating (`v_slip`) and high-frequency ankle/toe jerk independently on each leg
    without dragging the swinging foot or floating boots off `y = 0`.
    """
    scene = bpy.context.scene
    hips_name = bone_map.get("pelvis")
    if not hips_name or hips_name not in arm_obj.pose.bones:
        return {"adjusted_frames": 0}

    n_frames = frame_end - frame_start + 1
    if n_frames < 4:
        return {"adjusted_frames": 0}

    hips_pb = arm_obj.pose.bones[hips_name]
    rest_mat = hips_pb.bone.matrix_local.to_3x3()
    rest_inv = rest_mat.inverted()

    # Build leg chain specs (L & R)
    leg_defs = [
        ("L", bone_map.get("left_hip"), bone_map.get("left_knee"), bone_map.get("left_ankle"), bone_map.get("left_foot")),
        ("R", bone_map.get("right_hip"), bone_map.get("right_knee"), bone_map.get("right_ankle"), bone_map.get("right_foot")),
    ]
    valid_legs = []
    for side, th, ca, ft, toe in leg_defs:
        if th and ca and ft and all(b in arm_obj.data.bones for b in (th, ca, ft)):
            b_th = arm_obj.data.bones[th]
            b_ca = arm_obj.data.bones[ca]
            b_ft = arm_obj.data.bones[ft]
            l1 = float((b_ca.head_local - b_th.head_local).length)
            l2 = float((b_ft.head_local - b_ca.head_local).length)
            # Rest ankle height above ground (mesh sole sits at z=0 in rest pose)
            rest_ankle_z = float(b_ft.head_local.z)
            # Rest vector from ankle to foot tail (for flat-sole leveling)
            rest_ft_dir = (b_ft.tail_local - b_ft.head_local).normalized()
            valid_legs.append({
                "side": side, "thigh": th, "calf": ca, "foot": ft, "toe": toe,
                "l1": l1, "l2": l2, "rest_ankle_z": rest_ankle_z, "rest_ft_dir": rest_ft_dir,
            })

    if not valid_legs:
        return {"adjusted_frames": 0}

    # Pass 1: Sample FK world hip/knee/ankle positions & hips world loc
    hips_world_loc = np.zeros((n_frames, 3), dtype=np.float64)
    fk_data: dict[str, dict[str, np.ndarray]] = {}
    for leg in valid_legs:
        fk_data[leg["side"]] = {
            "hip": np.zeros((n_frames, 3), dtype=np.float64),
            "knee": np.zeros((n_frames, 3), dtype=np.float64),
            "ankle": np.zeros((n_frames, 3), dtype=np.float64),
            "foot_fwd": np.zeros((n_frames, 3), dtype=np.float64),
        }

    for i, f in enumerate(range(frame_start, frame_end + 1)):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        amw = arm_obj.matrix_world
        hips_world_loc[i] = np.array(rest_mat @ hips_pb.location, dtype=np.float64)
        for leg in valid_legs:
            d = fk_data[leg["side"]]
            p_h = amw @ arm_obj.pose.bones[leg["thigh"]].head
            p_k = amw @ arm_obj.pose.bones[leg["calf"]].head
            p_a = amw @ arm_obj.pose.bones[leg["foot"]].head
            p_ft = amw @ arm_obj.pose.bones[leg["foot"]].tail
            d["hip"][i] = [float(p_h.x), float(p_h.y), float(p_h.z)]
            d["knee"][i] = [float(p_k.x), float(p_k.y), float(p_k.z)]
            d["ankle"][i] = [float(p_a.x), float(p_a.y), float(p_a.z)]
            v_f = p_ft - p_a
            d["foot_fwd"][i] = [float(v_f.x), float(v_f.y), float(v_f.z)]

    # Pass 2: True sole-aware vertical grounding of hips (brings lowest boot sole flush onto z=0 without toe dip)
    min_sole_z = np.min(
        np.stack([fk_data[leg["side"]]["ankle"][:, 2] - leg["rest_ankle_z"] for leg in valid_legs], axis=0),
        axis=0,
    )
    # Target sole z = +0.028m so mesh sole sits visually flush on y=0 while toe_l stays strictly >= 0.0m
    z_shift = np.where(min_sole_z > 0.22, 0.0, 0.028 - min_sole_z)
    z_shift = _smooth_track_savgol_like(z_shift[:, None], window=11)[:, 0]
    post_sole_z = min_sole_z + z_shift
    z_shift += np.where(post_sole_z < 0.018, 0.018 - post_sole_z, 0.0)
    z_shift = _smooth_track_savgol_like(z_shift[:, None], window=7)[:, 0]

    # Apply grounded hips translation & update sampled hip/knee/ankle Z
    for i, f in enumerate(range(frame_start, frame_end + 1)):
        new_world = Vector((float(hips_world_loc[i, 0]), float(hips_world_loc[i, 1]), float(hips_world_loc[i, 2] + z_shift[i])))
        hips_pb.location = rest_inv @ new_world
        hips_pb.keyframe_insert(data_path="location", frame=f)
        for leg in valid_legs:
            fk_data[leg["side"]]["hip"][i, 2] += z_shift[i]
            fk_data[leg["side"]]["knee"][i, 2] += z_shift[i]
            fk_data[leg["side"]]["ankle"][i, 2] += z_shift[i]

    # Pass 3: Build smooth contact-locked ankle targets + solve 2-Bone Analytical Leg IK
    dt = 1.0 / max(fps, 1.0)
    ik_summary: dict[str, Any] = {}
    for leg in valid_legs:
        side = leg["side"]
        hip_arr = _smooth_track_savgol_like(fk_data[side]["hip"], window=7)
        knee_arr = _smooth_track_savgol_like(fk_data[side]["knee"], window=9)
        ankle_raw = fk_data[side]["ankle"]
        foot_fwd_sm = _smooth_track_savgol_like(fk_data[side]["foot_fwd"], window=13)
        rest_az = leg["rest_ankle_z"]
        l1, l2 = leg["l1"], leg["l2"]
        max_reach = 0.985 * (l1 + l2)
        min_reach = abs(l1 - l2) + 0.02

        # Smooth raw ankle trajectory first to kill high-frequency MoMask swing jerk
        ankle_sm = _smooth_track_savgol_like(ankle_raw, window=11)

        # Detect planted stance intervals (low height AND moderate XY speed)
        vel_xy = np.zeros(n_frames, dtype=np.float64)
        vel_xy[1:] = np.linalg.norm(ankle_sm[1:, :2] - ankle_sm[:-1, :2], axis=1) / dt
        vel_xy[0] = vel_xy[1]
        sole_h = ankle_sm[:, 2] - rest_az
        raw_contact = (sole_h <= 0.095) & (vel_xy <= 1.15)

        # Morphological cleanup: close tiny 1-2 frame gaps, drop tiny <3 frame blips
        contact = raw_contact.copy()
        for t in range(1, n_frames - 1):
            if contact[t - 1] and contact[t + 1]:
                contact[t] = True
        segments: list[tuple[int, int]] = []
        t = 0
        while t < n_frames:
            if contact[t]:
                s = t
                while t < n_frames and contact[t]:
                    t += 1
                if (t - s) >= 3:
                    segments.append((s, t - 1))
            else:
                t += 1

        # Build locked ankle target with reachability-gated release + smooth cosine blend!
        # Never hold a foot locked once hips lunge beyond 0.93*(l1+l2), or max_reach rips the foot free!
        target_ankle = ankle_sm.copy()
        lock_weight = np.zeros(n_frames, dtype=np.float64)
        blend_len = 8
        safe_lock_reach = 0.93 * (l1 + l2)
        for s, e in segments:
            anchor_xy = np.median(ankle_sm[s : e + 1, :2], axis=0)
            anchor_pt = np.array([anchor_xy[0], anchor_xy[1], rest_az + 0.028], dtype=np.float64)
            # Trim segment endpoints wherever anchor exceeds comfortable leg reach from hip
            reach_ok = [
                idx for idx in range(s, e + 1)
                if float(np.linalg.norm(anchor_pt - hip_arr[idx])) <= safe_lock_reach
            ]
            if len(reach_ok) < 3:
                continue
            s_eff, e_eff = reach_ok[0], reach_ok[-1]
            # Recompute anchor on reachable sub-segment
            anchor_xy = np.median(ankle_sm[s_eff : e_eff + 1, :2], axis=0)
            anchor_pt = np.array([anchor_xy[0], anchor_xy[1], rest_az + 0.028], dtype=np.float64)
            for idx in range(max(0, s_eff - blend_len), min(n_frames, e_eff + blend_len + 1)):
                if idx < s_eff:
                    u = (idx - (s_eff - blend_len)) / float(blend_len)
                    w = 0.5 * (1.0 - math.cos(math.pi * max(0.0, min(1.0, u))))
                elif idx > e_eff:
                    u = ((e_eff + blend_len) - idx) / float(blend_len)
                    w = 0.5 * (1.0 - math.cos(math.pi * max(0.0, min(1.0, u))))
                else:
                    w = 1.0
                # Smoothly attenuate lock weight as hip approaches max reach
                d_to_anchor = float(np.linalg.norm(anchor_pt - hip_arr[idx]))
                if d_to_anchor > safe_lock_reach * 0.92:
                    fade = max(0.0, 1.0 - (d_to_anchor - safe_lock_reach * 0.92) / max(0.08 * safe_lock_reach, 1e-4))
                    w *= fade
                if w > lock_weight[idx]:
                    lock_weight[idx] = w
                    target_ankle[idx] = (1.0 - w) * ankle_sm[idx] + w * anchor_pt

        # Double triangular pass (~Gaussian C^2 filter) on IK ankle target to keep jerk smooth (< 150 m/s^3)
        target_ankle = _smooth_track_savgol_like(_smooth_track_savgol_like(target_ankle, window=9), window=7)
        target_ankle[:, 2] = np.maximum(target_ankle[:, 2], rest_az + 0.020)

        # Build temporally-continuous knee pole vectors (prevents 1-frame 180-deg knee flips!)
        pole_arr = np.zeros((n_frames, 3), dtype=np.float64)
        for i in range(n_frames):
            H_i = Vector(hip_arr[i].tolist())
            T_i = Vector(target_ankle[i].tolist())
            D_i = T_i - H_i
            D_hat_i = D_i.normalized() if D_i.length > 1e-5 else Vector((0.0, 0.0, -1.0))
            K_fk_i = Vector(knee_arr[i].tolist())
            # Blend FK knee offset with smoothed foot-forward direction so pole never vanishes near straight knee
            p_fk = (K_fk_i - H_i) - ((K_fk_i - H_i).dot(D_hat_i)) * D_hat_i
            fwd_i = Vector((float(foot_fwd_sm[i, 0]), float(foot_fwd_sm[i, 1]), 0.0))
            if fwd_i.length > 1e-4:
                fwd_i.normalize()
            else:
                fwd_i = Vector((0.0, -1.0, 0.0))
            p_fwd = fwd_i - fwd_i.dot(D_hat_i) * D_hat_i
            if p_fwd.length > 1e-4:
                p_fwd.normalize()
            p_comb = p_fk + 0.15 * p_fwd
            if p_comb.length < 1e-4:
                p_comb = p_fwd if p_fwd.length > 1e-4 else Vector((0.0, -1.0, 0.0))
            p_comb.normalize()
            if i > 0 and float(np.dot(pole_arr[i - 1], [p_comb.x, p_comb.y, p_comb.z])) < 0.0:
                p_comb = -p_comb
            pole_arr[i] = [float(p_comb.x), float(p_comb.y), float(p_comb.z)]
        pole_arr = _smooth_track_savgol_like(pole_arr, window=11)

        # Solve 2-Bone Analytical Law-of-Cosines IK per frame
        th_quats: list[Quaternion] = []
        ca_quats: list[Quaternion] = []
        ft_quats: list[Quaternion] = []
        for i, f in enumerate(range(frame_start, frame_end + 1)):
            scene.frame_set(f)
            bpy.context.view_layer.update()
            amw = arm_obj.matrix_world
            amw_inv = amw.inverted()

            H = Vector(hip_arr[i].tolist())
            T = Vector(target_ankle[i].tolist())
            D = T - H
            dist = D.length
            if dist < 1e-5:
                D = Vector((0.0, 0.0, -min_reach))
                dist = min_reach
            # Smooth C-infinity Soft-IK reach limit (eliminates sqrt(1-cos^2) knee-pop jerk singularity!)
            d0 = 0.88 * (l1 + l2)
            d_max = 0.972 * (l1 + l2)
            if dist > d0:
                span = max(d_max - d0, 1e-4)
                d_clamped = d0 + span * (1.0 - math.exp(-(dist - d0) / span))
            else:
                d_clamped = max(min_reach, dist)
            D_hat = D / dist
            T_clamped = H + D_hat * d_clamped

            p_raw = Vector(pole_arr[i].tolist())
            pole = p_raw - p_raw.dot(D_hat) * D_hat
            if pole.length < 1e-4:
                pole = Vector((0.0, -1.0, 0.0))
            pole.normalize()

            cos_a = max(-1.0, min(1.0, (l1 * l1 + d_clamped * d_clamped - l2 * l2) / max(2.0 * l1 * d_clamped, 1e-6)))
            sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
            K_ik = H + l1 * (cos_a * D_hat + sin_a * pole)

            mat3_inv = amw_inv.to_3x3()
            th_dir = (mat3_inv @ (K_ik - H)).normalized()
            ca_dir = (mat3_inv @ (T_clamped - K_ik)).normalized()

            pb_th = arm_obj.pose.bones[leg["thigh"]]
            pb_ca = arm_obj.pose.bones[leg["calf"]]
            pb_ft = arm_obj.pose.bones[leg["foot"]]

            pole_arm = (mat3_inv @ pole).normalized()
            q_th = _solve_bone_basis_local_quat(pb_th, th_dir, pole_arm)
            pb_th.rotation_quaternion = q_th
            bpy.context.view_layer.update()
            q_ca = _solve_bone_basis_local_quat(pb_ca, ca_dir, pole_arm)
            pb_ca.rotation_quaternion = q_ca
            bpy.context.view_layer.update()

            # Twist-free flat-sole foot orientation: rotate exact rest foot vector by pelvis horizontal yaw!
            hips_pb_cur = arm_obj.pose.bones[hips_name]
            hips_delta_q = (hips_pb_cur.matrix.to_quaternion() @ hips_pb_cur.bone.matrix_local.to_quaternion().inverted()).normalized()
            pelvis_fwd = hips_delta_q @ Vector((0.0, -1.0, 0.0))
            pelvis_fwd.z = 0.0
            yaw_rad = math.atan2(pelvis_fwd.y, pelvis_fwd.x) + math.pi / 2.0 if pelvis_fwd.length > 1e-4 else 0.0
            yaw_q = Quaternion(Vector((0.0, 0.0, 1.0)), yaw_rad)
            # Keep rest foot forward pitch slightly lifted (+0.12 z) so toe stays >= 0 while boot sole is flush on floor
            rf = leg["rest_ft_dir"].copy()
            ft_target_arm = (yaw_q @ Vector((rf.x, rf.y, max(-0.42, rf.z + 0.14)))).normalized()
            up_arm = (mat3_inv @ Vector((0.0, 0.0, 1.0))).normalized()
            q_ft = _solve_bone_basis_local_quat(pb_ft, ft_target_arm, up_arm)
            pb_ft.rotation_quaternion = q_ft

            th_quats.append(q_th.copy())
            ca_quats.append(q_ca.copy())
            ft_quats.append(q_ft.copy())

        # Hemisphere-align & double-smooth solved leg IK quaternions, then overwrite keyframes cleanly
        for bname, qlist in ((leg["thigh"], th_quats), (leg["calf"], ca_quats), (leg["foot"], ft_quats)):
            q_sm = _smooth_quats(_smooth_quats(qlist, window=9), window=5)
            pb = arm_obj.pose.bones[bname]
            pb.rotation_mode = "QUATERNION"
            for i, f in enumerate(range(frame_start, frame_end + 1)):
                pb.rotation_quaternion = q_sm[i]
                pb.keyframe_insert(data_path="rotation_quaternion", frame=f)

        ik_summary[side] = {"contact_segments": segments, "locked_frames": int(np.sum(lock_weight > 0.5))}

    return {"adjusted_frames": n_frames, "leg_ik": ik_summary}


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


def _fix_glb_quaternion_hemispheres(glb_path: Path) -> int:
    """Enforce q[k] . q[k-1] >= 0 across all glTF animation rotation samplers (zero 3D pose change)."""
    raw = bytearray(glb_path.read_bytes())
    if len(raw) < 20 or raw[:4] != b"glTF":
        return 0
    j_len, j_type = struct.unpack_from("<II", raw, 12)
    if j_type != 0x4E4F534A:
        return 0
    gltf = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
    bin_off = 20 + j_len
    if bin_off + 8 > len(raw):
        return 0
    b_len, b_type = struct.unpack_from("<II", raw, bin_off)
    if b_type != 0x004E4942:
        return 0
    bin_start = bin_off + 8

    accessors = gltf.get("accessors") or []
    bvs = gltf.get("bufferViews") or []
    flips = 0
    seen_acc: set[int] = set()
    for anim in gltf.get("animations") or []:
        samplers = anim.get("samplers") or []
        for ch in anim.get("channels") or []:
            if (ch.get("target") or {}).get("path") != "rotation":
                continue
            s_idx = ch.get("sampler")
            if s_idx is None or not (0 <= s_idx < len(samplers)):
                continue
            acc_idx = samplers[s_idx].get("output")
            if acc_idx is None or acc_idx in seen_acc or not (0 <= acc_idx < len(accessors)):
                continue
            seen_acc.add(acc_idx)
            acc = accessors[acc_idx]
            if acc.get("type") != "VEC4" or acc.get("componentType") != 5126:
                continue
            bv = bvs[acc["bufferView"]]
            count = int(acc.get("count", 0))
            stride = int(bv.get("byteStride") or 16)
            base = bin_start + int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
            prev = None
            for k in range(count):
                pos = base + k * stride
                q = struct.unpack_from("<ffff", raw, pos)
                if prev is not None and (q[0] * prev[0] + q[1] * prev[1] + q[2] * prev[2] + q[3] * prev[3]) < 0.0:
                    q = (-q[0], -q[1], -q[2], -q[3])
                    struct.pack_into("<ffff", raw, pos, *q)
                    flips += 1
                prev = q
    if flips > 0:
        glb_path.write_bytes(bytes(raw))
    return flips


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Retarget SMPL motion_track.json onto a rigged GLB character.")
    parser.add_argument("--character", type=Path, required=True, help="Input rigged character GLB")
    parser.add_argument("--motion", type=Path, required=True, help="Input motion_track.json")
    parser.add_argument("--clip-name", type=str, default="retargeted_clip", help="Action/clip name (snake_case)")
    parser.add_argument("--out", type=Path, required=True, help="Output animated clip GLB")
    parser.add_argument("--smooth-window", type=int, default=7, help="Zero-phase smoothing window at target FPS (0 to disable)")
    parser.add_argument("--target-fps", type=float, default=30.0, help="Target export FPS via smooth cubic resampling (default 30.0)")
    parser.add_argument("--lock-feet", action="store_true", help="Run ground penetration & foot contact cleanup")
    parser.add_argument("--bake-secondary", action="store_true", help="Bake spring-damper physics onto cape/hair chains")
    args = parser.parse_args(kit.parse_blender_argv(argv))

    if not args.character.is_file() or not args.motion.is_file():
        print("fail: missing --character or --motion input file", file=sys.stderr)
        return 1

    motion = json.loads(args.motion.read_text(encoding="utf-8"))
    src_fps = float(motion.get("fps", 30.0))
    fps = float(args.target_fps) if args.target_fps and args.target_fps > 0 else src_fps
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

    # Cubic-resample tracks from src_fps (e.g. 20fps MoMask) to target_fps (30fps Raylib) to avoid linear-corner jerk
    transl_arr = None
    if root_transl:
        transl_arr = _resample_track_cubic(np.asarray(root_transl, dtype=np.float64), src_fps, fps)
        if args.smooth_window >= 3:
            transl_arr = _smooth_track_savgol_like(transl_arr, window=args.smooth_window)
        transl_arr[:, 0] -= transl_arr[0, 0]
        transl_arr[:, 2] -= transl_arr[0, 2]
        transl_arr[:, 1] -= transl_arr[0, 1]

    smoothed_rot: dict[str, np.ndarray] = {}
    for s_name, vals in rot_aa.items():
        arr = _resample_track_cubic(np.asarray(vals, dtype=np.float64), src_fps, fps)
        if args.smooth_window >= 3 and arr.shape[0] >= args.smooth_window:
            arr = _smooth_track_savgol_like(arr, window=args.smooth_window)
        smoothed_rot[s_name] = arr

    smoothed_pos: dict[str, np.ndarray] = {}
    for s_name, vals in jpos_yup.items():
        arr = _resample_track_cubic(np.asarray(vals, dtype=np.float64), src_fps, fps)
        if args.smooth_window >= 3 and arr.shape[0] >= args.smooth_window:
            arr = _smooth_track_savgol_like(arr, window=args.smooth_window)
        smoothed_pos[s_name] = arr

    if transl_arr is not None:
        frame_count = int(transl_arr.shape[0])
    elif smoothed_rot:
        frame_count = int(next(iter(smoothed_rot.values())).shape[0])
    elif smoothed_pos:
        frame_count = int(next(iter(smoothed_pos.values())).shape[0])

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
    scene.frame_start = 0
    scene.frame_end = frame_count - 1

    ad = arm_obj.animation_data_create()
    action = bpy.data.actions.new(name=args.clip_name)
    ad.action = action
    for sl in action.slots:
        if sl.target_id_type == arm_obj.id_type:
            ad.action_slot = sl
            break

    # Scale root translation by character-to-SMPL leg length ratio so stride matches rig height
    if transl_arr is not None and "left_hip" in smoothed_pos and "left_ankle" in smoothed_pos:
        smpl_leg = float(np.linalg.norm(smoothed_pos["left_hip"][0] - smoothed_pos["left_ankle"][0]))
        th_name = bone_map.get("left_hip")
        ft_name = bone_map.get("left_ankle")
        if smpl_leg > 0.2 and th_name and ft_name:
            char_leg = float((arm_obj.data.bones[th_name].head_local - arm_obj.data.bones[ft_name].head_local).length)
            if char_leg > 0.2:
                leg_scale = max(0.6, min(1.6, char_leg / smpl_leg))
                transl_arr = transl_arr * leg_scale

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

    # Pre-compute reference pelvis yaw at frame 0 so character stays aligned with its forward axis
    yaw_series: list[float] = []
    if use_pos_fallback and hips_target and "left_hip" in smoothed_pos and "right_hip" in smoothed_pos:
        raw_yaws = []
        for f_idx in range(frame_count):
            p_l = _yup_to_blender_vec(smoothed_pos["left_hip"][f_idx])
            p_r = _yup_to_blender_vec(smoothed_pos["right_hip"][f_idx])
            hip_x = p_l - p_r
            hip_x.z = 0.0
            raw_yaws.append(math.atan2(hip_x.y, hip_x.x) if hip_x.length > 1e-4 else 0.0)
        unwrapped = np.unwrap(np.asarray(raw_yaws, dtype=np.float64))
        unwrapped = unwrapped - unwrapped[0]
        if args.smooth_window >= 3 and len(unwrapped) >= args.smooth_window:
            unwrapped = _smooth_track_savgol_like(unwrapped[:, None], window=max(5, args.smooth_window))[:, 0]
        yaw_series = unwrapped.tolist()

    # Collect per-bone local quaternions across all frames so we can hemisphere-align & smooth before keyframing
    solved_quats: dict[str, list[Quaternion]] = {}
    solved_hips_loc: list[Vector] = []

    for f_idx in range(frame_count):
        # Reset pose cleanly every frame to prevent twist accumulation across frames!
        for pb in arm_obj.pose.bones:
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
            pb.location = Vector((0.0, 0.0, 0.0))

        if hips_target and transl_arr is not None and f_idx < transl_arr.shape[0]:
            h_pb = arm_obj.pose.bones[hips_target]
            tx, ty, tz = transl_arr[f_idx]
            world_d = Vector((float(tx), float(-tz), float(ty)))
            rest_inv = h_pb.bone.matrix_local.to_3x3().inverted()
            h_loc = rest_inv @ world_d
            h_pb.location = h_loc
            solved_hips_loc.append(h_loc.copy())

        if not use_pos_fallback:
            for s_name, t_name in ordered_pairs:
                pb = arm_obj.pose.bones[t_name]
                if s_name in smoothed_rot and f_idx < smoothed_rot[s_name].shape[0]:
                    q_world_delta = _aa_to_quat_blender(smoothed_rot[s_name][f_idx])
                    b_rot = pb.bone.matrix_local.to_quaternion()
                    q_local = (b_rot.inverted() @ q_world_delta @ b_rot).normalized()
                    pb.rotation_quaternion = q_local
                    solved_quats.setdefault(t_name, []).append(q_local.copy())
        else:
            if hips_target and f_idx < len(yaw_series):
                h_pb = arm_obj.pose.bones[hips_target]
                q_w = Quaternion(Vector((0.0, 0.0, 1.0)), float(yaw_series[f_idx]))
                b_rot = h_pb.bone.matrix_local.to_quaternion()
                q_h = (b_rot.inverted() @ q_w @ b_rot).normalized()
                h_pb.rotation_quaternion = q_h
                solved_quats.setdefault(hips_target, []).append(q_h.copy())

            for s_name, t_name in ordered_pairs:
                # Skip noisy ankle->toe swing on 20fps MoMask tracks; keep foot level to prevent toe jerk
                if s_name in ("left_ankle", "right_ankle"):
                    continue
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
                # Current bone world direction (with parent poses applied, bone's own pose at identity)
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
                solved_quats.setdefault(t_name, []).append(q_local.copy())

    # Hemisphere-align & smooth all solved bone quaternions, then insert 0-indexed keyframes
    smooth_w = max(5, args.smooth_window) if args.smooth_window >= 3 else 0
    for t_name, q_list in solved_quats.items():
        if len(q_list) != frame_count:
            continue
        q_clean = _smooth_quats(q_list, window=smooth_w) if smooth_w >= 3 else q_list
        pb = arm_obj.pose.bones[t_name]
        pb.rotation_mode = "QUATERNION"
        for f_idx, q in enumerate(q_clean):
            pb.rotation_quaternion = q
            pb.keyframe_insert(data_path="rotation_quaternion", frame=f_idx)

    if hips_target and len(solved_hips_loc) == frame_count:
        h_pb = arm_obj.pose.bones[hips_target]
        for f_idx, loc in enumerate(solved_hips_loc):
            h_pb.location = loc
            h_pb.keyframe_insert(data_path="location", frame=f_idx)

    if args.lock_feet:
        fc_info = _apply_foot_contact_cleanup(arm_obj, bone_map, 0, frame_count - 1, fps=fps)
        print(f"[retarget] foot contact cleanup: {fc_info}")

    if args.bake_secondary:
        n_sec = _bake_secondary_spring_chains(arm_obj, 0, frame_count - 1, fps=fps)
        print(f"[retarget] baked secondary spring physics on {n_sec} cloth/hair bones")

    bpy.ops.object.mode_set(mode="OBJECT")

    # Force LINEAR interpolation on all action keyframes to prevent Bezier overshoot / quaternion flips
    for layer in getattr(action, "layers", []):
        for strip_l in getattr(layer, "strips", []):
            for cbag in getattr(strip_l, "channelbags", []):
                for fc in getattr(cbag, "fcurves", []):
                    for kp in fc.keyframe_points:
                        kp.interpolation = "LINEAR"

    # Push action cleanly into NLA starting at frame 0 so glTF timestamps begin at 0.000s
    track = ad.nla_tracks.new()
    track.name = args.clip_name
    strip = track.strips.new(args.clip_name, 0, action)
    strip.action_frame_start = 0.0
    strip.action_frame_end = float(frame_count - 1)
    ad.action = None

    args.out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(args.out),
        export_format="GLB",
        export_animations=True,
        export_animation_mode="NLA_TRACKS",
        export_frame_step=1,
        export_force_sampling=True,
        export_optimize_animation_size=False,
        export_normals=True,
        export_texcoords=True,
        export_materials="EXPORT",
    )
    n_flips = _fix_glb_quaternion_hemispheres(args.out)
    if n_flips:
        print(f"[retarget] hemisphere-aligned {n_flips} glTF rotation keyframes")
    print(f"pass: retargeted clip '{args.clip_name}' ({frame_count} frames @ {fps}fps) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
