#!/usr/bin/env python3
"""Pure-Python + mathutils deterministic motion solvers for Blender 5.3."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import bpy
from bpy_extras import anim_utils
from mathutils import Euler, Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit  # noqa: E402


def enforce_quaternion_continuity(quats: list[Quaternion]) -> list[Quaternion]:
    """Normalize and enforce hemisphere continuity (dot >= 0) across consecutive frames."""
    if not quats:
        return []
    out: list[Quaternion] = []
    prev: Quaternion | None = None
    for q in quats:
        qn = q.copy()
        if qn.magnitude < 1e-8:
            qn = Quaternion((1.0, 0.0, 0.0, 0.0))
        else:
            qn.normalize()
        if prev is not None and qn.dot(prev) < 0.0:
            qn = -qn
        out.append(qn)
        prev = qn
    return out


def yup_euler_deg_to_blender_quat(rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> Quaternion:
    """Convert +Y-up XYZ Euler degrees into a Blender character-space Quaternion.

    Uses Euler.to_quaternion() before axis conjugation so multi-turn/360deg spins
    preserve double-cover sign (-q at 360deg) without SO(3) matrix collapse.
    """
    q_yup = Euler((math.radians(float(rx)), math.radians(float(ry)), math.radians(float(rz))), "XYZ").to_quaternion()
    q_bl = Quaternion((q_yup.w, q_yup.x, -q_yup.z, q_yup.y))
    q_bl.normalize()
    return q_bl


def set_bone_char_delta(
    arm_obj: bpy.types.Object,
    bone_name: str,
    q_char_delta: Quaternion,
) -> Quaternion:
    """Compute roll-invariant bone-local rotation for a character-space delta quaternion."""
    bone = arm_obj.data.bones.get(bone_name)
    if bone is None:
        raise KeyError(f"Bone '{bone_name}' not found in armature '{arm_obj.name}'")
    q_rest_arm = bone.matrix_local.to_quaternion()
    q_rest_arm.normalize()
    q_local = q_rest_arm.inverted() @ q_char_delta @ q_rest_arm
    q_local.normalize()
    return q_local


def set_bone_world_target(
    arm_obj: bpy.types.Object,
    bone_name: str,
    r_target_arm: Matrix,
    pose_mats_arm: dict[str, Matrix],
) -> Quaternion:
    """Compute bone-local basis quaternion to reach target orientation r_target_arm in armature space."""
    bone = arm_obj.data.bones.get(bone_name)
    if bone is None:
        raise KeyError(f"Bone '{bone_name}' not found in armature '{arm_obj.name}'")

    r_target_3 = r_target_arm.to_3x3()
    m_rest_arm = bone.matrix_local.copy()
    r_rest_arm = m_rest_arm.to_3x3()

    if bone.parent is not None:
        p_name = bone.parent.name
        m_pose_parent = pose_mats_arm.get(p_name, bone.parent.matrix_local)
        m_rest_rel = bone.parent.matrix_local.inverted() @ m_rest_arm
        r_ref = m_pose_parent.to_3x3() @ m_rest_rel.to_3x3()
        r_basis = r_ref.inverted() @ r_target_3
        pose_mats_arm[bone_name] = m_pose_parent @ m_rest_rel @ r_basis.to_4x4()
    else:
        r_basis = r_rest_arm.inverted() @ r_target_3
        pose_mats_arm[bone_name] = m_rest_arm @ r_basis.to_4x4()

    q_basis = r_basis.to_quaternion()
    q_basis.normalize()
    return q_basis


def aim_bone_basis(
    rest_dir_arm: Vector,
    target_dir_arm: Vector,
    pole_dir_arm: Vector | None = None,
) -> Matrix:
    """Compute minimum-twist or pole-aligned 3x3 rotation mapping rest_dir_arm to target_dir_arm."""
    if rest_dir_arm.length < 1e-8 or target_dir_arm.length < 1e-8:
        return Matrix.Identity(3)
    u = rest_dir_arm.normalized()
    v = target_dir_arm.normalized()

    if pole_dir_arm is not None and pole_dir_arm.length > 1e-6:
        p = pole_dir_arm.normalized()
        pu = p - u * p.dot(u)
        pv = p - v * p.dot(v)
        if pu.length > 1e-4 and pv.length > 1e-4:
            pu.normalize()
            pv.normalize()
            wu = u.cross(pu).normalized()
            wv = v.cross(pv).normalized()
            b_rest = Matrix((u, pu, wu)).transposed()
            b_targ = Matrix((v, pv, wv)).transposed()
            return b_targ @ b_rest.inverted()

    return u.rotation_difference(v).to_matrix()


def solve_two_bone_ik_world(
    p_root: Vector,
    p_target: Vector,
    pole_dir: Vector,
    len1: float,
    len2: float,
) -> tuple[Vector, Vector]:
    """Closed-form analytical 2-bone IK returning (p_mid, p_end) with 0.999 soft clamp."""
    l1 = max(float(len1), 1e-5)
    l2 = max(float(len2), 1e-5)
    d_vec = Vector(p_target) - Vector(p_root)
    dist = d_vec.length
    if dist < 1e-6:
        dir_rt = Vector((0.0, 0.0, -1.0))
    else:
        dir_rt = d_vec / dist

    max_reach = 0.999 * (l1 + l2)
    min_reach = max(abs(l1 - l2) + 1e-4, 1e-4)
    clamped = max(min_reach, min(dist, max_reach))
    p_end = Vector(p_root) + dir_rt * clamped

    cos_alpha = (l1 * l1 + clamped * clamped - l2 * l2) / (2.0 * l1 * clamped)
    cos_alpha = max(-1.0, min(1.0, cos_alpha))
    sin_alpha = math.sqrt(max(0.0, 1.0 - cos_alpha * cos_alpha))

    pole_v = Vector(pole_dir)
    pole_perp = pole_v - dir_rt * pole_v.dot(dir_rt)
    if pole_perp.length < 1e-6:
        fallback = Vector((0.0, -1.0, 0.0)) if abs(dir_rt.y) < 0.9 else Vector((1.0, 0.0, 0.0))
        pole_perp = fallback - dir_rt * fallback.dot(dir_rt)
    pole_hat = pole_perp.normalized()

    p_mid = Vector(p_root) + dir_rt * (l1 * cos_alpha) + pole_hat * (l1 * sin_alpha)
    return p_mid, p_end


def _compute_hip_clamp_delta_z(
    p_hip_bl: Vector,
    p_ankle_bl: Vector,
    max_reach: float,
) -> float:
    """Return positive downward Z shift needed so dist(p_hip_bl - (0,0,dz), p_ankle_bl) <= max_reach."""
    delta = p_hip_bl - p_ankle_bl
    horiz2 = delta.x * delta.x + delta.y * delta.y
    dist = delta.length
    if dist <= max_reach:
        return 0.0
    rem_z2 = max(0.0, max_reach * max_reach - horiz2)
    allowed_dz = math.sqrt(rem_z2)
    target_hip_z = p_ankle_bl.z + allowed_dz
    return max(0.0, p_hip_bl.z - target_hip_z)


def compute_leg_ankle_target_bl(
    arm_obj: bpy.types.Object,
    side: str,
    hips_pos_bl: Vector,
    leg_spec_yup: dict[str, Any],
    rest_ankle_height_yup: float | None = None,
) -> tuple[Vector, float, float]:
    """Resolve desired ankle target in Blender armature space plus (heel_lift_deg, toe_roll_deg)."""
    bones = arm_obj.data.bones
    foot_b = bones[f"foot_{side}"]
    hips_b = bones["hips"]

    rest_ankle_bl = foot_b.head_local.copy()
    rest_ankle_yup = kit.blender_to_yup_pos(rest_ankle_bl)
    rest_hips_yup = kit.blender_to_yup_pos(hips_b.head_local)
    base_ankle_y = float(rest_ankle_yup.y) if rest_ankle_height_yup is None else float(rest_ankle_height_yup)

    planted = bool(leg_spec_yup.get("planted", False))
    heel_lift = float(leg_spec_yup.get("heel_lift", 0.0))
    toe_roll = float(leg_spec_yup.get("toe_roll", 0.0))
    foot_len = max((foot_b.tail_local - foot_b.head_local).length, 0.05)

    hips_yup = kit.blender_to_yup_pos(hips_pos_bl)

    if "target_pos" in leg_spec_yup and leg_spec_yup["target_pos"] is not None:
        tp = leg_spec_yup["target_pos"]
        ankle_yup = Vector((float(tp[0]), float(tp[1]), float(tp[2])))
    elif "pos_rel_hips" in leg_spec_yup and leg_spec_yup["pos_rel_hips"] is not None:
        rel = leg_spec_yup["pos_rel_hips"]
        ankle_yup = hips_yup + Vector((float(rel[0]), float(rel[1]), float(rel[2])))
        if planted:
            ankle_yup.y = base_ankle_y
        else:
            ankle_yup.y = max(ankle_yup.y, base_ankle_y)
    else:
        ankle_yup = Vector((rest_ankle_yup.x, base_ankle_y, rest_ankle_yup.z))
        if not planted:
            ankle_yup.x += hips_yup.x - rest_hips_yup.x
            ankle_yup.z += hips_yup.z - rest_hips_yup.z

    if planted:
        lift_offset = foot_len * math.sin(math.radians(max(0.0, heel_lift)))
        ankle_yup.y = base_ankle_y + lift_offset
    else:
        ankle_yup.y = max(ankle_yup.y, base_ankle_y)

    return kit.yup_to_blender_pos(ankle_yup), heel_lift, toe_roll


def solve_leg_ik_and_foot_lock(
    arm_obj: bpy.types.Object,
    side: str,
    hips_pos_bl: Vector,
    hips_rot_bl: Quaternion,
    leg_spec_yup: dict[str, Any],
    pose_mats_arm: dict[str, Matrix] | None = None,
    rest_ankle_height_yup: float | None = None,
) -> dict[str, Quaternion]:
    """Solve 2-bone leg IK with sole-preserving ankle lock and hip hyperextension clamp."""
    bones = arm_obj.data.bones
    thigh_name = f"thigh_{side}"
    shin_name = f"shin_{side}"
    foot_name = f"foot_{side}"
    toe_name = f"toe_{side}"

    thigh_b = bones[thigh_name]
    shin_b = bones[shin_name]
    foot_b = bones[foot_name]
    hips_b = bones["hips"]

    if pose_mats_arm is None:
        pose_mats_arm = {}

    # Ensure hips pose matrix is seeded in pose_mats_arm
    if "hips" not in pose_mats_arm:
        hips_rest = hips_b.matrix_local
        hips_rest_q = hips_rest.to_quaternion()
        hips_local_q = set_bone_char_delta(arm_obj, "hips", hips_rot_bl)
        hips_delta_pos = hips_pos_bl - hips_rest.translation
        hips_local_pos = hips_rest_q.inverted() @ hips_delta_pos
        pose_mats_arm["hips"] = (
            hips_rest
            @ Matrix.Translation(hips_local_pos)
            @ hips_local_q.to_matrix().to_4x4()
        )

    m_hips_pose = pose_mats_arm["hips"]
    m_thigh_rest_rel = hips_b.matrix_local.inverted() @ thigh_b.matrix_local
    p_hip_bl = (m_hips_pose @ m_thigh_rest_rel).translation

    p_ankle_bl, heel_lift, toe_roll = compute_leg_ankle_target_bl(
        arm_obj,
        side,
        hips_pos_bl,
        leg_spec_yup,
        rest_ankle_height_yup=rest_ankle_height_yup,
    )

    len1 = max(thigh_b.length, (shin_b.head_local - thigh_b.head_local).length)
    len2 = max(shin_b.length, (foot_b.head_local - shin_b.head_local).length)
    max_reach = 0.999 * (len1 + len2)

    dz = _compute_hip_clamp_delta_z(p_hip_bl, p_ankle_bl, max_reach)
    if dz > 1e-6:
        hips_pos_bl.z -= dz
        p_hip_bl.z -= dz
        m_hips_pose = m_hips_pose.copy()
        m_hips_pose.translation = Vector((m_hips_pose.translation.x, m_hips_pose.translation.y, m_hips_pose.translation.z - dz))
        pose_mats_arm["hips"] = m_hips_pose

    if "pole_dir" in leg_spec_yup and leg_spec_yup["pole_dir"] is not None:
        pd = leg_spec_yup["pole_dir"]
        pole_bl = kit.yup_to_blender_pos(Vector((float(pd[0]), float(pd[1]), float(pd[2]))))
    else:
        hips_yaw_only = Quaternion((0.0, 0.0, 1.0), hips_rot_bl.to_euler("XYZ").z)
        pole_bl = hips_yaw_only @ Vector((0.0, -1.0, 0.0))

    p_knee_bl, p_ankle_solved_bl = solve_two_bone_ik_world(p_hip_bl, p_ankle_bl, pole_bl, len1, len2)

    thigh_rest_dir = (thigh_b.tail_local - thigh_b.head_local).normalized()
    shin_rest_dir = (shin_b.tail_local - shin_b.head_local).normalized()

    r_thigh_target = aim_bone_basis(thigh_rest_dir, p_knee_bl - p_hip_bl, pole_bl) @ thigh_b.matrix_local.to_3x3()
    q_thigh = set_bone_world_target(arm_obj, thigh_name, r_thigh_target, pose_mats_arm)

    r_shin_target = aim_bone_basis(shin_rest_dir, p_ankle_solved_bl - p_knee_bl, pole_bl) @ shin_b.matrix_local.to_3x3()
    q_shin = set_bone_world_target(arm_obj, shin_name, r_shin_target, pose_mats_arm)

    planted = bool(leg_spec_yup.get("planted", False))
    foot_yaw_deg = float(leg_spec_yup.get("hip_yaw", 0.0))
    ankle_pitch_deg = float(leg_spec_yup.get("ankle_pitch", 0.0))
    if planted:
        q_foot_world_delta = yup_euler_deg_to_blender_quat(rx=heel_lift, ry=foot_yaw_deg, rz=0.0)
        r_foot_target = q_foot_world_delta.to_matrix() @ foot_b.matrix_local.to_3x3()
        q_foot = set_bone_world_target(arm_obj, foot_name, r_foot_target, pose_mats_arm)
    else:
        q_foot_delta = yup_euler_deg_to_blender_quat(rx=ankle_pitch_deg + heel_lift, ry=0.0, rz=0.0)
        q_foot = set_bone_char_delta(arm_obj, foot_name, q_foot_delta)
        m_shin_pose = pose_mats_arm[shin_name]
        m_foot_rel = shin_b.matrix_local.inverted() @ foot_b.matrix_local
        pose_mats_arm[foot_name] = m_shin_pose @ m_foot_rel @ q_foot.to_matrix().to_4x4()

    out: dict[str, Quaternion] = {
        thigh_name: q_thigh,
        shin_name: q_shin,
        foot_name: q_foot,
    }

    if toe_name in bones:
        if planted and abs(heel_lift) > 1e-4 and abs(toe_roll) < 1e-4:
            toe_pitch = -heel_lift
        else:
            toe_pitch = -toe_roll
        q_toe_delta = yup_euler_deg_to_blender_quat(rx=toe_pitch, ry=0.0, rz=0.0)
        out[toe_name] = set_bone_char_delta(arm_obj, toe_name, q_toe_delta)

    return out


def simulate_secondary_chain(
    parent_world_mats: list[Matrix],
    rest_chain_dirs_local: list[Vector],
    rest_chain_mats_local: list[Matrix],
    params: dict[str, Any],
    fps: float,
    loop: bool = True,
) -> list[list[Quaternion]]:
    """Second-order spring-damper solver in Blender armature space with periodic loop closure."""
    n_frames = len(parent_world_mats)
    n_bones = len(rest_chain_mats_local)
    if n_frames == 0 or n_bones == 0:
        return [[] for _ in range(n_bones)]

    f = max(float(params.get("f", 2.5)), 0.05)
    zeta = max(float(params.get("zeta", 0.35)), 0.0)
    r_resp = float(params.get("r", 0.5))
    gravity = float(params.get("gravity", 9.81))
    drag = max(float(params.get("drag", 0.2)), 0.0)
    max_angle_deg = max(float(params.get("max_angle_deg", 45.0)), 1.0)
    max_angle_rad = math.radians(max_angle_deg)

    wind_yup = params.get("wind", [0.0, 0.0, 0.0])
    wind_bl = kit.yup_to_blender_pos(wind_yup) if wind_yup is not None else Vector((0.0, 0.0, 0.0))

    min_back_z_yup = params.get("min_back_z", None)
    min_y_bl: float | None = None
    if min_back_z_yup is not None:
        min_y_bl = float(kit.yup_to_blender_pos((0.0, 0.0, float(min_back_z_yup))).y)

    omega = 2.0 * math.pi * f
    k_spring = omega * omega
    k_damp = 2.0 * zeta * omega
    k3 = r_resp * zeta / max(omega, 1e-4)
    dt = 1.0 / max(float(fps), 1.0)
    substeps = max(1, int(math.ceil(omega * dt / 0.35)))
    sub_dt = dt / substeps

    # Pre-normalize local rest directions
    local_dirs = [Vector(d).normalized() if Vector(d).length > 1e-8 else Vector((0.0, 1.0, 0.0)) for d in rest_chain_dirs_local]

    # Initialize state from frame 0 rest pose
    state_dirs: list[Vector] = []
    state_vels: list[Vector] = []
    prev_targets: list[Vector] = []
    cur_m = parent_world_mats[0].copy()
    for b_idx in range(n_bones):
        cur_m = cur_m @ rest_chain_mats_local[b_idx]
        d0 = (cur_m.to_3x3() @ local_dirs[b_idx]).normalized()
        state_dirs.append(d0.copy())
        state_vels.append(Vector((0.0, 0.0, 0.0)))
        prev_targets.append(d0.copy())

    ext_accel = Vector((0.0, 0.0, -gravity * 0.25)) + wind_bl * 0.65

    def _step_frame(m_parent_root: Matrix, record: bool, out_tracks: list[list[Quaternion]]) -> None:
        nonlocal prev_targets
        m_parent = m_parent_root.copy()
        for b_idx in range(n_bones):
            m_rest_rel = rest_chain_mats_local[b_idx]
            m_target = m_parent @ m_rest_rel
            d_rest_arm = (m_target.to_3x3() @ local_dirs[b_idx]).normalized()
            d_target_vel = (d_rest_arm - prev_targets[b_idx]) / dt
            prev_targets[b_idx] = d_rest_arm.copy()

            d_cur = state_dirs[b_idx]
            v_cur = state_vels[b_idx]

            # External force projected orthogonal to current bone direction
            ext_perp = ext_accel - d_cur * ext_accel.dot(d_cur)
            for _ in range(substeps):
                accel = (
                    (d_rest_arm - d_cur) * k_spring
                    + d_target_vel * (k_spring * k3)
                    - v_cur * (k_damp + drag)
                    + ext_perp * 0.05
                )
                v_cur = v_cur + accel * sub_dt
                d_cur = (d_cur + v_cur * sub_dt).normalized()

            # Cone clamp around d_rest_arm
            dot_val = max(-1.0, min(1.0, d_cur.dot(d_rest_arm)))
            ang = math.acos(dot_val)
            if ang > max_angle_rad:
                rot_axis = d_rest_arm.cross(d_cur)
                if rot_axis.length > 1e-6:
                    q_clamp = Quaternion(rot_axis.normalized(), max_angle_rad)
                    d_cur = (q_clamp @ d_rest_arm).normalized()
                    v_cur = v_cur * 0.5

            # Torso / hip back-plane push-out (Blender +Y is character back)
            if min_y_bl is not None:
                seg_len = max(m_rest_rel.translation.length, 0.25)
                head_pos = m_target.translation
                tip_pos = head_pos + d_cur * seg_len
                if tip_pos.y < min_y_bl:
                    tip_pos.y = min_y_bl
                    d_pushed = tip_pos - head_pos
                    if d_pushed.length > 1e-6:
                        d_cur = d_pushed.normalized()
                        v_cur.y = max(0.0, v_cur.y)

            state_dirs[b_idx] = d_cur
            state_vels[b_idx] = v_cur

            r_aim = aim_bone_basis(d_rest_arm, d_cur)
            r_target_arm = r_aim @ m_target.to_3x3()
            r_basis = m_target.to_3x3().inverted() @ r_target_arm
            q_basis = r_basis.to_quaternion()
            q_basis.normalize()

            if record:
                out_tracks[b_idx].append(q_basis)

            m_parent = m_target @ r_basis.to_4x4()

    tracks: list[list[Quaternion]] = [[] for _ in range(n_bones)]
    if loop and n_frames >= 2:
        n_intervals = n_frames - 1
        for cycle in range(3):
            if cycle < 2:
                for f_idx in range(n_intervals):
                    _step_frame(parent_world_mats[f_idx], record=False, out_tracks=tracks)
            else:
                for f_idx in range(n_frames):
                    _step_frame(parent_world_mats[f_idx], record=True, out_tracks=tracks)

        # Blend residual seam smoothly across [0..N] so q[0] == q[N] bit-for-bit
        for b_idx in range(n_bones):
            raw = tracks[b_idx]
            q0 = raw[0].copy()
            q_end = raw[-1].copy()
            if q_end.dot(q0) < 0.0:
                q_end = -q_end
            q_err = q0 @ q_end.inverted()
            q_err.normalize()
            if q_err.w < 0.0:
                q_err = -q_err
            blended: list[Quaternion] = []
            for k in range(n_frames):
                w = k / max(1, n_intervals)
                # Smoothstep blend across the full cycle
                ws = w * w * (3.0 - 2.0 * w)
                corr = Quaternion((1.0, 0.0, 0.0, 0.0)).slerp(q_err, ws)
                qk = corr @ raw[k]
                qk.normalize()
                blended.append(qk)
            blended[-1] = blended[0].copy()
            tracks[b_idx] = enforce_quaternion_continuity(blended)
    else:
        for f_idx in range(n_frames):
            _step_frame(parent_world_mats[f_idx], record=True, out_tracks=tracks)
        for b_idx in range(n_bones):
            tracks[b_idx] = enforce_quaternion_continuity(tracks[b_idx])

    return tracks


def _get_action_channelbag(action: bpy.types.Action) -> Any | None:
    """Retrieve first channelbag from a Blender 5.3 Slotted Action."""
    layers = getattr(action, "layers", None)
    if layers:
        for layer in layers:
            for strip in getattr(layer, "strips", ()):
                cbs = getattr(strip, "channelbags", None)
                if cbs:
                    return cbs[0]
    slots = getattr(action, "slots", None)
    if slots:
        for slot in slots:
            try:
                cb = anim_utils.action_get_channelbag_for_slot(action, slot)
                if cb is not None:
                    return cb
            except Exception:
                pass
    return None


def _estimate_leg_length(arm_obj: bpy.types.Object) -> float:
    bones = arm_obj.data.bones
    for side in ("l", "r"):
        th = bones.get(f"thigh_{side}")
        sh = bones.get(f"shin_{side}")
        if th is not None and sh is not None:
            return max(th.length + sh.length, 0.1)
    hips = bones.get("hips")
    if hips is not None:
        return max(float(hips.head_local.z), 0.1)
    return 1.0


def retarget_humanoid_action(
    src_arm: bpy.types.Object,
    src_action: bpy.types.Action,
    dst_arm: bpy.types.Object,
    clip_name: str | None = None,
) -> bpy.types.Action:
    """Retarget a humanoid_core Slotted Action via rest-pose delta transfer & leg-length hip scaling."""
    src_cb = _get_action_channelbag(src_action)
    if src_cb is None:
        raise ValueError(f"Action '{src_action.name}' has no Blender 5.3 channelbag")

    src_leg = _estimate_leg_length(src_arm)
    dst_leg = _estimate_leg_length(dst_arm)
    hip_scale = dst_leg / max(src_leg, 1e-4)

    if getattr(src_action, "use_frame_range", False) and src_action.frame_end > src_action.frame_start:
        f_start = int(round(src_action.frame_start))
        f_end = int(round(src_action.frame_end))
    else:
        all_frames = [int(round(kp.co.x)) for fc in src_cb.fcurves for kp in fc.keyframe_points]
        f_start = min(all_frames) if all_frames else 0
        f_end = max(all_frames) if all_frames else 30
    frames = list(range(f_start, f_end + 1))

    # Group FCurves by bone name and property
    bone_fcurves: dict[str, dict[str, dict[int, Any]]] = {}
    for fc in src_cb.fcurves:
        dp = fc.data_path
        if not dp.startswith('pose.bones["'):
            continue
        end_q = dp.find('"].')
        if end_q < 0:
            continue
        bname = dp[len('pose.bones["') : end_q].replace('\\"', '"')
        prop = dp[end_q + 3 :]
        bone_fcurves.setdefault(bname, {}).setdefault(prop, {})[int(fc.array_index)] = fc

    out_name = clip_name or f"{src_action.name}_retargeted"
    dst_action = bpy.data.actions.new(name=out_name)
    dst_action.use_frame_range = True
    dst_action.frame_start = 0
    dst_action.frame_end = max(1, f_end - f_start)
    dst_action.use_cyclic = bool(getattr(src_action, "use_cyclic", False))
    dst_action.use_fake_user = True

    dst_slot = dst_action.slots.new(id_type="OBJECT", name=dst_arm.name)
    dst_cb = anim_utils.action_ensure_channelbag_for_slot(dst_action, dst_slot)
    dst_arm.animation_data_create()
    dst_arm.animation_data.action = dst_action
    dst_arm.animation_data.action_slot = dst_slot

    src_bones = src_arm.data.bones
    dst_bones = dst_arm.data.bones

    for bname, props in bone_fcurves.items():
        if bname not in src_bones or bname not in dst_bones:
            continue
        q_src_rest = src_bones[bname].matrix_local.to_quaternion()
        q_src_rest.normalize()
        q_dst_rest = dst_bones[bname].matrix_local.to_quaternion()
        q_dst_rest.normalize()

        escaped = bname.replace('"', '\\"')
        out_frames = [f - f_start for f in frames]

        if "rotation_quaternion" in props:
            comp_map = props["rotation_quaternion"]
            quats_dst: list[Quaternion] = []
            for f in frames:
                w = comp_map[0].evaluate(f) if 0 in comp_map else 1.0
                x = comp_map[1].evaluate(f) if 1 in comp_map else 0.0
                y = comp_map[2].evaluate(f) if 2 in comp_map else 0.0
                z = comp_map[3].evaluate(f) if 3 in comp_map else 0.0
                q_src_loc = Quaternion((w, x, y, z))
                if q_src_loc.magnitude < 1e-8:
                    q_src_loc = Quaternion((1.0, 0.0, 0.0, 0.0))
                else:
                    q_src_loc.normalize()
                q_char_delta = q_src_rest @ q_src_loc @ q_src_rest.inverted()
                q_dst_loc = q_dst_rest.inverted() @ q_char_delta @ q_dst_rest
                q_dst_loc.normalize()
                quats_dst.append(q_dst_loc)
            quats_dst = enforce_quaternion_continuity(quats_dst)
            for idx in range(4):
                fc_out = dst_cb.fcurves.ensure(f'pose.bones["{escaped}"].rotation_quaternion', index=idx, group_name=bname)
                for fr, qv in zip(out_frames, quats_dst):
                    kp = fc_out.keyframe_points.insert(float(fr), float(qv[idx]), options={"FAST"})
                    kp.interpolation = "LINEAR"
                fc_out.update()

        if "location" in props:
            comp_map = props["location"]
            for idx in range(3):
                fc_out = dst_cb.fcurves.ensure(f'pose.bones["{escaped}"].location', index=idx, group_name=bname)
                fc_out.keyframe_points.add(len(out_frames))
                for k_i, f in enumerate(frames):
                    lx = comp_map[0].evaluate(f) if 0 in comp_map else 0.0
                    ly = comp_map[1].evaluate(f) if 1 in comp_map else 0.0
                    lz = comp_map[2].evaluate(f) if 2 in comp_map else 0.0
                    d_arm = q_src_rest @ Vector((lx, ly, lz))
                    d_scaled = d_arm * (hip_scale if bname in ("hips", "root", "pelvis") else 1.0)
                    loc_dst = q_dst_rest.inverted() @ d_scaled
                    kp = fc_out.keyframe_points[k_i]
                    kp.co = (float(out_frames[k_i]), float(loc_dst[idx]))
                    kp.interpolation = "LINEAR"
                fc_out.update()

    return dst_action
