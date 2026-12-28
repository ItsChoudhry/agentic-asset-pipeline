#!/usr/bin/env python3
"""Declarative motion_plan.json -> Blender 5.3 Slotted Action + clip.glb + clip_meta.json."""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import struct
import sys
from pathlib import Path
from typing import Any

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

_BLENDER_DIR = Path(__file__).resolve().parent
_TOOLS_DIR = _BLENDER_DIR.parent
sys.path.insert(0, str(_BLENDER_DIR))
sys.path.insert(0, str(_TOOLS_DIR))

import anim_actions  # noqa: E402
import anim_solvers  # noqa: E402
import kit  # noqa: E402
import motion_presets  # noqa: E402

_GLB_MAGIC = 0x46546C67
_GLB_VERSION = 2
_CHUNK_JSON = 0x4E4F534A
_CHUNK_BIN = 0x004E4942


def _shape_curve(u: float, curve_out: str) -> float:
    u_c = max(0.0, min(1.0, float(u)))
    if curve_out == "linear_loop":
        return u_c
    if curve_out == "hold":
        return 0.0 if u_c < 1.0 else 1.0
    if curve_out == "snappy_strike":
        return 1.0 - (1.0 - u_c) ** 3
    if curve_out == "overshoot":
        c1 = 1.70158
        c3 = c1 + 1.0
        return 1.0 + c3 * ((u_c - 1.0) ** 3) + c1 * ((u_c - 1.0) ** 2)
    # Default: ease_in_out (smoothstep)
    return u_c * u_c * (3.0 - 2.0 * u_c)


def _mirror_beat(beat: dict[str, Any], new_t: float) -> dict[str, Any]:
    """Mirror a keyframe beat L<->R and negate lateral/yaw/roll channels."""
    m = copy.deepcopy(beat)
    m["t"] = float(new_t)
    m.pop("t_sec", None)

    # Swap arms and legs
    arm_l = m.get("arm_l")
    arm_r = m.get("arm_r")
    if arm_l is not None or arm_r is not None:
        m["arm_l"] = copy.deepcopy(arm_r) if arm_r is not None else None
        m["arm_r"] = copy.deepcopy(arm_l) if arm_l is not None else None
        if m["arm_l"] is None:
            m.pop("arm_l", None)
        if m["arm_r"] is None:
            m.pop("arm_r", None)

    leg_l = m.get("leg_l")
    leg_r = m.get("leg_r")
    if leg_l is not None or leg_r is not None:
        m["leg_l"] = copy.deepcopy(leg_r) if leg_r is not None else None
        m["leg_r"] = copy.deepcopy(leg_l) if leg_l is not None else None
        if m["leg_l"] is None:
            m.pop("leg_l", None)
        if m["leg_r"] is None:
            m.pop("leg_r", None)

    for limb_key in ("arm_l", "arm_r"):
        limb = m.get(limb_key)
        if isinstance(limb, dict):
            for k in ("roll", "wrist_twist"):
                if k in limb:
                    limb[k] = -float(limb[k])
            for k in ("target_pos", "pole_dir"):
                if isinstance(limb.get(k), list) and len(limb[k]) == 3:
                    limb[k][0] = -float(limb[k][0])

    for leg_key in ("leg_l", "leg_r"):
        leg = m.get(leg_key)
        if isinstance(leg, dict):
            for k in ("hip_roll", "hip_yaw"):
                if k in leg:
                    leg[k] = -float(leg[k])
            for k in ("pos_rel_hips", "target_pos", "pole_dir"):
                if isinstance(leg.get(k), list) and len(leg[k]) == 3:
                    leg[k][0] = -float(leg[k][0])

    pelvis = m.get("pelvis")
    if isinstance(pelvis, dict):
        for k in ("shift_x", "tilt_side", "twist"):
            if k in pelvis:
                pelvis[k] = -float(pelvis[k])
        if isinstance(pelvis.get("offset"), list) and len(pelvis["offset"]) == 3:
            pelvis["offset"][0] = -float(pelvis["offset"][0])

    for torso_k in ("spine", "chest"):
        td = m.get(torso_k)
        if isinstance(td, dict):
            for k in ("tilt_side", "twist"):
                if k in td:
                    td[k] = -float(td[k])

    neck = m.get("neck")
    if isinstance(neck, dict):
        for k in ("yaw", "roll"):
            if k in neck:
                neck[k] = -float(neck[k])

    head = m.get("head")
    if isinstance(head, dict):
        for k in ("look_yaw", "tilt_side"):
            if k in head:
                head[k] = -float(head[k])

    joints = m.get("joints")
    if isinstance(joints, dict):
        new_joints: dict[str, Any] = {}
        for bname, jspec in joints.items():
            if bname.endswith("_l"):
                target_name = bname[:-2] + "_r"
            elif bname.endswith("_r"):
                target_name = bname[:-2] + "_l"
            else:
                target_name = bname
            jc = copy.deepcopy(jspec)
            for rk in ("rot_y", "rot_z"):
                if rk in jc:
                    jc[rk] = -float(jc[rk])
            if isinstance(jc.get("pos"), list) and len(jc["pos"]) == 3:
                jc["pos"][0] = -float(jc["pos"][0])
            new_joints[target_name] = jc
        m["joints"] = new_joints

    return m


def _interp_value(a: Any, b: Any, alpha: float, u_raw: float) -> Any:
    if a is None and b is None:
        return None
    if a is None:
        return copy.deepcopy(b)
    if b is None:
        return copy.deepcopy(a)
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(b) if u_raw >= 0.999 else bool(a)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) + (float(b) - float(a)) * alpha
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [_interp_value(x, y, alpha, u_raw) for x, y in zip(a, b)]
    if isinstance(a, dict) and isinstance(b, dict):
        out: dict[str, Any] = {}
        all_keys = set(a.keys()) | set(b.keys())
        for k in all_keys:
            if k in a and k in b:
                out[k] = _interp_value(a[k], b[k], alpha, u_raw)
            elif k in a:
                va = a[k]
                if isinstance(va, (int, float)) and not isinstance(va, bool):
                    default_b = 1.0 if k in ("height_ratio", "factor") else 0.0
                    out[k] = float(va) + (default_b - float(va)) * alpha
                else:
                    out[k] = copy.deepcopy(va)
            else:
                vb = b[k]
                if isinstance(vb, (int, float)) and not isinstance(vb, bool):
                    default_a = 1.0 if k in ("height_ratio", "factor") else 0.0
                    out[k] = default_a + (float(vb) - default_a) * alpha
                else:
                    out[k] = copy.deepcopy(vb)
        return out
    return copy.deepcopy(b) if u_raw >= 0.999 else copy.deepcopy(a)


def _expand_keyframes(plan: dict[str, Any], duration_sec: float) -> list[dict[str, Any]]:
    raw_kfs = copy.deepcopy(plan.get("keyframes") or [])
    base_arch = plan.get("base_archetype")
    if base_arch and not raw_kfs:
        preset_plan = motion_presets.generate_motion_plan(
            preset_name=str(base_arch),
            clip_name=plan.get("clip_name"),
            duration_sec=duration_sec,
            fps=int(round(float(plan.get("fps", 30)))),
            loop=bool(plan.get("loop", True)),
            params=plan.get("preset_params") or {},
        )
        raw_kfs = copy.deepcopy(preset_plan.get("keyframes") or [])
        if "secondary_dynamics" not in plan and "secondary_dynamics" in preset_plan:
            plan["secondary_dynamics"] = copy.deepcopy(preset_plan["secondary_dynamics"])
        if not plan.get("events") and preset_plan.get("events"):
            plan["events"] = copy.deepcopy(preset_plan["events"])

    if not raw_kfs:
        raise ValueError("motion_plan has no keyframes and no base_archetype preset")

    beats: list[dict[str, Any]] = []
    for kf in raw_kfs:
        b = copy.deepcopy(kf)
        if "t" not in b and "t_sec" in b:
            b["t"] = float(b["t_sec"]) / max(duration_sec, 1e-6)
        b["t"] = max(0.0, min(1.0, float(b.get("t", 0.0))))
        beats.append(b)
    beats.sort(key=lambda x: x["t"])

    if bool(plan.get("mirror_second_half", False)):
        first_half = [b for b in beats if b["t"] <= 0.5 + 1e-6]
        if not first_half:
            first_half = beats
        mirrored: list[dict[str, Any]] = list(first_half)
        has_half = any(abs(b["t"] - 0.5) < 1e-4 for b in first_half)
        for b in first_half:
            if b["t"] < 0.5 - 1e-4:
                if abs(b["t"]) < 1e-4 and has_half:
                    continue
                mirrored.append(_mirror_beat(b, b["t"] + 0.5))
        # Ensure exact closure at t = 1.0 matching t = 0.0
        end_beat = copy.deepcopy(first_half[0])
        end_beat["t"] = 1.0
        mirrored = [b for b in mirrored if b["t"] < 1.0 - 1e-4] + [end_beat]
        beats = sorted(mirrored, key=lambda x: x["t"])

    if beats[0]["t"] > 1e-4:
        start_b = copy.deepcopy(beats[0])
        start_b["t"] = 0.0
        beats.insert(0, start_b)

    if bool(plan.get("loop", False)) and beats[-1]["t"] < 1.0 - 1e-4:
        end_b = copy.deepcopy(beats[0])
        end_b["t"] = 1.0
        beats.append(end_b)
    elif beats[-1]["t"] < 1.0 - 1e-4:
        end_b = copy.deepcopy(beats[-1])
        end_b["t"] = 1.0
        beats.append(end_b)

    return beats


def _sample_beats(beats: list[dict[str, Any]], n_frames: int) -> list[dict[str, Any]]:
    sampled: list[dict[str, Any]] = []
    for f_idx in range(n_frames + 1):
        t = f_idx / max(1, n_frames)
        if t <= beats[0]["t"] + 1e-8:
            sampled.append(copy.deepcopy(beats[0]))
            continue
        if t >= beats[-1]["t"] - 1e-8:
            sampled.append(copy.deepcopy(beats[-1]))
            continue
        seg_idx = 0
        for i in range(len(beats) - 1):
            if beats[i]["t"] - 1e-8 <= t <= beats[i + 1]["t"] + 1e-8:
                seg_idx = i
                break
        ba = beats[seg_idx]
        bb = beats[seg_idx + 1]
        span = max(bb["t"] - ba["t"], 1e-8)
        u = max(0.0, min(1.0, (t - ba["t"]) / span))
        curve = str(ba.get("curve_out", "ease_in_out"))
        alpha = _shape_curve(u, curve)
        pose = _interp_value(ba, bb, alpha, u)
        pose["t"] = t
        sampled.append(pose)
    return sampled


def dispatch_motion_source(plan: dict[str, Any]) -> dict[str, Any]:
    """Dispatch motion_source backend ('dsl_keyframes' active; ML import hooks validated)."""
    ms = plan.get("motion_source") or {"type": "dsl_keyframes"}
    mtype = str(ms.get("type", "dsl_keyframes"))
    if mtype == "dsl_keyframes":
        return copy.deepcopy(plan)
    if mtype in ("ml_smpl_import", "ml_landmarks_ik"):
        src_path = ms.get("source_path")
        if src_path and Path(str(src_path)).is_file() and str(src_path).lower().endswith(".json"):
            payload = json.loads(Path(str(src_path)).read_text(encoding="utf-8"))
            if isinstance(payload, dict) and payload.get("keyframes"):
                merged = copy.deepcopy(plan)
                merged["keyframes"] = payload["keyframes"]
                return merged
        raise ValueError(
            f"motion_source '{mtype}' requires a valid external motion payload at motion_source.source_path (got {src_path!r})"
        )
    raise ValueError(f"Unsupported motion_source.type '{mtype}'")


def _discover_chain_bones(arm_obj: bpy.types.Object, prefix: str, spec: dict[str, Any]) -> list[str]:
    if spec.get("bones"):
        return [str(b) for b in spec["bones"] if str(b) in arm_obj.data.bones]
    pat = re.compile(rf"^{re.escape(prefix)}_(\d+)$")
    found: list[tuple[int, str]] = []
    for b in arm_obj.data.bones:
        m = pat.match(b.name)
        if m:
            found.append((int(m.group(1)), b.name))
    found.sort(key=lambda x: x[0])
    return [name for _, name in found]


def _resolve_socket_pos_yup(arm_obj: bpy.types.Object, socket_name: str) -> Vector | None:
    clean = socket_name[len("socket_") :] if socket_name.startswith("socket_") else socket_name
    emp = bpy.data.objects.get(f"socket_{clean}") or bpy.data.objects.get(socket_name)
    if emp is None:
        return None
    return kit.blender_to_yup_pos(arm_obj.matrix_world.inverted() @ emp.matrix_world.translation)


def _bone_depth(bone: bpy.types.Bone) -> int:
    d = 0
    cur = bone.parent
    while cur is not None:
        d += 1
        cur = cur.parent
    return d


def _normalize_events(raw_events: list[dict[str, Any]] | None, duration_sec: float) -> list[dict[str, Any]]:
    norm_events: list[dict[str, Any]] = []
    for ev in raw_events or []:
        t_ev = float(ev.get("t_norm", ev.get("t", 0.0)))
        t_ev = max(0.0, min(1.0, t_ev))
        norm_events.append(
            {
                "name": str(ev["name"]),
                "t_norm": round(t_ev, 6),
                "t_sec": round(t_ev * duration_sec, 6),
                "socket": ev.get("socket", None),
                "payload": ev.get("payload", None),
            }
        )
    return norm_events


def compile_motion_plan(
    arm_obj: bpy.types.Object | None,
    plan: dict[str, Any],
    fps_override: int | None = None,
) -> tuple[bpy.types.Action, bpy.types.ActionSlot, dict[str, Any]]:
    """Compile motion_plan.json into a Blender 5.3 Slotted Action + clip_meta dict."""
    if arm_obj is None:
        arms = kit.get_armature_objects()
        if not arms:
            raise RuntimeError("No Armature found in Blender scene for compile_motion_plan")
        arm_obj = arms[0]

    resolved = dispatch_motion_source(plan)
    clip_name = str(resolved["clip_name"])
    duration_sec = float(resolved["duration_sec"])
    fps = float(fps_override if fps_override is not None else resolved.get("fps", 30))
    loop = bool(resolved["loop"])
    root_motion = bool(resolved.get("root_motion", False))
    root_motion_bone = resolved.get("root_motion_bone", None)
    root_motion_delta = resolved.get("root_motion_delta", None)

    n_frames = max(1, int(round(duration_sec * fps)))
    frame_count = n_frames + 1

    beats = _expand_keyframes(resolved, duration_sec)
    sampled_poses = _sample_beats(beats, n_frames)

    bones = arm_obj.data.bones
    topo_bones = sorted(bones.keys(), key=lambda bn: _bone_depth(bones[bn]))

    rot_tracks: dict[str, list[Quaternion]] = {}
    loc_tracks: dict[str, list[Vector]] = {}
    scale_tracks: dict[str, list[Vector]] = {}
    pose_mats_history: list[dict[str, Matrix]] = []

    def _rec_rot(bname: str, f_idx: int, q: Quaternion) -> None:
        if bname not in rot_tracks:
            rot_tracks[bname] = [Quaternion((1.0, 0.0, 0.0, 0.0)) for _ in range(frame_count)]
        rot_tracks[bname][f_idx] = q.copy()

    def _rec_loc(bname: str, f_idx: int, v: Vector) -> None:
        if bname not in loc_tracks:
            loc_tracks[bname] = [Vector((0.0, 0.0, 0.0)) for _ in range(frame_count)]
        loc_tracks[bname][f_idx] = v.copy()

    def _rec_scale(bname: str, f_idx: int, v: Vector) -> None:
        if bname not in scale_tracks:
            scale_tracks[bname] = [Vector((1.0, 1.0, 1.0)) for _ in range(frame_count)]
        scale_tracks[bname][f_idx] = v.copy()

    def _update_pose_mat(
        pose_mats: dict[str, Matrix],
        bname: str,
        q_local: Quaternion | None = None,
        loc_local: Vector | None = None,
    ) -> None:
        bone = bones[bname]
        q_use = q_local if q_local is not None else Quaternion((1.0, 0.0, 0.0, 0.0))
        v_use = loc_local if loc_local is not None else Vector((0.0, 0.0, 0.0))
        m_basis = Matrix.Translation(v_use) @ q_use.to_matrix().to_4x4()
        if bone.parent is not None:
            m_parent = pose_mats.get(bone.parent.name, bone.parent.matrix_local)
            m_rest_rel = bone.parent.matrix_local.inverted() @ bone.matrix_local
            pose_mats[bname] = m_parent @ m_rest_rel @ m_basis
        else:
            pose_mats[bname] = bone.matrix_local @ m_basis

    for f_idx, pose in enumerate(sampled_poses):
        t_norm = f_idx / max(1, n_frames)
        pose_mats: dict[str, Matrix] = {bn: bones[bn].matrix_local.copy() for bn in topo_bones}

        # 1. Optional root motion translation
        hips_bone = bones.get("hips") or bones.get("pelvis")
        hips_name = hips_bone.name if hips_bone is not None else None
        rm_bone: str | None = None
        rm_d_bl = Vector((0.0, 0.0, 0.0))
        if root_motion and root_motion_delta is not None:
            cand_rm = str(root_motion_bone or ("root" if "root" in bones else "hips"))
            if cand_rm in bones:
                rm_bone = cand_rm
                d_yup = Vector((float(root_motion_delta[0]), float(root_motion_delta[1]), float(root_motion_delta[2]))) * t_norm
                rm_d_bl = kit.yup_to_blender_pos(d_yup)
                if rm_bone != hips_name:
                    q_rm_rest = bones[rm_bone].matrix_local.to_quaternion()
                    loc_rm = q_rm_rest.inverted() @ rm_d_bl
                    _rec_loc(rm_bone, f_idx, loc_rm)
                    _update_pose_mat(pose_mats, rm_bone, loc_local=loc_rm)

        # 2. Pelvis / Hips
        pelvis_spec = pose.get("pelvis")
        ancestor_travel_bl = rm_d_bl if (rm_bone is not None and rm_bone != hips_name) else Vector((0.0, 0.0, 0.0))
        hips_travel_bl = rm_d_bl if (rm_bone is not None) else Vector((0.0, 0.0, 0.0))

        hips_pos_bl = (hips_bone.head_local + hips_travel_bl) if hips_bone is not None else (Vector((0.0, 0.0, 0.9)) + hips_travel_bl)
        hips_rot_bl = Quaternion((1.0, 0.0, 0.0, 0.0))

        if hips_bone is not None and isinstance(pelvis_spec, dict):
            h_ratio = float(pelvis_spec.get("height_ratio", 1.0))
            off = pelvis_spec.get("offset") or [0.0, 0.0, 0.0]
            off_bl = kit.yup_to_blender_pos(off)
            shift_x = float(pelvis_spec.get("shift_x", 0.0))
            hips_pos_bl = Vector(
                (
                    hips_bone.head_local.x + hips_travel_bl.x + shift_x + off_bl.x,
                    hips_bone.head_local.y + hips_travel_bl.y + off_bl.y,
                    hips_bone.head_local.z * h_ratio + hips_travel_bl.z + off_bl.z,
                )
            )
            lean_fwd = float(pelvis_spec.get("lean_fwd", 0.0))
            tilt_side = float(pelvis_spec.get("tilt_side", 0.0))
            twist = float(pelvis_spec.get("twist", 0.0))
            hips_rot_bl = anim_solvers.yup_euler_deg_to_blender_quat(lean_fwd, twist, -tilt_side)

        # Pre-clamp hips height if leg IK targets exceed 0.999 * (len1 + len2)
        max_dz = 0.0
        if hips_name == "hips" and ("thigh_l" in bones and "thigh_r" in bones):
            leg_l_spec = pose.get("leg_l") or {}
            leg_r_spec = pose.get("leg_r") or {}
            use_ik_l = isinstance(pose.get("leg_l"), dict) and leg_l_spec.get("mode", "ik") == "ik"
            use_ik_r = isinstance(pose.get("leg_r"), dict) and leg_r_spec.get("mode", "ik") == "ik"
            if use_ik_l or use_ik_r:
                q_hips_loc_tmp = anim_solvers.set_bone_char_delta(arm_obj, "hips", hips_rot_bl)
                q_hips_rest = hips_bone.matrix_local.to_quaternion()
                loc_hips_tmp = q_hips_rest.inverted() @ (hips_pos_bl - (hips_bone.head_local + ancestor_travel_bl))
                _update_pose_mat(pose_mats, "hips", q_local=q_hips_loc_tmp, loc_local=loc_hips_tmp)
                for s_ch, l_sp, do_ik in (("l", leg_l_spec, use_ik_l), ("r", leg_r_spec, use_ik_r)):
                    if not do_ik:
                        continue
                    th_b = bones[f"thigh_{s_ch}"]
                    sh_b = bones[f"shin_{s_ch}"]
                    ft_b = bones[f"foot_{s_ch}"]
                    m_th_rel = hips_bone.matrix_local.inverted() @ th_b.matrix_local
                    p_hip_joint = (pose_mats["hips"] @ m_th_rel).translation
                    p_ank_bl, _, _ = anim_solvers.compute_leg_ankle_target_bl(arm_obj, s_ch, hips_pos_bl, l_sp)
                    l1 = max(th_b.length, (sh_b.head_local - th_b.head_local).length)
                    l2 = max(sh_b.length, (ft_b.head_local - sh_b.head_local).length)
                    dz = anim_solvers._compute_hip_clamp_delta_z(p_hip_joint, p_ank_bl, 0.999 * (l1 + l2))
                    if dz > max_dz:
                        max_dz = dz
                if max_dz > 1e-6:
                    hips_pos_bl.z -= max_dz

        if hips_name is not None:
            has_pelvis = isinstance(pelvis_spec, dict)
            has_hips_rm = rm_bone == hips_name
            has_clamp = max_dz > 1e-6
            if has_pelvis or has_hips_rm or has_clamp:
                q_hips_loc = anim_solvers.set_bone_char_delta(arm_obj, hips_name, hips_rot_bl)
                q_hips_rest = hips_bone.matrix_local.to_quaternion()
                loc_hips = q_hips_rest.inverted() @ (hips_pos_bl - (hips_bone.head_local + ancestor_travel_bl))
                if has_pelvis:
                    _rec_rot(hips_name, f_idx, q_hips_loc)
                _rec_loc(hips_name, f_idx, loc_hips)
                _update_pose_mat(pose_mats, hips_name, q_local=q_hips_loc if has_pelvis else None, loc_local=loc_hips)
            else:
                _update_pose_mat(pose_mats, hips_name)

        # 3. Torso, Neck, Head
        for t_bone in ("spine", "chest"):
            tspec = pose.get(t_bone)
            if t_bone in bones and isinstance(tspec, dict):
                qc = anim_solvers.yup_euler_deg_to_blender_quat(
                    float(tspec.get("lean_fwd", 0.0)),
                    float(tspec.get("twist", 0.0)),
                    -float(tspec.get("tilt_side", 0.0)),
                )
                ql = anim_solvers.set_bone_char_delta(arm_obj, t_bone, qc)
                _rec_rot(t_bone, f_idx, ql)
                _update_pose_mat(pose_mats, t_bone, q_local=ql)
            elif t_bone in bones:
                _update_pose_mat(pose_mats, t_bone)

        nspec = pose.get("neck")
        if "neck" in bones and isinstance(nspec, dict):
            qc = anim_solvers.yup_euler_deg_to_blender_quat(
                float(nspec.get("pitch", 0.0)),
                float(nspec.get("yaw", 0.0)),
                -float(nspec.get("roll", 0.0)),
            )
            ql = anim_solvers.set_bone_char_delta(arm_obj, "neck", qc)
            _rec_rot("neck", f_idx, ql)
            _update_pose_mat(pose_mats, "neck", q_local=ql)
        elif "neck" in bones:
            _update_pose_mat(pose_mats, "neck")

        hspec = pose.get("head")
        if "head" in bones and isinstance(hspec, dict):
            qc = anim_solvers.yup_euler_deg_to_blender_quat(
                float(hspec.get("look_pitch", 0.0)),
                float(hspec.get("look_yaw", 0.0)),
                -float(hspec.get("tilt_side", 0.0)),
            )
            ql = anim_solvers.set_bone_char_delta(arm_obj, "head", qc)
            _rec_rot("head", f_idx, ql)
            _update_pose_mat(pose_mats, "head", q_local=ql)
        elif "head" in bones:
            _update_pose_mat(pose_mats, "head")

        # 4. Arms (FK or 2-bone IK)
        for side, sx in (("l", 1.0), ("r", -1.0)):
            aspec = pose.get(f"arm_{side}")
            if not isinstance(aspec, dict):
                continue
            sh_name = f"shoulder_{side}"
            ua_name = f"upper_arm_{side}"
            la_name = f"lower_arm_{side}"
            ha_name = f"hand_{side}"

            if sh_name in bones and "shoulder_raise" in aspec:
                qc_sh = anim_solvers.yup_euler_deg_to_blender_quat(0.0, 0.0, sx * float(aspec["shoulder_raise"]))
                ql_sh = anim_solvers.set_bone_char_delta(arm_obj, sh_name, qc_sh)
                _rec_rot(sh_name, f_idx, ql_sh)
                _update_pose_mat(pose_mats, sh_name, q_local=ql_sh)
            elif sh_name in bones:
                _update_pose_mat(pose_mats, sh_name)

            if aspec.get("mode", "fk") == "ik" and ua_name in bones and la_name in bones:
                ua_b = bones[ua_name]
                la_b = bones[la_name]
                p_sh = pose_mats[sh_name] if sh_name in pose_mats else bones[sh_name].matrix_local
                p_ua_start = (p_sh @ (bones[sh_name].matrix_local.inverted() @ ua_b.matrix_local)).translation
                t_pos_yup = None
                if aspec.get("target_pos") is not None:
                    tp = aspec["target_pos"]
                    t_pos_yup = Vector((float(tp[0]), float(tp[1]), float(tp[2])))
                elif aspec.get("target_socket"):
                    t_pos_yup = _resolve_socket_pos_yup(arm_obj, str(aspec["target_socket"]))
                if t_pos_yup is None:
                    t_pos_yup = kit.blender_to_yup_pos(la_b.tail_local)
                p_target_bl = kit.yup_to_blender_pos(t_pos_yup)
                pd = aspec.get("pole_dir") or [0.0, -0.35, -1.0]
                pole_bl = kit.yup_to_blender_pos(pd)
                p_el_bl, p_wr_bl = anim_solvers.solve_two_bone_ik_world(p_ua_start, p_target_bl, pole_bl, ua_b.length, la_b.length)
                ua_dir = (ua_b.tail_local - ua_b.head_local).normalized()
                la_dir = (la_b.tail_local - la_b.head_local).normalized()
                r_ua_t = anim_solvers.aim_bone_basis(ua_dir, p_el_bl - p_ua_start, pole_bl) @ ua_b.matrix_local.to_3x3()
                q_ua = anim_solvers.set_bone_world_target(arm_obj, ua_name, r_ua_t, pose_mats)
                r_la_t = anim_solvers.aim_bone_basis(la_dir, p_wr_bl - p_el_bl, pole_bl) @ la_b.matrix_local.to_3x3()
                q_la = anim_solvers.set_bone_world_target(arm_obj, la_name, r_la_t, pose_mats)
                _rec_rot(ua_name, f_idx, q_ua)
                _rec_rot(la_name, f_idx, q_la)
            else:
                if ua_name in bones:
                    qc_ua = anim_solvers.yup_euler_deg_to_blender_quat(
                        -float(aspec.get("swing", 0.0)),
                        sx * float(aspec.get("roll", 0.0)),
                        sx * float(aspec.get("raise", 0.0)),
                    )
                    ql_ua = anim_solvers.set_bone_char_delta(arm_obj, ua_name, qc_ua)
                    _rec_rot(ua_name, f_idx, ql_ua)
                    _update_pose_mat(pose_mats, ua_name, q_local=ql_ua)
                if la_name in bones:
                    qc_la = anim_solvers.yup_euler_deg_to_blender_quat(
                        0.0,
                        -sx * float(aspec.get("elbow_bend", 0.0)),
                        0.0,
                    )
                    ql_la = anim_solvers.set_bone_char_delta(arm_obj, la_name, qc_la)
                    _rec_rot(la_name, f_idx, ql_la)
                    _update_pose_mat(pose_mats, la_name, q_local=ql_la)

            if ha_name in bones:
                qc_ha = anim_solvers.yup_euler_deg_to_blender_quat(
                    0.0,
                    sx * float(aspec.get("wrist_twist", 0.0)),
                    0.0,
                )
                ql_ha = anim_solvers.set_bone_char_delta(arm_obj, ha_name, qc_ha)
                _rec_rot(ha_name, f_idx, ql_ha)
                _update_pose_mat(pose_mats, ha_name, q_local=ql_ha)

        # 5. Legs (2-bone IK + foot lock or FK)
        for side, sx in (("l", 1.0), ("r", -1.0)):
            lspec = pose.get(f"leg_{side}")
            th_name = f"thigh_{side}"
            sh_name = f"shin_{side}"
            ft_name = f"foot_{side}"
            if not isinstance(lspec, dict) or th_name not in bones or sh_name not in bones or ft_name not in bones:
                continue
            if lspec.get("mode", "ik") == "fk":
                qc_th = anim_solvers.yup_euler_deg_to_blender_quat(
                    -float(lspec.get("hip_pitch", 0.0)),
                    float(lspec.get("hip_yaw", 0.0)),
                    sx * float(lspec.get("hip_roll", 0.0)),
                )
                ql_th = anim_solvers.set_bone_char_delta(arm_obj, th_name, qc_th)
                _rec_rot(th_name, f_idx, ql_th)
                _update_pose_mat(pose_mats, th_name, q_local=ql_th)

                qc_sh = anim_solvers.yup_euler_deg_to_blender_quat(float(lspec.get("knee_bend", 0.0)), 0.0, 0.0)
                ql_sh = anim_solvers.set_bone_char_delta(arm_obj, sh_name, qc_sh)
                _rec_rot(sh_name, f_idx, ql_sh)
                _update_pose_mat(pose_mats, sh_name, q_local=ql_sh)

                qc_ft = anim_solvers.yup_euler_deg_to_blender_quat(-float(lspec.get("ankle_pitch", 0.0)) + float(lspec.get("heel_lift", 0.0)), 0.0, 0.0)
                ql_ft = anim_solvers.set_bone_char_delta(arm_obj, ft_name, qc_ft)
                _rec_rot(ft_name, f_idx, ql_ft)
                _update_pose_mat(pose_mats, ft_name, q_local=ql_ft)
            else:
                leg_quats = anim_solvers.solve_leg_ik_and_foot_lock(
                    arm_obj,
                    side,
                    hips_pos_bl,
                    hips_rot_bl,
                    lspec,
                    pose_mats_arm=pose_mats,
                )
                for bname, qb in leg_quats.items():
                    _rec_rot(bname, f_idx, qb)

        # 6. Generic joints overrides (sorted topologically)
        joints_spec = pose.get("joints")
        if isinstance(joints_spec, dict):
            for bname in topo_bones:
                if bname not in joints_spec:
                    continue
                js = joints_spec[bname]
                if not isinstance(js, dict):
                    continue
                space = str(js.get("space", "character"))
                rx = float(js.get("rot_x", 0.0))
                ry = float(js.get("rot_y", 0.0))
                rz = float(js.get("rot_z", 0.0))
                if space == "bone_local":
                    q_loc = Euler((math.radians(rx), math.radians(ry), math.radians(rz)), "XYZ").to_quaternion()
                    q_loc.normalize()
                else:
                    q_char = anim_solvers.yup_euler_deg_to_blender_quat(rx, ry, rz)
                    q_loc = anim_solvers.set_bone_char_delta(arm_obj, bname, q_char)
                _rec_rot(bname, f_idx, q_loc)

                loc_v: Vector | None = None
                if isinstance(js.get("pos"), list) and len(js["pos"]) == 3:
                    p_raw = js["pos"]
                    if space == "bone_local":
                        loc_v = Vector((float(p_raw[0]), float(p_raw[1]), float(p_raw[2])))
                    else:
                        p_bl = kit.yup_to_blender_pos(p_raw)
                        q_rest = bones[bname].matrix_local.to_quaternion()
                        loc_v = q_rest.inverted() @ p_bl
                    _rec_loc(bname, f_idx, loc_v)

                if isinstance(js.get("scale"), list) and len(js["scale"]) == 3:
                    sc = js["scale"]
                    if space == "bone_local":
                        sc_v = Vector((float(sc[0]), float(sc[1]), float(sc[2])))
                    else:
                        sc_v = Vector((float(sc[0]), float(sc[2]), float(sc[1])))
                    _rec_scale(bname, f_idx, sc_v)

                _update_pose_mat(pose_mats, bname, q_local=q_loc, loc_local=loc_v)

        # 7. Squash & stretch
        sq_spec = pose.get("squash")
        if isinstance(sq_spec, dict) and "factor" in sq_spec:
            sy = max(0.1, float(sq_spec["factor"]))
            sxz = 1.0 / math.sqrt(sy)
            sq_targets = [bn for bn in topo_bones if bn.startswith("squash_")]
            if not sq_targets and "root" in bones:
                sq_targets = ["root"]
            for bn in sq_targets:
                _rec_scale(bn, f_idx, Vector((sxz, sy, sxz)))

        pose_mats_history.append(pose_mats)

    # 8. Secondary dynamics chains (spring-damper + periodic seam closure)
    sec_dyn = resolved.get("secondary_dynamics")
    if isinstance(sec_dyn, dict):
        for prefix, sec_params in sec_dyn.items():
            if not isinstance(sec_params, dict):
                continue
            chain_bones = _discover_chain_bones(arm_obj, prefix, sec_params)
            if not chain_bones:
                continue
            root_bone = bones[chain_bones[0]]
            parent_name = root_bone.parent.name if root_bone.parent is not None else None
            parent_world_mats = [
                pm[parent_name].copy() if (parent_name and parent_name in pm) else Matrix.Identity(4)
                for pm in pose_mats_history
            ]
            rest_dirs = [Vector((0.0, 1.0, 0.0)) for _ in chain_bones]
            rest_mats: list[Matrix] = []
            for idx, bn in enumerate(chain_bones):
                b = bones[bn]
                prev_m = bones[parent_name].matrix_local if (idx == 0 and parent_name) else (
                    bones[chain_bones[idx - 1]].matrix_local if idx > 0 else Matrix.Identity(4)
                )
                rest_mats.append(prev_m.inverted() @ b.matrix_local)

            chain_tracks = anim_solvers.simulate_secondary_chain(
                parent_world_mats,
                rest_dirs,
                rest_mats,
                sec_params,
                fps=fps,
                loop=loop,
            )
            for bn, q_list in zip(chain_bones, chain_tracks):
                rot_tracks[bn] = q_list

    # 9. Write Blender 5.3 Slotted Action tracks
    action, slot, cb = anim_actions.create_clip_action(
        arm_obj,
        clip_name=clip_name,
        frame_end=n_frames,
        loop=loop,
        fps=int(round(fps)),
    )
    frames_idx = list(range(frame_count))
    all_bones = set(rot_tracks.keys()) | set(loc_tracks.keys()) | set(scale_tracks.keys())

    for bname in sorted(all_bones):
        rots = rot_tracks.get(bname)
        if rots is not None:
            rots = anim_actions.enforce_quaternion_continuity(rots)
            if loop and len(rots) >= 2:
                # Preserve exact double-cover closure (-q0 allowed for 360deg spins)
                if rots[-1].dot(rots[0]) < 0.0 and abs(abs(rots[-1].dot(rots[0])) - 1.0) < 1e-6:
                    rots[-1] = -rots[0]
                elif abs(rots[-1].dot(rots[0]) - 1.0) < 1e-6:
                    rots[-1] = rots[0].copy()
        locs = loc_tracks.get(bname)
        if locs is not None and loop and not root_motion and len(locs) >= 2:
            if (locs[-1] - locs[0]).length < 1e-3:
                locs[-1] = locs[0].copy()
        scls = scale_tracks.get(bname)
        anim_actions.write_bone_track(
            cb,
            bname,
            frames_idx,
            rotations=rots,
            locations=locs,
            scales=scls,
            interpolation="LINEAR",
        )

    anim_actions.strip_unit_scale_tracks(cb)

    # 10. Build clip_meta
    norm_events = _normalize_events(resolved.get("events"), duration_sec)

    clip_meta: dict[str, Any] = {
        "schema_version": "1.0.0",
        "name": clip_name,
        "duration_sec": round(duration_sec, 6),
        "fps": int(round(fps)) if abs(fps - round(fps)) < 1e-5 else float(fps),
        "frame_count": int(frame_count),
        "loop": loop,
        "root_motion": root_motion,
        "root_motion_bone": root_motion_bone,
        "root_motion_delta": list(root_motion_delta) if root_motion_delta is not None else None,
        "events": norm_events,
    }
    return action, slot, clip_meta


def stamp_glb_animation_extras(glb_path: Path, clip_meta: dict[str, Any]) -> None:
    """Stamp animations[0].extras in an exported GLB cleanly."""
    raw = glb_path.read_bytes()
    magic, version, _total_len = struct.unpack_from("<III", raw, 0)
    if magic != _GLB_MAGIC or version != _GLB_VERSION:
        raise ValueError(f"Invalid GLB header in {glb_path}")

    offset = 12
    json_bytes: bytes | None = None
    bin_bytes: bytes | None = None
    while offset < len(raw):
        clen, ctype = struct.unpack_from("<II", raw, offset)
        cdata = raw[offset + 8 : offset + 8 + clen]
        if ctype == _CHUNK_JSON:
            json_bytes = cdata
        elif ctype == _CHUNK_BIN:
            bin_bytes = cdata
        offset += 8 + clen

    if json_bytes is None:
        raise ValueError(f"No JSON chunk in {glb_path}")

    gltf = json.loads(json_bytes.decode("utf-8").rstrip(" \x00"))
    anims = gltf.get("animations") or []
    if not anims:
        raise RuntimeError(f"Exported GLB {glb_path} contains 0 animations")

    anims[0]["name"] = clip_meta["name"]
    anims[0]["extras"] = {
        "fps": clip_meta["fps"],
        "frame_count": clip_meta["frame_count"],
        "loop": clip_meta["loop"],
        "root_motion": clip_meta["root_motion"],
        "root_motion_bone": clip_meta["root_motion_bone"],
        "root_motion_delta": clip_meta["root_motion_delta"],
        "events": clip_meta["events"],
    }

    new_json = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    pad_json = (4 - (len(new_json) % 4)) % 4
    new_json_padded = new_json + (b" " * pad_json)

    chunks = [struct.pack("<II", len(new_json_padded), _CHUNK_JSON) + new_json_padded]
    if bin_bytes is not None:
        pad_bin = (4 - (len(bin_bytes) % 4)) % 4
        bin_padded = bin_bytes + (b"\x00" * pad_bin)
        chunks.append(struct.pack("<II", len(bin_padded), _CHUNK_BIN) + bin_padded)

    payload = b"".join(chunks)
    header = struct.pack("<III", _GLB_MAGIC, _GLB_VERSION, 12 + len(payload))
    glb_path.write_bytes(header + payload)


def _clear_existing_actions() -> None:
    for act in list(bpy.data.actions):
        act.use_fake_user = False
        bpy.data.actions.remove(act)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compile motion_plan.json into a Blender 5.3 Slotted Action clip.glb")
    parser.add_argument("--input", required=True, type=Path, help="Input rigged normalized.glb")
    parser.add_argument("--plan", required=True, type=Path, help="Input motion_plan.json")
    parser.add_argument("--out", required=True, type=Path, help="Output clip.glb")
    parser.add_argument("--meta-out", default=None, type=Path, help="Optional output clip_meta.json")
    parser.add_argument("--retarget-from", default=None, type=Path, help="Optional source animated .glb to retarget from")
    parser.add_argument("--fps", default=None, type=int, help="Optional FPS override")
    args = parser.parse_args(kit.parse_blender_argv(argv))

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    target_fps = int(round(float(args.fps if args.fps is not None else plan.get("fps", 30))))

    kit.clear_scene()
    bpy.context.scene.render.fps = target_fps
    bpy.context.scene.render.fps_base = 1.0

    if args.retarget_from is not None:
        kit.import_glb(args.retarget_from)
        src_arms = kit.get_armature_objects()
        if not src_arms or not bpy.data.actions:
            raise RuntimeError(f"--retarget-from {args.retarget_from} must contain an armature and animation action")
        src_arm = src_arms[0]
        src_action = bpy.data.actions[0]
        src_objs = set(bpy.data.objects)

        kit.import_glb(args.input)
        dst_objs = [o for o in bpy.data.objects if o not in src_objs]
        dst_arms = [o for o in dst_objs if o.type == "ARMATURE"]
        if not dst_arms:
            raise RuntimeError(f"No destination armature found in {args.input}")
        dst_arm = dst_arms[0]
        clip_name = str(plan.get("clip_name") or src_action.name)
        ret_action = anim_solvers.retarget_humanoid_action(src_arm, src_action, dst_arm, clip_name=clip_name)

        # Remove source objects & actions so only destination asset exports
        for obj in list(src_objs):
            bpy.data.objects.remove(obj, do_unlink=True)
        for act in list(bpy.data.actions):
            if act != ret_action:
                act.use_fake_user = False
                bpy.data.actions.remove(act)

        f_count = int(round(ret_action.frame_end - ret_action.frame_start)) + 1
        dur = round((f_count - 1) / max(target_fps, 1), 6)
        clip_meta = {
            "schema_version": "1.0.0",
            "name": clip_name,
            "duration_sec": dur,
            "fps": target_fps,
            "frame_count": f_count,
            "loop": bool(plan.get("loop", getattr(ret_action, "use_cyclic", False))),
            "root_motion": bool(plan.get("root_motion", False)),
            "root_motion_bone": plan.get("root_motion_bone", None),
            "root_motion_delta": plan.get("root_motion_delta", None),
            "events": _normalize_events(plan.get("events"), dur),
        }
    else:
        kit.import_glb(args.input)
        _clear_existing_actions()
        arms = kit.get_armature_objects()
        if not arms:
            raise RuntimeError(f"No armature found in {args.input}")
        arm_obj = arms[0]
        if arm_obj.animation_data is not None:
            arm_obj.animation_data_clear()
        _action, _slot, clip_meta = compile_motion_plan(arm_obj, plan, fps_override=target_fps)

    kit.export_glb(
        args.out,
        rigged=True,
        export_animations=True,
        animation_mode="ACTIONS",
    )
    stamp_glb_animation_extras(args.out, clip_meta)

    if args.meta_out is not None:
        args.meta_out.parent.mkdir(parents=True, exist_ok=True)
        args.meta_out.write_text(json.dumps(clip_meta, indent=2) + "\n", encoding="utf-8")

    print(f"Compiled clip '{clip_meta['name']}' ({clip_meta['duration_sec']}s, {clip_meta['frame_count']}f @ {clip_meta['fps']}fps) -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
