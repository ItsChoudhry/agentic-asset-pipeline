#!/usr/bin/env python3
"""Data-driven Blender 5.3 armature archetype builders for agentic-asset-pipeline."""

from __future__ import annotations

import math
import re
from typing import Any, Callable

import bpy
from mathutils import Vector

_BONE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")
_FORBIDDEN_PREFIXES = ("mch_", "org_", "ctrl_")
_MIN_BONE_LENGTH = 1e-4
_MAX_BONE_BYTES = 31


def _validate_bone_name(name: str, existing: set[str]) -> None:
    if not name or not _BONE_NAME_RE.match(name):
        raise ValueError(f"Bone name '{name}' must be ASCII snake_case matching ^[a-z0-9][a-z0-9_]*$")
    if len(name.encode("utf-8")) > _MAX_BONE_BYTES:
        raise ValueError(f"Bone name '{name}' exceeds {_MAX_BONE_BYTES} bytes (Raylib limit)")
    if name == "neutral_bone":
        raise ValueError("Bone name 'neutral_bone' is forbidden")
    if name.startswith(_FORBIDDEN_PREFIXES):
        raise ValueError(f"Bone name '{name}' uses forbidden prefix {_FORBIDDEN_PREFIXES}")
    if name in existing:
        raise ValueError(f"Duplicate bone name '{name}'")


def _ensure_object_mode() -> None:
    active = bpy.context.active_object
    if active is not None and active.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")


def _create_armature(name: str = "Armature") -> tuple[bpy.types.Object, bpy.types.Armature, bpy.types.BoneCollection]:
    _ensure_object_mode()
    arm_data = bpy.data.armatures.new(name)
    arm_obj = bpy.data.objects.new(name, arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    arm_obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    col = arm_data.collections.get("Deform") or arm_data.collections.new("Deform")
    return arm_obj, arm_data, col


def _add_edit_bone(
    arm_data: bpy.types.Armature,
    col: bpy.types.BoneCollection,
    existing: set[str],
    name: str,
    head: Vector | tuple[float, float, float],
    tail: Vector | tuple[float, float, float],
    parent: bpy.types.EditBone | None = None,
    connect: bool = False,
    use_deform: bool = True,
    roll: float = 0.0,
) -> bpy.types.EditBone:
    _validate_bone_name(name, existing)
    h = Vector(head)
    t = Vector(tail)
    if (t - h).length < _MIN_BONE_LENGTH:
        raise ValueError(f"Zero-length bone '{name}' (length {(t - h).length:.6g} < {_MIN_BONE_LENGTH})")
    eb = arm_data.edit_bones.new(name)
    eb.head = h
    eb.tail = t
    if parent is not None:
        eb.parent = parent
        eb.use_connect = bool(connect)
    else:
        eb.use_connect = False
    eb.use_deform = bool(use_deform)
    eb.roll = float(roll)
    col.assign(eb)
    existing.add(name)
    return eb


def _finalize_armature(arm_obj: bpy.types.Object) -> bpy.types.Object:
    arm_data = arm_obj.data
    for eb in arm_data.edit_bones:
        if (eb.tail - eb.head).length < _MIN_BONE_LENGTH:
            raise ValueError(f"Zero-length bone '{eb.name}' detected during finalize")
    bpy.ops.object.mode_set(mode="OBJECT")
    arm_obj.location = (0.0, 0.0, 0.0)
    arm_obj.rotation_mode = "XYZ"
    arm_obj.rotation_euler = (0.0, 0.0, 0.0)
    arm_obj.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()
    return arm_obj


def add_fk_chain(
    arm_obj: bpy.types.Object,
    parent_bone: str,
    prefix: str,
    count: int,
    start_pos: Vector | tuple[float, float, float],
    direction: Vector | tuple[float, float, float],
    length: float,
) -> list[str]:
    """Append an FK deform bone chain (prefix_01..prefix_NN) to an existing Armature."""
    if count < 1:
        raise ValueError(f"FK chain count must be >= 1, got {count}")
    seg_len = float(length) / count
    if seg_len < _MIN_BONE_LENGTH:
        raise ValueError(f"FK chain segment length {seg_len:.6g} < {_MIN_BONE_LENGTH}")
    dir_vec = Vector(direction)
    if dir_vec.length < 1e-8:
        raise ValueError("FK chain direction vector must be non-zero")
    dir_vec.normalize()

    _ensure_object_mode()
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    arm_data = arm_obj.data
    if parent_bone not in arm_data.edit_bones:
        bpy.ops.object.mode_set(mode="OBJECT")
        raise ValueError(f"Parent bone '{parent_bone}' not found in '{arm_obj.name}'")

    col = arm_data.collections.get("Deform") or (
        arm_data.collections[0] if len(arm_data.collections) > 0 else arm_data.collections.new("Deform")
    )
    existing = {eb.name for eb in arm_data.edit_bones}
    parent_eb = arm_data.edit_bones[parent_bone]
    cur_pos = Vector(start_pos)
    created: list[str] = []

    for idx in range(1, count + 1):
        bname = f"{prefix}_{idx:02d}"
        next_pos = cur_pos + dir_vec * seg_len
        eb = _add_edit_bone(
            arm_data,
            col,
            existing,
            bname,
            cur_pos,
            next_pos,
            parent=parent_eb,
            connect=(idx > 1),
            use_deform=True,
        )
        created.append(bname)
        parent_eb = eb
        cur_pos = next_pos

    _finalize_armature(arm_obj)
    return created


def build_humanoid_rig(
    height_m: float = 1.8,
    rest_pose: str = "a_pose",
    fingers: str = "none",
    proportions: dict[str, float] | None = None,
    name: str = "Armature",
) -> bpy.types.Object:
    """Build canonical 22-bone humanoid_core (30 simple / 52 full fingers) in Blender Z-up."""
    if height_m <= 0.01:
        raise ValueError(f"height_m must be > 0.01, got {height_m}")
    pose = rest_pose.lower()
    if pose not in ("a_pose", "t_pose"):
        raise ValueError(f"Unsupported humanoid rest_pose '{rest_pose}' (expected 'a_pose' or 't_pose')")
    finger_mode = fingers.lower()
    if finger_mode not in ("none", "simple", "full"):
        raise ValueError(f"Unsupported fingers mode '{fingers}' (expected 'none', 'simple', 'full')")

    props = proportions or {}
    s = float(height_m) / 1.8
    sh_half = float(props.get("shoulder_half_width", 0.18 * s))
    hip_half = float(props.get("hip_half_width", 0.095 * s))
    upper_arm_len = float(props.get("upper_arm_len", 0.27 * s))
    lower_arm_len = float(props.get("lower_arm_len", 0.24 * s))
    hand_len = float(props.get("hand_len", 0.10 * s))
    thigh_len = float(props.get("thigh_len", 0.43 * s))
    shin_len = float(props.get("shin_len", 0.40 * s))

    arm_obj, arm_data, col = _create_armature(name)
    existing: set[str] = set()

    root = _add_edit_bone(arm_data, col, existing, "root", (0.0, 0.0, 0.0), (0.0, 0.0, 0.14 * s))
    hips = _add_edit_bone(arm_data, col, existing, "hips", (0.0, 0.0, 0.92 * s), (0.0, 0.0, 1.04 * s), parent=root)
    spine = _add_edit_bone(arm_data, col, existing, "spine", (0.0, 0.0, 1.04 * s), (0.0, 0.0, 1.22 * s), parent=hips, connect=True)
    chest = _add_edit_bone(arm_data, col, existing, "chest", (0.0, 0.0, 1.22 * s), (0.0, 0.0, 1.44 * s), parent=spine, connect=True)
    neck = _add_edit_bone(arm_data, col, existing, "neck", (0.0, 0.0, 1.44 * s), (0.0, 0.0, 1.54 * s), parent=chest, connect=True)
    _add_edit_bone(arm_data, col, existing, "head", (0.0, 0.0, 1.54 * s), (0.0, 0.0, 1.80 * s), parent=neck, connect=True)

    arm_drop = math.radians(40.0) if pose == "a_pose" else 0.0
    prebend_rad = math.radians(4.0)

    for side, sx in (("l", 1.0), ("r", -1.0)):
        sh_head = Vector((sx * 0.04 * s, 0.0, 1.40 * s))
        sh_tail = Vector((sx * sh_half, 0.0, 1.41 * s))
        sh_eb = _add_edit_bone(arm_data, col, existing, f"shoulder_{side}", sh_head, sh_tail, parent=chest)

        u_arm = Vector((sx * math.cos(arm_drop), 0.0, -math.sin(arm_drop))).normalized()
        elbow = sh_tail + u_arm * upper_arm_len + Vector((0.0, upper_arm_len * math.sin(prebend_rad), 0.0))
        wrist = sh_tail + u_arm * (upper_arm_len + lower_arm_len)
        hand_tip = wrist + u_arm * hand_len

        ua_eb = _add_edit_bone(arm_data, col, existing, f"upper_arm_{side}", sh_tail, elbow, parent=sh_eb, connect=True)
        la_eb = _add_edit_bone(arm_data, col, existing, f"lower_arm_{side}", elbow, wrist, parent=ua_eb, connect=True)
        h_eb = _add_edit_bone(arm_data, col, existing, f"hand_{side}", wrist, hand_tip, parent=la_eb, connect=True)

        if finger_mode == "simple":
            palm_perp = Vector((0.0, -1.0, 0.0))
            for f_idx, fname in enumerate(("thumb", "index", "middle", "fingers")):
                off_y = (-0.025 + f_idx * 0.015) * s
                f_head = wrist + u_arm * (0.65 * hand_len) + palm_perp * off_y
                f_dir = (u_arm + (Vector((0.0, -0.45, -0.2)) if fname == "thumb" else Vector((0.0, 0.0, 0.0)))).normalized()
                _add_edit_bone(
                    arm_data,
                    col,
                    existing,
                    f"{fname}_{side}",
                    f_head,
                    f_head + f_dir * (0.06 * s),
                    parent=h_eb,
                )
        elif finger_mode == "full":
            for f_idx, fname in enumerate(("thumb", "index", "middle", "ring", "pinky")):
                off_y = (-0.03 + f_idx * 0.014) * s
                base = wrist + u_arm * (0.55 * hand_len if fname == "thumb" else 0.85 * hand_len) + Vector((0.0, off_y, 0.0))
                f_dir = (u_arm + (Vector((0.0, -0.45, -0.2)) if fname == "thumb" else Vector((0.0, 0.0, 0.0)))).normalized()
                p_eb = h_eb
                cur = base
                seg_l = (0.022 if fname in ("thumb", "pinky") else 0.026) * s
                for seg in range(1, 4):
                    nxt = cur + f_dir * seg_l
                    p_eb = _add_edit_bone(
                        arm_data,
                        col,
                        existing,
                        f"{fname}_{seg:02d}_{side}",
                        cur,
                        nxt,
                        parent=p_eb,
                        connect=(seg > 1),
                    )
                    cur = nxt

        hip_pt = Vector((sx * hip_half, 0.0, 0.90 * s))
        knee_pt = Vector((sx * hip_half, -thigh_len * math.sin(prebend_rad), 0.90 * s - thigh_len))
        ankle_pt = Vector((sx * hip_half, 0.0, 0.90 * s - thigh_len - shin_len))
        ball_pt = Vector((sx * hip_half, -0.11 * s, 0.015 * s))
        toe_pt = Vector((sx * hip_half, -0.18 * s, 0.015 * s))

        th_eb = _add_edit_bone(arm_data, col, existing, f"thigh_{side}", hip_pt, knee_pt, parent=hips)
        shn_eb = _add_edit_bone(arm_data, col, existing, f"shin_{side}", knee_pt, ankle_pt, parent=th_eb, connect=True)
        ft_eb = _add_edit_bone(arm_data, col, existing, f"foot_{side}", ankle_pt, ball_pt, parent=shn_eb, connect=True)
        _add_edit_bone(arm_data, col, existing, f"toe_{side}", ball_pt, toe_pt, parent=ft_eb, connect=True)

    return _finalize_armature(arm_obj)


def build_quadruped_rig(
    length_m: float = 1.4,
    shoulder_height_m: float = 0.85,
    tail_segments: int = 3,
    name: str = "Armature",
) -> bpy.types.Object:
    """Build quadruped rig facing -Y (glTF +Z) with front/rear limbs and optional tail."""
    L = float(length_m)
    H = float(shoulder_height_m)
    arm_obj, arm_data, col = _create_armature(name)
    existing: set[str] = set()

    root = _add_edit_bone(arm_data, col, existing, "root", (0.0, 0.0, 0.0), (0.0, -0.15 * L, 0.0))
    pelvis = _add_edit_bone(arm_data, col, existing, "pelvis", (0.0, 0.35 * L, 0.72 * H), (0.0, 0.22 * L, 0.75 * H), parent=root)
    sp1 = _add_edit_bone(arm_data, col, existing, "spine_01", (0.0, 0.22 * L, 0.75 * H), (0.0, 0.02 * L, 0.78 * H), parent=pelvis, connect=True)
    sp2 = _add_edit_bone(arm_data, col, existing, "spine_02", (0.0, 0.02 * L, 0.78 * H), (0.0, -0.18 * L, 0.82 * H), parent=sp1, connect=True)
    chest = _add_edit_bone(arm_data, col, existing, "chest", (0.0, -0.18 * L, 0.82 * H), (0.0, -0.35 * L, 0.86 * H), parent=sp2, connect=True)
    neck = _add_edit_bone(arm_data, col, existing, "neck", (0.0, -0.35 * L, 0.86 * H), (0.0, -0.48 * L, 1.08 * H), parent=chest, connect=True)
    _add_edit_bone(arm_data, col, existing, "head", (0.0, -0.48 * L, 1.08 * H), (0.0, -0.66 * L, 1.04 * H), parent=neck, connect=True)

    for side, sx in (("l", 1.0), ("r", -1.0)):
        x = sx * 0.14 * L
        sc = _add_edit_bone(arm_data, col, existing, f"scapula_{side}", (x * 0.6, -0.28 * L, 0.90 * H), (x, -0.32 * L, 0.68 * H), parent=chest)
        uf = _add_edit_bone(arm_data, col, existing, f"upper_leg_f_{side}", (x, -0.32 * L, 0.68 * H), (x, -0.29 * L, 0.36 * H), parent=sc, connect=True)
        lf = _add_edit_bone(arm_data, col, existing, f"lower_leg_f_{side}", (x, -0.29 * L, 0.36 * H), (x, -0.31 * L, 0.06 * H), parent=uf, connect=True)
        _add_edit_bone(arm_data, col, existing, f"paw_f_{side}", (x, -0.31 * L, 0.06 * H), (x, -0.38 * L, 0.01 * H), parent=lf, connect=True)

        tb = _add_edit_bone(arm_data, col, existing, f"thigh_b_{side}", (x, 0.32 * L, 0.72 * H), (x, 0.25 * L, 0.42 * H), parent=pelvis)
        sb = _add_edit_bone(arm_data, col, existing, f"shin_b_{side}", (x, 0.25 * L, 0.42 * H), (x, 0.36 * L, 0.20 * H), parent=tb, connect=True)
        hb = _add_edit_bone(arm_data, col, existing, f"hock_b_{side}", (x, 0.36 * L, 0.20 * H), (x, 0.33 * L, 0.05 * H), parent=sb, connect=True)
        _add_edit_bone(arm_data, col, existing, f"paw_b_{side}", (x, 0.33 * L, 0.05 * H), (x, 0.26 * L, 0.01 * H), parent=hb, connect=True)

    _finalize_armature(arm_obj)
    if tail_segments > 0:
        add_fk_chain(arm_obj, "pelvis", "tail", tail_segments, (0.0, 0.36 * L, 0.74 * H), (0.0, 1.0, 0.15), 0.35 * L)
    return arm_obj


def build_winged_rig(
    height_m: float = 1.8,
    wingspan_m: float = 2.6,
    wing_segments: int = 3,
    rest_pose: str = "a_pose",
    name: str = "Armature",
) -> bpy.types.Object:
    """Build winged biped rig extending humanoid_core with symmetric wing chains."""
    arm_obj = build_humanoid_rig(height_m=height_m, rest_pose=rest_pose, fingers="none", name=name)
    s = float(height_m) / 1.8
    span_half = float(wingspan_m) * 0.5
    segs = max(2, int(wing_segments))
    for side, sx in (("l", 1.0), ("r", -1.0)):
        add_fk_chain(
            arm_obj,
            "chest",
            f"wing_{side}",
            segs,
            (sx * 0.10 * s, 0.08 * s, 1.38 * s),
            (sx * 0.95, 0.18, 0.20),
            span_half,
        )
    return arm_obj


def build_mech_rig(
    height_m: float = 2.2,
    rest_pose: str = "a_pose",
    name: str = "Armature",
) -> bpy.types.Object:
    """Build rigid-part mech rig with clean pivot joints and optional pauldron bones."""
    s = float(height_m) / 2.2
    arm_obj, arm_data, col = _create_armature(name)
    existing: set[str] = set()

    root = _add_edit_bone(arm_data, col, existing, "root", (0.0, 0.0, 0.0), (0.0, 0.0, 0.20 * s))
    pelvis = _add_edit_bone(arm_data, col, existing, "pelvis", (0.0, 0.0, 1.05 * s), (0.0, 0.0, 1.25 * s), parent=root)
    torso = _add_edit_bone(arm_data, col, existing, "torso", (0.0, 0.0, 1.25 * s), (0.0, 0.0, 1.75 * s), parent=pelvis, connect=True)
    _add_edit_bone(arm_data, col, existing, "head", (0.0, 0.0, 1.75 * s), (0.0, 0.0, 2.15 * s), parent=torso, connect=True)

    drop = math.radians(30.0) if rest_pose.lower() == "a_pose" else 0.0
    for side, sx in (("l", 1.0), ("r", -1.0)):
        pauldron = _add_edit_bone(
            arm_data,
            col,
            existing,
            f"pauldron_{side}",
            (sx * 0.26 * s, 0.0, 1.68 * s),
            (sx * 0.42 * s, 0.0, 1.72 * s),
            parent=torso,
        )
        u = Vector((sx * math.cos(drop), 0.0, -math.sin(drop))).normalized()
        p0 = Vector((sx * 0.38 * s, 0.0, 1.62 * s))
        p1 = p0 + u * (0.34 * s)
        p2 = p1 + u * (0.32 * s)
        p3 = p2 + u * (0.14 * s)
        au = _add_edit_bone(arm_data, col, existing, f"arm_upper_{side}", p0, p1, parent=pauldron)
        al = _add_edit_bone(arm_data, col, existing, f"arm_lower_{side}", p1, p2, parent=au, connect=True)
        _add_edit_bone(arm_data, col, existing, f"hand_{side}", p2, p3, parent=al, connect=True)

        hx = sx * 0.20 * s
        lu = _add_edit_bone(arm_data, col, existing, f"leg_upper_{side}", (hx, 0.0, 1.02 * s), (hx, -0.03 * s, 0.54 * s), parent=pelvis)
        ll = _add_edit_bone(arm_data, col, existing, f"leg_lower_{side}", (hx, -0.03 * s, 0.54 * s), (hx, 0.0, 0.08 * s), parent=lu, connect=True)
        _add_edit_bone(arm_data, col, existing, f"foot_{side}", (hx, 0.0, 0.08 * s), (hx, -0.22 * s, 0.02 * s), parent=ll, connect=True)

    return _finalize_armature(arm_obj)


def build_squash_rig(
    height_m: float = 1.0,
    segments: int = 3,
    name: str = "Armature",
) -> bpy.types.Object:
    """Build vertical squash-and-stretch bone chain for slimes/stylized props."""
    h = float(height_m)
    segs = max(2, int(segments))
    arm_obj, arm_data, col = _create_armature(name)
    existing: set[str] = set()
    _add_edit_bone(arm_data, col, existing, "root", (0.0, 0.0, 0.0), (0.0, 0.0, max(0.08 * h, 0.02)))
    _finalize_armature(arm_obj)
    add_fk_chain(arm_obj, "root", "squash", segs, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), h)
    return arm_obj


def build_hinged_prop_rig(
    hinge_axis: str = "X",
    parts: list[dict[str, Any]] | None = None,
    size_m: float = 1.0,
    name: str = "Armature",
) -> bpy.types.Object:
    """Build articulated_rigid prop rig (e.g., chest root -> body, lid, latch)."""
    s = float(size_m)
    arm_obj, arm_data, col = _create_armature(name)
    existing: set[str] = set()
    root = _add_edit_bone(arm_data, col, existing, "root", (0.0, 0.0, 0.0), (0.0, 0.0, 0.15 * s))

    if parts:
        created_map: dict[str, bpy.types.EditBone] = {"root": root}
        for spec in parts:
            pname = str(spec["name"])
            parent_name = str(spec.get("parent", "root"))
            parent_eb = created_map.get(parent_name, root)
            head = tuple(float(v) for v in spec["head"])
            tail = tuple(float(v) for v in spec["tail"])
            created_map[pname] = _add_edit_bone(arm_data, col, existing, pname, head, tail, parent=parent_eb)
    else:
        axis_u = hinge_axis.upper()
        hinge_dir = Vector((1.0, 0.0, 0.0)) if axis_u == "X" else (Vector((0.0, 1.0, 0.0)) if axis_u == "Y" else Vector((0.0, 0.0, 1.0)))
        body = _add_edit_bone(arm_data, col, existing, "body", (0.0, 0.0, 0.0), (0.0, 0.0, 0.45 * s), parent=root)
        lid_h = Vector((0.0, 0.24 * s, 0.45 * s))
        lid_t = lid_h + hinge_dir * (0.35 * s)
        lid = _add_edit_bone(arm_data, col, existing, "lid", lid_h, lid_t, parent=body)
        _add_edit_bone(arm_data, col, existing, "latch", (0.0, -0.25 * s, 0.45 * s), (0.0, -0.25 * s, 0.34 * s), parent=lid)

    return _finalize_armature(arm_obj)


def build_vehicle_rig(
    length_m: float = 3.0,
    width_m: float = 1.6,
    height_m: float = 1.2,
    wheel_count: int = 4,
    has_turret: bool = False,
    name: str = "Armature",
) -> bpy.types.Object:
    """Build vehicle rig with chassis, wheel axles, and optional turret bones."""
    L, W, H = float(length_m), float(width_m), float(height_m)
    arm_obj, arm_data, col = _create_armature(name)
    existing: set[str] = set()

    root = _add_edit_bone(arm_data, col, existing, "root", (0.0, 0.0, 0.0), (0.0, -0.25 * L, 0.0))
    chassis = _add_edit_bone(arm_data, col, existing, "chassis", (0.0, 0.0, 0.35 * H), (0.0, -0.35 * L, 0.35 * H), parent=root)

    if wheel_count == 4:
        wheel_specs = [
            ("wheel_fl", (0.48 * W, -0.34 * L, 0.28 * H), (0.58 * W, -0.34 * L, 0.28 * H)),
            ("wheel_fr", (-0.48 * W, -0.34 * L, 0.28 * H), (-0.58 * W, -0.34 * L, 0.28 * H)),
            ("wheel_rl", (0.48 * W, 0.34 * L, 0.28 * H), (0.58 * W, 0.34 * L, 0.28 * H)),
            ("wheel_rr", (-0.48 * W, 0.34 * L, 0.28 * H), (-0.58 * W, 0.34 * L, 0.28 * H)),
        ]
        for wname, wh, wt in wheel_specs:
            _add_edit_bone(arm_data, col, existing, wname, wh, wt, parent=chassis)
    else:
        pairs = max(1, wheel_count // 2)
        for idx in range(pairs):
            y_pos = -0.35 * L + (0.70 * L * idx / max(1, pairs - 1))
            for side, sx in (("l", 1.0), ("r", -1.0)):
                _add_edit_bone(
                    arm_data,
                    col,
                    existing,
                    f"wheel_{idx + 1:02d}_{side}",
                    (sx * 0.48 * W, y_pos, 0.28 * H),
                    (sx * 0.58 * W, y_pos, 0.28 * H),
                    parent=chassis,
                )

    if has_turret:
        yaw = _add_edit_bone(arm_data, col, existing, "turret_yaw", (0.0, 0.0, 0.85 * H), (0.0, 0.0, 1.05 * H), parent=chassis)
        _add_edit_bone(arm_data, col, existing, "turret_pitch", (0.0, -0.10 * L, 0.98 * H), (0.0, -0.65 * L, 0.98 * H), parent=yaw)

    return _finalize_armature(arm_obj)


def build_kinetic_env_rig(
    kind: str = "windmill",
    height_m: float = 4.0,
    rotor_axis: str = "-Y",
    blade_count: int = 4,
    name: str = "Armature",
) -> bpy.types.Object:
    """Build kinetic environment structure rig (e.g., windmill root -> tower -> rotor)."""
    h = float(height_m)
    arm_obj, arm_data, col = _create_armature(name)
    existing: set[str] = set()

    root = _add_edit_bone(arm_data, col, existing, "root", (0.0, 0.0, 0.0), (0.0, 0.0, 0.30 * h / 4.0 + 0.05))
    if kind == "drawbridge":
        tower = _add_edit_bone(arm_data, col, existing, "gatehouse", (0.0, 0.0, 0.0), (0.0, 0.0, 0.7 * h), parent=root)
        _add_edit_bone(arm_data, col, existing, "bridge_deck", (0.0, -0.25 * h, 0.1 * h), (0.5 * h, -0.25 * h, 0.1 * h), parent=tower)
    else:
        tower = _add_edit_bone(arm_data, col, existing, "tower", (0.0, 0.0, 0.0), (0.0, 0.0, 0.75 * h), parent=root)
        axis_map = {
            "-Y": Vector((0.0, -1.0, 0.0)),
            "+Y": Vector((0.0, 1.0, 0.0)),
            "X": Vector((1.0, 0.0, 0.0)),
            "-X": Vector((-1.0, 0.0, 0.0)),
            "Z": Vector((0.0, 0.0, 1.0)),
        }
        rdir = axis_map.get(rotor_axis.upper(), Vector((0.0, -1.0, 0.0))).normalized()
        hub = Vector((0.0, -0.30 * (h / 4.0), 0.72 * h))
        _add_edit_bone(arm_data, col, existing, "rotor", hub, hub + rdir * (0.25 * h / 4.0 + 0.1), parent=tower)

    return _finalize_armature(arm_obj)


def build_foliage_bones_rig(
    height_m: float = 3.5,
    branch_levels: int = 2,
    branch_count: int = 3,
    name: str = "Armature",
) -> bpy.types.Object:
    """Build hierarchical trunk + branch rig for hero/choppable foliage."""
    h = float(height_m)
    arm_obj, arm_data, col = _create_armature(name)
    existing: set[str] = set()
    _add_edit_bone(arm_data, col, existing, "root", (0.0, 0.0, 0.0), (0.0, 0.0, 0.15))
    _finalize_armature(arm_obj)

    trunk_segs = max(2, int(branch_levels) + 1)
    trunk_bones = add_fk_chain(arm_obj, "root", "trunk", trunk_segs, (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.75 * h)
    anchor = trunk_bones[-1]
    z_anchor = 0.65 * h
    for b_idx in range(max(1, int(branch_count))):
        ang = (2.0 * math.pi * b_idx) / max(1, int(branch_count))
        bdir = Vector((math.cos(ang), math.sin(ang), 0.55)).normalized()
        add_fk_chain(arm_obj, anchor, f"branch_{b_idx + 1:02d}", 2, (0.0, 0.0, z_anchor), bdir, 0.35 * h)
    return arm_obj


def _build_multi_limbed_rig(height_m: float = 1.8, extra_arms: int = 2, name: str = "Armature") -> bpy.types.Object:
    arm_obj = build_humanoid_rig(height_m=height_m, rest_pose="a_pose", fingers="none", name=name)
    s = float(height_m) / 1.8
    for pair in range(max(1, extra_arms // 2)):
        for side, sx in (("l", 1.0), ("r", -1.0)):
            add_fk_chain(
                arm_obj,
                "spine",
                f"aux_{pair + 1}_{side}",
                2,
                (sx * 0.16 * s, 0.04 * s, (1.18 - pair * 0.12) * s),
                (sx * 0.85, -0.1, -0.45),
                0.55 * s,
            )
    return arm_obj


def _build_serpentine_rig(length_m: float = 2.5, segments: int = 8, name: str = "Armature") -> bpy.types.Object:
    arm_obj, arm_data, col = _create_armature(name)
    existing: set[str] = set()
    _add_edit_bone(arm_data, col, existing, "root", (0.0, 0.0, 0.0), (0.0, -0.15, 0.0))
    _finalize_armature(arm_obj)
    add_fk_chain(arm_obj, "root", "seg", max(3, int(segments)), (0.0, -0.5 * length_m, 0.08), (0.0, 1.0, 0.0), float(length_m))
    return arm_obj


def _build_floating_drone_rig(size_m: float = 0.8, rotors: int = 4, name: str = "Armature") -> bpy.types.Object:
    s = float(size_m)
    arm_obj, arm_data, col = _create_armature(name)
    existing: set[str] = set()
    root = _add_edit_bone(arm_data, col, existing, "root", (0.0, 0.0, 0.0), (0.0, 0.0, 0.2 * s))
    core = _add_edit_bone(arm_data, col, existing, "core", (0.0, 0.0, 0.35 * s), (0.0, -0.25 * s, 0.35 * s), parent=root)
    for idx in range(max(1, int(rotors))):
        ang = (2.0 * math.pi * idx) / max(1, int(rotors)) + math.pi * 0.25
        pos = Vector((math.cos(ang) * 0.45 * s, math.sin(ang) * 0.45 * s, 0.42 * s))
        _add_edit_bone(arm_data, col, existing, f"rotor_{idx + 1:02d}", pos, pos + Vector((0.0, 0.0, 0.12 * s)), parent=core)
    return _finalize_armature(arm_obj)


def _build_turret_rig(height_m: float = 1.4, name: str = "Armature") -> bpy.types.Object:
    s = float(height_m)
    arm_obj, arm_data, col = _create_armature(name)
    existing: set[str] = set()
    root = _add_edit_bone(arm_data, col, existing, "root", (0.0, 0.0, 0.0), (0.0, 0.0, 0.25 * s))
    yaw = _add_edit_bone(arm_data, col, existing, "turret_yaw", (0.0, 0.0, 0.35 * s), (0.0, 0.0, 0.65 * s), parent=root)
    _add_edit_bone(arm_data, col, existing, "turret_pitch", (0.0, -0.1 * s, 0.65 * s), (0.0, -0.75 * s, 0.65 * s), parent=yaw)
    return _finalize_armature(arm_obj)


def _build_soft_chain_rig(length_m: float = 1.0, segments: int = 5, name: str = "Armature") -> bpy.types.Object:
    arm_obj, arm_data, col = _create_armature(name)
    existing: set[str] = set()
    _add_edit_bone(arm_data, col, existing, "root", (0.0, 0.0, 0.0), (0.0, 0.0, 0.1))
    _finalize_armature(arm_obj)
    add_fk_chain(arm_obj, "root", "link", max(2, int(segments)), (0.0, 0.0, float(length_m)), (0.0, 0.0, -1.0), float(length_m))
    return arm_obj


def _build_none_rig(**_kwargs: Any) -> None:
    return None


ARCHETYPE_REGISTRY: dict[str, dict[str, Any]] = {
    "none": {
        "category": "any",
        "builder": _build_none_rig,
        "default_rest_pose": "rest",
        "bone_count_hint": 0,
        "description": "Static non-deforming asset (no armature)",
        "kwargs": {},
    },
    "humanoid_core": {
        "category": "character",
        "builder": build_humanoid_rig,
        "default_rest_pose": "a_pose",
        "bone_count_hint": 22,
        "description": "Canonical 22-bone Raylib/Mixamo retargetable humanoid",
        "kwargs": {"fingers": "none"},
    },
    "humanoid_fingers": {
        "category": "character",
        "builder": build_humanoid_rig,
        "default_rest_pose": "a_pose",
        "bone_count_hint": 30,
        "description": "Humanoid with simple (30) or full (52) finger chains",
        "kwargs": {"fingers": "simple"},
    },
    "quadruped": {
        "category": "character",
        "builder": build_quadruped_rig,
        "default_rest_pose": "rest",
        "bone_count_hint": 26,
        "description": "Four-legged creature with spine, neck, head, and tail",
        "kwargs": {},
    },
    "winged_biped": {
        "category": "character",
        "builder": build_winged_rig,
        "default_rest_pose": "a_pose",
        "bone_count_hint": 28,
        "description": "Humanoid base with symmetric articulated wings",
        "kwargs": {},
    },
    "multi_limbed": {
        "category": "character",
        "builder": _build_multi_limbed_rig,
        "default_rest_pose": "a_pose",
        "bone_count_hint": 26,
        "description": "Humanoid with auxiliary limb chains",
        "kwargs": {},
    },
    "serpentine": {
        "category": "character",
        "builder": _build_serpentine_rig,
        "default_rest_pose": "rest",
        "bone_count_hint": 9,
        "description": "Segmented spine/serpent chain",
        "kwargs": {},
    },
    "floating_drone": {
        "category": "character",
        "builder": _build_floating_drone_rig,
        "default_rest_pose": "rest",
        "bone_count_hint": 6,
        "description": "Hovering drone core with rotor/thruster bones",
        "kwargs": {},
    },
    "mech": {
        "category": "character",
        "builder": build_mech_rig,
        "default_rest_pose": "a_pose",
        "bone_count_hint": 18,
        "description": "Rigid-part mechanical biped rig",
        "kwargs": {},
    },
    "squash_stretch": {
        "category": "character",
        "builder": build_squash_rig,
        "default_rest_pose": "rest",
        "bone_count_hint": 4,
        "description": "Vertical squash-and-stretch spline rig",
        "kwargs": {},
    },
    "turret": {
        "category": "prop",
        "builder": _build_turret_rig,
        "default_rest_pose": "rest",
        "bone_count_hint": 3,
        "description": "Yaw + pitch articulated turret",
        "kwargs": {},
    },
    "articulated_rigid": {
        "category": "prop",
        "builder": build_hinged_prop_rig,
        "default_rest_pose": "rest",
        "bone_count_hint": 4,
        "description": "Hinged/latched rigid prop rig (chests, doors, levers)",
        "kwargs": {},
    },
    "soft_chain": {
        "category": "prop",
        "builder": _build_soft_chain_rig,
        "default_rest_pose": "rest",
        "bone_count_hint": 6,
        "description": "FK chain for banners, ropes, chains",
        "kwargs": {},
    },
    "vehicle": {
        "category": "prop",
        "builder": build_vehicle_rig,
        "default_rest_pose": "rest",
        "bone_count_hint": 6,
        "description": "Vehicle chassis + wheels + optional turret",
        "kwargs": {},
    },
    "kinetic_structure": {
        "category": "environment",
        "builder": build_kinetic_env_rig,
        "default_rest_pose": "rest",
        "bone_count_hint": 3,
        "description": "Windmill, waterwheel, or drawbridge kinetic rig",
        "kwargs": {},
    },
    "foliage_bones": {
        "category": "environment",
        "builder": build_foliage_bones_rig,
        "default_rest_pose": "rest",
        "bone_count_hint": 10,
        "description": "Hierarchical trunk and branch rig for hero trees",
        "kwargs": {},
    },
    "foliage_vertex_wind": {
        "category": "environment",
        "builder": _build_none_rig,
        "default_rest_pose": "rest",
        "bone_count_hint": 0,
        "description": "Static foliage using COLOR_0 RGBA GPU wind weights",
        "kwargs": {},
    },
}

FOLIAGE_MODE_REGISTRY: dict[str, dict[str, Any]] = {
    "foliage_vertex_wind": {
        "requires_bones": False,
        "description": "Static mesh with Crytek/GPU Gems 3 COLOR_0 RGBA wind weights",
        "color_0_channels": {
            "R": "primary trunk/branch sway phase [0..1]",
            "G": "branch/leaf flutter phase [0..1]",
            "B": "leaf/tip flutter amplitude [0..1]",
            "A": "vertical bend stiffness / height gradient (0=base anchored, 1=tip)",
        },
        "default_archetype": "foliage_vertex_wind",
    },
    "foliage_bones": {
        "requires_bones": True,
        "description": "Hierarchical trunk and branch bones for hero or choppable trees",
        "default_archetype": "foliage_bones",
    },
}


def build_rig_from_archetype(archetype: str, **kwargs: Any) -> bpy.types.Object | None:
    """Instantiate an armature from ARCHETYPE_REGISTRY (returns None for static/vertex-wind)."""
    key = archetype.strip().lower()
    if key not in ARCHETYPE_REGISTRY:
        raise ValueError(f"Unknown rig archetype '{archetype}'. Known: {sorted(ARCHETYPE_REGISTRY.keys())}")
    entry = ARCHETYPE_REGISTRY[key]
    builder: Callable[..., bpy.types.Object | None] = entry["builder"]
    if key in ("none", "foliage_vertex_wind"):
        return None
    merged = dict(entry.get("kwargs", {}))
    merged.update(kwargs)
    return builder(**merged)
