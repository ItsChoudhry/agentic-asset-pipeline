#!/usr/bin/env python3
"""Blender 5.3 Slotted Actions & NLA helpers for Asset Factory."""

from __future__ import annotations

from typing import Sequence

import bpy
from bpy_extras import anim_utils
from mathutils import Quaternion, Vector


def enforce_quaternion_continuity(quats: Sequence[Quaternion]) -> list[Quaternion]:
    """Normalize quaternions and flip signs so consecutive frames stay in the same hemisphere."""
    out: list[Quaternion] = []
    prev: Quaternion | None = None
    for raw_q in quats:
        q = raw_q.copy() if isinstance(raw_q, Quaternion) else Quaternion(tuple(float(v) for v in raw_q))
        if q.magnitude <= 1e-12:
            q = Quaternion((1.0, 0.0, 0.0, 0.0))
        else:
            q.normalize()
        if prev is not None and q.dot(prev) < 0.0:
            q = -q
        out.append(q)
        prev = q
    return out


def create_clip_action(
    arm_obj: bpy.types.Object,
    clip_name: str,
    frame_end: int,
    loop: bool = True,
    fps: int = 30,
) -> tuple[bpy.types.Action, bpy.types.ActionSlot, bpy.types.ActionChannelbag]:
    """Create a Blender 5.3 slotted Action + Channelbag and assign it to arm_obj."""
    action = bpy.data.actions.new(name=str(clip_name))
    action.use_frame_range = True
    action.frame_start = 0
    action.frame_end = int(frame_end)
    action.use_cyclic = bool(loop)
    action.use_fake_user = True

    slot = action.slots.new(id_type="OBJECT", name=arm_obj.name)
    cb = anim_utils.action_ensure_channelbag_for_slot(action, slot)

    arm_obj.animation_data_create()
    arm_obj.animation_data.action = action
    arm_obj.animation_data.action_slot = slot

    if arm_obj.type == "ARMATURE" and arm_obj.pose is not None:
        for pb in arm_obj.pose.bones:
            pb.rotation_mode = "QUATERNION"

    scene = bpy.context.scene
    if scene is not None:
        scene.render.fps = int(fps)
        scene.render.fps_base = 1.0

    return action, slot, cb


def _write_fcurve_component(
    cb: bpy.types.ActionChannelbag,
    data_path: str,
    index: int,
    group_name: str,
    frames: Sequence[int | float],
    values: Sequence[float],
    interpolation: str,
) -> None:
    fc = cb.fcurves.ensure(data_path, index=index, group_name=group_name)
    if len(fc.keyframe_points) > 0:
        fc.keyframe_points.clear()
    for frame, val in zip(frames, values):
        kp = fc.keyframe_points.insert(float(frame), float(val), options={"FAST"})
        kp.interpolation = interpolation
    fc.update()


def write_bone_track(
    cb: bpy.types.ActionChannelbag,
    bone_name: str,
    frames: Sequence[int | float],
    rotations: Sequence[Quaternion] | None = None,
    locations: Sequence[Vector] | None = None,
    scales: Sequence[Vector] | None = None,
    interpolation: str = "LINEAR",
) -> None:
    """Write rotation_quaternion, location, and/or scale tracks for a pose bone."""
    if not frames:
        return
    n = len(frames)
    escaped = bone_name.replace('"', '\\"')
    interp = str(interpolation).upper()

    if rotations is not None:
        if len(rotations) != n:
            raise ValueError(
                f"Bone '{bone_name}' rotations count {len(rotations)} != frames count {n}"
            )
        if interp == "LINEAR":
            rot_list = enforce_quaternion_continuity(rotations)
        else:
            rot_list = []
            for raw_q in rotations:
                q = raw_q.copy() if isinstance(raw_q, Quaternion) else Quaternion(tuple(float(v) for v in raw_q))
                if q.magnitude <= 1e-12:
                    q = Quaternion((1.0, 0.0, 0.0, 0.0))
                else:
                    q.normalize()
                rot_list.append(q)
        data_path = f'pose.bones["{escaped}"].rotation_quaternion'
        for comp_idx in range(4):
            _write_fcurve_component(
                cb,
                data_path,
                comp_idx,
                bone_name,
                frames,
                [float(q[comp_idx]) for q in rot_list],
                interp,
            )

    if locations is not None:
        if len(locations) != n:
            raise ValueError(
                f"Bone '{bone_name}' locations count {len(locations)} != frames count {n}"
            )
        loc_list = [v if isinstance(v, Vector) else Vector((float(v[0]), float(v[1]), float(v[2]))) for v in locations]
        data_path = f'pose.bones["{escaped}"].location'
        for comp_idx in range(3):
            _write_fcurve_component(
                cb,
                data_path,
                comp_idx,
                bone_name,
                frames,
                [float(v[comp_idx]) for v in loc_list],
                interp,
            )

    if scales is not None:
        if len(scales) != n:
            raise ValueError(
                f"Bone '{bone_name}' scales count {len(scales)} != frames count {n}"
            )
        scl_list = [v if isinstance(v, Vector) else Vector((float(v[0]), float(v[1]), float(v[2]))) for v in scales]
        data_path = f'pose.bones["{escaped}"].scale'
        for comp_idx in range(3):
            _write_fcurve_component(
                cb,
                data_path,
                comp_idx,
                bone_name,
                frames,
                [float(v[comp_idx]) for v in scl_list],
                interp,
            )


def stash_action_on_nla(
    arm_obj: bpy.types.Object,
    action: bpy.types.Action,
    slot: bpy.types.ActionSlot,
    track_name: str | None = None,
    start_frame: int = 0,
) -> bpy.types.NlaStrip:
    """Stash a slotted Action on arm_obj's NLA stack with mandatory strip.action_slot."""
    arm_obj.animation_data_create()
    track = arm_obj.animation_data.nla_tracks.new()
    if track_name:
        track.name = str(track_name)
    strip_name = str(track_name) if track_name else action.name
    strip = track.strips.new(strip_name, int(start_frame), action)
    strip.action_slot = slot
    return strip


def strip_unit_scale_tracks(cb: bpy.types.ActionChannelbag, tol: float = 1e-4) -> int:
    """Remove any .scale FCurve whose keyframes are all within (1.0 +/- tol)."""
    removed = 0
    for fc in list(cb.fcurves):
        if not fc.data_path.endswith(".scale"):
            continue
        kps = fc.keyframe_points
        if len(kps) == 0 or all(abs(float(kp.co[1]) - 1.0) <= tol for kp in kps):
            cb.fcurves.remove(fc)
            removed += 1
    return removed
