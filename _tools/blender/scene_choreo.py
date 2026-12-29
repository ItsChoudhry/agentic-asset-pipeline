#!/usr/bin/env python3
"""Multi-asset Blender 5.3 scene assembler for Asset Factory."""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy
from bpy_extras import anim_utils
from mathutils import Euler, Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anim_actions  # noqa: E402
import kit  # noqa: E402
import socket_helpers  # noqa: E402

_DUPLICATE_SUFFIX_RE = re.compile(r"\.\d{3}$")


def _resolve_path(raw: str, repo_root: Path, scene_dir: Path) -> Path:
    p = Path(raw)
    if p.is_absolute() and p.exists():
        return p
    for base in (scene_dir, repo_root):
        cand = base / p
        if cand.exists():
            return cand.resolve()
    return (repo_root / p).resolve()


def _read_glb_anim_names(glb_path: Path) -> list[str]:
    try:
        data = glb_path.read_bytes()
        if len(data) < 20:
            return []
        c0_len, c0_type = struct.unpack("<II", data[12:20])
        if c0_type != 0x4E4F534A:
            return []
        gltf_json = json.loads(data[20 : 20 + c0_len].decode("utf-8"))
        return [
            str(a.get("name", ""))
            for a in (gltf_json.get("animations") or [])
            if isinstance(a, dict) and a.get("name")
        ]
    except Exception:
        return []


def _find_slot_for_object(action: bpy.types.Action, obj: bpy.types.Object) -> bpy.types.ActionSlot | None:
    slots = [s for s in action.slots if s.target_id_type == obj.id_type]
    if not slots:
        slots = list(action.slots)
    if not slots:
        return None
    for s in slots:
        if s.name_display == obj.name:
            return s
    base_obj_name = _DUPLICATE_SUFFIX_RE.sub("", obj.name)
    for s in slots:
        if _DUPLICATE_SUFFIX_RE.sub("", s.name_display) == base_obj_name:
            return s
    return slots[0]


def _capture_and_clear_actor_clips(
    new_objs: list[bpy.types.Object],
    new_acts: list[bpy.types.Action],
    expected_clip_names: list[str],
) -> tuple[dict[str, tuple[bpy.types.Action, bpy.types.ActionSlot, bpy.types.Object]], bpy.types.Object | None]:
    """Capture {orig_clip_name: (action, slot, target_obj)} and clear default imported NLA/active actions."""
    clips: dict[str, tuple[bpy.types.Action, bpy.types.ActionSlot, bpy.types.Object]] = {}
    arms = [o for o in new_objs if o.type == "ARMATURE"]
    primary_arm = arms[0] if arms else None
    default_target = primary_arm or (new_objs[0] if new_objs else None)

    for act in new_acts:
        act.use_fake_user = True

    expected_set = set(expected_clip_names)

    for obj in new_objs:
        ad = getattr(obj, "animation_data", None)
        if ad is None:
            continue
        for track in list(ad.nla_tracks):
            tname = str(track.name)
            for strip in list(track.strips):
                act = strip.action
                if act is None:
                    continue
                slot = strip.action_slot or _find_slot_for_object(act, obj)
                if slot is None:
                    continue
                orig_name = tname if (not expected_set or tname in expected_set) else _DUPLICATE_SUFFIX_RE.sub("", act.name)
                if orig_name not in clips:
                    clips[orig_name] = (act, slot, obj)
        if ad.action is not None:
            act = ad.action
            slot = ad.action_slot or _find_slot_for_object(act, obj)
            if slot is not None:
                cand_name = _DUPLICATE_SUFFIX_RE.sub("", act.name)
                if cand_name not in clips:
                    clips[cand_name] = (act, slot, obj)

        for track in list(ad.nla_tracks):
            ad.nla_tracks.remove(track)
        ad.action = None

    for act in new_acts:
        cand_name = _DUPLICATE_SUFFIX_RE.sub("", act.name)
        if cand_name in clips:
            continue
        if default_target is None:
            continue
        slot = _find_slot_for_object(act, default_target)
        if slot is not None:
            clips[cand_name] = (act, slot, default_target)

    if primary_arm is not None and primary_arm.pose is not None:
        for pb in primary_arm.pose.bones:
            pb.location = (0.0, 0.0, 0.0)
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
            pb.scale = (1.0, 1.0, 1.0)

    return clips, primary_arm


def _yup_trs_to_blender_mat(
    pos_yup: list[float] | tuple[float, float, float],
    rot_deg_yup: list[float] | tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale_yup: list[float] | tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Matrix:
    rx, ry, rz = (math.radians(float(a)) for a in rot_deg_yup)
    m_rot_yup = Euler((rx, ry, rz), "XYZ").to_matrix().to_4x4()
    m_yup = (
        Matrix.Translation(Vector((float(pos_yup[0]), float(pos_yup[1]), float(pos_yup[2]))))
        @ m_rot_yup
        @ Matrix.Diagonal((float(scale_yup[0]), float(scale_yup[1]), float(scale_yup[2]), 1.0))
    )
    return kit.yup_to_blender_mat(m_yup)


def _resolve_socket_spec(
    actor_info: dict[str, Any],
    socket_name: str,
) -> dict[str, Any]:
    """Resolve socket metadata canonically from manifest.json extensions.sockets with GLB Empty fallback."""
    clean = socket_name[len("socket_") :] if socket_name.startswith("socket_") else socket_name
    manifest = actor_info.get("manifest") or {}
    sockets_ext = (manifest.get("extensions") or {}).get("sockets") or []
    for entry in sockets_ext:
        if isinstance(entry, dict) and entry.get("name") == clean:
            mb = entry.get("model_bind") or {}
            pos = mb.get("position", [0.0, 0.0, 0.0])
            rot = mb.get("rotation_quat", [0.0, 0.0, 0.0, 1.0])
            scl = mb.get("scale", [1.0, 1.0, 1.0])
            m_yup = (
                Matrix.Translation(Vector((float(pos[0]), float(pos[1]), float(pos[2]))))
                @ Quaternion((float(rot[3]), float(rot[0]), float(rot[1]), float(rot[2]))).to_matrix().to_4x4()
                @ Matrix.Diagonal((float(scl[0]), float(scl[1]), float(scl[2]), 1.0))
            )
            return {
                "name": clean,
                "mate_mode": str(entry.get("mate_mode") or "aligned"),
                "parent_bone": entry.get("parent_bone"),
                "mat_bl": kit.yup_to_blender_mat(m_yup),
            }

    for obj in actor_info.get("objects") or []:
        if obj.type != "EMPTY":
            continue
        base_name = _DUPLICATE_SUFFIX_RE.sub("", obj.name)
        if base_name == f"socket_{clean}":
            arm = actor_info.get("armature")
            m_yup = socket_helpers.compute_socket_world_matrix_yup(obj, arm_obj=arm)
            pbone = (
                str(obj.parent_bone)
                if (obj.parent is not None and obj.parent_type == "BONE" and obj.parent_bone)
                else None
            )
            mate_mode = str(obj.get("mate_mode") or "aligned")
            return {
                "name": clean,
                "mate_mode": mate_mode,
                "parent_bone": pbone,
                "mat_bl": kit.yup_to_blender_mat(m_yup),
            }

    raise ValueError(
        f"Socket '{clean}' not found in manifest or GLB Empties for actor '{actor_info['actor_id']}'"
    )


def _place_actors(cast: list[dict[str, Any]], actors: dict[str, dict[str, Any]]) -> None:
    """Place root actors via spawn_* and attach child actors via socket mating."""
    unplaced = [str(entry["actor_id"]) for entry in cast]
    placed: set[str] = set()

    # First pass: place all non-attached actors
    for entry in cast:
        aid = str(entry["actor_id"])
        if entry.get("attach_to") is not None:
            continue
        info = actors[aid]
        root = info["root"]
        pos = entry.get("spawn_pos", [0.0, 0.0, 0.0])
        rot = entry.get("spawn_rot_deg", [0.0, 0.0, 0.0])
        scl = entry.get("spawn_scale", [1.0, 1.0, 1.0])
        root.matrix_world = _yup_trs_to_blender_mat(pos, rot, scl)
        placed.add(aid)

    bpy.context.view_layer.update()

    # Topological passes for attached actors (supports chained attachments)
    remaining = [entry for entry in cast if entry.get("attach_to") is not None]
    while remaining:
        progressed = False
        next_remaining: list[dict[str, Any]] = []
        for entry in remaining:
            aid = str(entry["actor_id"])
            att = entry["attach_to"]
            parent_aid = str(att["parent_actor"])
            if parent_aid not in actors:
                raise ValueError(f"Actor '{aid}' attach_to unknown parent_actor '{parent_aid}'")
            if parent_aid not in placed:
                next_remaining.append(entry)
                continue

            parent_info = actors[parent_aid]
            child_info = actors[aid]
            child_root = child_info["root"]
            parent_root = parent_info["root"]

            parent_sock = _resolve_socket_spec(parent_info, str(att["parent_socket"]))
            child_sock = _resolve_socket_spec(child_info, str(att["child_socket"]))

            roll_rad = math.radians(float(att.get("roll_deg", 0.0)))
            mate_mode = parent_sock["mate_mode"]
            if mate_mode == "opposing":
                m_align_yup = Matrix.Rotation(math.pi, 4, "Y") @ Matrix.Rotation(roll_rad, 4, "Z")
            else:
                m_align_yup = Matrix.Rotation(roll_rad, 4, "Z") if abs(roll_rad) > 1e-9 else Matrix.Identity(4)
            m_align_bl = kit.yup_to_blender_mat(m_align_yup)

            scl = entry.get("spawn_scale", [1.0, 1.0, 1.0])
            s_bl = Matrix.Diagonal((float(scl[0]), float(scl[2]), float(scl[1]), 1.0))

            m_parent_sock_w = parent_root.matrix_world @ parent_sock["mat_bl"]
            m_child_w = m_parent_sock_w @ m_align_bl @ s_bl @ child_sock["mat_bl"].inverted()

            pbone_name = parent_sock["parent_bone"]
            parent_arm = parent_info.get("armature")
            if pbone_name is not None:
                if parent_arm is None or pbone_name not in parent_arm.data.bones:
                    raise ValueError(
                        f"Socket '{parent_sock['name']}' on '{parent_aid}' references missing parent_bone '{pbone_name}'"
                    )
                bone = parent_arm.data.bones[pbone_name]
                child_root.parent = parent_arm
                child_root.parent_type = "BONE"
                child_root.parent_bone = pbone_name
                child_root.matrix_parent_inverse = Matrix.Identity(4)
                tail_mw = (
                    parent_arm.matrix_world
                    @ bone.matrix_local
                    @ Matrix.Translation((0.0, bone.length, 0.0))
                )
                child_root.matrix_basis = tail_mw.inverted() @ m_child_w
            else:
                child_root.parent = parent_root
                child_root.parent_type = "OBJECT"
                child_root.matrix_parent_inverse = Matrix.Identity(4)
                child_root.matrix_basis = parent_root.matrix_world.inverted() @ m_child_w

            bpy.context.view_layer.update()
            placed.add(aid)
            progressed = True

        if not progressed:
            unresolved = [e["actor_id"] for e in next_remaining]
            raise ValueError(f"Cyclic or unresolved attach_to dependency among actors: {unresolved}")
        remaining = next_remaining

    for aid in unplaced:
        if aid not in placed:
            raise ValueError(f"Failed to place actor '{aid}'")


def _apply_world_path(
    actor_info: dict[str, Any],
    world_path: list[dict[str, Any]],
    spawn_rot_deg: list[float],
    spawn_scale: list[float],
    fps: int,
) -> None:
    if not world_path:
        return
    root = actor_info["root"]
    root.rotation_mode = "QUATERNION"
    action = bpy.data.actions.new(name=f"{root.name}_path")
    action.use_fake_user = True
    slot = action.slots.new(id_type="OBJECT", name=root.name)
    cb = anim_utils.action_ensure_channelbag_for_slot(action, slot)
    root.animation_data_create()

    frames: list[float] = []
    locs: list[Vector] = []
    quats: list[Quaternion] = []
    rx0, ry0, rz0 = (float(spawn_rot_deg[0]), float(spawn_rot_deg[1]), float(spawn_rot_deg[2]))

    for wp in sorted(world_path, key=lambda x: float(x["t_sec"])):
        t_sec = float(wp["t_sec"])
        pos_yup = wp["pos"]
        ry = float(wp.get("rot_y_deg", ry0))
        frames.append(t_sec * float(fps))
        locs.append(kit.yup_to_blender_pos(pos_yup))
        q_bl = Euler((math.radians(rx0), math.radians(ry), math.radians(rz0)), "XYZ").to_quaternion()
        # Convert Y-up Euler rotation into Blender space via matrix similarity
        m_rot_yup = Euler((math.radians(rx0), math.radians(ry), math.radians(rz0)), "XYZ").to_matrix().to_4x4()
        q_bl = kit.yup_to_blender_mat(m_rot_yup).to_quaternion()
        quats.append(q_bl)

    quats = anim_actions.enforce_quaternion_continuity(quats)
    for comp_idx in range(3):
        fc = cb.fcurves.ensure("location", index=comp_idx, group_name="Object Transforms")
        for f, v in zip(frames, locs):
            kp = fc.keyframe_points.insert(float(f), float(v[comp_idx]), options={"FAST"})
            kp.interpolation = "LINEAR"
        fc.update()

    for comp_idx in range(4):
        fc = cb.fcurves.ensure("rotation_quaternion", index=comp_idx, group_name="Object Transforms")
        for f, q in zip(frames, quats):
            kp = fc.keyframe_points.insert(float(f), float(q[comp_idx]), options={"FAST"})
            kp.interpolation = "LINEAR"
        fc.update()

    action.use_frame_range = True
    action.frame_start = float(min(frames))
    action.frame_end = float(max(frames))

    track = root.animation_data.nla_tracks.new()
    track.name = f"{actor_info['actor_id']}_world_path"
    strip = track.strips.new(action.name, int(round(frames[0])), action)
    strip.action_slot = slot
    strip.extrapolation = "HOLD_FORWARD"

    root.scale = (float(spawn_scale[0]), float(spawn_scale[2]), float(spawn_scale[1]))


def _schedule_timeline(
    timeline: list[dict[str, Any]],
    cast_by_id: dict[str, dict[str, Any]],
    actors: dict[str, dict[str, Any]],
    fps: int,
) -> None:
    # Group timeline entries per actor sorted by start_sec so NLA stacking/crossfades are deterministic
    by_actor: dict[str, list[dict[str, Any]]] = {}
    for entry in timeline:
        aid = str(entry["actor_id"])
        if aid not in actors:
            raise ValueError(f"Timeline references unknown actor_id '{aid}'")
        by_actor.setdefault(aid, []).append(entry)

    for aid, entries in by_actor.items():
        actor_info = actors[aid]
        entries_sorted = sorted(entries, key=lambda e: float(e["start_sec"]))
        prev_strip: bpy.types.NlaStrip | None = None
        prev_is_loop = False
        prev_clip_len = 1.0
        prev_strip_scale = 1.0
        prev_blend_out_frames = 0

        for idx, entry in enumerate(entries_sorted):
            clip_name = str(entry["clip"])
            if clip_name not in actor_info["clips"]:
                avail = sorted(actor_info["clips"].keys())
                raise ValueError(
                    f"Clip '{clip_name}' not found on actor '{aid}' (available: {avail})"
                )
            act, slot, target_obj = actor_info["clips"][clip_name]
            target_obj.animation_data_create()

            start_sec = float(entry["start_sec"])
            dur_sec = float(entry["duration_sec"])
            speed = float(entry.get("speed", 1.0))
            is_loop = bool(entry.get("loop", act.use_cyclic))

            # Optional smooth NLA crossfade durations (default 0.20s blend_in when following an earlier clip)
            raw_blend_in = entry.get("blend_in_sec")
            if raw_blend_in is not None:
                blend_in_sec = max(0.0, float(raw_blend_in))
            else:
                blend_in_sec = 0.20 if idx > 0 else 0.0

            raw_blend_out = entry.get("blend_out_sec")
            blend_out_sec = max(0.0, float(raw_blend_out)) if raw_blend_out is not None else 0.0

            start_frame = int(round(start_sec * float(fps)))
            clip_len_frames = max(float(act.frame_end - act.frame_start), 1.0)
            strip_scale = 1.0 / speed
            target_frames = max(dur_sec * float(fps), 1.0)

            max_blend = max(0, int(target_frames * 0.45))
            blend_in_frames = min(int(round(blend_in_sec * float(fps))), max_blend)
            blend_out_frames = min(int(round(blend_out_sec * float(fps))), max_blend)

            # Ensure previous strip overlaps smoothly across this strip's blend_in window
            if prev_strip is not None and blend_in_frames > 0:
                if prev_blend_out_frames == 0:
                    prev_strip.extrapolation = "HOLD_FORWARD"
                overlap_end = float(start_frame + blend_in_frames)
                if prev_is_loop and prev_strip.frame_end < overlap_end:
                    needed = max(overlap_end - float(prev_strip.frame_start), 1.0)
                    prev_strip.repeat = max(needed / (prev_clip_len * prev_strip_scale), 1e-4)

            track = target_obj.animation_data.nla_tracks.new()
            track.name = f"{aid}_{clip_name}_{idx}"
            strip = track.strips.new(clip_name, start_frame, act)
            strip.action_slot = slot
            strip.scale = strip_scale
            if is_loop:
                strip.repeat = max(target_frames / (clip_len_frames * strip_scale), 1e-4)
            else:
                strip.repeat = 1.0
                strip.frame_end = float(start_frame) + target_frames

            strip.blend_type = "REPLACE"
            strip.blend_in = float(blend_in_frames)
            strip.blend_out = float(blend_out_frames)
            # HOLD_FORWARD holds only AFTER frame_end (zero contribution before frame_start);
            # use NOTHING when an explicit blend_out is authored so the clip fades back out cleanly.
            strip.extrapolation = "NOTHING" if blend_out_frames > 0 else "HOLD_FORWARD"

            prev_strip = strip
            prev_is_loop = is_loop
            prev_clip_len = clip_len_frames
            prev_strip_scale = strip_scale
            prev_blend_out_frames = blend_out_frames

            if entry.get("world_path"):
                cast_entry = cast_by_id[aid]
                _apply_world_path(
                    actor_info,
                    entry["world_path"],
                    cast_entry.get("spawn_rot_deg", [0.0, 0.0, 0.0]),
                    cast_entry.get("spawn_scale", [1.0, 1.0, 1.0]),
                    fps,
                )


def _apply_foliage_wind_sway(
    actors: dict[str, dict[str, Any]],
    cast_by_id: dict[str, dict[str, Any]],
    duration_sec: float,
    loop: bool,
) -> None:
    """Attach native Geometry Nodes wind sway to static foliage_vertex_wind meshes carrying COLOR_0."""
    for aid, info in actors.items():
        if info.get("armature") is not None or info.get("clips"):
            continue
        manifest = info.get("manifest") or {}
        rig_ext = (manifest.get("extensions") or {}).get("rig") or {}
        declared_wind = (
            rig_ext.get("archetype") == "foliage_vertex_wind"
            or rig_ext.get("foliage_mode") == "foliage_vertex_wind"
        )
        mesh_objs = [o for o in info.get("objects") or [] if o.type == "MESH" and o.data is not None]
        if not mesh_objs:
            continue

        spawn_pos = cast_by_id.get(aid, {}).get("spawn_pos", [0.0, 0.0, 0.0])
        spatial_phase = float(spawn_pos[0]) * 0.85 + float(spawn_pos[2]) * 0.65

        # Quantize wind frequencies to exact loop harmonics when scene.loop is True
        if loop and duration_sec > 0.25:
            base_omega = (2.0 * math.pi / duration_sec) * max(1, round(duration_sec * 0.42))
            flutter_omega = (2.0 * math.pi / duration_sec) * max(2, round(duration_sec * 0.95))
        else:
            base_omega = 2.4
            flutter_omega = 5.3

        for m_idx, obj in enumerate(mesh_objs):
            color_attrs = list(obj.data.color_attributes)
            if not color_attrs:
                continue
            attr_name = color_attrs[0].name
            if not declared_wind and attr_name not in ("Color", "COLOR_0", "Col"):
                continue

            # Measure local vertical height to scale sway amplitude naturally (tufts vs tall birches)
            zs = [v.co.z for v in obj.data.vertices]
            height = (max(zs) - min(zs)) if zs else 1.0
            primary_amp = max(0.015, min(0.10, height * 0.055 if height < 1.0 else height * 0.026))
            flutter_amp = primary_amp * 0.32

            ng = bpy.data.node_groups.new(f"FoliageWind_{aid}_{m_idx}", "GeometryNodeTree")
            ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
            ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

            n_in = ng.nodes.new("NodeGroupInput")
            n_out = ng.nodes.new("NodeGroupOutput")
            n_time = ng.nodes.new("GeometryNodeInputSceneTime")
            n_attr = ng.nodes.new("GeometryNodeInputNamedAttribute")
            n_attr.data_type = "FLOAT_COLOR"
            n_attr.inputs["Name"].default_value = attr_name
            n_sep = ng.nodes.new("FunctionNodeSeparateColor")

            # Primary sway along X: sin(t * base_omega + spatial_phase + R * 2.5) * A * primary_amp
            n_t1 = ng.nodes.new("ShaderNodeMath")
            n_t1.operation = "MULTIPLY"
            n_t1.inputs[1].default_value = base_omega

            n_r_ph = ng.nodes.new("ShaderNodeMath")
            n_r_ph.operation = "MULTIPLY"
            n_r_ph.inputs[1].default_value = 2.5

            n_ph1 = ng.nodes.new("ShaderNodeMath")
            n_ph1.operation = "ADD"

            n_ph1_sp = ng.nodes.new("ShaderNodeMath")
            n_ph1_sp.operation = "ADD"
            n_ph1_sp.inputs[1].default_value = spatial_phase

            n_sin1 = ng.nodes.new("ShaderNodeMath")
            n_sin1.operation = "SINE"

            n_sway_x = ng.nodes.new("ShaderNodeMath")
            n_sway_x.operation = "MULTIPLY"

            n_sway_x_amp = ng.nodes.new("ShaderNodeMath")
            n_sway_x_amp.operation = "MULTIPLY"
            n_sway_x_amp.inputs[1].default_value = primary_amp

            # Secondary cross-breeze & tip flutter along Y: sin(t * flutter_omega + spatial_phase + G * 6.283) * (A * B) * flutter_amp
            n_t2 = ng.nodes.new("ShaderNodeMath")
            n_t2.operation = "MULTIPLY"
            n_t2.inputs[1].default_value = flutter_omega

            n_g_ph = ng.nodes.new("ShaderNodeMath")
            n_g_ph.operation = "MULTIPLY"
            n_g_ph.inputs[1].default_value = 6.283185

            n_ph2 = ng.nodes.new("ShaderNodeMath")
            n_ph2.operation = "ADD"

            n_ph2_sp = ng.nodes.new("ShaderNodeMath")
            n_ph2_sp.operation = "ADD"
            n_ph2_sp.inputs[1].default_value = spatial_phase + 1.1

            n_sin2 = ng.nodes.new("ShaderNodeMath")
            n_sin2.operation = "SINE"

            n_ab = ng.nodes.new("ShaderNodeMath")
            n_ab.operation = "MULTIPLY"

            n_flut = ng.nodes.new("ShaderNodeMath")
            n_flut.operation = "MULTIPLY"

            n_flut_amp = ng.nodes.new("ShaderNodeMath")
            n_flut_amp.operation = "MULTIPLY"
            n_flut_amp.inputs[1].default_value = flutter_amp

            # Gentle cross-breeze component on Y (0.45 * primary + flutter)
            n_cross = ng.nodes.new("ShaderNodeMath")
            n_cross.operation = "MULTIPLY"
            n_cross.inputs[1].default_value = 0.45

            n_off_y = ng.nodes.new("ShaderNodeMath")
            n_off_y.operation = "ADD"

            n_comb = ng.nodes.new("ShaderNodeCombineXYZ")
            n_setp = ng.nodes.new("GeometryNodeSetPosition")

            lk = ng.links
            lk.new(n_in.outputs["Geometry"], n_setp.inputs["Geometry"])
            lk.new(n_attr.outputs["Attribute"], n_sep.inputs["Color"])

            lk.new(n_time.outputs["Seconds"], n_t1.inputs[0])
            lk.new(n_sep.outputs["Red"], n_r_ph.inputs[0])
            lk.new(n_t1.outputs["Value"], n_ph1.inputs[0])
            lk.new(n_r_ph.outputs["Value"], n_ph1.inputs[1])
            lk.new(n_ph1.outputs["Value"], n_ph1_sp.inputs[0])
            lk.new(n_ph1_sp.outputs["Value"], n_sin1.inputs[0])
            lk.new(n_sin1.outputs["Value"], n_sway_x.inputs[0])
            lk.new(n_sep.outputs["Alpha"], n_sway_x.inputs[1])
            lk.new(n_sway_x.outputs["Value"], n_sway_x_amp.inputs[0])

            lk.new(n_time.outputs["Seconds"], n_t2.inputs[0])
            lk.new(n_sep.outputs["Green"], n_g_ph.inputs[0])
            lk.new(n_t2.outputs["Value"], n_ph2.inputs[0])
            lk.new(n_g_ph.outputs["Value"], n_ph2.inputs[1])
            lk.new(n_ph2.outputs["Value"], n_ph2_sp.inputs[0])
            lk.new(n_ph2_sp.outputs["Value"], n_sin2.inputs[0])
            lk.new(n_sep.outputs["Alpha"], n_ab.inputs[0])
            lk.new(n_sep.outputs["Blue"], n_ab.inputs[1])
            lk.new(n_sin2.outputs["Value"], n_flut.inputs[0])
            lk.new(n_ab.outputs["Value"], n_flut.inputs[1])
            lk.new(n_flut.outputs["Value"], n_flut_amp.inputs[0])

            lk.new(n_sway_x_amp.outputs["Value"], n_cross.inputs[0])
            lk.new(n_cross.outputs["Value"], n_off_y.inputs[0])
            lk.new(n_flut_amp.outputs["Value"], n_off_y.inputs[1])

            lk.new(n_sway_x_amp.outputs["Value"], n_comb.inputs["X"])
            lk.new(n_off_y.outputs["Value"], n_comb.inputs["Y"])
            lk.new(n_comb.outputs["Vector"], n_setp.inputs["Offset"])
            lk.new(n_setp.outputs["Geometry"], n_out.inputs["Geometry"])

            mod = obj.modifiers.new(name="FoliageWind", type="NODES")
            mod.node_group = ng

            # Bypass glTF importer's automatic Multiply(BaseColor, COLOR_0) so GPU wind weights
            # aren't rendered as red/yellow albedo tint in EEVEE.
            for mat in obj.data.materials:
                if mat is None or mat.node_tree is None:
                    continue
                nt_m = mat.node_tree
                for node in nt_m.nodes:
                    if node.type != "MIX":
                        continue
                    has_attr_input = any(
                        lk.from_node.type in ("ATTRIBUTE", "VERTEX_COLOR")
                        for inp in node.inputs
                        for lk in inp.links
                    )
                    if has_attr_input and "Factor" in node.inputs:
                        node.inputs["Factor"].default_value = 0.0


def _setup_dojo_sunset_atmosphere() -> None:
    """Create dramatic golden-crimson Japanese dojo sunset sky, 3-point key/fill/rim lights, and dark earth horizon skirt."""
    scene = bpy.context.scene

    world = bpy.data.worlds.new("DojoSunsetWorld")
    scene.world = world
    nt = world.node_tree
    if nt is None:
        world.use_nodes = True
        nt = world.node_tree
    nt.nodes.clear()

    n_tex = nt.nodes.new("ShaderNodeTexCoord")
    n_sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    n_map = nt.nodes.new("ShaderNodeMapRange")
    n_map.clamp = True
    n_map.inputs["From Min"].default_value = -0.02
    n_map.inputs["From Max"].default_value = 0.34
    n_map.inputs["To Min"].default_value = 0.0
    n_map.inputs["To Max"].default_value = 1.0

    n_ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = n_ramp.color_ramp
    cr.interpolation = "EASE"
    cr.elements[0].position = 0.0
    cr.elements[0].color = (0.14, 0.11, 0.10, 1.0)  # deep warm dusk earth below horizon
    cr.elements[1].position = 1.0
    cr.elements[1].color = (0.07, 0.11, 0.24, 1.0)  # rich twilight indigo zenith
    e_hor = cr.elements.new(0.10)
    e_hor.color = (0.98, 0.44, 0.18, 1.0)  # blazing amber-crimson sunset glow
    e_mid = cr.elements.new(0.32)
    e_mid.color = (0.62, 0.28, 0.30, 1.0)  # warm dusk violet-rose transition
    e_hi = cr.elements.new(0.62)
    e_hi.color = (0.18, 0.20, 0.36, 1.0)  # cool slate twilight sky

    n_bg = nt.nodes.new("ShaderNodeBackground")
    n_bg.inputs["Strength"].default_value = 0.92
    n_out = nt.nodes.new("ShaderNodeOutputWorld")

    nt.links.new(n_tex.outputs["Generated"], n_sep.inputs["Vector"])
    nt.links.new(n_sep.outputs["Z"], n_map.inputs["Value"])
    nt.links.new(n_map.outputs["Result"], n_ramp.inputs["Fac"])
    nt.links.new(n_ramp.outputs["Color"], n_bg.inputs["Color"])
    nt.links.new(n_bg.outputs["Background"], n_out.inputs["Surface"])

    env_col = bpy.data.collections.new("scene_atmosphere")
    scene.collection.children.link(env_col)

    # Low warm golden-amber sunset key sun (~22 deg elevation)
    sun_data = bpy.data.lights.new("DojoSunsetKey", type="SUN")
    sun_data.energy = 3.8
    sun_data.color = (1.0, 0.78, 0.54)
    sun_data.angle = math.radians(2.8)
    sun_data.use_shadow = True
    sun_obj = bpy.data.objects.new("DojoSunsetKey", sun_data)
    env_col.objects.link(sun_obj)
    sun_obj.location = (8.0, -7.5, 4.8)
    sun_obj.rotation_mode = "QUATERNION"
    sun_dir = Vector((-0.66, 0.62, -0.42)).normalized()
    sun_obj.rotation_quaternion = sun_dir.to_track_quat("-Z", "Y")

    # Cool indigo twilight sky fill (shadowless)
    fill_data = bpy.data.lights.new("DojoTwilightFill", type="SUN")
    fill_data.energy = 1.05
    fill_data.color = (0.56, 0.68, 0.98)
    fill_data.angle = math.radians(30.0)
    fill_data.use_shadow = False
    fill_obj = bpy.data.objects.new("DojoTwilightFill", fill_data)
    env_col.objects.link(fill_obj)
    fill_obj.location = (-7.0, 5.0, 8.0)
    fill_obj.rotation_mode = "QUATERNION"
    fill_dir = Vector((0.55, -0.40, -0.73)).normalized()
    fill_obj.rotation_quaternion = fill_dir.to_track_quat("-Z", "Y")

    # Dramatic golden-orange rim backlight for crisp anime silhouette separation
    rim_data = bpy.data.lights.new("DojoSunsetRim", type="SUN")
    rim_data.energy = 1.85
    rim_data.color = (1.0, 0.62, 0.36)
    rim_data.angle = math.radians(6.0)
    rim_data.use_shadow = False
    rim_obj = bpy.data.objects.new("DojoSunsetRim", rim_data)
    env_col.objects.link(rim_obj)
    rim_obj.location = (-4.0, 8.0, 4.2)
    rim_obj.rotation_mode = "QUATERNION"
    rim_dir = Vector((0.36, -0.84, -0.40)).normalized()
    rim_obj.rotation_quaternion = rim_dir.to_track_quat("-Z", "Y")

    # Warm courtyard stone-lantern point bounce accent
    lantern_data = bpy.data.lights.new("DojoLanternGlow", type="POINT")
    lantern_data.energy = 140.0
    lantern_data.color = (1.0, 0.68, 0.30)
    lantern_data.shadow_soft_size = 0.25
    lantern_obj = bpy.data.objects.new("DojoLanternGlow", lantern_data)
    env_col.objects.link(lantern_obj)
    lantern_obj.location = kit.yup_to_blender_pos([1.85, 1.55, -1.75])

    # Dark courtyard earth-slate distant horizon skirt
    cast_meshes = [o for o in kit.get_mesh_objects(scene) if not bool(o.get("af_env_backdrop"))]
    if cast_meshes:
        mn_b, mx_b, _ = kit.get_world_bounds_blender(cast_meshes)
        skirt_cx = float((mn_b.x + mx_b.x) * 0.5)
        skirt_cy = float((mn_b.y + mx_b.y) * 0.5)
        skirt_z = float(mn_b.z) - 0.008
    else:
        skirt_cx, skirt_cy, skirt_z = 0.0, 0.0, -0.36

    skirt_mesh = bpy.data.meshes.new("SceneHorizonSkirtMesh")
    bm_sk = bmesh.new()
    bmesh.ops.create_circle(
        bm_sk,
        cap_ends=True,
        cap_tris=False,
        segments=48,
        radius=90.0,
        matrix=Matrix.Translation((skirt_cx, skirt_cy, skirt_z)),
    )
    bm_sk.to_mesh(skirt_mesh)
    bm_sk.free()

    skirt_mat = bpy.data.materials.new("DojoHorizonEarthMat")
    skirt_mat.diffuse_color = (0.14, 0.12, 0.11, 1.0)
    s_nt = skirt_mat.node_tree
    if s_nt is None:
        skirt_mat.use_nodes = True
        s_nt = skirt_mat.node_tree
    s_nt.nodes.clear()

    sn_tc = s_nt.nodes.new("ShaderNodeTexCoord")
    sn_len = s_nt.nodes.new("ShaderNodeVectorMath")
    sn_len.operation = "LENGTH"
    sn_mr = s_nt.nodes.new("ShaderNodeMapRange")
    sn_mr.clamp = True
    sn_mr.inputs["From Min"].default_value = 4.5
    sn_mr.inputs["From Max"].default_value = 60.0
    sn_mr.inputs["To Min"].default_value = 0.0
    sn_mr.inputs["To Max"].default_value = 1.0

    sn_ramp = s_nt.nodes.new("ShaderNodeValToRGB")
    scr = sn_ramp.color_ramp
    scr.interpolation = "EASE"
    scr.elements[0].position = 0.0
    scr.elements[0].color = (0.12, 0.11, 0.10, 1.0)
    scr.elements[1].position = 1.0
    scr.elements[1].color = (0.28, 0.19, 0.16, 1.0)

    sn_bsdf = s_nt.nodes.new("ShaderNodeBsdfPrincipled")
    sn_bsdf.inputs["Roughness"].default_value = 0.94
    if "Specular IOR Level" in sn_bsdf.inputs:
        sn_bsdf.inputs["Specular IOR Level"].default_value = 0.08
    sn_out = s_nt.nodes.new("ShaderNodeOutputMaterial")

    s_nt.links.new(sn_tc.outputs["Object"], sn_len.inputs[0])
    s_nt.links.new(sn_len.outputs["Value"], sn_mr.inputs["Value"])
    s_nt.links.new(sn_mr.outputs["Result"], sn_ramp.inputs["Fac"])
    s_nt.links.new(sn_ramp.outputs["Color"], sn_bsdf.inputs["Base Color"])
    s_nt.links.new(sn_bsdf.outputs["BSDF"], sn_out.inputs["Surface"])

    skirt_mesh.materials.append(skirt_mat)
    skirt_obj = bpy.data.objects.new("SceneHorizonSkirt", skirt_mesh)
    skirt_obj["af_env_backdrop"] = True
    env_col.objects.link(skirt_obj)


def _setup_vfx(plan: dict[str, Any], fps: int) -> None:
    """Create optional anime scene VFX meshes (e.g., Dark Magic crescent slash arc)."""
    vfx_list = plan.get("vfx")
    if not isinstance(vfx_list, list) or not vfx_list:
        return
    scene = bpy.context.scene
    vfx_col = bpy.data.collections.new("scene_vfx")
    scene.collection.children.link(vfx_col)

    for idx, item in enumerate(vfx_list):
        if not isinstance(item, dict):
            continue
        vtype = str(item.get("type") or "")
        if vtype == "dark_aura":
            start_sec = float(item.get("start_sec", 0.0))
            peak_sec = float(item.get("peak_sec", start_sec + 0.5))
            end_sec = float(item.get("end_sec", start_sec + 1.2))
            center_yup = item.get("center", [0.0, 0.0, 0.0])
            radius_a = float(item.get("radius", 0.62))
            height_a = float(item.get("height", 2.05))
            flame_count = int(item.get("flame_count", 16))
            core_col = tuple(float(c) for c in item.get("core_color", [0.03, 0.01, 0.07, 1.0]))
            edge_col = tuple(float(c) for c in item.get("edge_color", [0.54, 0.12, 1.0, 1.0]))
            em_strength = float(item.get("emission_strength", 7.5))

            mesh = bpy.data.meshes.new(f"VfxDarkAuraMesh_{idx}")
            bm = bmesh.new()
            for fi in range(flame_count):
                # Open 110-deg camera viewing window toward +Z (front-right in scene) when keep_front_clear=True
                if bool(item.get("keep_front_clear", True)):
                    arc_span_a = math.radians(250.0)
                    base_ang = math.radians(-35.0) + arc_span_a * (fi / float(max(1, flame_count - 1)))
                else:
                    base_ang = 2.0 * math.pi * (fi / float(flame_count))
                r_ring = radius_a * (0.78 + 0.28 * ((fi * 37) % 10) / 10.0)
                h_blade = height_a * (0.65 + 0.38 * ((fi * 53) % 10) / 10.0)
                twist_rad = math.radians(42.0 + (fi % 3) * 16.0)
                w_base = 0.068 + 0.022 * (fi % 3)
                segs_h = 8
                prev_ring = None
                for sh in range(segs_h + 1):
                    v = sh / float(segs_h)
                    ang = base_ang + v * twist_rad
                    rr = r_ring * (1.0 - 0.14 * v + 0.12 * math.sin(v * math.pi * 2.0 + fi))
                    zz = v * h_blade
                    w = w_base * ((1.0 - v) ** 0.80) * (0.65 + 0.35 * math.sin(v * math.pi))
                    cx, cy = rr * math.cos(ang), rr * math.sin(ang)
                    tx, ty = -math.sin(ang), math.cos(ang)
                    rx, ry = math.cos(ang), math.sin(ang)
                    v_l = bm.verts.new((cx - tx * w, cy - ty * w, zz))
                    v_m = bm.verts.new((cx + rx * (w * 0.32), cy + ry * (w * 0.32), zz))
                    v_r = bm.verts.new((cx + tx * w, cy + ty * w, zz))
                    if prev_ring is not None:
                        pl, pm, pr = prev_ring
                        f1 = bm.faces.new((pl, pm, v_m, v_l))
                        f1.material_index = 0
                        f2 = bm.faces.new((pm, pr, v_r, v_m))
                        f2.material_index = 1
                    prev_ring = (v_l, v_m, v_r)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bm.to_mesh(mesh)
            bm.free()

            mat_core = kit.create_pbr_material(
                f"VfxAuraCore_{idx}",
                base_color=(0.004, 0.001, 0.010, 1.0),
                roughness=0.20,
                emission_color=(0.012, 0.002, 0.032, 1.0),
                emission_strength=0.35,
            )
            mat_edge = kit.create_pbr_material(
                f"VfxAuraEdge_{idx}",
                base_color=edge_col,
                roughness=0.18,
                emission_color=edge_col,
                emission_strength=min(em_strength, 3.2),
            )
            mesh.materials.append(mat_core)
            mesh.materials.append(mat_edge)

            obj = bpy.data.objects.new(f"VfxDarkAura_{idx}", mesh)
            obj["af_env_backdrop"] = True
            vfx_col.objects.link(obj)
            obj.location = kit.yup_to_blender_pos(center_yup)
            obj.rotation_mode = "XYZ"

            f_pre = max(0.0, start_sec * fps - 1.0)
            f_start = start_sec * fps
            f_peak = peak_sec * fps
            f_end = end_sec * fps
            f_post = end_sec * fps + 1.0

            action = bpy.data.actions.new(name=f"VfxDarkAuraAnim_{idx}")
            action.use_fake_user = True
            slot = action.slots.new(id_type="OBJECT", name=obj.name)
            cb = anim_utils.action_ensure_channelbag_for_slot(action, slot)
            obj.animation_data_create()
            obj.animation_data.action = action
            obj.animation_data.action_slot = slot

            # Swirling vertical flare-up scale + Z spin
            scale_keys = [
                (0.0, (0.0001, 0.0001, 0.0001)),
                (f_pre, (0.0001, 0.0001, 0.0001)),
                (f_start, (0.35, 0.35, 0.25)),
                (f_peak * 0.5 + f_start * 0.5, (0.95, 0.95, 0.90)),
                (f_peak, (1.15, 1.15, 1.18)),
                (f_end, (1.28, 1.28, 0.55)),
                (f_post, (0.0001, 0.0001, 0.0001)),
            ]
            for ci in range(3):
                fc = cb.fcurves.ensure("scale", index=ci, group_name="VFX")
                for fr, sc in scale_keys:
                    kp = fc.keyframe_points.insert(float(fr), float(sc[ci]), options={"FAST"})
                    kp.interpolation = "LINEAR"
                fc.update()
            fc_rz = cb.fcurves.ensure("rotation_euler", index=2, group_name="VFX")
            for fr, ang in ((0.0, 0.0), (f_start, 0.0), (f_peak, 4.2), (f_end, 7.6), (f_post, 8.0)):
                kp = fc_rz.keyframe_points.insert(float(fr), float(ang), options={"FAST"})
                kp.interpolation = "LINEAR"
            fc_rz.update()

            # Pulsing Dark Magic violet point light bathing Yami during flare-up
            ld = bpy.data.lights.new(f"VfxDarkAuraLight_{idx}", type="POINT")
            ld.color = (0.58, 0.16, 1.0)
            ld.energy = 0.0
            ld.shadow_soft_size = 0.35
            lo = bpy.data.objects.new(f"VfxDarkAuraLight_{idx}", ld)
            vfx_col.objects.link(lo)
            lo.location = kit.yup_to_blender_pos([center_yup[0], center_yup[1] + 1.15, center_yup[2]])
            for fr, eng in (
                (0.0, 0.0),
                (f_pre, 0.0),
                (f_start, 45.0),
                (f_peak, 320.0),
                (f_end, 120.0),
                (f_post, 0.0),
            ):
                ld.energy = float(eng)
                ld.keyframe_insert(data_path="energy", frame=float(fr))
            continue

        if vtype != "slash_arc":
            continue
        start_sec = float(item.get("start_sec", 0.0))
        peak_sec = float(item.get("peak_sec", start_sec + 0.08))
        end_sec = float(item.get("end_sec", start_sec + 0.30))
        center_yup = item.get("center", [0.0, 1.2, 0.0])
        rot_deg = item.get("rot_deg", [0.0, 0.0, -38.0])
        radius_outer = float(item.get("radius", 1.35))
        band_width = float(item.get("width", 0.28))
        arc_deg = float(item.get("arc_deg", 145.0))
        core_col = tuple(float(c) for c in item.get("core_color", [0.04, 0.01, 0.08, 1.0]))
        edge_col = tuple(float(c) for c in item.get("edge_color", [0.58, 0.14, 1.0, 1.0]))
        em_strength = float(item.get("emission_strength", 9.0))

        # Build crisp curved crescent ribbon mesh in local XY (radius along X/Y, tapered tips)
        mesh = bpy.data.meshes.new(f"VfxSlashArcMesh_{idx}")
        bm = bmesh.new()
        segs = 32
        a_start = -math.radians(arc_deg) * 0.5
        a_span = math.radians(arc_deg)
        rings: list[tuple[Any, Any, Any]] = []
        for s in range(segs + 1):
            u = s / float(segs)
            ang = a_start + u * a_span
            taper = math.sin(u * math.pi) ** 0.7
            w = max(0.008, band_width * taper)
            r_out = radius_outer
            r_mid = radius_outer - w * 0.26
            r_in = radius_outer - w
            thick = 0.016 * taper
            ca, sa = math.cos(ang), math.sin(ang)
            v_out = bm.verts.new((r_out * ca, r_out * sa, 0.0))
            v_mid = bm.verts.new((r_mid * ca, r_mid * sa, thick))
            v_in = bm.verts.new((r_in * ca, r_in * sa, 0.0))
            rings.append((v_out, v_mid, v_in))
        for s in range(segs):
            a0, b0, c0 = rings[s]
            a1, b1, c1 = rings[s + 1]
            f1 = bm.faces.new((a0, a1, b1, b0))
            f1.material_index = 1  # bright violet energy outer edge
            f2 = bm.faces.new((b0, b1, c1, c0))
            f2.material_index = 0  # dark obsidian magic inner core
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh)
        bm.free()

        mat_core = kit.create_pbr_material(
            f"VfxSlashCore_{idx}",
            base_color=(0.004, 0.001, 0.010, 1.0),
            roughness=0.18,
            emission_color=(0.015, 0.002, 0.04, 1.0),
            emission_strength=0.30,
        )
        mat_edge = kit.create_pbr_material(
            f"VfxSlashEdge_{idx}",
            base_color=edge_col,
            roughness=0.15,
            emission_color=edge_col,
            emission_strength=min(em_strength, 3.6),
        )
        mesh.materials.append(mat_core)
        mesh.materials.append(mat_edge)

        obj = bpy.data.objects.new(f"VfxSlashArc_{idx}", mesh)
        obj["af_env_backdrop"] = True
        vfx_col.objects.link(obj)
        obj.matrix_world = _yup_trs_to_blender_mat(center_yup, rot_deg, [1.0, 1.0, 1.0])

        # Animate scale pop-in & dissipate smoothly around the slash beat (zero-scale outside window)
        f_pre = max(0.0, start_sec * fps - 1.0)
        f_start = start_sec * fps
        f_peak = peak_sec * fps
        f_end = end_sec * fps
        f_post = end_sec * fps + 1.0

        action = bpy.data.actions.new(name=f"VfxSlashArcAnim_{idx}")
        action.use_fake_user = True
        slot = action.slots.new(id_type="OBJECT", name=obj.name)
        cb = anim_utils.action_ensure_channelbag_for_slot(action, slot)
        obj.animation_data_create()
        obj.animation_data.action = action
        obj.animation_data.action_slot = slot

        f_fade_mid = f_peak + 0.55 * (f_end - f_peak)
        scale_keys = [
            (0.0, (0.0001, 0.0001, 0.0001)),
            (f_pre, (0.0001, 0.0001, 0.0001)),
            (f_start, (0.45, 0.45, 0.45)),
            (f_peak, (1.08, 1.08, 1.08)),
            (f_fade_mid, (1.16, 0.42, 0.18)),
            (f_end, (0.0001, 0.0001, 0.0001)),
            (f_post, (0.0001, 0.0001, 0.0001)),
        ]
        for ci in range(3):
            fc = cb.fcurves.ensure("scale", index=ci, group_name="VFX")
            for fr, sc in scale_keys:
                kp = fc.keyframe_points.insert(float(fr), float(sc[ci]), options={"FAST"})
                kp.interpolation = "LINEAR"
            fc.update()


def _setup_nordic_atmosphere() -> None:
    """Create Golden-hour Nordic daylight sky shader, sun/sky lights, and distant horizon skirt."""
    scene = bpy.context.scene

    # 1. Procedural Nordic blue-to-warm-horizon World sky shader
    world = bpy.data.worlds.new("NordicDaylightWorld")
    scene.world = world
    nt = world.node_tree
    if nt is None:
        world.use_nodes = True
        nt = world.node_tree
    nt.nodes.clear()

    n_tex = nt.nodes.new("ShaderNodeTexCoord")
    n_sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    n_map = nt.nodes.new("ShaderNodeMapRange")
    n_map.clamp = True
    n_map.inputs["From Min"].default_value = -0.02
    n_map.inputs["From Max"].default_value = 0.26
    n_map.inputs["To Min"].default_value = 0.0
    n_map.inputs["To Max"].default_value = 1.0

    n_ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = n_ramp.color_ramp
    cr.interpolation = "EASE"
    cr.elements[0].position = 0.0
    cr.elements[0].color = (0.34, 0.39, 0.30, 1.0)  # soft muted meadow-mist below horizon
    cr.elements[1].position = 1.0
    cr.elements[1].color = (0.18, 0.44, 0.78, 1.0)  # crisp Nordic zenith sky blue
    e_hor = cr.elements.new(0.12)
    e_hor.color = (0.95, 0.87, 0.71, 1.0)  # warm sunlit misty golden-hour horizon
    e_mid = cr.elements.new(0.42)
    e_mid.color = (0.44, 0.68, 0.90, 1.0)  # pale Nordic sky blue

    n_bg = nt.nodes.new("ShaderNodeBackground")
    n_bg.inputs["Strength"].default_value = 0.85
    n_out = nt.nodes.new("ShaderNodeOutputWorld")

    nt.links.new(n_tex.outputs["Generated"], n_sep.inputs["Vector"])
    nt.links.new(n_sep.outputs["Z"], n_map.inputs["Value"])
    nt.links.new(n_map.outputs["Result"], n_ramp.inputs["Fac"])
    nt.links.new(n_ramp.outputs["Color"], n_bg.inputs["Color"])
    nt.links.new(n_bg.outputs["Background"], n_out.inputs["Surface"])

    # 2. Golden-hour directional SUN key (~35 deg elevation) + cool sky fill SUN (shadowless)
    env_col = bpy.data.collections.new("scene_atmosphere")
    scene.collection.children.link(env_col)

    sun_data = bpy.data.lights.new("NordicSunKey", type="SUN")
    sun_data.energy = 3.2
    sun_data.color = (1.0, 0.91, 0.76)
    sun_data.angle = math.radians(3.5)
    sun_data.use_shadow = True
    sun_obj = bpy.data.objects.new("NordicSunKey", sun_data)
    env_col.objects.link(sun_obj)
    sun_obj.location = (8.0, -7.0, 7.5)
    sun_obj.rotation_mode = "QUATERNION"
    # Direction pointing from sun toward origin (~35 deg elevation)
    sun_dir = Vector((-0.62, 0.54, -0.57)).normalized()
    sun_obj.rotation_quaternion = sun_dir.to_track_quat("-Z", "Y")

    fill_data = bpy.data.lights.new("NordicSkyFill", type="SUN")
    fill_data.energy = 0.75
    fill_data.color = (0.68, 0.82, 1.0)
    fill_data.angle = math.radians(25.0)
    fill_data.use_shadow = False
    fill_obj = bpy.data.objects.new("NordicSkyFill", fill_data)
    env_col.objects.link(fill_obj)
    fill_obj.location = (-6.0, 6.0, 9.0)
    fill_obj.rotation_mode = "QUATERNION"
    fill_dir = Vector((0.45, -0.45, -0.77)).normalized()
    fill_obj.rotation_quaternion = fill_dir.to_track_quat("-Z", "Y")

    # 3. Subtle distant horizon ground plane skirt beneath meadow tiles (z = -0.405 when tiles sit at -0.4)
    cast_meshes = [o for o in kit.get_mesh_objects(scene) if not bool(o.get("af_env_backdrop"))]
    if cast_meshes:
        mn_b, mx_b, _ = kit.get_world_bounds_blender(cast_meshes)
        skirt_cx = float((mn_b.x + mx_b.x) * 0.5)
        skirt_cy = float((mn_b.y + mx_b.y) * 0.5)
        skirt_z = -0.405 if float(mn_b.z) <= -0.15 else float(mn_b.z) - 0.005
    else:
        skirt_cx, skirt_cy, skirt_z = 0.0, 0.0, -0.405

    skirt_mesh = bpy.data.meshes.new("SceneHorizonSkirtMesh")
    bm_sk = bmesh.new()
    bmesh.ops.create_circle(
        bm_sk,
        cap_ends=True,
        cap_tris=False,
        segments=48,
        radius=90.0,
        matrix=Matrix.Translation((skirt_cx, skirt_cy, skirt_z)),
    )
    bm_sk.to_mesh(skirt_mesh)
    bm_sk.free()

    skirt_mat = bpy.data.materials.new("NordicHorizonMeadowMat")
    skirt_mat.diffuse_color = (0.28, 0.36, 0.22, 1.0)
    s_nt = skirt_mat.node_tree
    if s_nt is None:
        skirt_mat.use_nodes = True
        s_nt = skirt_mat.node_tree
    s_nt.nodes.clear()

    sn_tc = s_nt.nodes.new("ShaderNodeTexCoord")
    sn_len = s_nt.nodes.new("ShaderNodeVectorMath")
    sn_len.operation = "LENGTH"
    sn_mr = s_nt.nodes.new("ShaderNodeMapRange")
    sn_mr.clamp = True
    sn_mr.inputs["From Min"].default_value = 4.0
    sn_mr.inputs["From Max"].default_value = 65.0
    sn_mr.inputs["To Min"].default_value = 0.0
    sn_mr.inputs["To Max"].default_value = 1.0

    sn_ramp = s_nt.nodes.new("ShaderNodeValToRGB")
    scr = sn_ramp.color_ramp
    scr.interpolation = "EASE"
    scr.elements[0].position = 0.0
    scr.elements[0].color = (0.23, 0.31, 0.18, 1.0)  # muted Nordic meadow turf near tiles
    scr.elements[1].position = 1.0
    scr.elements[1].color = (0.58, 0.62, 0.56, 1.0)  # soft sunlit misty distant horizon

    sn_bsdf = s_nt.nodes.new("ShaderNodeBsdfPrincipled")
    sn_bsdf.inputs["Roughness"].default_value = 0.96
    if "Specular IOR Level" in sn_bsdf.inputs:
        sn_bsdf.inputs["Specular IOR Level"].default_value = 0.08
    sn_out = s_nt.nodes.new("ShaderNodeOutputMaterial")

    s_nt.links.new(sn_tc.outputs["Object"], sn_len.inputs[0])
    s_nt.links.new(sn_len.outputs["Value"], sn_mr.inputs["Value"])
    s_nt.links.new(sn_mr.outputs["Result"], sn_ramp.inputs["Fac"])
    s_nt.links.new(sn_ramp.outputs["Color"], sn_bsdf.inputs["Base Color"])
    s_nt.links.new(sn_bsdf.outputs["BSDF"], sn_out.inputs["Surface"])

    skirt_mesh.materials.append(skirt_mat)
    skirt_obj = bpy.data.objects.new("SceneHorizonSkirt", skirt_mesh)
    skirt_obj["af_env_backdrop"] = True
    env_col.objects.link(skirt_obj)


def _setup_camera(
    plan: dict[str, Any],
    duration_sec: float,
    fps: int,
) -> dict[str, Any]:
    scene = bpy.context.scene
    cam_data = bpy.data.cameras.new("SceneCamera")
    cam_obj = bpy.data.objects.new("SceneCamera", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.rotation_mode = "QUATERNION"
    scene.camera = cam_obj

    cam_spec = plan.get("camera")
    if not isinstance(cam_spec, dict) or not cam_spec.get("keyframes"):
        meshes = [o for o in kit.get_mesh_objects(scene) if not bool(o.get("af_env_backdrop"))]
        mn, mx, sz = kit.get_world_bounds_blender(meshes)
        center = (mn + mx) * 0.5
        span = max(float(sz.length), 2.0)
        pos_bl = center + Vector((span * 1.15, -span * 1.35, span * 0.65))
        cam_obj.location = pos_bl
        cam_obj.rotation_quaternion = (center - pos_bl).to_track_quat("-Z", "Y")
        cam_data.lens = 35.0
        pos_yup = kit.blender_to_yup_pos(pos_bl)
        tgt_yup = kit.blender_to_yup_pos(center)
        return {
            "mode": "static",
            "keyframes": [
                {
                    "t_sec": 0.0,
                    "pos": [round(float(pos_yup.x), 4), round(float(pos_yup.y), 4), round(float(pos_yup.z), 4)],
                    "target": [round(float(tgt_yup.x), 4), round(float(tgt_yup.y), 4), round(float(tgt_yup.z), 4)],
                    "lens_mm": 35.0,
                }
            ],
        }

    mode = str(cam_spec.get("mode", "static"))
    keyframes = list(cam_spec.get("keyframes") or [])

    if mode == "static":
        kf0 = keyframes[0]
        pos_bl = kit.yup_to_blender_pos(kf0["pos"])
        tgt_bl = kit.yup_to_blender_pos(kf0["target"])
        cam_obj.location = pos_bl
        cam_obj.rotation_quaternion = (tgt_bl - pos_bl).to_track_quat("-Z", "Y")
        cam_data.lens = float(kf0.get("lens_mm", 35.0))
    elif mode == "orbit":
        kf0 = keyframes[0]
        pos0_bl = kit.yup_to_blender_pos(kf0["pos"])
        tgt_bl = kit.yup_to_blender_pos(kf0["target"])
        cam_data.lens = float(kf0.get("lens_mm", 35.0))
        offset = pos0_bl - tgt_bl
        n_steps = max(2, int(round(duration_sec * fps)))
        action = bpy.data.actions.new(name="SceneCameraOrbit")
        action.use_fake_user = True
        slot = action.slots.new(id_type="OBJECT", name=cam_obj.name)
        cb = anim_utils.action_ensure_channelbag_for_slot(action, slot)
        cam_obj.animation_data_create()
        cam_obj.animation_data.action = action
        cam_obj.animation_data.action_slot = slot

        frames = list(range(n_steps + 1))
        locs: list[Vector] = []
        quats: list[Quaternion] = []
        for i in frames:
            ang = 2.0 * math.pi * (float(i) / float(n_steps))
            rot_m = Matrix.Rotation(ang, 3, "Z")
            p = tgt_bl + (rot_m @ offset)
            locs.append(p)
            quats.append((tgt_bl - p).to_track_quat("-Z", "Y"))
        quats = anim_actions.enforce_quaternion_continuity(quats)
        for ci in range(3):
            fc = cb.fcurves.ensure("location", index=ci, group_name="Camera")
            for f, v in zip(frames, locs):
                kp = fc.keyframe_points.insert(float(f), float(v[ci]), options={"FAST"})
                kp.interpolation = "LINEAR"
            fc.update()
        for ci in range(4):
            fc = cb.fcurves.ensure("rotation_quaternion", index=ci, group_name="Camera")
            for f, q in zip(frames, quats):
                kp = fc.keyframe_points.insert(float(f), float(q[ci]), options={"FAST"})
                kp.interpolation = "LINEAR"
            fc.update()
    else:  # "keyframes"
        action = bpy.data.actions.new(name="SceneCameraKeyframes")
        action.use_fake_user = True
        slot = action.slots.new(id_type="OBJECT", name=cam_obj.name)
        cb = anim_utils.action_ensure_channelbag_for_slot(action, slot)
        cam_obj.animation_data_create()
        cam_obj.animation_data.action = action
        cam_obj.animation_data.action_slot = slot

        sorted_kfs = sorted(keyframes, key=lambda k: float(k["t_sec"]))
        frames_kf = [float(k["t_sec"]) * float(fps) for k in sorted_kfs]
        locs_kf = [kit.yup_to_blender_pos(k["pos"]) for k in sorted_kfs]
        interps_kf = [str(k.get("interpolation", "LINEAR")).upper() for k in sorted_kfs]
        quats_kf = anim_actions.enforce_quaternion_continuity(
            [(kit.yup_to_blender_pos(k["target"]) - p).to_track_quat("-Z", "Y") for k, p in zip(sorted_kfs, locs_kf)]
        )
        for ci in range(3):
            fc = cb.fcurves.ensure("location", index=ci, group_name="Camera")
            for f, v, itp in zip(frames_kf, locs_kf, interps_kf):
                kp = fc.keyframe_points.insert(float(f), float(v[ci]), options={"FAST"})
                kp.interpolation = itp if itp in ("LINEAR", "BEZIER", "CONSTANT") else "LINEAR"
            fc.update()
        for ci in range(4):
            fc = cb.fcurves.ensure("rotation_quaternion", index=ci, group_name="Camera")
            for f, q, itp in zip(frames_kf, quats_kf, interps_kf):
                kp = fc.keyframe_points.insert(float(f), float(q[ci]), options={"FAST"})
                kp.interpolation = itp if itp in ("LINEAR", "BEZIER", "CONSTANT") else "LINEAR"
            fc.update()
        cam_data.lens = float(sorted_kfs[0].get("lens_mm", 35.0))
        if any("lens_mm" in k for k in sorted_kfs):
            for f, k in zip(frames_kf, sorted_kfs):
                cam_data.lens = float(k.get("lens_mm", cam_data.lens))
                cam_data.keyframe_insert(data_path="lens", frame=float(f))
            if cam_data.animation_data and cam_data.animation_data.action:
                for layer in cam_data.animation_data.action.layers:
                    for strip in layer.strips:
                        for cbag in strip.channelbags:
                            for fc in cbag.fcurves:
                                for kp, itp in zip(fc.keyframe_points, interps_kf):
                                    kp.interpolation = itp if itp in ("LINEAR", "BEZIER", "CONSTANT") else "LINEAR"
                                fc.update()

    return {"mode": mode, "keyframes": keyframes}


def assemble_scene(
    scene_dir: Path,
    plan_path: Path,
    out_blend: Path,
    out_manifest: Path,
    out_glb: Path | None = None,
) -> dict[str, Any]:
    repo_root = kit.find_repo_root()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))

    scene_id = str(plan.get("scene_id") or scene_dir.name)
    profile = str(plan.get("profile") or "default-lowpoly")
    duration_sec = float(plan.get("duration_sec", 5.0))
    fps = int(round(float(plan.get("fps", 30))))
    loop = bool(plan.get("loop", True))

    kit.clear_scene()
    scene = bpy.context.scene
    # Critical: set FPS before any kit.import_glb() so glTF timestamps map at true scene FPS
    scene.render.fps = fps
    scene.render.fps_base = 1.0
    scene.frame_start = 0
    scene.frame_end = int(round(duration_sec * fps))

    cast = list(plan.get("cast") or [])
    if not cast:
        raise ValueError("scene_plan.json cast must contain at least 1 actor")

    actors: dict[str, dict[str, Any]] = {}
    cast_by_id: dict[str, dict[str, Any]] = {}
    normalized_cast: list[dict[str, Any]] = []

    for entry in cast:
        aid = str(entry["actor_id"])
        asset_id = str(entry["asset_id"])
        if aid in actors:
            raise ValueError(f"Duplicate actor_id '{aid}' in cast")

        glb_path = _resolve_path(str(entry["glb"]), repo_root, scene_dir)
        if not glb_path.is_file():
            raise FileNotFoundError(f"Actor '{aid}' GLB not found: {glb_path}")

        manifest_data: dict[str, Any] = {}
        manifest_rel = entry.get("manifest")
        manifest_path: Path | None = None
        if manifest_rel:
            manifest_path = _resolve_path(str(manifest_rel), repo_root, scene_dir)
        else:
            for cand in (
                glb_path.parent / "manifest.json",
                repo_root / "exports" / profile / asset_id / "manifest.json",
            ):
                if cand.is_file():
                    manifest_path = cand
                    break
        if manifest_path is not None and manifest_path.is_file():
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))

        expected_clips = _read_glb_anim_names(glb_path)
        before_objs = set(bpy.data.objects)
        before_acts = set(bpy.data.actions)

        kit.import_glb(glb_path)

        new_objs = [o for o in bpy.data.objects if o not in before_objs]
        new_acts = [a for a in bpy.data.actions if a not in before_acts]

        col = bpy.data.collections.new(f"actor_{aid}")
        scene.collection.children.link(col)
        for obj in new_objs:
            for old_col in list(obj.users_collection):
                old_col.objects.unlink(obj)
            col.objects.link(obj)

        actor_root = bpy.data.objects.new(f"actor_root_{aid}", None)
        actor_root.empty_display_type = "PLAIN_AXES"
        actor_root.empty_display_size = 0.25
        col.objects.link(actor_root)

        clips_map, primary_arm = _capture_and_clear_actor_clips(new_objs, new_acts, expected_clips)

        new_objs_set = set(new_objs)
        top_level = [o for o in new_objs if o.parent is None or o.parent not in new_objs_set]
        for obj in top_level:
            obj.parent = actor_root
            obj.parent_type = "OBJECT"
            obj.matrix_parent_inverse = Matrix.Identity(4)

        actors[aid] = {
            "actor_id": aid,
            "asset_id": asset_id,
            "glb": glb_path,
            "manifest": manifest_data,
            "collection": col,
            "root": actor_root,
            "objects": new_objs,
            "armature": primary_arm,
            "clips": clips_map,
        }
        cast_by_id[aid] = entry

        cast_out = dict(entry)
        cast_out.setdefault("spawn_pos", [0.0, 0.0, 0.0])
        normalized_cast.append(cast_out)

    _place_actors(cast, actors)
    timeline = list(plan.get("timeline") or [])
    _schedule_timeline(timeline, cast_by_id, actors, fps)
    _apply_foliage_wind_sway(actors, cast_by_id, duration_sec, loop)
    atmosphere = str(plan.get("atmosphere") or "nordic").lower()
    if atmosphere == "dojo_sunset":
        _setup_dojo_sunset_atmosphere()
    else:
        _setup_nordic_atmosphere()
    _setup_vfx(plan, fps)
    camera_out = _setup_camera(plan, duration_sec, fps)

    bpy.context.view_layer.update()
    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend.resolve()))

    if out_glb is not None:
        kit.export_glb(out_glb, export_animations=True, animation_mode="NLA_TRACKS")

    plan_outputs = plan.get("outputs") if isinstance(plan.get("outputs"), dict) else {}
    outputs_out: dict[str, Any] = dict(plan_outputs)
    outputs_out["scene_blend"] = out_blend.name if out_blend.parent == out_manifest.parent else str(out_blend)
    if out_glb is not None:
        outputs_out["scene_glb"] = out_glb.name if out_glb.parent == out_manifest.parent else str(out_glb)
    else:
        outputs_out.setdefault("scene_glb", None)
    if not outputs_out.get("preview_gif"):
        outputs_out["preview_gif"] = "scene_preview.gif"

    manifest_out: dict[str, Any] = {
        "schema_version": "1.0.0",
        "scene_id": scene_id,
        "profile": profile,
        "duration_sec": duration_sec,
        "fps": fps,
        "loop": loop,
        "cast": normalized_cast,
        "timeline": timeline,
        "camera": camera_out,
        "outputs": outputs_out,
    }
    if isinstance(plan.get("eval"), dict):
        manifest_out["eval"] = plan["eval"]

    schema_path = repo_root / "_shared" / "schemas" / "scene-manifest.schema.json"
    if schema_path.is_file():
        try:
            import jsonschema

            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            jsonschema.validate(instance=manifest_out, schema=schema)
        except ImportError:
            pass

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(json.dumps(manifest_out, indent=2) + "\n", encoding="utf-8")
    return manifest_out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Assemble a multi-asset animated scene in Blender 5.3."
    )
    parser.add_argument("--scene-dir", type=Path, required=True, help="Scene directory (scenes/<id>)")
    parser.add_argument("--plan", type=Path, default=None, help="Path to scene_plan.json")
    parser.add_argument("--out-blend", type=Path, default=None, help="Output scene.blend path")
    parser.add_argument("--out-manifest", type=Path, default=None, help="Output scene_manifest.json path")
    parser.add_argument("--out-glb", type=Path, default=None, help="Optional output scene.glb path")
    args = parser.parse_args(kit.parse_blender_argv(argv))

    scene_dir = args.scene_dir.resolve()
    plan_path = args.plan
    if plan_path is None:
        for cand in (
            scene_dir / "02_choreo" / "scene_plan.json",
            scene_dir / "scene_plan.json",
            scene_dir / "01_brief" / "scene_plan.json",
        ):
            if cand.is_file():
                plan_path = cand
                break
    if plan_path is None or not plan_path.is_file():
        print(f"error: scene_plan.json not found for {scene_dir}", file=sys.stderr)
        return 1

    out_blend = args.out_blend or (scene_dir / "02_choreo" / "scene.blend")
    out_manifest = args.out_manifest or (scene_dir / "02_choreo" / "scene_manifest.json")

    try:
        assemble_scene(scene_dir, plan_path, out_blend, out_manifest, out_glb=args.out_glb)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Assembled scene -> {out_blend} & {out_manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
