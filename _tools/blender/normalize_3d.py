#!/usr/bin/env python3
"""Normalize raw 3D glTF (.glb) geometry, rigs, sockets, transforms, pivot, normals, UVs, and textures."""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

GLB_MAGIC = 0x46546C67
CHUNK_JSON = 0x4E4F534A

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit  # noqa: E402
import skin_helpers  # noqa: E402
import socket_helpers  # noqa: E402


def _write_check(out_check: Path | None, line: str) -> None:
    if out_check is not None:
        out_check.parent.mkdir(parents=True, exist_ok=True)
        out_check.write_text(line + "\n", encoding="utf-8")


def _ensure_object_mode() -> None:
    active = bpy.context.active_object
    if active is not None and active.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")


def _nearest_pot_clamped(val: int, max_tex: int) -> int:
    if val <= 1:
        return 1
    # Clamp max_tex down to a power of two if needed
    max_pot = 1
    while max_pot * 2 <= max(1, max_tex):
        max_pot *= 2
    if val >= max_pot:
        return max_pot
    low = 1 << (val.bit_length() - 1)
    high = low * 2
    if high > max_pot:
        return low
    return low if (val - low) <= (high - val) else high


def _material_uses_image(mat: bpy.types.Material | None) -> bool:
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return False
    for node in mat.node_tree.nodes:
        if node.type == "TEX_IMAGE" and getattr(node, "image", None) is not None:
            return True
    return False


def _parse_target_size(raw: str) -> tuple[float, float, float]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 3:
        raise ValueError(f"--target-size must have 3 comma-separated floats, got '{raw}'")
    return (float(parts[0]), float(parts[1]), float(parts[2]))


def _reset_object_trs(obj: bpy.types.Object) -> None:
    obj.parent = None
    obj.parent_type = "OBJECT"
    obj.matrix_parent_inverse = Matrix.Identity(4)
    obj.location = (0.0, 0.0, 0.0)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    obj.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
    obj.scale = (1.0, 1.0, 1.0)


def _recalc_face_normals_welded(bm: bmesh.types.BMesh) -> None:
    """Recalculate outward normals on a welded topology copy so glTF split-vertex seams don't flip faces."""
    if len(bm.faces) == 0:
        return
    bm.faces.ensure_lookup_table()
    bm_weld = bm.copy()
    orig_layer = bm_weld.faces.layers.int.new("_orig_idx")
    for idx, f in enumerate(bm_weld.faces):
        f[orig_layer] = idx
    bmesh.ops.remove_doubles(bm_weld, verts=bm_weld.verts, dist=1e-6)
    bm_weld.normal_update()
    pre_normals = {f[orig_layer]: f.normal.copy() for f in bm_weld.faces}
    bmesh.ops.recalc_face_normals(bm_weld, faces=bm_weld.faces)
    to_flip = [
        f[orig_layer]
        for f in bm_weld.faces
        if f.normal.dot(pre_normals[f[orig_layer]]) < 0.0
    ]
    bm_weld.free()
    for idx in to_flip:
        bm.faces[idx].normal_flip()


def _gltf_node_local_matrix(node: dict[str, Any]) -> Matrix:
    if "matrix" in node:
        m = [float(x) for x in node["matrix"]]
        return Matrix(
            (
                (m[0], m[4], m[8], m[12]),
                (m[1], m[5], m[9], m[13]),
                (m[2], m[6], m[10], m[14]),
                (m[3], m[7], m[11], m[15]),
            )
        )
    t = node.get("translation", [0.0, 0.0, 0.0])
    r = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    s = node.get("scale", [1.0, 1.0, 1.0])
    q = Quaternion((float(r[3]), float(r[0]), float(r[1]), float(r[2])))
    q.normalize()
    return (
        Matrix.Translation((float(t[0]), float(t[1]), float(t[2])))
        @ q.to_matrix().to_4x4()
        @ Matrix.Diagonal((float(s[0]), float(s[1]), float(s[2]), 1.0))
    )


def _recover_gltf_socket_world_bl(glb_path: Path) -> dict[str, Matrix]:
    """Recover true world-space Blender matrices for socket_* nodes directly from GLB JSON.

    Workaround for Blender 5.3's import_scene.gltf shifting BONE-parented Empty transforms
    when the Armature root carries non-unit scale.
    """
    try:
        data = glb_path.read_bytes()
    except OSError:
        return {}
    if len(data) < 20:
        return {}
    magic, version, declared_len = struct.unpack("<III", data[:12])
    if magic != GLB_MAGIC or version != 2 or declared_len != len(data):
        return {}
    chunk0_len, chunk0_type = struct.unpack("<II", data[12:20])
    if chunk0_type != CHUNK_JSON or 20 + chunk0_len > len(data):
        return {}
    try:
        gltf_json = json.loads(data[20 : 20 + chunk0_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {}
    if not isinstance(gltf_json, dict):
        return {}

    nodes = gltf_json.get("nodes") or []
    joint_nodes: set[int] = set()
    for skin in gltf_json.get("skins") or []:
        for j in skin.get("joints") or []:
            joint_nodes.add(int(j))
        if skin.get("skeleton") is not None:
            joint_nodes.add(int(skin["skeleton"]))

    recovered: dict[str, Matrix] = {}
    visited: set[int] = set()

    def _walk(node_idx: int, parent_yup: Matrix) -> None:
        if node_idx in visited or node_idx < 0 or node_idx >= len(nodes):
            return
        visited.add(node_idx)
        node = nodes[node_idx]
        world_yup = parent_yup @ _gltf_node_local_matrix(node)
        name = str(node.get("name", ""))
        if (
            name.startswith("socket_")
            and node_idx not in joint_nodes
            and "mesh" not in node
            and "skin" not in node
        ):
            recovered[name] = kit.yup_to_blender_mat(world_yup)
        for child_idx in node.get("children") or []:
            _walk(int(child_idx), world_yup)

    scenes = gltf_json.get("scenes") or []
    default_scene_idx = gltf_json.get("scene")
    if isinstance(default_scene_idx, int) and 0 <= default_scene_idx < len(scenes):
        for root_idx in scenes[default_scene_idx].get("nodes") or []:
            _walk(int(root_idx), Matrix.Identity(4))
    for scene in scenes:
        for root_idx in scene.get("nodes") or []:
            _walk(int(root_idx), Matrix.Identity(4))
    for idx in range(len(nodes)):
        if idx not in visited:
            _walk(idx, Matrix.Identity(4))

    return recovered


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Normalize raw.glb to Raylib coordinate, rig, socket, pivot, scale, UV, and texture standards."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input raw.glb path")
    parser.add_argument("--output", type=Path, required=True, help="Output normalized.glb path")
    parser.add_argument(
        "--profile",
        default=None,
        help="Profile name under _shared/profiles/ (default: from asset CONTEXT.md or default-lowpoly)",
    )
    parser.add_argument(
        "--asset-dir",
        type=Path,
        default=None,
        help="Optional asset directory containing CONTEXT.md",
    )
    parser.add_argument(
        "--pivot",
        choices=["bottom-center", "center", "custom"],
        default="bottom-center",
        help="Pivot placement mode (default: bottom-center)",
    )
    parser.add_argument(
        "--target-height",
        type=float,
        default=None,
        help="Uniformly scale asset so Y-up height equals this value in meters",
    )
    parser.add_argument(
        "--target-size",
        type=str,
        default=None,
        help="Comma-separated x,y,z target dimensions in meters (scales max extent)",
    )
    parser.add_argument(
        "--max-tex",
        type=int,
        default=512,
        help="Maximum texture width/height in pixels (POT-clamped, default: 512)",
    )
    parser.add_argument(
        "--out-check",
        type=Path,
        default=None,
        help="Optional check.md output path",
    )
    parser.add_argument(
        "--feedback",
        type=Path,
        default=None,
        help="Optional 03_normalize/kitchen_ticket.json or feedback_loop.json (auto-detected if present)",
    )
    args = parser.parse_args(kit.parse_blender_argv(argv))

    # Helper to send an upstream ticket straight back to 02_generate if 03_normalize discovers a source defect
    def _send_upstream_ticket(rule_id: str, reason: str) -> None:
        if args.asset_dir is None:
            return
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
            import eval_feedback  # noqa: E402

            fm = kit.parse_yaml_frontmatter(args.asset_dir / "CONTEXT.md")
            aid = str(fm.get("id") or args.asset_dir.name)
            cat = str(fm.get("category") or "object")
            prof = str(args.profile or fm.get("profile") or "mid-poly")
            synth_metrics = {
                "passed": False,
                "checks": [{"rule_id": rule_id, "passed": False, "message": reason}],
            }
            eval_feedback.emit_from_asset_dir(
                args.asset_dir,
                asset_id=aid,
                category=cat,
                profile=prof,
                attempt=1,
                passed=False,
                kind="3d",
                discovered_at_stage="03_normalize",
                metrics=synth_metrics,
                root=kit.find_repo_root(),
                dispatch_ticket=True,
            )
        except Exception:
            pass

    # Auto-detect 03_normalize/kitchen_ticket.json so 03_normalize natively consumes feedback on redo!
    feedback_overrides: dict[str, Any] = {}
    feedback_actions: set[str] = set()
    ticket_path = args.feedback
    if ticket_path is None and args.asset_dir is not None:
        cand_ticket = args.asset_dir / "03_normalize" / "kitchen_ticket.json"
        if cand_ticket.is_file():
            ticket_path = cand_ticket
    if ticket_path is not None and ticket_path.is_file():
        try:
            t_data = json.loads(ticket_path.read_text(encoding="utf-8"))
            feedback_overrides = dict(t_data.get("overrides") or t_data.get("generation_overrides") or {})
            feedback_actions = set(t_data.get("repair_actions") or [])
            for k, v in feedback_overrides.items():
                if isinstance(v, bool) and v:
                    feedback_actions.add(k)
        except Exception:
            pass

    if not args.input.is_file():
        msg = f"fail: missing input file {args.input}"
        _write_check(args.out_check, msg)
        print(msg)
        return 1

    context_fm: dict[str, Any] = {}
    if args.asset_dir is not None:
        context_fm = kit.parse_yaml_frontmatter(args.asset_dir / "CONTEXT.md")

    profile_name = str(args.profile or context_fm.get("profile") or "default-lowpoly")
    repo_root = kit.find_repo_root()
    try:
        profile = kit.load_profile(profile_name, repo_root=repo_root)
    except FileNotFoundError as exc:
        msg = f"fail: {exc}"
        _write_check(args.out_check, msg)
        print(msg)
        return 1

    rigging_cfg = profile.get("rigging_3d", {})
    sockets_cfg = profile.get("sockets_3d", {})
    max_influences = int(rigging_cfg.get("max_influences_per_vertex", 4))
    max_bone_name_len = int(rigging_cfg.get("max_bone_name_len", 31))
    bake_socket_bones = bool(sockets_cfg.get("bake_socket_bones", False))
    if isinstance(context_fm.get("bake_socket_bones"), bool):
        bake_socket_bones = bool(context_fm["bake_socket_bones"])

    kit.clear_scene()
    try:
        kit.import_glb(args.input)
    except Exception as exc:
        msg = f"fail: glTF import error ({exc})"
        _write_check(args.out_check, msg)
        print(msg)
        return 1

    _ensure_object_mode()
    meshes = kit.get_mesh_objects()
    if not meshes:
        msg = "fail: no mesh objects found in input GLB"
        _send_upstream_ticket("MESH_NON_EMPTY", msg)
        _write_check(args.out_check, msg)
        print(msg)
        return 1

    armatures = kit.get_armature_objects()
    if len(armatures) > 1:
        names = ", ".join(a.name for a in armatures)
        msg = f"fail: multiple armatures found ({len(armatures)}: {names}); Raylib supports at most 1 skin"
        _send_upstream_ticket("RIG_SINGLE_SKIN", msg)
        _write_check(args.out_check, msg)
        print(msg)
        return 1

    arm_obj = armatures[0] if armatures else None
    sockets = kit.get_socket_objects()

    # Make mesh data single-user and apply any constructive non-Armature modifiers
    for obj in meshes:
        if obj.data is not None and obj.data.users > 1:
            obj.data = obj.data.copy()
        skin_helpers.apply_non_armature_modifiers(obj)

    total_faces = sum(len(o.data.polygons) for o in meshes if o.data is not None)
    if total_faces == 0:
        msg = "fail: input meshes contain 0 faces"
        _write_check(args.out_check, msg)
        print(msg)
        return 1

    # 1. Reset Armature to REST pose and clear all pose.bones transforms
    if arm_obj is not None:
        arm_obj.data.pose_position = "REST"
        for pb in arm_obj.pose.bones:
            pb.location = (0.0, 0.0, 0.0)
            pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
            pb.rotation_euler = (0.0, 0.0, 0.0)
            pb.scale = (1.0, 1.0, 1.0)
        bpy.context.view_layer.update()

    # 2. Snapshot Socket Empties and Armature EditBones in world space
    gltf_socket_world_bl = _recover_gltf_socket_world_bl(args.input)
    socket_snaps: list[dict[str, Any]] = []
    for emp in sockets:
        pbone = (
            emp.parent_bone
            if (
                arm_obj is not None
                and emp.parent == arm_obj
                and emp.parent_type == "BONE"
                and emp.parent_bone
                and emp.parent_bone in arm_obj.data.bones
            )
            else None
        )
        m_sock_w = gltf_socket_world_bl.get(emp.name)
        if m_sock_w is not None:
            m_sock_w = m_sock_w.copy()
        else:
            m_sock_w = emp.matrix_world.copy()
        socket_snaps.append(
            {
                "obj": emp,
                "matrix_world": m_sock_w,
                "parent_bone": pbone,
            }
        )

    bone_snaps: list[dict[str, Any]] = []
    if arm_obj is not None:
        arm_mw = arm_obj.matrix_world.copy()
        arm_mw_3 = arm_mw.to_3x3()
        bpy.ops.object.select_all(action="DESELECT")
        arm_obj.select_set(True)
        bpy.context.view_layer.objects.active = arm_obj
        bpy.ops.object.mode_set(mode="EDIT")
        for eb in arm_obj.data.edit_bones:
            z_dir = arm_mw_3 @ eb.z_axis
            z_axis_w = z_dir.normalized() if z_dir.length > 1e-8 else Vector((0.0, 0.0, 1.0))
            bone_snaps.append(
                {
                    "name": eb.name,
                    "head_w": arm_mw @ eb.head,
                    "tail_w": arm_mw @ eb.tail,
                    "z_axis_w": z_axis_w,
                    "head_radius": float(eb.head_radius),
                    "tail_radius": float(eb.tail_radius),
                    "envelope_distance": float(eb.envelope_distance),
                    "parent_name": eb.parent.name if eb.parent is not None else None,
                    "use_deform": bool(eb.use_deform),
                    "use_connect": bool(eb.use_connect),
                }
            )
        bpy.ops.object.mode_set(mode="OBJECT")

    # 3. Bake mesh vertices into world space, clear mesh/armature/socket parents & reset TRS
    for obj in meshes:
        if obj.data is not None:
            mw = obj.matrix_world.copy()
            for v in obj.data.vertices:
                v.co = mw @ v.co
            obj.data.update()
        _reset_object_trs(obj)

    if arm_obj is not None:
        _reset_object_trs(arm_obj)

    for snap in socket_snaps:
        _reset_object_trs(snap["obj"])

    bpy.context.view_layer.update()

    # Remove cameras, lights, non-socket empties, and any glTF_not_exported objects
    keep_ptrs = {o.as_pointer() for o in meshes}
    if arm_obj is not None:
        keep_ptrs.add(arm_obj.as_pointer())
    for emp in sockets:
        keep_ptrs.add(emp.as_pointer())

    for obj in list(bpy.context.scene.objects):
        if obj.as_pointer() not in keep_ptrs or kit._is_gltf_not_exported(obj):
            bpy.data.objects.remove(obj, do_unlink=True)

    # Re-write EditBones in world space (now matching armature local space)
    if arm_obj is not None and bone_snaps:
        bpy.ops.object.select_all(action="DESELECT")
        arm_obj.select_set(True)
        bpy.context.view_layer.objects.active = arm_obj
        bpy.ops.object.mode_set(mode="EDIT")
        for eb in arm_obj.data.edit_bones:
            eb.use_connect = False
        for snap in bone_snaps:
            eb = arm_obj.data.edit_bones[snap["name"]]
            eb.head = snap["head_w"]
            eb.tail = snap["tail_w"]
            eb.head_radius = snap["head_radius"]
            eb.tail_radius = snap["tail_radius"]
            eb.envelope_distance = snap["envelope_distance"]
            eb.use_deform = snap["use_deform"]
            eb.align_roll(snap["z_axis_w"])
        for snap in bone_snaps:
            eb = arm_obj.data.edit_bones[snap["name"]]
            eb.use_connect = snap["use_connect"]
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.view_layer.update()

    # 4. Compute optional orientation correction (from 03_normalize/kitchen_ticket.json), scale_factor & pivot shift_bl
    rot_mat = Matrix.Identity(4)
    if "reorient_plus_z" in feedback_actions or feedback_overrides.get("yaw_deg") is not None:
        _, _, sz_pre = kit.get_world_bounds_yup(meshes)
        cat_name = str(context_fm.get("category") or "object").lower()
        rot_eul = Euler((0.0, 0.0, 0.0), "XYZ")
        if cat_name == "character" and sz_pre[2] > sz_pre[1] * 1.15 and sz_pre[2] > sz_pre[0]:
            rot_eul.x = -math.pi * 0.5
        if feedback_overrides.get("yaw_deg") is not None:
            rot_eul.z = math.radians(float(feedback_overrides["yaw_deg"]))
        rot_mat = rot_eul.to_matrix().to_4x4()
        if rot_mat != Matrix.Identity(4):
            for obj in meshes:
                if obj.data is not None:
                    for v in obj.data.vertices:
                        v.co = rot_mat @ v.co
                    obj.data.update()
            for snap in bone_snaps:
                snap["head_w"] = rot_mat @ snap["head_w"]
                snap["tail_w"] = rot_mat @ snap["tail_w"]
                snap["z_axis_w"] = (rot_mat.to_3x3() @ snap["z_axis_w"]).normalized()
            for snap in socket_snaps:
                snap["matrix_world"] = rot_mat @ snap["matrix_world"]

    scale_factor = 1.0
    _, _, sz_yup = kit.get_world_bounds_yup(meshes)
    if args.target_height is not None and args.target_height > 0.0:
        if sz_yup[1] > 1e-8:
            scale_factor = args.target_height / sz_yup[1]
    elif args.target_size is not None:
        tx, ty, tz = _parse_target_size(args.target_size)
        target_max = max(tx, ty, tz)
        curr_max = max(sz_yup)
        if target_max > 0.0 and curr_max > 1e-8:
            scale_factor = target_max / curr_max

    mn_bl, mx_bl, _ = kit.get_world_bounds_blender(meshes)
    mn_scaled = mn_bl * scale_factor
    mx_scaled = mx_bl * scale_factor
    shift_bl = Vector((0.0, 0.0, 0.0))
    if args.pivot == "bottom-center":
        shift_bl = Vector(
            (
                (mn_scaled.x + mx_scaled.x) * 0.5,
                (mn_scaled.y + mx_scaled.y) * 0.5,
                mn_scaled.z,
            )
        )
    elif args.pivot == "center":
        shift_bl = (mn_scaled + mx_scaled) * 0.5

    norm_mat = Matrix.Translation(-shift_bl) @ Matrix.Scale(scale_factor, 4)

    # 5. Apply norm_mat identically to meshes, EditBones, re-attached meshes, and Socket Empties
    for obj in meshes:
        if obj.data is not None:
            for v in obj.data.vertices:
                v.co = norm_mat @ v.co
            obj.data.update()

    if arm_obj is not None and bone_snaps:
        bpy.ops.object.select_all(action="DESELECT")
        arm_obj.select_set(True)
        bpy.context.view_layer.objects.active = arm_obj
        bpy.ops.object.mode_set(mode="EDIT")
        for eb in arm_obj.data.edit_bones:
            eb.use_connect = False
        for snap in bone_snaps:
            eb = arm_obj.data.edit_bones[snap["name"]]
            eb.head = norm_mat @ snap["head_w"]
            eb.tail = norm_mat @ snap["tail_w"]
            eb.head_radius = snap["head_radius"] * scale_factor
            eb.tail_radius = snap["tail_radius"] * scale_factor
            eb.envelope_distance = snap["envelope_distance"] * scale_factor
            eb.align_roll(snap["z_axis_w"])
        for snap in bone_snaps:
            eb = arm_obj.data.edit_bones[snap["name"]]
            eb.use_connect = snap["use_connect"]
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.view_layer.update()

        # Re-attach every mesh to arm_obj with identity parent inverse and active ARMATURE modifier
        for obj in meshes:
            obj.parent = arm_obj
            obj.parent_type = "OBJECT"
            obj.matrix_parent_inverse = Matrix.Identity(4)
            arm_mod = next((m for m in obj.modifiers if m.type == "ARMATURE"), None)
            if arm_mod is None:
                arm_mod = obj.modifiers.new(name="Armature", type="ARMATURE")
            arm_mod.object = arm_obj
            arm_mod.use_vertex_groups = True

    for snap in socket_snaps:
        emp = snap["obj"]
        m_sock_w: Matrix = snap["matrix_world"]
        pos_new = norm_mat @ m_sock_w.translation
        _, rot_q, _ = m_sock_w.decompose()
        rot_q.normalize()
        m_sock_new = Matrix.Translation(pos_new) @ rot_q.to_matrix().to_4x4()

        pbone = snap["parent_bone"]
        if pbone is not None and arm_obj is not None and pbone in arm_obj.data.bones:
            bone = arm_obj.data.bones[pbone]
            emp.parent = arm_obj
            emp.parent_type = "BONE"
            emp.parent_bone = pbone
            emp.matrix_parent_inverse = Matrix.Identity(4)
            tail_mw = arm_obj.matrix_world @ bone.matrix_local @ Matrix.Translation((0.0, bone.length, 0.0))
            emp.matrix_basis = tail_mw.inverted() @ m_sock_new
            emp.scale = (1.0, 1.0, 1.0)
        else:
            emp.parent = None
            emp.parent_type = "OBJECT"
            emp.matrix_parent_inverse = Matrix.Identity(4)
            emp.matrix_world = m_sock_new
            emp.scale = (1.0, 1.0, 1.0)

    bpy.context.view_layer.update()

    # 6. Optional opt-in: bake socket bones into armature
    if bake_socket_bones and arm_obj is not None and sockets:
        socket_helpers.bake_socket_bones_into_armature(
            arm_obj, sockets, max_bone_name_len=max_bone_name_len
        )

    # 7. Geometry hygiene (preserves deform layers and color_attributes), UVs, textures, weight sanitization
    for obj in meshes:
        if obj.data is None:
            continue
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        loose = [v for v in bm.verts if not v.link_faces]
        for v in loose:
            bm.verts.remove(v)
        if len(bm.faces) > 0:
            _recalc_face_normals_welded(bm)
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()

        is_textured = any(_material_uses_image(m) for m in obj.data.materials)
        if is_textured and len(obj.data.uv_layers) == 0:
            kit.ensure_uv_box_project(obj)

    # Resize packed/loaded images to POT <= max_tex using bpy.types.Image.scale + .pack()
    resized_imgs: list[str] = []
    for img in bpy.data.images:
        if img.name in ("Render Result", "Viewer Node"):
            continue
        if img.source == "GENERATED":
            continue
        w, h = int(img.size[0]), int(img.size[1])
        if w <= 0 or h <= 0:
            continue
        tw = _nearest_pot_clamped(w, args.max_tex)
        th = _nearest_pot_clamped(h, args.max_tex)
        if (tw, th) != (w, h):
            # Ensure pixel buffer is decoded before scale()
            if not img.has_data:
                _ = len(img.pixels)
            img.scale(tw, th)
            img.pack()
            resized_imgs.append(f"{img.name}: {w}x{h}->{tw}x{th}")

    if arm_obj is not None:
        for obj in meshes:
            skin_helpers.sanitize_weights(obj, arm_obj, max_influences=max_influences)

    # 8. Export normalized GLB preserving armature & socket_* Empties
    export_objs: list[bpy.types.Object] = list(meshes)
    if arm_obj is not None:
        export_objs.append(arm_obj)
    export_objs.extend(sockets)

    kit.export_glb(args.output, export_objs, rigged=(arm_obj is not None))

    if ticket_path is not None and ticket_path.is_file():
        applied_log = {
            "schema_version": "1.2.0",
            "stage": "03_normalize",
            "consumed_ticket": str(ticket_path),
            "applied_actions": sorted(feedback_actions),
            "applied_overrides": feedback_overrides,
            "output_glb": str(args.output),
        }
        (args.output.parent / "applied_feedback.json").write_text(
            json.dumps(applied_log, indent=2) + "\n", encoding="utf-8"
        )

    mn_y, mx_y, sz_y = kit.get_world_bounds_yup(meshes)
    bone_count = len(arm_obj.data.bones) if arm_obj is not None else 0
    summary = (
        f"pass\n\nNormalized `{args.input.name}` -> `{args.output.name}` "
        f"(pivot={args.pivot}, size_yup={sz_y}, rigged={arm_obj is not None}, "
        f"bones={bone_count}, sockets={len(sockets)}, resized_images={len(resized_imgs)})."
    )
    _write_check(args.out_check, summary)
    print(summary.splitlines()[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
