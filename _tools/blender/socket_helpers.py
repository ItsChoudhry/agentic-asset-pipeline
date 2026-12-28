#!/usr/bin/env python3
"""Canonical socket taxonomy, bone-tail parenting compensation, and metadata extraction."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import bpy
from mathutils import Euler, Matrix, Quaternion, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit  # noqa: E402

_SOCKET_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")
_BONE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")

SOCKET_TYPE_REGISTRY: dict[str, dict[str, str]] = {
    "equip":    {"mate_mode": "aligned",  "proxy": "blade",       "description": "Character hand/body equipment mount"},
    "grip":     {"mate_mode": "aligned",  "proxy": "grip",        "description": "Handheld prop grip origin"},
    "mount":    {"mate_mode": "aligned",  "proxy": "cube",        "description": "Surface or prop attachment mount"},
    "snap":     {"mate_mode": "opposing", "proxy": "snap_plate",  "description": "Modular kit port (+Z outward normal)"},
    "fx":       {"mate_mode": "aligned",  "proxy": "fx_spark",    "description": "VFX/particle emitter anchor"},
    "interact": {"mate_mode": "aligned",  "proxy": "reticle",     "description": "Player interaction/prompt target"},
    "seat":     {"mate_mode": "aligned",  "proxy": "seat_pad",    "description": "Character sit/ride anchor"},
    "camera":   {"mate_mode": "aligned",  "proxy": "cam_frustum", "description": "Camera framing/look anchor"},
    "aim":      {"mate_mode": "aligned",  "proxy": "reticle",     "description": "Muzzle/aim direction (+Z forward)"},
}


def _ensure_object_mode() -> None:
    active = bpy.context.active_object
    if active is not None and active.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")


def _clean_socket_name(raw_name: str) -> str:
    clean = raw_name[len("socket_"):] if raw_name.startswith("socket_") else raw_name
    if not clean or not _SOCKET_NAME_RE.match(clean):
        raise ValueError(f"Socket name '{raw_name}' must be snake_case matching ^[a-z0-9][a-z0-9_]*$")
    if len(clean) > 63:
        raise ValueError(f"Socket name '{clean}' exceeds 63 characters")
    return clean


def _to_rot_mat4(rot: Quaternion | Euler | Matrix | tuple[float, float, float] | None) -> Matrix:
    if rot is None:
        return Matrix.Identity(4)
    if isinstance(rot, Matrix):
        return rot.to_4x4()
    if isinstance(rot, Quaternion):
        return rot.to_matrix().to_4x4()
    if isinstance(rot, Euler):
        return rot.to_matrix().to_4x4()
    if len(rot) == 4:
        return Quaternion((float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3]))).to_matrix().to_4x4()
    if len(rot) == 3:
        return Euler((float(rot[0]), float(rot[1]), float(rot[2])), "XYZ").to_matrix().to_4x4()
    raise ValueError(f"Unsupported rotation value: {rot!r}")


def _as_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, str):
        return [val] if val else []
    return [str(x) for x in list(val)]


def add_socket(
    name: str,
    socket_type: str = "mount",
    parent_obj: bpy.types.Object | None = None,
    parent_bone: str | None = None,
    world_pos_bl: tuple[float, float, float] | Vector = (0.0, 0.0, 0.0),
    world_rot_bl: Quaternion | Euler | Matrix | tuple[float, float, float] | None = None,
    mate_mode: str | None = None,
    handedness: str | None = None,
    accepts: list[str] | None = None,
    provides: list[str] | None = None,
    snap_group: str | None = None,
    snap_roll_step_deg: float | None = None,
    tags: list[str] | None = None,
    display_size: float = 0.08,
) -> bpy.types.Object:
    """Create a socket_<name> Empty with bone-tail parenting compensation and IDProperties."""
    _ensure_object_mode()
    bpy.context.view_layer.update()

    clean = _clean_socket_name(name)
    obj_name = f"socket_{clean}"
    existing = bpy.data.objects.get(obj_name)
    if existing is not None:
        bpy.data.objects.remove(existing, do_unlink=True)

    stype = str(socket_type).strip().lower()
    default_mate = SOCKET_TYPE_REGISTRY.get(stype, {"mate_mode": "aligned"})["mate_mode"]
    resolved_mate = str(mate_mode or default_mate)
    if resolved_mate not in ("aligned", "opposing"):
        raise ValueError(f"Invalid mate_mode '{resolved_mate}' (expected 'aligned' or 'opposing')")

    emp = bpy.data.objects.new(obj_name, None)
    emp.empty_display_type = "ARROWS"
    emp.empty_display_size = float(display_size)
    bpy.context.scene.collection.objects.link(emp)

    m_socket_w = Matrix.Translation(Vector(world_pos_bl)) @ _to_rot_mat4(world_rot_bl)

    if parent_bone is not None:
        if parent_obj is None or parent_obj.type != "ARMATURE":
            raise ValueError(f"parent_bone '{parent_bone}' requires an ARMATURE parent_obj")
        if parent_bone not in parent_obj.data.bones:
            raise ValueError(f"Bone '{parent_bone}' not found in armature '{parent_obj.name}'")
        bone = parent_obj.data.bones[parent_bone]
        emp.parent = parent_obj
        emp.parent_type = "BONE"
        emp.parent_bone = parent_bone
        emp.matrix_parent_inverse = Matrix.Identity(4)
        tail_mw = parent_obj.matrix_world @ bone.matrix_local @ Matrix.Translation((0.0, bone.length, 0.0))
        emp.matrix_basis = tail_mw.inverted() @ m_socket_w
    elif parent_obj is not None:
        emp.parent = parent_obj
        emp.parent_type = "OBJECT"
        emp.matrix_parent_inverse = Matrix.Identity(4)
        emp.matrix_basis = parent_obj.matrix_world.inverted() @ m_socket_w
    else:
        emp.matrix_world = m_socket_w

    emp.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()

    emp["socket_type"] = stype
    emp["mate_mode"] = resolved_mate
    if handedness is not None:
        emp["handedness"] = str(handedness)
    emp["accepts"] = [str(x) for x in (accepts or [])]
    emp["provides"] = [str(x) for x in (provides or [])]
    if snap_group is not None:
        emp["snap_group"] = str(snap_group)
    if snap_roll_step_deg is not None:
        emp["snap_roll_step_deg"] = float(snap_roll_step_deg)
    emp["tags"] = [str(x) for x in (tags or [])]
    return emp


def add_standard_humanoid_sockets(arm_obj: bpy.types.Object) -> list[bpy.types.Object]:
    """Attach canonical humanoid sockets (hand_r, hand_l, head_top, back_weapon, hip_l, hip_r)."""
    if arm_obj.type != "ARMATURE":
        raise ValueError(f"Expected ARMATURE object, got '{arm_obj.type}'")
    _ensure_object_mode()
    bpy.context.view_layer.update()

    bones = arm_obj.data.bones
    mw = arm_obj.matrix_world
    created: list[bpy.types.Object] = []

    if "head" in bones and "root" in bones:
        est_height = max(((mw @ bones["head"].tail_local) - (mw @ bones["root"].head_local)).z, 0.5)
    else:
        est_height = 1.8
    s = est_height / 1.8

    if "hand_r" in bones:
        b = bones["hand_r"]
        pos = mw @ ((b.head_local + b.tail_local) * 0.5)
        created.append(
            add_socket(
                "hand_r",
                socket_type="equip",
                parent_obj=arm_obj,
                parent_bone="hand_r",
                world_pos_bl=pos,
                handedness="right",
                accepts=["weapon", "tool", "shield"],
                tags=["hand", "right"],
            )
        )

    if "hand_l" in bones:
        b = bones["hand_l"]
        pos = mw @ ((b.head_local + b.tail_local) * 0.5)
        created.append(
            add_socket(
                "hand_l",
                socket_type="equip",
                parent_obj=arm_obj,
                parent_bone="hand_l",
                world_pos_bl=pos,
                handedness="left",
                accepts=["shield", "torch", "weapon"],
                tags=["hand", "left"],
            )
        )

    if "head" in bones:
        b = bones["head"]
        pos = mw @ b.tail_local
        created.append(
            add_socket(
                "head_top",
                socket_type="equip",
                parent_obj=arm_obj,
                parent_bone="head",
                world_pos_bl=pos,
                handedness="none",
                accepts=["helmet", "crown", "hat"],
                tags=["head"],
            )
        )

    if "chest" in bones:
        b = bones["chest"]
        pos = mw @ ((b.head_local + b.tail_local) * 0.5) + Vector((0.0, 0.14 * s, 0.0))
        created.append(
            add_socket(
                "back_weapon",
                socket_type="mount",
                parent_obj=arm_obj,
                parent_bone="chest",
                world_pos_bl=pos,
                handedness="none",
                accepts=["weapon", "shield", "quiver", "backpack"],
                tags=["back"],
            )
        )

    if "hips" in bones:
        b = bones["hips"]
        hip_c = mw @ ((b.head_local + b.tail_local) * 0.5)
        created.append(
            add_socket(
                "hip_l",
                socket_type="mount",
                parent_obj=arm_obj,
                parent_bone="hips",
                world_pos_bl=hip_c + Vector((0.15 * s, 0.0, -0.02 * s)),
                handedness="left",
                accepts=["pouch", "scabbard", "dagger"],
                tags=["hip", "left"],
            )
        )
        created.append(
            add_socket(
                "hip_r",
                socket_type="mount",
                parent_obj=arm_obj,
                parent_bone="hips",
                world_pos_bl=hip_c + Vector((-0.15 * s, 0.0, -0.02 * s)),
                handedness="right",
                accepts=["pouch", "scabbard", "dagger"],
                tags=["hip", "right"],
            )
        )

    return created


def compute_socket_world_matrix_yup(
    socket_obj: bpy.types.Object,
    arm_obj: bpy.types.Object | None = None,
) -> Matrix:
    """Compute a socket's +Y-up bind matrix in model space from Blender world transform."""
    bpy.context.view_layer.update()
    if socket_obj.parent is not None and socket_obj.parent_type == "BONE" and socket_obj.parent_bone:
        arm = arm_obj or socket_obj.parent
        bone = arm.data.bones.get(socket_obj.parent_bone)
        if bone is not None:
            tail_mw = arm.matrix_world @ bone.matrix_local @ Matrix.Translation((0.0, bone.length, 0.0))
            mw_bl = tail_mw @ socket_obj.matrix_parent_inverse @ socket_obj.matrix_basis
            return kit.blender_to_yup_mat(mw_bl)
    return kit.blender_to_yup_mat(socket_obj.matrix_world)


def _truncate_unique_bone_name(raw_name: str, max_len: int, existing: set[str]) -> str:
    clean = re.sub(r"[^a-z0-9_]", "_", raw_name.lower()).strip("_") or "socket_bone"
    if not clean[0].isalnum():
        clean = "s_" + clean
    base = clean[:max_len]
    if base not in existing and _BONE_NAME_RE.match(base):
        return base
    idx = 1
    while True:
        suffix = f"_{idx}"
        cand = base[: max(1, max_len - len(suffix))] + suffix
        if cand not in existing and _BONE_NAME_RE.match(cand):
            return cand
        idx += 1


def bake_socket_bones_into_armature(
    arm_obj: bpy.types.Object,
    socket_objs: list[bpy.types.Object],
    max_bone_name_len: int = 31,
) -> list[str]:
    """Bake socket_* Empties as use_deform=True bones into arm_obj (opt-in mode)."""
    if arm_obj.type != "ARMATURE":
        raise ValueError(f"Expected ARMATURE object, got '{arm_obj.type}'")
    if not socket_objs:
        return []

    _ensure_object_mode()
    bpy.context.view_layer.update()

    arm_mw = arm_obj.matrix_world.copy()
    arm_mw_inv = arm_mw.inverted()
    arm_mw_inv_3 = arm_mw_inv.to_3x3()

    snapshots: list[tuple[str, str | None, Matrix]] = []
    for sock in socket_objs:
        pbone = (
            sock.parent_bone
            if (sock.parent == arm_obj and sock.parent_type == "BONE" and sock.parent_bone)
            else None
        )
        snapshots.append((sock.name, pbone, sock.matrix_world.copy()))

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    arm_data = arm_obj.data
    col = arm_data.collections.get("Deform") or (
        arm_data.collections[0] if len(arm_data.collections) > 0 else arm_data.collections.new("Deform")
    )
    existing = {eb.name for eb in arm_data.edit_bones}
    default_root = arm_data.edit_bones[0].name if len(arm_data.edit_bones) > 0 else None

    created: list[str] = []
    for raw_name, pbone, mw_sock in snapshots:
        bname = _truncate_unique_bone_name(raw_name, max_bone_name_len, existing)
        existing.add(bname)
        eb = arm_data.edit_bones.new(bname)
        head_local = arm_mw_inv @ mw_sock.translation
        y_dir = (arm_mw_inv_3 @ (mw_sock.to_3x3() @ Vector((0.0, 1.0, 0.0)))).normalized()
        z_dir = (arm_mw_inv_3 @ (mw_sock.to_3x3() @ Vector((0.0, 0.0, 1.0)))).normalized()
        eb.head = head_local
        eb.tail = head_local + y_dir * 0.05
        eb.align_roll(z_dir)
        eb.use_connect = False
        eb.use_deform = True
        parent_key = pbone if (pbone and pbone in arm_data.edit_bones) else default_root
        if parent_key and parent_key in arm_data.edit_bones:
            eb.parent = arm_data.edit_bones[parent_key]
        col.assign(eb)
        created.append(bname)

    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()
    return created


def _matrix_to_socket_transform(mat_yup: Matrix) -> dict[str, list[float]]:
    pos, rot_q, scl = mat_yup.decompose()
    rot_q.normalize()
    return {
        "position": [round(float(pos.x), 6), round(float(pos.y), 6), round(float(pos.z), 6)],
        "rotation_quat": [
            round(float(rot_q.x), 6),
            round(float(rot_q.y), 6),
            round(float(rot_q.z), 6),
            round(float(rot_q.w), 6),
        ],
        "scale": [round(float(scl.x), 6), round(float(scl.y), 6), round(float(scl.z), 6)],
    }


def extract_rig_and_socket_metadata(
    scene: bpy.types.Scene | None = None,
    gltf_json: dict[str, Any] | None = None,
    archetype: str | None = None,
    rest_pose: str | None = None,
    secondary_chains: list[str] | None = None,
    foliage_mode: str | None = None,
    bake_socket_bones: bool = False,
    socket_storage: str = "manifest_and_gltf_empty",
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Extract schema-valid extensions.rig and extensions.sockets from Blender scene + glTF JSON."""
    sc = scene or bpy.context.scene
    bpy.context.view_layer.update()

    arms = kit.get_armature_objects(sc)
    meshes = kit.get_mesh_objects(sc)

    arch_norm = archetype.strip().lower() if archetype else None
    fol_norm = foliage_mode.strip().lower() if foliage_mode else None

    rig_meta: dict[str, Any] | None
    if arch_norm == "foliage_vertex_wind" or (not arms and fol_norm == "foliage_vertex_wind"):
        rig_meta = {
            "archetype": "foliage_vertex_wind",
            "rest_pose": str(rest_pose or "rest"),
            "bone_count": 0,
            "max_influences_per_vertex": 0,
            "root_bone": None,
            "secondary_chains": [str(x) for x in (secondary_chains or [])],
            "foliage_mode": "foliage_vertex_wind",
            "bake_socket_bones": bool(bake_socket_bones),
            "bones": [],
        }
    elif not arms:
        rig_meta = None
    else:
        arm_obj = arms[0]
        arm_mw = arm_obj.matrix_world
        bones_by_name = arm_obj.data.bones

        ordered_names: list[str] = []
        if gltf_json and gltf_json.get("skins"):
            nodes = gltf_json.get("nodes") or []
            joint_indices = gltf_json["skins"][0].get("joints") or []
            for ni in joint_indices:
                if 0 <= int(ni) < len(nodes):
                    jname = nodes[int(ni)].get("name")
                    if jname:
                        ordered_names.append(str(jname))
        if not ordered_names:
            deform_bones = [b.name for b in bones_by_name if b.use_deform]
            ordered_names = deform_bones or [b.name for b in bones_by_name]

        joint_set = set(ordered_names)
        bones_list: list[dict[str, Any]] = []
        for idx, bname in enumerate(ordered_names):
            b = bones_by_name.get(bname)
            if b is None:
                continue
            h_yup = kit.blender_to_yup_pos(arm_mw @ b.head_local)
            t_yup = kit.blender_to_yup_pos(arm_mw @ b.tail_local)
            p_name = b.parent.name if (b.parent is not None and b.parent.name in joint_set) else None
            bones_list.append(
                {
                    "name": bname,
                    "index": idx,
                    "parent": p_name,
                    "head_yup": [round(float(h_yup.x), 6), round(float(h_yup.y), 6), round(float(h_yup.z), 6)],
                    "tail_yup": [round(float(t_yup.x), 6), round(float(t_yup.y), 6), round(float(t_yup.z), 6)],
                }
            )

        roots = [entry["name"] for entry in bones_list if entry["parent"] is None]
        root_bone = roots[0] if roots else (bones_list[0]["name"] if bones_list else None)

        max_inf = 0
        for mobj in meshes:
            if mobj.data is None:
                continue
            valid_vg = {vg.index for vg in mobj.vertex_groups if vg.name in joint_set}
            for v in mobj.data.vertices:
                cnt = sum(1 for g in v.groups if g.group in valid_vg and g.weight > 1e-6)
                if cnt > max_inf:
                    max_inf = cnt
        if bones_list and max_inf == 0:
            max_inf = 1
        max_inf = min(4, max_inf)

        arch_resolved = None if arch_norm in (None, "", "none") else arch_norm
        resolved_arch = arch_resolved or ("foliage_bones" if fol_norm == "foliage_bones" else "custom_rig")
        rig_meta = {
            "archetype": resolved_arch,
            "rest_pose": str(rest_pose or "rest"),
            "bone_count": len(bones_list),
            "max_influences_per_vertex": max_inf,
            "root_bone": root_bone,
            "secondary_chains": [str(x) for x in (secondary_chains or [])],
            "foliage_mode": fol_norm,
            "bake_socket_bones": bool(bake_socket_bones),
            "bones": bones_list,
        }

    sockets_meta: list[dict[str, Any]] = []
    for emp in sorted(kit.get_socket_objects(sc), key=lambda o: o.name):
        clean_name = emp.name[len("socket_"):] if emp.name.startswith("socket_") else emp.name
        stype = str(emp.get("socket_type") or "mount")
        default_mate = SOCKET_TYPE_REGISTRY.get(stype, {"mate_mode": "aligned"})["mate_mode"]
        mate_mode = str(emp.get("mate_mode") or default_mate)
        handedness_raw = emp.get("handedness", None)
        handedness = None if handedness_raw in (None, "") else str(handedness_raw)

        parent_bone: str | None = None
        parent_arm: bpy.types.Object | None = None
        if emp.parent is not None and emp.parent.type == "ARMATURE" and emp.parent_type == "BONE" and emp.parent_bone:
            parent_bone = str(emp.parent_bone)
            parent_arm = emp.parent

        m_yup = compute_socket_world_matrix_yup(emp, arm_obj=parent_arm)
        model_bind = _matrix_to_socket_transform(m_yup)

        bone_local: dict[str, list[float]] | None = None
        if parent_bone is not None and parent_arm is not None:
            bone = parent_arm.data.bones.get(parent_bone)
            if bone is not None:
                m_joint_yup = kit.blender_to_yup_mat(parent_arm.matrix_world @ bone.matrix_local)
                bone_local = _matrix_to_socket_transform(m_joint_yup.inverted() @ m_yup)

        snap_group_raw = emp.get("snap_group", None)
        snap_group = None if snap_group_raw in (None, "") else str(snap_group_raw)
        snap_roll_raw = emp.get("snap_roll_step_deg", None)
        snap_roll = None if snap_roll_raw is None else float(snap_roll_raw)

        sockets_meta.append(
            {
                "name": clean_name,
                "gltf_node": None if socket_storage == "manifest_only" else emp.name,
                "type": stype,
                "mate_mode": mate_mode,
                "handedness": handedness,
                "parent_bone": parent_bone,
                "model_bind": model_bind,
                "bone_local": bone_local,
                "accepts": _as_str_list(emp.get("accepts", [])),
                "provides": _as_str_list(emp.get("provides", [])),
                "snap_group": snap_group,
                "snap_roll_step_deg": snap_roll,
                "tags": _as_str_list(emp.get("tags", [])),
            }
        )

    return rig_meta, sockets_meta
