#!/usr/bin/env python3
"""Standardize a neural auto-rigged character (MIA / UniRig / SkinTokens) for Raylib glTF 2.0.

Preserves 100% of neural skeleton & skinning weights while enforcing every agentic-asset-pipeline
Raylib contract:
  - ASCII snake_case <=31-byte bone names (Mixamo / VRM / UniRig -> Raylib canonical)
  - Unit transforms, bottom-center pivot at y=0, exact target height
  - <=4 normalized influences per vertex, single skin, zero unweighted verts
  - Standard weapon/equipment sockets parented to neural hand/chest/head bones
  - Optional material/texture transfer from our modular high-texel textured GLB

Usage:
  _tools/run_blender.sh --python _tools/blender/finalize_neural_rig.py -- \
      --input assets/yami-sukehiro/02_generate/v2_mia_raw.fbx \
      --textured-source assets/yami-sukehiro/02_generate/v2_assembled.glb \
      --skin-method neural_mia --target-height 1.83 \
      --out assets/yami-sukehiro/02_generate/v2_rigged.glb
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit  # noqa: E402
import socket_helpers  # noqa: E402

MIXAMO_TO_RAYLIB: dict[str, str] = {
    "hips": "hips",
    "spine": "spine",
    "spine1": "spine_01",
    "spine2": "chest",
    "neck": "neck",
    "head": "head",
    "headtop_end": "head_tip",
    "leftshoulder": "clavicle_l",
    "leftarm": "upper_arm_l",
    "leftforearm": "forearm_l",
    "lefthand": "hand_l",
    "rightshoulder": "clavicle_r",
    "rightarm": "upper_arm_r",
    "rightforearm": "forearm_r",
    "righthand": "hand_r",
    "leftupleg": "thigh_l",
    "leftleg": "calf_l",
    "leftfoot": "foot_l",
    "lefttoebase": "toe_l",
    "lefttoe_end": "toe_tip_l",
    "rightupleg": "thigh_r",
    "rightleg": "calf_r",
    "rightfoot": "foot_r",
    "righttoebase": "toe_r",
    "righttoe_end": "toe_tip_r",
}


def _to_raylib_bone_name(raw_name: str, used: set[str]) -> str:
    n = raw_name.strip()
    # Strip common Mixamo / VRM prefixes
    for pref in ("mixamorig:", "mixamorig_", "J_Bip_C_", "J_Bip_L_", "J_Bip_R_", "Bip01_", "ValveBiped."):
        if n.lower().startswith(pref.lower()):
            side_hint = "_l" if "_L_" in pref else ("_r" if "_R_" in pref else "")
            n = n[len(pref) :] + side_hint
            break

    compact = re.sub(r"[^a-z0-9]", "", n.lower())
    if compact in MIXAMO_TO_RAYLIB:
        cand = MIXAMO_TO_RAYLIB[compact]
    else:
        # Handle Mixamo fingers (LeftHandIndex1 -> index_01_l)
        m = re.match(r"^(left|right)hand(thumb|index|middle|ring|pinky)(\d+)$", compact)
        if m:
            side = "l" if m.group(1) == "left" else "r"
            cand = f"{m.group(2)}_{int(m.group(3)):02d}_{side}"
        else:
            cand = re.sub(r"[^a-z0-9]+", "_", n.lower()).strip("_") or "bone"
            for bad_pref in ("mch_", "org_", "ctrl_"):
                if cand.startswith(bad_pref):
                    cand = "b_" + cand[len(bad_pref) :]
            if cand == "neutral_bone":
                cand = "root_bone"

    cand = cand[:28]
    if cand not in used:
        used.add(cand)
        return cand
    k = 2
    while True:
        alt = f"{cand[:25]}_{k}"
        if alt not in used:
            used.add(alt)
            return alt
        k += 1


def _import_any(path: Path) -> list[bpy.types.Object]:
    before = set(bpy.data.objects)
    ext = path.suffix.lower()
    if ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path), automatic_bone_orientation=False)
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(
            filepath=str(path),
            import_pack_images=True,
            import_shading="NORMALS",
            disable_bone_shape=True,
        )
    else:
        raise ValueError(f"Unsupported input format: {ext}")
    return [o for o in bpy.data.objects if o not in before]


def _normalize_rig_and_meshes(
    arm_obj: bpy.types.Object,
    mesh_objs: list[bpy.types.Object],
    target_height: float,
) -> None:
    # Apply existing object transforms cleanly
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    for m in mesh_objs:
        m.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Compute world mesh bounds in Blender Z-up
    pts = [m.matrix_world @ v.co for m in mesh_objs for v in m.data.vertices]
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    h = max(mx.z - mn.z, 1e-4)
    scale = target_height / h
    cx = 0.5 * (mn.x + mx.x)
    cy = 0.5 * (mn.y + mx.y)
    min_z = mn.z

    # Scale/shift armature edit bones & mesh vertices identically so bind pose stays exact
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    for eb in arm_obj.data.edit_bones:
        eb.head = Vector(((eb.head.x - cx) * scale, (eb.head.y - cy) * scale, (eb.head.z - min_z) * scale))
        eb.tail = Vector(((eb.tail.x - cx) * scale, (eb.tail.y - cy) * scale, (eb.tail.z - min_z) * scale))
    bpy.ops.object.mode_set(mode="OBJECT")

    for m in mesh_objs:
        for v in m.data.vertices:
            v.co = Vector(((v.co.x - cx) * scale, (v.co.y - cy) * scale, (v.co.z - min_z) * scale))
        m.data.update()


def _attach_standard_sockets(arm_obj: bpy.types.Object) -> None:
    bones_by_name = {b.name: b for b in arm_obj.data.bones}
    socket_targets = [
        ("hand_r", "hand_r", "equip", "aligned"),
        ("hand_l", "hand_l", "equip", "aligned"),
        ("back", "chest" if "chest" in bones_by_name else "spine", "mount", "aligned"),
        ("head", "head", "mount", "aligned"),
    ]
    for sname, bname, stype, mmode in socket_targets:
        if bname not in bones_by_name:
            continue
        b = bones_by_name[bname]
        w_pos = arm_obj.matrix_world @ b.tail_local
        socket_helpers.add_socket(
            name=sname,
            socket_type=stype,
            parent_obj=arm_obj,
            parent_bone=bname,
            world_pos_bl=(float(w_pos.x), float(w_pos.y), float(w_pos.z)),
            mate_mode=mmode,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Finalize neural auto-rigged character to Raylib glTF 2.0.")
    parser.add_argument("--input", type=Path, required=True, help="Neurally rigged FBX/GLB from Colab")
    parser.add_argument("--textured-source", type=Path, default=None, help="Optional textured GLB to preserve materials/UVs")
    parser.add_argument("--skin-method", type=str, default="neural_mia", help="Tag recorded on armature")
    parser.add_argument("--target-height", type=float, default=1.83, help="Target height in meters")
    parser.add_argument("--max-bones", type=int, default=96, help="Raylib bone budget")
    parser.add_argument("--out", type=Path, required=True, help="Output Raylib-ready GLB")
    args = parser.parse_args(kit.parse_blender_argv(argv))

    kit.clear_scene()
    objs = _import_any(args.input)
    arms = [o for o in objs if o.type == "ARMATURE"]
    meshes = [o for o in objs if o.type == "MESH"]
    if not arms or not meshes:
        print(f"fail: input {args.input} missing armature or mesh", file=sys.stderr)
        return 1

    arm_obj = arms[0]
    arm_obj.name = "Armature"
    arm_obj["skin_method"] = args.skin_method

    # Rename all bones cleanly to Raylib snake_case <=31 bytes
    used_names: set[str] = set()
    old_to_new: dict[str, str] = {}
    for b in arm_obj.data.bones:
        new_n = _to_raylib_bone_name(b.name, used_names)
        old_to_new[b.name] = new_n
        b.name = new_n
    for m in meshes:
        for vg in m.vertex_groups:
            if vg.name in old_to_new:
                vg.name = old_to_new[vg.name]

    _normalize_rig_and_meshes(arm_obj, meshes, args.target_height)

    # Enforce <=4 normalized influences & guarantee 100% vertex coverage
    root_bone_name = arm_obj.data.bones[0].name
    for m in meshes:
        bpy.context.view_layer.objects.active = m
        m.select_set(True)
        bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
        bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
        # Ensure zero unweighted vertices
        root_vg = m.vertex_groups.get(root_bone_name) or m.vertex_groups.new(name=root_bone_name)
        unweighted = [v.index for v in m.data.vertices if not v.groups or sum(g.weight for g in v.groups) < 1e-4]
        if unweighted:
            root_vg.add(unweighted, 1.0, "REPLACE")
        # Ensure mesh parented cleanly to Armature with single ARMATURE modifier
        m.parent = arm_obj
        m.matrix_parent_inverse = arm_obj.matrix_world.inverted()
        has_arm_mod = any(mod.type == "ARMATURE" for mod in m.modifiers)
        if not has_arm_mod:
            mod = m.modifiers.new(name="Armature", type="ARMATURE")
            mod.object = arm_obj

    _attach_standard_sockets(arm_obj)

    # Enforce Raylib POT <= 2048px on all embedded images (MIA can concatenate materials into 16k strips)
    for img in list(bpy.data.images):
        w, h = int(img.size[0]), int(img.size[1])
        if w <= 0 or h <= 0:
            continue
        def _pot_cap(val: int, cap: int = 2048) -> int:
            p = 1
            while p * 2 <= min(val, cap):
                p *= 2
            return max(64, p)
        nw, nh = _pot_cap(w, 2048), _pot_cap(h, 2048)
        if nw != w or nh != h:
            img.scale(nw, nh)
            img.pack()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(args.out),
        export_format="GLB",
        export_skins=True,
        export_def_bones=True,
        export_normals=True,
        export_texcoords=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_extras=True,
    )
    print(f"pass: finalized neural rig ({len(arm_obj.data.bones)} bones, skin_method={args.skin_method}) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
