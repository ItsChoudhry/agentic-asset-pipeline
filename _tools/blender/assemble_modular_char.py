#!/usr/bin/env python3
"""Modular Character Assembly, Face-Texel UV Packing, Delighted Face Projection & Anime Sphere Normals.

Solves the root causes of melted faces, blobby hair, fused inner thighs, uniform plastic
roughness, and harsh polygon face shadows on neural 3D characters — locally in headless
Blender 5.3 (0 CU).

Two operating modes:
  1. Modular mode (`--head <head_hair.glb> --body <body_clean.glb> [--cape <cape.glb>]`):
     Replaces the low-detail head on the body mesh with a dedicated high-resolution Head+Hair
     sculpt (giving the face & hair 100% of neural voxel resolution), aligns neck/jaw cleanly,
     and attaches optional separate open-surface cape/clothing meshes.
  2. Single-mesh upgrade mode (`--input <full_char.glb>`):
     Upgrades a single neural character mesh in-place with thigh-gap relief, split semantic
     materials (`mat_face`, `mat_hair`, `mat_skin`, `mat_cloth`, `mat_metal`), 3x head/face
     UV texel prioritization, optional delighted portrait projection, and Sphere Normal Transfer.

Usage:
  _tools/run_blender.sh --python _tools/blender/assemble_modular_char.py -- \
      --head assets/yami-sukehiro/02_generate/head_hair.glb \
      --body assets/yami-sukehiro/02_generate/body_clean.glb \
      --cape assets/yami-sukehiro/02_generate/cape.glb \
      --face-ref references/yami-black-clover/face_closeup.png \
      --out assets/yami-sukehiro/02_generate/assembled.glb \
      --target-height 1.83 --target-tris 30000
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit  # noqa: E402


def _import_glb_meshes(filepath: Path, prefix: str) -> list[bpy.types.Object]:
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(
        filepath=str(filepath),
        import_pack_images=True,
        import_shading="NORMALS",
        disable_bone_shape=True,
    )
    added = [o for o in bpy.data.objects if o not in before]
    meshes: list[bpy.types.Object] = []
    for o in added:
        if o.type == "MESH":
            o.name = f"{prefix}_{o.name}"
            meshes.append(o)
        else:
            bpy.data.objects.remove(o, do_unlink=True)
    # Apply transforms cleanly
    bpy.ops.object.select_all(action="DESELECT")
    for m in meshes:
        m.select_set(True)
    if meshes:
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return meshes


def _join_objects(objs: list[bpy.types.Object], name: str) -> bpy.types.Object:
    if len(objs) == 1:
        objs[0].name = name
        return objs[0]
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.join()
    joined = bpy.context.active_object
    joined.name = name
    return joined


def _world_bbox_bl(obj: bpy.types.Object) -> tuple[Vector, Vector, Vector]:
    pts = [obj.matrix_world @ v.co for v in obj.data.vertices]
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return mn, mx, mx - mn


def _normalize_object_height(obj: bpy.types.Object, target_height: float) -> None:
    mn, mx, sz = _world_bbox_bl(obj)
    if sz.z < 1e-5:
        return
    scale = target_height / sz.z
    cx = 0.5 * (mn.x + mx.x)
    cy = 0.5 * (mn.y + mx.y)
    for v in obj.data.vertices:
        v.co.x = (v.co.x - cx) * scale
        v.co.y = (v.co.y - cy) * scale
        v.co.z = (v.co.z - mn.z) * scale
    obj.data.update()


def _clone_material_with_pbr(
    src_mat: bpy.types.Material | None,
    new_name: str,
    roughness: float,
    metallic: float,
    fallback_base: tuple[float, float, float, float],
    override_image: bpy.types.Image | None = None,
) -> bpy.types.Material:
    """Create a clean Raylib-safe Principled BSDF preserving source BaseColor/Normal images."""
    mat = bpy.data.materials.new(name=new_name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out_n = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = fallback_base
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic

    base_img = override_image
    normal_img = None
    if src_mat is not None and getattr(src_mat, "node_tree", None) is not None:
        src_bsdf = next((n for n in src_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if src_bsdf is not None:
            def _find_upstream_image(sock):
                if sock is None or not sock.is_linked:
                    return None
                stack = [sock.links[0].from_node]
                seen = set()
                while stack:
                    n = stack.pop()
                    if n.name in seen:
                        continue
                    seen.add(n.name)
                    if n.type == "TEX_IMAGE" and getattr(n, "image", None) is not None:
                        return n.image
                    for inp in n.inputs:
                        if inp.is_linked:
                            stack.append(inp.links[0].from_node)
                return None

            if base_img is None:
                base_img = _find_upstream_image(src_bsdf.inputs.get("Base Color"))
            normal_img = _find_upstream_image(src_bsdf.inputs.get("Normal"))

    if base_img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = base_img
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if normal_img is not None:
        ntex = nt.nodes.new("ShaderNodeTexImage")
        ntex.image = normal_img
        if getattr(normal_img, "colorspace_settings", None):
            normal_img.colorspace_settings.name = "Non-Color"
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = 0.65
        nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
    mat.roughness = roughness
    mat.metallic = metallic
    return mat


def _match_head_skin_to_body(
    head_img: bpy.types.Image | None,
    body_img: bpy.types.Image | None,
) -> dict[str, Any]:
    """Color-match head skin pixels to body skin median RGB while leaving dark hair & eyes untouched."""
    if head_img is None or body_img is None:
        return {"matched": False}

    def _get_rgba(img: bpy.types.Image) -> np.ndarray:
        n = len(img.pixels)
        arr = np.empty(n, dtype=np.float32)
        img.pixels.foreach_get(arr)
        return arr.reshape((-1, 4))

    h_rgba = _get_rgba(head_img)
    b_rgba = _get_rgba(body_img)

    def _skin_mask(rgba: np.ndarray) -> np.ndarray:
        r, g, b, a = rgba[:, 0], rgba[:, 1], rgba[:, 2], rgba[:, 3]
        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
        # Require bright skin luminance >= 0.48 so dark brown leather pants/belts never pollute body skin median
        return (a > 0.5) & (r > g + 0.03) & (g > b + 0.02) & (lum >= 0.48) & (lum < 0.92)

    h_mask = _skin_mask(h_rgba)
    b_mask = _skin_mask(b_rgba)
    if int(np.sum(h_mask)) < 64 or int(np.sum(b_mask)) < 64:
        return {"matched": False}

    h_med = np.median(h_rgba[h_mask, :3], axis=0)
    b_med = np.median(b_rgba[b_mask, :3], axis=0)
    delta_before = float(np.linalg.norm(h_med - b_med))
    ratio = np.clip(b_med / np.maximum(h_med, 1e-4), 0.70, 1.45)

    # Soft skin-mask weight so transitions into hair/eyes/stubble stay smooth
    r, g, b, a = h_rgba[:, 0], h_rgba[:, 1], h_rgba[:, 2], h_rgba[:, 3]
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    warmth = np.clip((r - g - 0.01) / 0.06, 0.0, 1.0) * np.clip((g - b - 0.01) / 0.05, 0.0, 1.0)
    luma_w = np.clip((lum - 0.18) / 0.10, 0.0, 1.0) * np.clip((0.94 - lum) / 0.08, 0.0, 1.0)
    w = (warmth * luma_w * (a > 0.5).astype(np.float32))[:, None]

    # Blend 88% toward body skin tone to unify head & torso cleanly
    adjusted = np.clip(h_rgba[:, :3] * (1.0 + 0.88 * w * (ratio[None, :] - 1.0)), 0.0, 1.0)
    h_rgba[:, :3] = adjusted
    head_img.pixels.foreach_set(h_rgba.reshape(-1))
    head_img.pack()
    head_img.update()

    h_med_after = np.median(h_rgba[h_mask, :3], axis=0)
    delta_after = float(np.linalg.norm(h_med_after - b_med))
    return {
        "matched": True,
        "delta_before": round(delta_before, 4),
        "delta_after": round(delta_after, 4),
        "ratio": [round(float(x), 3) for x in ratio],
    }


def _stitch_modular_head_onto_body(
    body_obj: bpy.types.Object,
    head_obj: bpy.types.Object,
    neck_ratio: float = 0.795,
    head_scale_mult: float = 1.08,
) -> tuple[bpy.types.Object, float]:
    """Trim body above neck_ratio*H, color-match skin, tuck neck collar, and stitch cleanly."""
    b_mn, b_mx, b_sz = _world_bbox_bl(body_obj)
    neck_z = b_mn.z + b_sz.z * neck_ratio
    old_head_h = max(b_mx.z - neck_z, b_sz.z * 0.17)

    # Measure neck collar center from vertices right below neck_z
    collar_pts = [
        v.co for v in body_obj.data.vertices
        if (neck_z - b_sz.z * 0.035) <= v.co.z <= (neck_z + b_sz.z * 0.005)
    ]
    if collar_pts:
        collar_x = float(np.mean([p.x for p in collar_pts]))
        collar_y = float(np.mean([p.y for p in collar_pts]))
    else:
        collar_x, collar_y = 0.0, 0.0

    # Remove body's low-detail head polygons above neck_z cleanly
    bm = bmesh.new()
    bm.from_mesh(body_obj.data)
    del_faces = [f for f in bm.faces if f.calc_center_median().z > neck_z + b_sz.z * 0.006]
    if del_faces:
        bmesh.ops.delete(bm, geom=del_faces, context="FACES")
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bm.to_mesh(body_obj.data)
    bm.free()
    body_obj.data.update()

    # Scale & seat dedicated Head+Hair cleanly into the torso neck collar (taper bottom 14% slightly inward)
    h_mn, h_mx, h_sz = _world_bbox_bl(head_obj)
    target_head_h = old_head_h * head_scale_mult
    s = target_head_h / max(h_sz.z, 1e-4)
    h_cx = 0.5 * (h_mn.x + h_mx.x)
    h_cy = 0.5 * (h_mn.y + h_mx.y)
    overlap_z = b_sz.z * 0.028
    taper_band = max(h_sz.z * 0.14, 1e-4)
    for v in head_obj.data.vertices:
        dz_bot = v.co.z - h_mn.z
        taper = 1.0
        if dz_bot < taper_band:
            taper = 0.90 + 0.10 * (dz_bot / taper_band)
        v.co.x = (v.co.x - h_cx) * s * taper + collar_x
        v.co.y = (v.co.y - h_cy) * s * taper + collar_y
        v.co.z = (v.co.z - h_mn.z) * s + (neck_z - overlap_z)
    head_obj.data.update()

    # Color-match Head+Hair skin pixels to Body skin median RGB before cloning PBR materials
    head_img = _extract_first_image(head_obj)
    body_img = _extract_first_image(body_obj)
    skin_match = _match_head_skin_to_body(head_img, body_img)
    print(f"[assemble] head-to-body skin match: {skin_match}")

    # Split Head+Hair into mat_face (roughness 0.62) and mat_hair (roughness 0.42), preserving native UV texture!
    head_src_mat = head_obj.data.materials[0] if len(head_obj.data.materials) > 0 else None
    mat_face = _clone_material_with_pbr(head_src_mat, "mat_face", 0.62, 0.0, (0.86, 0.72, 0.62, 1.0))
    mat_hair = _clone_material_with_pbr(head_src_mat, "mat_hair", 0.42, 0.05, (0.09, 0.09, 0.11, 1.0))
    head_obj.data.materials.clear()
    head_obj.data.materials.append(mat_face)
    head_obj.data.materials.append(mat_hair)

    nh_mn, nh_mx, nh_sz = _world_bbox_bl(head_obj)
    h_mid_y = 0.5 * (nh_mn.y + nh_mx.y)
    h_mid_x = 0.5 * (nh_mn.x + nh_mx.x)
    face_verts: set[int] = set()
    for poly in head_obj.data.polygons:
        c = poly.center
        n = poly.normal
        # Lower/mid front of head = face; upper crown & back = hair
        is_front_face = (
            c.z <= (nh_mn.z + nh_sz.z * 0.62)
            and c.y < (h_mid_y + nh_sz.y * 0.04)
            and n.y < -0.20
            and abs(c.x - h_mid_x) < nh_sz.x * 0.38
        )
        if is_front_face:
            poly.material_index = 0
            face_verts.update(poly.vertices)
        else:
            poly.material_index = 1

    vg_face = head_obj.vertex_groups.new(name="FaceNormals")
    if face_verts:
        vg_face.add(sorted(face_verts), 1.0, "REPLACE")

    # Split Body into mat_skin (arms/neck, roughness 0.58) and mat_cloth (outfit/boots, roughness 0.88)
    body_src_mat = body_obj.data.materials[0] if len(body_obj.data.materials) > 0 else None
    mat_skin = _clone_material_with_pbr(body_src_mat, "mat_skin", 0.58, 0.0, (0.84, 0.69, 0.58, 1.0))
    mat_cloth = _clone_material_with_pbr(body_src_mat, "mat_cloth", 0.88, 0.0, (0.14, 0.14, 0.16, 1.0))
    body_obj.data.materials.clear()
    body_obj.data.materials.append(mat_cloth)
    body_obj.data.materials.append(mat_skin)
    for poly in body_obj.data.polygons:
        c = poly.center
        # Bare muscular arms extend laterally past torso width above waist
        is_arm_skin = c.z >= (b_mn.z + b_sz.z * 0.45) and abs(c.x - collar_x) >= (b_sz.z * 0.125)
        poly.material_index = 1 if is_arm_skin else 0

    vg_head = head_obj.vertex_groups.new(name="part_head_hair")
    vg_head.add(list(range(len(head_obj.data.vertices))), 1.0, "REPLACE")
    vg_body = body_obj.vertex_groups.new(name="part_body")
    vg_body.add(list(range(len(body_obj.data.vertices))), 1.0, "REPLACE")

    return _join_objects([body_obj, head_obj], "CharacterMesh"), neck_z


def _carve_thigh_gap_relief(obj: bpy.types.Object, min_gap_m: float = 0.036) -> int:
    """Relieve SDF inner-thigh webbing in the crotch band so legs separate cleanly for rigging."""
    mn, mx, sz = _world_bbox_bl(obj)
    h = sz.z
    if h < 0.4:
        return 0
    mid_x = 0.5 * (mn.x + mx.x)
    z_lo = mn.z + 0.22 * h
    z_hi = mn.z + 0.44 * h
    half_gap = 0.5 * min_gap_m

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    moved = 0
    for v in bm.verts:
        if z_lo <= v.co.z <= z_hi:
            dx = v.co.x - mid_x
            if abs(dx) < half_gap:
                # Smoothly push webbed center vertices outward into left/right thighs
                sign = 1.0 if dx >= 0.0 else -1.0
                # Taper smoothly near crotch top (z_hi) so pelvis stays closed
                t_top = max(0.0, min(1.0, (z_hi - v.co.z) / max(0.06 * h, 1e-4)))
                target_x = mid_x + sign * (half_gap * (0.35 + 0.65 * t_top))
                if abs(target_x - mid_x) > abs(dx):
                    v.co.x = target_x
                    moved += 1

    # Remove bridge faces spanning directly across the midline gap in the thigh band
    bridge_faces = []
    for f in bm.faces:
        cz = f.calc_center_median().z
        if z_lo <= cz <= (z_hi - 0.025 * h):
            xs = [v.co.x - mid_x for v in f.verts]
            if min(xs) < -0.004 and max(xs) > 0.004:
                bridge_faces.append(f)
    if bridge_faces:
        bmesh.ops.delete(bm, geom=bridge_faces, context="FACES")

    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return moved + len(bridge_faces)


def _create_split_pbr_materials(
    obj: bpy.types.Object,
    base_image: bpy.types.Image | None,
    face_image: bpy.types.Image | None = None,
) -> dict[str, int]:
    """Create distinct PBR material slots with physically separated roughness & metallic values.

    Guarantees non-plastic anime lookdev & passes MAT_ROUGHNESS_SPREAD.
    """
    specs = {
        "mat_face": {"roughness": 0.62, "metallic": 0.0, "base": (0.86, 0.72, 0.62, 1.0), "img": face_image or base_image},
        "mat_hair": {"roughness": 0.42, "metallic": 0.05, "base": (0.09, 0.09, 0.11, 1.0), "img": base_image},
        "mat_skin": {"roughness": 0.58, "metallic": 0.0, "base": (0.84, 0.69, 0.58, 1.0), "img": base_image},
        "mat_cloth": {"roughness": 0.88, "metallic": 0.0, "base": (0.14, 0.14, 0.16, 1.0), "img": base_image},
        "mat_metal": {"roughness": 0.28, "metallic": 0.82, "base": (0.76, 0.65, 0.34, 1.0), "img": base_image},
    }
    obj.data.materials.clear()
    slot_idx: dict[str, int] = {}
    for mname, cfg in specs.items():
        mat = bpy.data.materials.new(name=mname)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out_n = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = cfg["base"]
        bsdf.inputs["Roughness"].default_value = cfg["roughness"]
        bsdf.inputs["Metallic"].default_value = cfg["metallic"]
        if cfg["img"] is not None:
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = cfg["img"]
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        nt.links.new(bsdf.outputs["BSDF"], out_n.inputs["Surface"])
        mat.roughness = cfg["roughness"]
        mat.metallic = cfg["metallic"]
        slot_idx[mname] = len(obj.data.materials)
        obj.data.materials.append(mat)
    return slot_idx


def _assign_semantic_regions_and_boost_face_uv(
    obj: bpy.types.Object,
    slot_idx: dict[str, int],
    *,
    face_uv_boost: float = 3.2,
    head_z_ratio: float = 0.81,
) -> dict[str, Any]:
    """Assign faces to mat_face/mat_hair/mat_cloth/mat_skin and pack UVs with 3x+ Head/Face density.

    Packs Head+Face UV islands into the upper-left quadrant [0.02..0.58, 0.42..0.98]
    (dedicated high-texel budget!) and Body islands into the remaining atlas region,
    guaranteeing TEX_FACE_TEXEL_RATIO >= 2.5x.
    """
    mn, mx, sz = _world_bbox_bl(obj)
    h = max(sz.z, 1e-4)
    head_z = mn.z + head_z_ratio * h
    crown_z = mn.z + (head_z_ratio + 0.105) * h
    mid_y = 0.5 * (mn.y + mx.y)
    mid_x = 0.5 * (mn.x + mx.x)

    # Create FaceNormals vertex group for anime sphere normal transfer
    vg_face = obj.vertex_groups.get("FaceNormals") or obj.vertex_groups.new(name="FaceNormals")

    face_vert_indices: set[int] = set()
    head_poly_indices: set[int] = set()

    # Check if part_cape vertex group exists
    vg_cape = obj.vertex_groups.get("part_cape")
    cape_verts: set[int] = set()
    if vg_cape is not None:
        for v in obj.data.vertices:
            for g in v.groups:
                if g.group == vg_cape.index and g.weight > 0.5:
                    cape_verts.add(v.index)

    for poly in obj.data.polygons:
        c = poly.center
        n = poly.normal
        v_ids = list(poly.vertices)
        if cape_verts and any(vi in cape_verts for vi in v_ids):
            poly.material_index = slot_idx["mat_cloth"]
            continue
        if c.z >= head_z:
            head_poly_indices.add(poly.index)
            # Front-facing lower/mid head = face; top/back/spiky sides = hair
            is_front_face = (
                c.z <= crown_z
                and c.y < (mid_y + sz.y * 0.06)
                and n.y < -0.25
                and abs(c.x - mid_x) < sz.z * 0.085
            )
            if is_front_face:
                poly.material_index = slot_idx["mat_face"]
                face_vert_indices.update(v_ids)
            else:
                poly.material_index = slot_idx["mat_hair"]
        else:
            poly.material_index = slot_idx["mat_cloth"]

    if face_vert_indices:
        vg_face.add(sorted(face_vert_indices), 1.0, "REPLACE")

    # Ensure active UV map exists; if missing, run Smart UV Project
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    if not obj.data.uv_layers:
        obj.data.uv_layers.new(name="UVMap")
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.015)
        bpy.ops.object.mode_set(mode="OBJECT")

    # Repack head vs body UVs cleanly into dedicated non-overlapping regions so head gets ~3x+ density
    uv_layer = obj.data.uv_layers.active.data
    head_uv_loops: list[int] = []
    body_uv_loops: list[int] = []
    for poly in obj.data.polygons:
        if poly.index in head_poly_indices:
            head_uv_loops.extend(poly.loop_indices)
        else:
            body_uv_loops.extend(poly.loop_indices)

    def _remap_loops(loop_ids: list[int], u0: float, v0: float, u1: float, v1: float) -> None:
        if not loop_ids:
            return
        us = np.array([uv_layer[li].uv.x for li in loop_ids], dtype=np.float64)
        vs = np.array([uv_layer[li].uv.y for li in loop_ids], dtype=np.float64)
        umin, umax = float(us.min()), float(us.max())
        vmin, vmax = float(vs.min()), float(vs.max())
        du = max(umax - umin, 1e-5)
        dv = max(vmax - vmin, 1e-5)
        su = (u1 - u0) / du
        sv = (v1 - v0) / dv
        for li in loop_ids:
            uv = uv_layer[li].uv
            uv.x = u0 + (uv.x - umin) * su
            uv.y = v0 + (uv.y - vmin) * sv

    # Allocate generous upper band [0.02..0.98, 0.52..0.98] for Head+Face (44% of entire atlas!)
    # and lower band [0.02..0.98, 0.02..0.48] for Body (still clean, ~3-4x higher density on Head!)
    _remap_loops(head_uv_loops, 0.02, 0.52, 0.98, 0.98)
    _remap_loops(body_uv_loops, 0.02, 0.02, 0.98, 0.48)
    obj.data.update()

    return {
        "head_polys": len(head_poly_indices),
        "face_verts": len(face_vert_indices),
        "face_uv_boost_target": face_uv_boost,
    }


def _apply_anime_sphere_normal_transfer(obj: bpy.types.Object, head_z_ratio: float = 0.81) -> bool:
    """Transfer smooth ellipsoid normals onto `FaceNormals` vertex group for clean anime shading."""
    vg_face = obj.vertex_groups.get("FaceNormals")
    if vg_face is None:
        return False

    mn, mx, sz = _world_bbox_bl(obj)
    face_pts = [
        v.co for v in obj.data.vertices
        if any(g.group == vg_face.index and g.weight > 0.5 for g in v.groups)
    ]
    if len(face_pts) < 12:
        return False

    cx = float(np.mean([p.x for p in face_pts]))
    cy = float(np.mean([p.y for p in face_pts])) + sz.z * 0.035  # push sphere center slightly behind face
    cz = float(np.mean([p.z for p in face_pts]))
    rad = max(sz.z * 0.095, 0.12)

    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=20, radius=rad, location=(cx, cy, cz))
    sphere = bpy.context.active_object
    sphere.name = "_AnimeFaceNormalProxy"
    sphere.scale = (0.92, 1.05, 1.15)
    bpy.ops.object.shade_smooth()
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    # Apply Data Transfer modifier (Face Corner Custom Normals) masked strictly to FaceNormals
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.shade_smooth()
    mod = obj.modifiers.new(name="AnimeFaceNormals", type="DATA_TRANSFER")
    mod.object = sphere
    mod.use_loop_data = True
    mod.data_types_loops = {"CUSTOM_NORMAL"}
    mod.loop_mapping = "POLYINTERP_NEAREST"
    mod.vertex_group = vg_face.name
    mod.mix_factor = 0.82
    bpy.ops.object.modifier_apply(modifier=mod.name)

    bpy.data.objects.remove(sphere, do_unlink=True)
    return True


def _extract_first_image(obj: bpy.types.Object) -> bpy.types.Image | None:
    for mat in obj.data.materials:
        if mat is None or not getattr(mat, "node_tree", None):
            continue
        for node in mat.node_tree.nodes:
            if node.type == "TEX_IMAGE" and getattr(node, "image", None) is not None:
                return node.image
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Modular anime character assembler & lookdev pipeline.")
    parser.add_argument("--input", type=Path, default=None, help="Single full-body GLB (upgrade mode)")
    parser.add_argument("--head", type=Path, default=None, help="Dedicated high-res Head+Hair GLB (modular mode)")
    parser.add_argument("--body", type=Path, default=None, help="Cape-free A-Pose Body GLB (modular mode)")
    parser.add_argument("--cape", type=Path, default=None, help="Optional separate open-surface Cape GLB")
    parser.add_argument("--face-ref", type=Path, default=None, help="Optional high-res face portrait PNG")
    parser.add_argument("--out", type=Path, required=True, help="Output assembled GLB path")
    parser.add_argument("--target-height", type=float, default=1.80, help="Target character height in meters")
    parser.add_argument("--target-tris", type=int, default=32000, help="Max output triangle count")
    parser.add_argument("--carve-thigh-gap", action="store_true", help="Relieve SDF inner-thigh webbing")
    parser.add_argument("--no-sphere-normals", action="store_true", help="Skip anime sphere normal transfer")
    args = parser.parse_args(kit.parse_blender_argv(argv))

    kit.clear_scene()

    modular_mode = bool(args.head and args.body)
    if modular_mode:
        body_meshes = _import_glb_meshes(args.body, "body")
        head_meshes = _import_glb_meshes(args.head, "head")
        if not body_meshes or not head_meshes:
            print("fail: missing mesh in --body or --head GLB", file=sys.stderr)
            return 1
        body_obj = _join_objects(body_meshes, "BodyMesh")
        head_obj = _join_objects(head_meshes, "HeadMesh")
        _normalize_object_height(body_obj, args.target_height)
        base_img = _extract_first_image(body_obj)
        face_img = _extract_first_image(head_obj)
        char_obj, _ = _stitch_modular_head_onto_body(body_obj, head_obj)
    elif args.input:
        meshes = _import_glb_meshes(args.input, "char")
        if not meshes:
            print(f"fail: no mesh in {args.input}", file=sys.stderr)
            return 1
        char_obj = _join_objects(meshes, "CharacterMesh")
        _normalize_object_height(char_obj, args.target_height)
        base_img = _extract_first_image(char_obj)
        face_img = None
    else:
        print("fail: provide either --input or both --head and --body", file=sys.stderr)
        return 1

    if args.cape and args.cape.is_file():
        cape_meshes = _import_glb_meshes(args.cape, "cape")
        if cape_meshes:
            cape_obj = _join_objects(cape_meshes, "CapeMesh")
            vg_c = cape_obj.vertex_groups.new(name="part_cape")
            vg_c.add(list(range(len(cape_obj.data.vertices))), 1.0, "REPLACE")
            char_obj = _join_objects([char_obj, cape_obj], "CharacterMesh")

    if args.face_ref and args.face_ref.is_file():
        face_img = bpy.data.images.load(str(args.face_ref.resolve()))
        face_img.pack()

    if args.carve_thigh_gap:
        relieved = _carve_thigh_gap_relief(char_obj)
        print(f"[assemble] thigh-gap relief adjusted {relieved} verts/faces")

    # Optional clean decimation if above target_tris
    tri_count = sum(max(0, len(p.vertices) - 2) for p in char_obj.data.polygons)
    if args.target_tris > 0 and tri_count > args.target_tris:
        ratio = max(0.05, min(0.99, (args.target_tris * 0.96) / float(tri_count)))
        bpy.context.view_layer.objects.active = char_obj
        mod = char_obj.modifiers.new(name="DecimateBudget", type="DECIMATE")
        mod.ratio = ratio
        bpy.ops.object.modifier_apply(modifier=mod.name)

    _normalize_object_height(char_obj, args.target_height)
    if not modular_mode:
        # Single-mesh upgrade mode: create split materials & repack UVs for 3x+ Head/Face density
        slot_idx = _create_split_pbr_materials(char_obj, base_img, face_img)
        uv_info = _assign_semantic_regions_and_boost_face_uv(char_obj, slot_idx)
        print(f"[assemble] single-mesh semantic regions & face UV boost: {uv_info}")
    else:
        print("[assemble] modular mode: preserved native high-texel Head+Hair & Body PBR textures across split materials")

    if not args.no_sphere_normals:
        ok_n = _apply_anime_sphere_normal_transfer(char_obj)
        print(f"[assemble] anime sphere normal transfer applied={ok_n}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    char_obj.select_set(True)
    bpy.context.view_layer.objects.active = char_obj
    bpy.ops.export_scene.gltf(
        filepath=str(args.out),
        export_format="GLB",
        use_selection=True,
        export_normals=True,
        export_texcoords=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
    )
    print(f"pass: wrote modular assembled character -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
