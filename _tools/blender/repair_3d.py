#!/usr/bin/env python3
"""Automated Blender 5.3 Kitchen Repair Station for static 3D assets.

Consumes a stage `kitchen_ticket.json` (or `04_eval/feedback_loop.json`) alongside
an existing `.glb` asset and executes ONLY the targeted geometry/orientation/rig
repairs requested by the ticket — preserving passing geometry, materials, and UVs.

Usage:
    _tools/run_blender.sh --python _tools/blender/repair_3d.py -- \
        --input assets/<id>/02_generate/raw.glb \
        --output assets/<id>/02_generate/raw.glb \
        --ticket assets/<id>/02_generate/kitchen_ticket.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Euler, Vector

BLENDER_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BLENDER_DIR))

import kit  # noqa: E402


def _load_ticket_actions(ticket_path: Path) -> tuple[set[str], dict[str, Any]]:
    data = json.loads(ticket_path.read_text(encoding="utf-8"))
    actions: set[str] = set()
    overrides: dict[str, Any] = {}
    for key in ("repair_actions",):
        for a in data.get(key) or []:
            actions.add(str(a))
    pm = data.get("prompt_modifiers") or {}
    for a in pm.get("geometry_repair_actions") or []:
        actions.add(str(a))
    for k, v in (data.get("overrides") or data.get("generation_overrides") or {}).items():
        overrides[k] = v
        if isinstance(v, bool) and v:
            actions.add(str(k))
    return actions, overrides


def _count_mesh_stats(meshes: list[bpy.types.Object]) -> dict[str, int]:
    verts = 0
    tris = 0
    nm_edges = 0
    open_edges = 0
    degen_faces = 0
    for obj in meshes:
        if obj.data is None:
            continue
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        verts += len(bm.verts)
        for f in bm.faces:
            if len(f.verts) >= 3:
                tris += len(f.verts) - 2
            if f.calc_area() <= 1e-8:
                degen_faces += 1
        bm_w = bm.copy()
        bmesh.ops.remove_doubles(bm_w, verts=bm_w.verts, dist=1e-4)
        for e in bm_w.edges:
            nf = len(e.link_faces)
            if nf > 2:
                nm_edges += 1
            elif nf == 1:
                open_edges += 1
        bm_w.free()
        bm.free()
    return {
        "verts": verts,
        "tris": tris,
        "non_manifold_edges": nm_edges,
        "open_boundary_edges": open_edges,
        "degenerate_faces": degen_faces,
    }


def _repair_watertight_and_normals(
    meshes: list[bpy.types.Object],
    *,
    fix_watertight: bool,
    fix_normals: bool,
) -> dict[str, int]:
    removed_loose = 0
    dissolved_degen = 0
    deleted_nm_faces = 0
    filled_holes = 0

    for obj in meshes:
        if obj.data is None or len(obj.data.vertices) == 0:
            continue
        bm = bmesh.new()
        bm.from_mesh(obj.data)

        if fix_watertight:
            # 1. Remove loose vertices
            loose = [v for v in bm.verts if not v.link_faces]
            if loose:
                removed_loose += len(loose)
                bmesh.ops.delete(bm, geom=loose, context="VERTS")

            # 2. Collapse zero-area / ultra-tiny degenerate faces
            degen = [f for f in bm.faces if f.calc_area() <= 1e-8]
            if degen:
                dissolved_degen += len(degen)
                bmesh.ops.delete(bm, geom=degen, context="FACES")

            # 3. Remove internal non-manifold fin faces (faces attached to >2-face edges that have an open boundary edge)
            nm_fin_faces = set()
            for e in bm.edges:
                if len(e.link_faces) > 2:
                    for f in e.link_faces:
                        if any(len(fe.link_faces) == 1 for fe in f.edges):
                            nm_fin_faces.add(f)
            if nm_fin_faces:
                deleted_nm_faces += len(nm_fin_faces)
                bmesh.ops.delete(bm, geom=list(nm_fin_faces), context="FACES")

            # 4. Cap small open boundary loops (up to 16 edges)
            open_edges = [e for e in bm.edges if len(e.link_faces) == 1]
            if open_edges:
                res = bmesh.ops.holes_fill(bm, edges=open_edges, sides=16)
                filled_holes += len(res.get("faces", []))

            # 5. Gentle vertex weld for near-coincident seams (preserves UVs via bmesh loops)
            bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)

        if fix_normals or fix_watertight:
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

        bm.to_mesh(obj.data)
        bm.free()
        obj.data.update()

    return {
        "removed_loose_verts": removed_loose,
        "deleted_degenerate_faces": dissolved_degen,
        "deleted_non_manifold_fins": deleted_nm_faces,
        "filled_hole_faces": filled_holes,
    }


def _reorient_upright_and_forward(
    meshes: list[bpy.types.Object],
    armatures: list[bpy.types.Object],
    *,
    yaw_deg: float | None = None,
    category: str = "object",
) -> dict[str, Any]:
    """Ensure upright +Y up (Blender +Z up) and apply optional yaw alignment."""
    applied_rot = [0.0, 0.0, 0.0]
    mn, mx, sz = kit.get_world_bounds_yup(meshes)
    rot_eul = Euler((0.0, 0.0, 0.0), "XYZ")

    # Auto-fix classic Z-up lying-flat character where depth (+Z) >> height (+Y)
    if category == "character" and sz[2] > sz[1] * 1.15 and sz[2] > sz[0]:
        rot_eul.x = -math.pi * 0.5
        applied_rot[0] = -90.0

    if yaw_deg is not None and abs(float(yaw_deg)) > 1e-3:
        # Yaw around canonical +Y up = Blender +Z axis
        rot_eul.z = math.radians(float(yaw_deg))
        applied_rot[2] = float(yaw_deg)

    if any(abs(a) > 1e-5 for a in applied_rot):
        roots = [o for o in (armatures + meshes) if o.parent is None]
        rot_mat = rot_eul.to_matrix().to_4x4()
        for o in roots:
            o.matrix_world = rot_mat @ o.matrix_world
        bpy.context.view_layer.update()
        bpy.ops.object.select_all(action="DESELECT")
        for o in roots:
            o.select_set(True)
        bpy.context.view_layer.objects.active = roots[0]
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

    return {"applied_rotation_deg": applied_rot}


def _center_bottom_pivot(meshes: list[bpy.types.Object], armatures: list[bpy.types.Object]) -> list[float]:
    mn, mx, _ = kit.get_world_bounds_yup(meshes)
    # Canonical Y-up -> Blender Z-up: dx = -cx, dy_blender = +cz, dz_blender = -min_y
    cx = 0.5 * (mn[0] + mx[0])
    cz = 0.5 * (mn[2] + mx[2])
    min_y = mn[1]
    shift = Vector((-cx, cz, -min_y))
    if shift.length > 1e-5:
        roots = [o for o in (armatures + meshes) if o.parent is None]
        for o in roots:
            o.location += shift
        bpy.context.view_layer.update()
        bpy.ops.object.select_all(action="DESELECT")
        for o in roots:
            o.select_set(True)
        bpy.context.view_layer.objects.active = roots[0]
        bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)
    return [round(float(shift.x), 5), round(float(shift.y), 5), round(float(shift.z), 5)]


def _canonicalize_rig_axes(armatures: list[bpy.types.Object]) -> int:
    """Align spine/neck/head edit-bone rolls to canonical +Y up / +Z forward."""
    fixed_bones = 0
    for arm in armatures:
        bpy.ops.object.select_all(action="DESELECT")
        arm.select_set(True)
        bpy.context.view_layer.objects.active = arm
        bpy.ops.object.mode_set(mode="EDIT")
        for eb in arm.data.edit_bones:
            nl = eb.name.lower()
            if any(tok in nl for tok in ("spine", "chest", "neck", "head", "hips", "pelvis")):
                eb.align_roll(Vector((0.0, -1.0, 0.0)))  # Blender -Y = canonical +Z forward
                fixed_bones += 1
        bpy.ops.object.mode_set(mode="OBJECT")
    return fixed_bones


def _separate_clipping_submeshes(meshes: list[bpy.types.Object], clearance_m: float = 0.008) -> int:
    """Nudge secondary overlapping mesh objects slightly outward along centroid offset."""
    if len(meshes) < 2:
        return 0
    # Identify primary (largest-volume) body mesh and push smaller overlapping accessories clear
    bounds = []
    for o in meshes:
        mn, mx, sz = kit.get_world_bounds_yup([o])
        vol = max(sz[0] * sz[1] * sz[2], 1e-8)
        center = Vector((0.5 * (mn[0] + mx[0]), 0.5 * (mn[1] + mx[1]), 0.5 * (mn[2] + mx[2])))
        bounds.append((o, mn, mx, center, vol))
    bounds.sort(key=lambda item: item[4], reverse=True)
    primary = bounds[0]
    p_mn, p_mx, p_center = primary[1], primary[2], primary[3]
    nudged = 0
    for o, mn, mx, center, _ in bounds[1:]:
        overlap = all(mn[i] < p_mx[i] and mx[i] > p_mn[i] for i in range(3))
        if overlap:
            direction = center - p_center
            if direction.length < 1e-5:
                direction = Vector((0.0, 1.0, 0.0))
            else:
                direction.normalize()
            # Map canonical Y-up vector -> Blender Z-up delta
            delta = Vector((direction.x, -direction.z, direction.y)) * clearance_m
            o.location += delta
            nudged += 1
    if nudged > 0:
        bpy.context.view_layer.update()
        bpy.ops.object.select_all(action="DESELECT")
        for o in meshes:
            o.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)
    return nudged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Execute targeted kitchen-ticket repairs on a static 3D GLB.")
    parser.add_argument("--input", type=Path, required=True, help="Input .glb asset to repair")
    parser.add_argument("--output", type=Path, required=True, help="Output repaired .glb path")
    parser.add_argument("--ticket", type=Path, required=True, help="kitchen_ticket.json or feedback_loop.json")
    parser.add_argument("--category", default="object", help="Asset category (character|environment|object)")
    parser.add_argument("--report-out", type=Path, default=None, help="Optional repair_report.json path")
    args = parser.parse_args(kit.parse_blender_argv(argv))

    if not args.input.is_file():
        print(f"error: input GLB not found: {args.input}", file=sys.stderr)
        return 1
    if not args.ticket.is_file():
        print(f"error: kitchen ticket not found: {args.ticket}", file=sys.stderr)
        return 1

    actions, overrides = _load_ticket_actions(args.ticket)
    kit.clear_scene()
    kit.import_glb(args.input)

    meshes = kit.get_mesh_objects()
    armatures = kit.get_armature_objects()
    before = _count_mesh_stats(meshes)
    applied: dict[str, Any] = {}

    fix_watertight = "remesh_watertight" in actions or "weld_open_seams" in actions
    fix_normals = "recalculate_outward_normals" in actions
    if fix_watertight or fix_normals:
        applied["watertight_normals"] = _repair_watertight_and_normals(
            meshes, fix_watertight=fix_watertight, fix_normals=fix_normals
        )

    if "carve_clipping_clearance" in actions:
        applied["nudged_clipping_submeshes"] = _separate_clipping_submeshes(meshes)

    if "reorient_plus_z" in actions or overrides.get("yaw_deg") is not None:
        applied["orientation"] = _reorient_upright_and_forward(
            meshes, armatures, yaw_deg=overrides.get("yaw_deg"), category=args.category
        )

    if "center_bottom_pivot" in actions or "reorient_plus_z" in actions:
        applied["pivot_shift_blender"] = _center_bottom_pivot(meshes, armatures)

    if "canonicalize_rig_axes" in actions and armatures:
        applied["canonicalized_bones"] = _canonicalize_rig_axes(armatures)

    after = _count_mesh_stats(meshes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    kit.export_glb(args.output, rigged=len(armatures) > 0)

    report = {
        "schema_version": "1.0.0",
        "input": str(args.input),
        "output": str(args.output),
        "ticket": str(args.ticket),
        "requested_actions": sorted(actions),
        "applied_repairs": applied,
        "before_stats": before,
        "after_stats": after,
    }
    report_path = args.report_out or (args.output.parent / "repair_report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"pass: repaired {args.output} (actions={sorted(actions)}, before={before}, after={after})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
