#!/usr/bin/env python3
"""Normalize raw 3D glTF (.glb) geometry, transforms, pivot, normals, UVs, and textures."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit  # noqa: E402


def _write_check(out_check: Path | None, line: str) -> None:
    if out_check is not None:
        out_check.parent.mkdir(parents=True, exist_ok=True)
        out_check.write_text(line + "\n", encoding="utf-8")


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Normalize raw.glb to Raylib coordinate, pivot, scale, UV, and texture standards."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input raw.glb path")
    parser.add_argument("--output", type=Path, required=True, help="Output normalized.glb path")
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
    args = parser.parse_args(kit.parse_blender_argv(argv))

    if not args.input.is_file():
        msg = f"fail: missing input file {args.input}"
        _write_check(args.out_check, msg)
        print(msg)
        return 1

    kit.clear_scene()
    try:
        kit.import_glb(args.input)
    except Exception as exc:
        msg = f"fail: glTF import error ({exc})"
        _write_check(args.out_check, msg)
        print(msg)
        return 1

    meshes = kit.get_mesh_objects()
    if not meshes:
        msg = "fail: no mesh objects found in input GLB"
        _write_check(args.out_check, msg)
        print(msg)
        return 1

    # Remove non-mesh objects (empties, lights, cameras) after clearing parents cleanly
    for obj in meshes:
        if obj.parent is not None:
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
        if obj.data.users > 1:
            obj.data = obj.data.copy()

    for obj in list(bpy.context.scene.objects):
        if obj.type != "MESH":
            bpy.data.objects.remove(obj, do_unlink=True)

    meshes = kit.get_mesh_objects()
    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Ensure there is actual geometry
    total_faces = sum(len(o.data.polygons) for o in meshes if o.data is not None)
    if total_faces == 0:
        msg = "fail: input meshes contain 0 faces"
        _write_check(args.out_check, msg)
        print(msg)
        return 1

    # Uniform scale to match target height or target size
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

    if abs(scale_factor - 1.0) > 1e-7:
        for obj in meshes:
            obj.scale = (scale_factor, scale_factor, scale_factor)
        bpy.ops.object.select_all(action="DESELECT")
        for obj in meshes:
            obj.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Shift vertex geometry to satisfy pivot anchor with object origin at (0, 0, 0)
    mn_bl, mx_bl, _ = kit.get_world_bounds_blender(meshes)
    shift = Vector((0.0, 0.0, 0.0))
    if args.pivot == "bottom-center":
        shift = Vector(
            (
                (mn_bl.x + mx_bl.x) * 0.5,
                (mn_bl.y + mx_bl.y) * 0.5,
                mn_bl.z,
            )
        )
    elif args.pivot == "center":
        shift = (mn_bl + mx_bl) * 0.5

    if shift.length > 1e-9:
        for obj in meshes:
            for v in obj.data.vertices:
                v.co -= shift
            obj.data.update()

    # Re-apply transforms & reset rotation mode cleanly
    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Hygiene: remove loose vertices, recalculate outward normals, ensure UVs if textured
    for obj in meshes:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        loose = [v for v in bm.verts if not v.link_faces]
        for v in loose:
            bm.verts.remove(v)
        if len(bm.faces) > 0:
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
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

    kit.export_glb(args.output, meshes)

    mn_y, mx_y, sz_y = kit.get_world_bounds_yup(meshes)
    summary = (
        f"pass\n\nNormalized `{args.input.name}` -> `{args.output.name}` "
        f"(pivot={args.pivot}, size_yup={sz_y}, resized_images={len(resized_imgs)})."
    )
    _write_check(args.out_check, summary)
    print(summary.splitlines()[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
