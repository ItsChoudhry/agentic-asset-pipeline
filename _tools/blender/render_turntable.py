#!/usr/bin/env python3
"""Render 8-view 3D turntable + matcap + wireframe and composite labeled contact_sheet.png."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def _run_composite_mode(argv: list[str]) -> int:
    """Pillow-only compositing entrypoint invoked via <repo_root>/.venv/bin/python."""
    from PIL import Image, ImageDraw, ImageFont

    parser = argparse.ArgumentParser(description="Composite turntable tiles via Pillow.")
    parser.add_argument("--_composite", action="store_true")
    parser.add_argument("--tiles-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--concept", type=Path, default=None)
    parser.add_argument("--stats-json", type=str, default="{}")
    args = parser.parse_args(argv)

    tiles: list[dict[str, str]] = json.loads(args.tiles_json.read_text(encoding="utf-8"))
    stats: dict[str, Any] = json.loads(args.stats_json)

    tile_sz = args.tile_size
    pad = 8
    label_h = 22
    header_h = 34
    cols = 3
    extra_tiles = tiles[8:]
    base_slots = 9  # 8 standard tiles + 9th concept/stats tile
    total_slots = base_slots + len(extra_tiles)
    rows = max(3, math.ceil(total_slots / float(cols)))

    cell_w = tile_sz
    cell_h = tile_sz + label_h
    sheet_w = pad + cols * (cell_w + pad)
    sheet_h = header_h + pad + rows * (cell_h + pad)

    canvas = Image.new("RGB", (sheet_w, sheet_h), (24, 26, 30))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    title = (
        f"3D Contact Sheet | {stats.get('name', 'asset')} | "
        f"tris={stats.get('triangles', '?')} verts={stats.get('vertices', '?')} "
        f"size(m)={stats.get('size_yup', '?')}"
    )
    draw.text((pad, 10), title, fill=(235, 240, 245), font=font)

    for idx, item in enumerate(tiles[:8]):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + pad)
        y0 = header_h + pad + r * (cell_h + pad)

        tile_path = Path(item["path"])
        if tile_path.is_file():
            with Image.open(tile_path) as im:
                im_rgb = im.convert("RGB").resize((tile_sz, tile_sz), Image.Resampling.LANCZOS)
                canvas.paste(im_rgb, (x0, y0))
        draw.rectangle([x0, y0 + tile_sz, x0 + cell_w - 1, y0 + cell_h - 1], fill=(38, 42, 48))
        draw.text((x0 + 6, y0 + tile_sz + 5), item["label"], fill=(225, 230, 235), font=font)

    # 9th cell: concept image or stats card
    idx = 8
    r = idx // cols
    c = idx % cols
    x0 = pad + c * (cell_w + pad)
    y0 = header_h + pad + r * (cell_h + pad)
    if args.concept is not None and args.concept.is_file():
        with Image.open(args.concept) as cim:
            cim_rgb = cim.convert("RGB")
            cim_rgb.thumbnail((tile_sz, tile_sz), Image.Resampling.LANCZOS)
            bg = Image.new("RGB", (tile_sz, tile_sz), (32, 34, 38))
            ox = (tile_sz - cim_rgb.width) // 2
            oy = (tile_sz - cim_rgb.height) // 2
            bg.paste(cim_rgb, (ox, oy))
            canvas.paste(bg, (x0, y0))
        lbl = "Concept Reference"
    else:
        draw.rectangle([x0, y0, x0 + tile_sz - 1, y0 + tile_sz - 1], fill=(32, 35, 41))
        lines = [
            "Asset Summary",
            f"Meshes: {stats.get('meshes', 0)}",
            f"Triangles: {stats.get('triangles', 0)}",
            f"Vertices: {stats.get('vertices', 0)}",
            f"Materials: {stats.get('materials', 0)}",
            f"Size Y-up (m):",
            f"  {stats.get('size_yup', [])}",
            f"Grid: 1.0m floor square",
        ]
        for li, ln in enumerate(lines):
            draw.text((x0 + 12, y0 + 16 + li * 20), ln, fill=(210, 218, 226), font=font)
        lbl = "Stats / 1m Scale"
    draw.rectangle([x0, y0 + tile_sz, x0 + cell_w - 1, y0 + cell_h - 1], fill=(38, 42, 48))
    draw.text((x0 + 6, y0 + tile_sz + 5), lbl, fill=(225, 230, 235), font=font)

    # Optional extra close-up tiles (Row 4+: e.g. 1:1 Face/Hair Front, 3/4, Matcap)
    for e_i, item in enumerate(extra_tiles):
        slot_idx = 9 + e_i
        er = slot_idx // cols
        ec = slot_idx % cols
        ex0 = pad + ec * (cell_w + pad)
        ey0 = header_h + pad + er * (cell_h + pad)
        tile_path = Path(item["path"])
        if tile_path.is_file():
            with Image.open(tile_path) as im:
                im_rgb = im.convert("RGB").resize((tile_sz, tile_sz), Image.Resampling.LANCZOS)
                canvas.paste(im_rgb, (ex0, ey0))
        draw.rectangle([ex0, ey0 + tile_sz, ex0 + cell_w - 1, ey0 + cell_h - 1], fill=(46, 36, 48))
        draw.text((ex0 + 6, ey0 + tile_sz + 5), item["label"], fill=(245, 230, 210), font=font)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out, format="PNG")
    return 0


def _blender_main() -> int:
    import bmesh
    import bpy
    from mathutils import Vector

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import kit  # noqa: E402

    parser = argparse.ArgumentParser(
        description="Render 6 turntable views + matcap + wireframe and composite contact_sheet.png."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input .glb path")
    parser.add_argument("--out", type=Path, required=True, help="Output contact_sheet.png path")
    parser.add_argument(
        "--preview-out",
        type=Path,
        default=None,
        help="Optional path to copy the 3/4 hero render as preview.png",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=256,
        help="Square render resolution per view tile (default: 256)",
    )
    parser.add_argument(
        "--concept",
        type=Path,
        default=None,
        help="Optional 01_brief/concept.png to include in the contact sheet",
    )
    parser.add_argument(
        "--head-closeup",
        action="store_true",
        help="Force Row 4 1:1 Head/Face/Hair close-up inspection tiles (auto-enabled on high-poly humanoid characters)",
    )
    args = parser.parse_args(kit.parse_blender_argv())

    if not args.input.is_file():
        print(f"fail: missing input GLB {args.input}", file=sys.stderr)
        return 1

    kit.clear_scene()
    try:
        bpy.ops.import_scene.gltf(
            filepath=str(args.input),
            import_pack_images=True,
            import_shading="NORMALS",
            disable_bone_shape=True,
        )
    except Exception as exc:
        print(f"fail: could not import GLB ({exc})", file=sys.stderr)
        return 1

    # Remove any glTF_not_exported custom bone-shape helpers (e.g. Icosphere)
    not_exported_col = bpy.data.collections.get("glTF_not_exported")
    if not_exported_col is not None:
        for helper_obj in list(not_exported_col.all_objects):
            bpy.data.objects.remove(helper_obj, do_unlink=True)
        bpy.data.collections.remove(not_exported_col)

    for obj in list(bpy.context.scene.objects):
        if obj.type in ("ARMATURE", "EMPTY"):
            obj.hide_render = True

    meshes = kit.get_mesh_objects()
    if not meshes:
        print("fail: no mesh objects in input GLB", file=sys.stderr)
        return 1

    # Sync Principled BSDF Base Color -> material.diffuse_color so Workbench shows untextured colors
    for obj in meshes:
        if obj.data is None:
            continue
        for mat in obj.data.materials:
            if mat is None or not mat.use_nodes or mat.node_tree is None:
                continue
            for node in mat.node_tree.nodes:
                if node.type == "BSDF_PRINCIPLED" and "Base Color" in node.inputs:
                    col = node.inputs["Base Color"].default_value
                    mat.diffuse_color = (col[0], col[1], col[2], col[3])
                    break

    mn_bl, mx_bl, sz_bl = kit.get_world_bounds_blender(meshes)
    center = (mn_bl + mx_bl) * 0.5
    radius = max(sz_bl.length * 0.5, 0.25)

    mn_y, mx_y, sz_y = kit.get_world_bounds_yup(meshes)
    total_tris = sum(
        max(0, len(p.vertices) - 2)
        for o in meshes
        if o.data is not None
        for p in o.data.polygons
    )
    total_verts = sum(len(o.data.vertices) for o in meshes if o.data is not None)
    unique_mats = {
        m for o in meshes if o.data is not None for m in o.data.materials if m is not None
    }

    # Build a subtle 1-meter floor scale grid at Z = -0.002
    grid_mesh = bpy.data.meshes.new("ScaleGridMesh")
    bm = bmesh.new()
    extent = max(1.5, math.ceil(max(abs(mn_bl.x), abs(mx_bl.x), abs(mn_bl.y), abs(mx_bl.y)) + 0.5))
    extent_i = int(extent)
    step = 0.5
    half_w = 0.006
    z_pos = -0.002

    def _add_strip(x0: float, y0: float, x1: float, y1: float, mat_idx: int) -> None:
        v1 = bm.verts.new((x0, y0, z_pos))
        v2 = bm.verts.new((x1, y0, z_pos))
        v3 = bm.verts.new((x1, y1, z_pos))
        v4 = bm.verts.new((x0, y1, z_pos))
        f = bm.faces.new((v1, v2, v3, v4))
        f.material_index = mat_idx

    coord = -float(extent_i)
    while coord <= float(extent_i) + 1e-5:
        is_major = abs(coord - round(coord)) < 1e-4
        w = half_w * (1.6 if is_major else 0.8)
        m_idx = 1 if abs(abs(coord) - 0.5) < 1e-4 else 0
        _add_strip(-extent_i, coord - w, extent_i, coord + w, m_idx)
        _add_strip(coord - w, -extent_i, coord + w, extent_i, m_idx)
        coord += step

    bm.to_mesh(grid_mesh)
    bm.free()

    grid_mat_minor = bpy.data.materials.new("GridMinor")
    grid_mat_minor.diffuse_color = (0.32, 0.34, 0.38, 1.0)
    grid_mat_major = bpy.data.materials.new("GridMajor1m")
    grid_mat_major.diffuse_color = (0.28, 0.52, 0.78, 1.0)
    grid_mesh.materials.append(grid_mat_minor)
    grid_mesh.materials.append(grid_mat_major)

    grid_obj = bpy.data.objects.new("ScaleGrid", grid_mesh)
    bpy.context.scene.collection.objects.link(grid_obj)

    # Target empty & camera
    target_empty = bpy.data.objects.new("TurntableTarget", None)
    target_empty.location = center
    bpy.context.scene.collection.objects.link(target_empty)

    cam_data = bpy.data.cameras.new("TurntableCam")
    cam_data.lens = 50.0
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.01
    cam_data.clip_end = 1000.0
    cam_obj = bpy.data.objects.new("TurntableCam", cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)

    track = cam_obj.constraints.new(type="TRACK_TO")
    track.target = target_empty
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"

    scene = bpy.context.scene
    scene.camera = cam_obj
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = args.tile_size
    scene.render.resolution_y = args.tile_size
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    shading = scene.display.shading
    shading.light = "STUDIO"
    shading.color_type = "TEXTURE"
    shading.background_type = "VIEWPORT"
    shading.background_color = (0.16, 0.17, 0.20)
    shading.show_cavity = False

    # Sync Principled BSDF Roughness/Metallic onto Workbench viewport material properties
    # so matte cloth doesn't render with Workbench's default 0.4 plastic sheen.
    for mat in bpy.data.materials:
        if mat is None or not getattr(mat, "node_tree", None):
            continue
        bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        r_in = bsdf.inputs.get("Roughness")
        m_in = bsdf.inputs.get("Metallic")
        if r_in is not None:
            if not r_in.is_linked:
                mat.roughness = float(r_in.default_value)
            else:
                # Sample mean Green (roughness) & Blue (metallic) if ORM image texture is linked
                src_node = r_in.links[0].from_node
                img_node = src_node if src_node.type == "TEX_IMAGE" else None
                if img_node is None and src_node.type in ("SEPARATE_COLOR", "SEPRGB"):
                    c_in = src_node.inputs[0]
                    if c_in.is_linked and c_in.links[0].from_node.type == "TEX_IMAGE":
                        img_node = c_in.links[0].from_node
                if img_node is not None and img_node.image is not None:
                    px = img_node.image.pixels
                    n_floats = len(px)
                    if n_floats >= 4:
                        import numpy as np
                        arr = np.empty(n_floats, dtype=np.float32)
                        px.foreach_get(arr)
                        rgba = arr.reshape((-1, 4))
                        step = max(1, len(rgba) // 512)
                        sample = rgba[::step]
                        mat.roughness = float(sample[:, 1].mean())
                        mat.metallic = float(sample[:, 2].mean())
        if m_in is not None and not m_in.is_linked:
            mat.metallic = float(m_in.default_value)

    dist = radius * 3.1 + 0.35
    views = [
        ("front", "Front (+Z)", Vector((0.0, -1.0, 0.08)).normalized()),
        ("back", "Back (-Z)", Vector((0.0, 1.0, 0.08)).normalized()),
        ("left", "Left (-X)", Vector((-1.0, 0.0, 0.08)).normalized()),
        ("right", "Right (+X)", Vector((1.0, 0.0, 0.08)).normalized()),
        ("top", "Top (+Y)", Vector((0.0, -0.02, 1.0)).normalized()),
        ("hero", "3/4 Hero", Vector((0.75, -0.85, 0.55)).normalized()),
    ]

    with tempfile.TemporaryDirectory(prefix="af_turntable_") as tmp_str:
        tmp_dir = Path(tmp_str)
        tiles_manifest: list[dict[str, str]] = []

        # Render 6 textured views
        for key, label, direction in views:
            cam_obj.location = center + direction * dist
            out_png = tmp_dir / f"{key}.png"
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)
            tiles_manifest.append({"label": label, "path": str(out_png)})
            if key == "hero" and args.preview_out is not None:
                args.preview_out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(out_png, args.preview_out)

        # Render clay/matcap normal view at 3/4 hero angle
        hero_dir = Vector((0.75, -0.85, 0.55)).normalized()
        cam_obj.location = center + hero_dir * dist
        shading.light = "MATCAP"
        shading.studio_light = "check_normal+y.exr"
        shading.color_type = "SINGLE"
        shading.single_color = (0.85, 0.85, 0.85)
        matcap_png = tmp_dir / "matcap.png"
        scene.render.filepath = str(matcap_png)
        bpy.ops.render.render(write_still=True)
        tiles_manifest.append({"label": "Matcap Normal", "path": str(matcap_png)})

        # Render wireframe view at 3/4 hero angle using duplicate meshes with Wireframe modifier
        shading.light = "FLAT"
        shading.color_type = "MATERIAL"
        wire_base_mat = bpy.data.materials.new("WireBase")
        wire_base_mat.diffuse_color = (0.82, 0.84, 0.86, 1.0)
        wire_edge_mat = bpy.data.materials.new("WireEdge")
        wire_edge_mat.diffuse_color = (0.06, 0.08, 0.12, 1.0)

        wire_objs: list[bpy.types.Object] = []
        for obj in meshes:
            wobj = obj.copy()
            wobj.data = obj.data.copy()
            wobj.hide_render = False
            obj.hide_render = True
            wobj.data.materials.clear()
            wobj.data.materials.append(wire_base_mat)
            wobj.data.materials.append(wire_edge_mat)
            mod = wobj.modifiers.new(name="Wireframe", type="WIREFRAME")
            mod.use_even_offset = False
            mod.thickness = max(0.0008, radius * (0.0025 if total_tris > 8000 else 0.010))
            mod.use_replace = False
            mod.material_offset = 1
            bpy.context.scene.collection.objects.link(wobj)
            wire_objs.append(wobj)

        wire_png = tmp_dir / "wireframe.png"
        scene.render.filepath = str(wire_png)
        bpy.ops.render.render(write_still=True)
        tiles_manifest.append({"label": "Wireframe", "path": str(wire_png)})

        for wobj in wire_objs:
            bpy.data.objects.remove(wobj, do_unlink=True)
        for obj in meshes:
            obj.hide_render = False

        # Mandatory 1:1 Head/Face/Hair Close-Up Row for high-poly full-body humanoid characters
        is_tall_char = (
            sz_y[1] >= 1.55 * max(sz_y[0], sz_y[2], 1e-4)
            and total_tris >= 2500
        )
        if args.head_closeup or is_tall_char:
            # Frame the actual face + helmet brow (works for both tall humanoids and chibi proportions!)
            arm_objs = kit.get_armature_objects()
            head_z_bl = mn_bl.z + sz_bl.z * (0.87 if is_tall_char else 0.76)
            head_dist = max(sz_bl.z * (0.34 if is_tall_char else 0.48), 0.35)
            if arm_objs:
                h_bone = arm_objs[0].data.bones.get("head")
                if h_bone is not None:
                    amw = arm_objs[0].matrix_world
                    hz0 = float((amw @ h_bone.head_local).z)
                    hz1 = float((amw @ h_bone.tail_local).z)
                    # Center camera on full face band (chin/mouth/tusks + nose + eyes + helmet brow)
                    crown_z = float(mx_bl.z)
                    head_span = max(crown_z - hz0, 0.25)
                    face_z = hz0 + 0.26 * head_span
                    head_z_bl = max(mn_bl.z + sz_bl.z * 0.55, min(crown_z - 0.14, face_z))
                    head_dist = max(head_span * 1.48, sz_bl.z * 0.48, 0.45)
            head_center = Vector((center.x, center.y, head_z_bl))
            target_empty.location = head_center

            shading.light = "STUDIO"
            shading.color_type = "TEXTURE"
            for h_key, h_lbl, h_dir in (
                ("head_front", "1:1 Face/Hair Front", Vector((0.0, -1.0, 0.05)).normalized()),
                ("head_34", "1:1 Face/Hair 3/4", Vector((0.55, -0.82, 0.14)).normalized()),
            ):
                cam_obj.location = head_center + h_dir * head_dist
                out_h = tmp_dir / f"{h_key}.png"
                scene.render.filepath = str(out_h)
                bpy.ops.render.render(write_still=True)
                tiles_manifest.append({"label": h_lbl, "path": str(out_h)})

            shading.light = "MATCAP"
            shading.studio_light = "check_normal+y.exr"
            shading.color_type = "SINGLE"
            shading.single_color = (0.85, 0.85, 0.85)
            cam_obj.location = head_center + Vector((0.35, -0.92, 0.10)).normalized() * head_dist
            out_hm = tmp_dir / "head_matcap.png"
            scene.render.filepath = str(out_hm)
            bpy.ops.render.render(write_still=True)
            tiles_manifest.append({"label": "1:1 Face/Hair Matcap", "path": str(out_hm)})
            target_empty.location = center

        tiles_json = tmp_dir / "tiles.json"
        tiles_json.write_text(json.dumps(tiles_manifest), encoding="utf-8")

        stats_payload = {
            "name": args.input.stem,
            "meshes": len(meshes),
            "triangles": total_tris,
            "vertices": total_verts,
            "materials": len(unique_mats),
            "size_yup": sz_y,
        }

        repo_root = kit.find_repo_root()
        venv_py = repo_root / ".venv" / "bin" / "python"
        py_exec = str(venv_py) if venv_py.is_file() else sys.executable
        cmd = [
            py_exec,
            str(Path(__file__).resolve()),
            "--_composite",
            "--tiles-json",
            str(tiles_json),
            "--out",
            str(args.out),
            "--tile-size",
            str(args.tile_size),
            "--stats-json",
            json.dumps(stats_payload),
        ]
        if args.concept is not None and args.concept.is_file():
            cmd.extend(["--concept", str(args.concept)])

        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(
                f"fail: Pillow compositing failed (rc={proc.returncode}): {proc.stderr}",
                file=sys.stderr,
            )
            return 1

    print(f"pass: rendered contact sheet -> {args.out}")
    return 0


if __name__ == "__main__":
    if "--_composite" in sys.argv:
        sys.exit(_run_composite_mode(sys.argv[1:]))
    sys.exit(_blender_main())
