#!/usr/bin/env python3
"""Reusable Blender 5.3 headless helpers for the Asset Factory 3D pipeline."""

from __future__ import annotations

import argparse
import math
import sys
import tomllib
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Vector


def find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "_shared" / "profiles").is_dir():
            return parent
    return here.parent.parent.parent


def load_profile(profile_name: str, repo_root: Path | None = None) -> dict[str, Any]:
    root = repo_root or find_repo_root()
    profile_path = root / "_shared" / "profiles" / f"{profile_name}.toml"
    if not profile_path.is_file():
        raise FileNotFoundError(f"Profile not found: {profile_path}")
    with profile_path.open("rb") as f:
        return tomllib.load(f)


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if not val:
        return ""
    if (val.startswith('"') and val.endswith('"')) or (
        val.startswith("'") and val.endswith("'")
    ):
        return val[1:-1]
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~"):
        return None
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item) for item in inner.split(",")]
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def parse_yaml_frontmatter(md_path: Path) -> dict[str, Any]:
    """Parse minimal YAML frontmatter from a Markdown file using stdlib only."""
    if not md_path.is_file():
        return {}
    text = md_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}

    result: dict[str, Any] = {}
    current_dict_key: str | None = None
    for raw_line in lines[1:end_idx]:
        # Strip inline comment outside quotes
        line = raw_line
        in_quote = False
        quote_ch = ""
        for i, ch in enumerate(raw_line):
            if ch in ('"', "'"):
                if not in_quote:
                    in_quote = True
                    quote_ch = ch
                elif quote_ch == ch:
                    in_quote = False
            elif ch == "#" and not in_quote and (i == 0 or raw_line[i - 1].isspace()):
                line = raw_line[:i]
                break
        if not line.strip():
            continue
        if line.startswith((" ", "\t")) and current_dict_key is not None:
            stripped = line.strip()
            if stripped.startswith("- "):
                if not isinstance(result[current_dict_key], list):
                    result[current_dict_key] = []
                result[current_dict_key].append(_parse_scalar(stripped[2:]))
            elif ":" in stripped:
                k, v = stripped.split(":", 1)
                if not isinstance(result[current_dict_key], dict):
                    result[current_dict_key] = {}
                result[current_dict_key][k.strip()] = _parse_scalar(v)
            continue

        current_dict_key = None
        if ":" not in line:
            continue
        key, val_part = line.split(":", 1)
        key = key.strip()
        val_stripped = val_part.strip()
        if not val_stripped:
            result[key] = {}
            current_dict_key = key
        else:
            result[key] = _parse_scalar(val_stripped)
    return result


def parse_blender_argv(argv: list[str] | None = None) -> list[str]:
    raw = sys.argv[1:] if argv is None else argv
    if "--" in raw:
        return raw[raw.index("--") + 1 :]
    return raw


def clear_scene() -> None:
    """Reset Blender to an empty scene without default Cube/Camera/Light."""
    bpy.ops.wm.read_factory_settings(use_empty=True)


def get_mesh_objects(scene: bpy.types.Scene | None = None) -> list[bpy.types.Object]:
    sc = scene or bpy.context.scene
    return [obj for obj in sc.objects if obj.type == "MESH"]


def create_pbr_material(
    name: str,
    base_color: tuple[float, float, float, float] = (0.8, 0.8, 0.8, 1.0),
    metallic: float = 0.0,
    roughness: float = 0.5,
    specular_ior_level: float = 0.5,
    emission_color: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
    image_path: str | Path | None = None,
) -> bpy.types.Material:
    """Create a Blender 5.3 Principled BSDF material with optional packed texture."""
    mat = bpy.data.materials.new(name=name)
    if not mat.use_nodes:
        mat.use_nodes = True
    nt = mat.node_tree
    bsdf = None
    for node in nt.nodes:
        if node.type == "BSDF_PRINCIPLED":
            bsdf = node
            break
    if bsdf is None:
        nt.nodes.clear()
        bsdf = nt.nodes.new(type="ShaderNodeBsdfPrincipled")
        out = nt.nodes.new(type="ShaderNodeOutputMaterial")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    if "Base Color" in bsdf.inputs:
        bsdf.inputs["Base Color"].default_value = base_color
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = float(metallic)
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = float(roughness)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(specular_ior_level)
    if emission_color is not None and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = emission_color
    if "Emission Strength" in bsdf.inputs:
        bsdf.inputs["Emission Strength"].default_value = float(emission_strength)

    if image_path is not None:
        img_path = Path(image_path)
        img = bpy.data.images.load(str(img_path), check_existing=True)
        img.pack()
        tex_node = nt.nodes.new(type="ShaderNodeTexImage")
        tex_node.image = img
        nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])

    return mat


def ensure_uv_box_project(obj: bpy.types.Object, uv_name: str = "UVMap") -> None:
    """Pure bmesh cubic/box UV projection in [0, 1] (100% headless-safe)."""
    if obj.type != "MESH" or obj.data is None:
        return
    mesh = obj.data
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    uv_layer = bm.loops.layers.uv.get(uv_name) or bm.loops.layers.uv.new(uv_name)

    if len(bm.verts) == 0 or len(bm.faces) == 0:
        bm.to_mesh(mesh)
        bm.free()
        return

    coords = [v.co for v in bm.verts]
    min_x = min(c.x for c in coords)
    max_x = max(c.x for c in coords)
    min_y = min(c.y for c in coords)
    max_y = max(c.y for c in coords)
    min_z = min(c.z for c in coords)
    max_z = max(c.z for c in coords)
    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)
    span_z = max(max_z - min_z, 1e-6)

    for face in bm.faces:
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        if ax >= ay and ax >= az:
            cell = (0, 0) if n.x >= 0 else (0, 1)
            for loop in face.loops:
                co = loop.vert.co
                u_loc = (co.y - min_y) / span_y
                v_loc = (co.z - min_z) / span_z
                u = (cell[0] + 0.05 + 0.90 * u_loc) / 3.0
                v = (cell[1] + 0.05 + 0.90 * v_loc) / 2.0
                loop[uv_layer].uv = (u, v)
        elif ay >= ax and ay >= az:
            cell = (1, 0) if n.y >= 0 else (1, 1)
            for loop in face.loops:
                co = loop.vert.co
                u_loc = (co.x - min_x) / span_x
                v_loc = (co.z - min_z) / span_z
                u = (cell[0] + 0.05 + 0.90 * u_loc) / 3.0
                v = (cell[1] + 0.05 + 0.90 * v_loc) / 2.0
                loop[uv_layer].uv = (u, v)
        else:
            cell = (2, 0) if n.z >= 0 else (2, 1)
            for loop in face.loops:
                co = loop.vert.co
                u_loc = (co.x - min_x) / span_x
                v_loc = (co.y - min_y) / span_y
                u = (cell[0] + 0.05 + 0.90 * u_loc) / 3.0
                v = (cell[1] + 0.05 + 0.90 * v_loc) / 2.0
                loop[uv_layer].uv = (u, v)

    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


def smart_uv_project(obj: bpy.types.Object, uv_name: str = "UVMap") -> None:
    """Alias for deterministic headless box UV projection."""
    ensure_uv_box_project(obj, uv_name=uv_name)


def get_world_bounds_blender(
    objects: list[bpy.types.Object],
) -> tuple[Vector, Vector, Vector]:
    """Compute world-space AABB in Blender's Z-up coordinate system."""
    pts: list[Vector] = []
    for obj in objects:
        if obj.type != "MESH" or obj.data is None:
            continue
        mw = obj.matrix_world
        for v in obj.data.vertices:
            pts.append(mw @ v.co)
    if not pts:
        z = Vector((0.0, 0.0, 0.0))
        return z, z.copy(), z.copy()
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return mn, mx, mx - mn


def get_world_bounds_yup(
    objects: list[bpy.types.Object],
) -> tuple[list[float], list[float], list[float]]:
    """Compute world-space AABB in glTF +Y-up meters: (x, z, -y) from Blender (x, y, z)."""
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    for obj in objects:
        if obj.type != "MESH" or obj.data is None:
            continue
        mw = obj.matrix_world
        for v in obj.data.vertices:
            w = mw @ v.co
            if not (math.isfinite(w.x) and math.isfinite(w.y) and math.isfinite(w.z)):
                continue
            xs.append(w.x)
            ys.append(w.z)
            zs.append(-w.y)
    if not xs:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    mn = [round(min(xs), 6), round(min(ys), 6), round(min(zs), 6)]
    mx = [round(max(xs), 6), round(max(ys), 6), round(max(zs), 6)]
    sz = [round(mx[0] - mn[0], 6), round(mx[1] - mn[1], 6), round(mx[2] - mn[2], 6)]
    return mn, mx, sz


def import_glb(filepath: str | Path) -> None:
    bpy.ops.import_scene.gltf(
        filepath=str(filepath),
        import_pack_images=True,
        import_shading="NORMALS",
    )


def export_glb(
    filepath: str | Path,
    objects: list[bpy.types.Object] | None = None,
) -> None:
    """Export scene or specified objects as Raylib-compatible GLB in Blender 5.3."""
    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    use_sel = objects is not None
    if objects is not None:
        bpy.ops.object.select_all(action="DESELECT")
        for obj in objects:
            obj.select_set(True)
        if objects:
            bpy.context.view_layer.objects.active = objects[0]

    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        use_selection=use_sel,
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        export_draco_mesh_compression_enable=False,
        export_meshopt_compression_enable=False,
        export_use_gltfpack=False,
        export_use_ktx_compression=False,
        export_image_format="AUTO",
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_morph=False,
        export_animations=False,
        export_cameras=False,
        export_lights=False,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Blender 5.3 helper library for Asset Factory (also supports --demo-cube)."
    )
    parser.add_argument(
        "--demo-cube",
        type=Path,
        default=None,
        help="Optional path to write a 1m bottom-center UV-mapped demo cube GLB.",
    )
    args = parser.parse_args(parse_blender_argv(argv))
    if args.demo_cube is not None:
        clear_scene()
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.5))
        obj = bpy.context.active_object
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        mat = create_pbr_material("DemoMat", base_color=(0.75, 0.45, 0.25, 1.0), roughness=0.7)
        obj.data.materials.append(mat)
        ensure_uv_box_project(obj)
        export_glb(args.demo_cube, [obj])
    return 0


if __name__ == "__main__":
    sys.exit(main())
