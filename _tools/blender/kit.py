#!/usr/bin/env python3
"""Reusable Blender 5.3 headless helpers for the Asset Factory 3D pipeline."""

from __future__ import annotations

import argparse
import copy
import json
import math
import struct
import sys
import tomllib
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Matrix, Quaternion, Vector

_P_BLENDER_TO_YUP = Matrix.Rotation(-math.pi / 2.0, 4, "X")
_P_YUP_TO_BLENDER = Matrix.Rotation(math.pi / 2.0, 4, "X")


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


def _is_gltf_not_exported(obj: bpy.types.Object) -> bool:
    cols = list(getattr(obj, "users_collection", []))
    if not cols:
        return False
    return all(c.name == "glTF_not_exported" or c.name.startswith("glTF_not_exported") for c in cols)


def _remove_gltf_not_exported() -> None:
    for col in list(bpy.data.collections):
        if col.name == "glTF_not_exported" or col.name.startswith("glTF_not_exported"):
            for obj in list(col.objects):
                if _is_gltf_not_exported(obj):
                    bpy.data.objects.remove(obj, do_unlink=True)
                else:
                    col.objects.unlink(obj)
            if len(col.objects) == 0:
                bpy.data.collections.remove(col)


def get_mesh_objects(scene: bpy.types.Scene | None = None) -> list[bpy.types.Object]:
    sc = scene or bpy.context.scene
    return [obj for obj in sc.objects if obj.type == "MESH" and not _is_gltf_not_exported(obj)]


def get_armature_objects(scene: bpy.types.Scene | None = None) -> list[bpy.types.Object]:
    sc = scene or bpy.context.scene
    return [obj for obj in sc.objects if obj.type == "ARMATURE" and not _is_gltf_not_exported(obj)]


def get_socket_objects(scene: bpy.types.Scene | None = None) -> list[bpy.types.Object]:
    sc = scene or bpy.context.scene
    return [
        obj
        for obj in sc.objects
        if obj.type == "EMPTY" and obj.name.startswith("socket_") and not _is_gltf_not_exported(obj)
    ]


def blender_to_yup_pos(v: Vector | tuple[float, float, float] | list[float]) -> Vector:
    """Convert Blender Z-up position (x, y, z) to glTF +Y-up position (x, z, -y)."""
    return Vector((float(v[0]), float(v[2]), -float(v[1])))


def yup_to_blender_pos(v: Vector | tuple[float, float, float] | list[float]) -> Vector:
    """Convert glTF +Y-up position (x, y, z) to Blender Z-up position (x, -z, y)."""
    return Vector((float(v[0]), -float(v[2]), float(v[1])))


def blender_to_yup_mat(m: Matrix) -> Matrix:
    """Apply similarity transform P * M * P^-1 with P = R_X(-pi/2)."""
    return _P_BLENDER_TO_YUP @ m.to_4x4() @ _P_YUP_TO_BLENDER


def yup_to_blender_mat(m: Matrix) -> Matrix:
    """Apply inverse similarity transform P^-1 * M * P with P = R_X(-pi/2)."""
    return _P_YUP_TO_BLENDER @ m.to_4x4() @ _P_BLENDER_TO_YUP


def blender_to_yup_quat(
    q: Quaternion | tuple[float, float, float, float] | list[float],
) -> list[float]:
    """Convert Blender Quaternion((w, x, y, z)) to glTF [x, y, z, w] in +Y-up basis."""
    qb = q.copy() if isinstance(q, Quaternion) else Quaternion((float(q[0]), float(q[1]), float(q[2]), float(q[3])))
    qb.normalize()
    return [float(qb.x), float(qb.z), float(-qb.y), float(qb.w)]


def yup_to_blender_quat(
    q: tuple[float, float, float, float] | list[float] | Quaternion,
) -> Quaternion:
    """Convert glTF [x, y, z, w] in +Y-up basis to Blender Quaternion((w, x, y, z))."""
    if isinstance(q, Quaternion):
        qx, qy, qz, qw = q.x, q.y, q.z, q.w
    else:
        qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    qb = Quaternion((qw, qx, -qz, qy))
    qb.normalize()
    return qb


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
        disable_bone_shape=True,
    )
    _remove_gltf_not_exported()
    bpy.context.view_layer.update()


def _expand_export_selection(objects: list[bpy.types.Object]) -> list[bpy.types.Object]:
    """Include associated armatures and socket_* children so skinning/sockets are never dropped."""
    selected: list[bpy.types.Object] = []
    seen: set[int] = set()

    def _add(obj: bpy.types.Object | None) -> None:
        if obj is None or _is_gltf_not_exported(obj):
            return
        oid = obj.as_pointer()
        if oid not in seen:
            seen.add(oid)
            selected.append(obj)

    for obj in objects:
        _add(obj)

    # Pull in parent armatures and Armature modifier target armatures
    changed = True
    while changed:
        changed = False
        for obj in list(selected):
            if obj.parent is not None and obj.parent.type == "ARMATURE":
                if obj.parent.as_pointer() not in seen:
                    _add(obj.parent)
                    changed = True
            for mod in getattr(obj, "modifiers", ()):
                if mod.type == "ARMATURE" and getattr(mod, "object", None) is not None:
                    if mod.object.as_pointer() not in seen:
                        _add(mod.object)
                        changed = True
        # Pull in socket_* Empty children of selected armatures/meshes
        for cand in bpy.context.scene.objects:
            if (
                cand.type == "EMPTY"
                and cand.name.startswith("socket_")
                and not _is_gltf_not_exported(cand)
                and cand.parent is not None
                and cand.parent.as_pointer() in seen
                and cand.as_pointer() not in seen
            ):
                _add(cand)
                changed = True

    return selected


def _fix_glb_quaternion_continuity(out_path: Path) -> bool:
    """Enforce hemisphere continuity on LINEAR rotation samplers in an exported GLB."""
    glb_magic = 0x46546C67
    chunk_json = 0x4E4F534A
    chunk_bin = 0x004E4942

    data = out_path.read_bytes()
    if len(data) < 20:
        return False
    magic, version, declared_len = struct.unpack("<III", data[:12])
    if magic != glb_magic or version != 2 or declared_len != len(data):
        return False

    c0_len, c0_type = struct.unpack("<II", data[12:20])
    if c0_type != chunk_json or 20 + c0_len > len(data):
        return False
    gltf_json = json.loads(data[20 : 20 + c0_len].decode("utf-8"))
    if not isinstance(gltf_json, dict):
        return False

    bin_blob: bytes | None = None
    extra_chunks: list[tuple[int, bytes]] = []
    offset = 20 + c0_len
    while offset + 8 <= len(data):
        c_len, c_type = struct.unpack("<II", data[offset : offset + 8])
        c_end = offset + 8 + c_len
        if c_end > len(data):
            return False
        payload = data[offset + 8 : c_end]
        if c_type == chunk_bin and bin_blob is None:
            bin_blob = payload
        else:
            extra_chunks.append((c_type, payload))
        offset = c_end

    if bin_blob is None:
        return False

    animations = gltf_json.get("animations") or []
    accessors = gltf_json.get("accessors") or []
    buffer_views = gltf_json.get("bufferViews") or []
    buffers = gltf_json.get("buffers") or []
    if not animations or not accessors or not buffer_views or not buffers:
        return False
    if buffers[0].get("uri") is not None:
        return False

    # Count accessor references across all animation samplers so any shared output accessor can be cloned safely
    acc_ref_count: dict[int, int] = {}
    for anim in animations:
        for samp in anim.get("samplers") or []:
            for key in ("input", "output"):
                idx = samp.get(key)
                if isinstance(idx, int):
                    acc_ref_count[idx] = acc_ref_count.get(idx, 0) + 1

    bin_buf = bytearray(bin_blob)
    any_modified = False
    processed_acc: set[int] = set()

    for anim in animations:
        samplers = anim.get("samplers") or []
        for ch in anim.get("channels") or []:
            target = ch.get("target") or {}
            if target.get("path") != "rotation":
                continue
            s_idx = ch.get("sampler")
            if not isinstance(s_idx, int) or not (0 <= s_idx < len(samplers)):
                continue
            samp = samplers[s_idx]
            if samp.get("interpolation", "LINEAR") != "LINEAR":
                continue
            acc_idx = samp.get("output")
            if not isinstance(acc_idx, int) or not (0 <= acc_idx < len(accessors)):
                continue
            if acc_idx in processed_acc:
                continue

            acc = accessors[acc_idx]
            if int(acc.get("componentType", 0)) != 5126 or acc.get("type") != "VEC4":
                continue
            count = int(acc.get("count", 0))
            if count < 2:
                continue
            bv_idx = acc.get("bufferView")
            if not isinstance(bv_idx, int) or not (0 <= bv_idx < len(buffer_views)):
                continue
            bv = buffer_views[bv_idx]
            if int(bv.get("buffer", 0)) != 0:
                continue

            elem_size = 16  # 4 * float32
            stride = int(bv.get("byteStride") or elem_size)
            if stride < elem_size:
                continue
            base_offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
            if base_offset + (count - 1) * stride + elem_size > len(bin_buf):
                continue

            # If this output accessor is shared by multiple samplers, clone its data before mutating
            if acc_ref_count.get(acc_idx, 0) > 1:
                pad_len = (-len(bin_buf)) % 4
                if pad_len:
                    bin_buf.extend(b"\x00" * pad_len)
                new_bv_offset = len(bin_buf)
                cloned = bytearray(count * elem_size)
                for k in range(count):
                    vals = struct.unpack_from("<4f", bin_buf, base_offset + k * stride)
                    struct.pack_into("<4f", cloned, k * elem_size, *vals)
                bin_buf.extend(cloned)
                new_bv_idx = len(buffer_views)
                buffer_views.append(
                    {"buffer": 0, "byteOffset": new_bv_offset, "byteLength": len(cloned)}
                )
                new_acc = copy.deepcopy(acc)
                new_acc["bufferView"] = new_bv_idx
                new_acc.pop("byteOffset", None)
                new_acc_idx = len(accessors)
                accessors.append(new_acc)
                samp["output"] = new_acc_idx
                acc_ref_count[acc_idx] -= 1
                acc_ref_count[new_acc_idx] = 1
                acc = new_acc
                acc_idx = new_acc_idx
                base_offset = new_bv_offset
                stride = elem_size

            processed_acc.add(acc_idx)
            acc_modified = False
            prev = struct.unpack_from("<4f", bin_buf, base_offset)
            for k in range(1, count):
                off = base_offset + k * stride
                cur = struct.unpack_from("<4f", bin_buf, off)
                dot = prev[0] * cur[0] + prev[1] * cur[1] + prev[2] * cur[2] + prev[3] * cur[3]
                if dot < 0.0:
                    cur = (-cur[0], -cur[1], -cur[2], -cur[3])
                    struct.pack_into("<4f", bin_buf, off, *cur)
                    acc_modified = True
                    any_modified = True
                prev = cur

            if acc_modified:
                if "min" in acc or "max" in acc:
                    mins = [float("inf")] * 4
                    maxs = [float("-inf")] * 4
                    for k in range(count):
                        q = struct.unpack_from("<4f", bin_buf, base_offset + k * stride)
                        for c in range(4):
                            if q[c] < mins[c]:
                                mins[c] = float(q[c])
                            if q[c] > maxs[c]:
                                maxs[c] = float(q[c])
                    if "min" in acc:
                        acc["min"] = mins
                    if "max" in acc:
                        acc["max"] = maxs

    if not any_modified:
        return False

    bin_pad = (-len(bin_buf)) % 4
    if bin_pad:
        bin_buf.extend(b"\x00" * bin_pad)
    buffers[0]["byteLength"] = len(bin_buf)

    json_bytes = json.dumps(gltf_json, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    json_pad = (-len(json_bytes)) % 4
    json_padded = json_bytes + (b" " * json_pad)

    chunks = struct.pack("<II", len(json_padded), chunk_json) + json_padded
    chunks += struct.pack("<II", len(bin_buf), chunk_bin) + bytes(bin_buf)
    for c_type, payload in extra_chunks:
        c_pad = (-len(payload)) % 4
        padded = payload + (b"\x00" * c_pad)
        chunks += struct.pack("<II", len(padded), c_type) + padded

    total_len = 12 + len(chunks)
    out_path.write_bytes(struct.pack("<III", glb_magic, 2, total_len) + chunks)
    return True


def export_glb(
    filepath: str | Path,
    objects: list[bpy.types.Object] | None = None,
    rigged: bool | None = None,
    export_animations: bool = False,
    animation_mode: str = "ACTIONS",
) -> None:
    """Export scene or specified objects as Raylib-compatible GLB in Blender 5.3."""
    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _remove_gltf_not_exported()

    if bpy.context.active_object is not None and bpy.context.active_object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")

    use_sel = objects is not None
    if objects is not None:
        export_objs = _expand_export_selection(list(objects))
        bpy.ops.object.select_all(action="DESELECT")
        for obj in export_objs:
            obj.select_set(True)
        if export_objs:
            bpy.context.view_layer.objects.active = export_objs[0]
    else:
        export_objs = [o for o in bpy.context.scene.objects if not _is_gltf_not_exported(o)]

    if rigged is None:
        rigged = any(o.type == "ARMATURE" for o in export_objs) or any(
            m.type == "ARMATURE" and getattr(m, "object", None) is not None
            for o in export_objs
            if o.type == "MESH"
            for m in o.modifiers
        )

    if export_animations:
        for obj in export_objs:
            ad = getattr(obj, "animation_data", None)
            if ad is None:
                continue
            if ad.action is not None:
                ad.action.use_fake_user = True
            for track in getattr(ad, "nla_tracks", ()):
                for strip in getattr(track, "strips", ()):
                    if strip.action is not None:
                        strip.action.use_fake_user = True

    common_kwargs: dict[str, Any] = {
        "filepath": str(out_path),
        "use_selection": use_sel,
        "export_format": "GLB",
        "export_yup": True,
        "export_extras": True,
        "export_vertex_color": "ACTIVE",
        "export_active_vertex_color_when_no_material": True,
        "export_draco_mesh_compression_enable": False,
        "export_meshopt_compression_enable": False,
        "export_use_gltfpack": False,
        "export_use_ktx_compression": False,
        "export_image_format": "AUTO",
        "export_texcoords": True,
        "export_normals": True,
        "export_materials": "EXPORT",
        "export_morph": False,
        "export_animations": bool(export_animations),
        "export_cameras": False,
        "export_lights": False,
    }

    if export_animations:
        common_kwargs.update(
            {
                "export_animation_mode": str(animation_mode),
                "export_frame_range": False,
                "export_anim_slide_to_zero": True,
                "export_force_sampling": True,
                "export_frame_step": 1,
                "export_sampling_interpolation_fallback": "LINEAR",
                "export_reset_pose_bones": True,
                "export_rest_position_armature": True,
                "export_optimize_animation_size": True,
                "export_optimize_animation_keep_anim_armature": True,
            }
        )
        if animation_mode == "ACTIONS":
            common_kwargs["export_anim_single_armature"] = True

    if rigged:
        common_kwargs.update(
            {
                "export_apply": False,
                "export_skins": True,
                "export_all_influences": False,
                "export_influence_nb": 4,
                "export_def_bones": True,
                "export_rest_position_armature": True,
                "export_armature_object_remove": False,
                "export_leaf_bone": False,
            }
        )
    else:
        common_kwargs.update(
            {
                "export_apply": True,
                "export_skins": False,
            }
        )

    bpy.ops.export_scene.gltf(**common_kwargs)
    if export_animations:
        _fix_glb_quaternion_continuity(out_path)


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
