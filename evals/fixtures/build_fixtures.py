#!/usr/bin/env python3
"""Deterministic generator for lightweight 3D (.glb), 2D (.png), and calibration fixtures.

Run from workspace root:
    uv run python evals/fixtures/build_fixtures.py
"""
from __future__ import annotations

import io
import json
import math
import random
import struct
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent / "generated"
CAL_DIR = OUT_DIR / "calibration"

GLB_MAGIC = 0x46546C67
GLB_VERSION = 2
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942

ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963
UNSIGNED_BYTE = 5121
UNSIGNED_SHORT = 5123
FLOAT = 5126


def make_png_bytes(width: int, height: int, seed: int = 42, mode: str = "RGBA") -> bytes:
    rng = random.Random(seed)
    img = Image.new(mode, (width, height))
    px = img.load()
    base_r, base_g, base_b = rng.randint(90, 170), rng.randint(60, 130), rng.randint(40, 90)
    for y in range(height):
        for x in range(width):
            checker = ((x // 8) + (y // 8)) % 2
            delta = 18 if checker == 0 else -18
            r = max(0, min(255, base_r + delta))
            g = max(0, min(255, base_g + delta))
            b = max(0, min(255, base_b + delta))
            if mode == "RGBA":
                px[x, y] = (r, g, b, 255)
            else:
                px[x, y] = (r, g, b)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def pack_glb(gltf: dict[str, Any], bin_blob: bytes, magic: int = GLB_MAGIC) -> bytes:
    json_bytes = json.dumps(gltf, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    bin_padded = bin_blob
    while len(bin_padded) % 4 != 0:
        bin_padded += b"\x00"

    chunks = [struct.pack("<II", len(json_bytes), CHUNK_JSON) + json_bytes]
    if len(bin_padded) > 0:
        chunks.append(struct.pack("<II", len(bin_padded), CHUNK_BIN) + bin_padded)

    total_len = 12 + sum(len(c) for c in chunks)
    header = struct.pack("<III", magic, GLB_VERSION, total_len)
    return header + b"".join(chunks)


def box_geometry(
    half_x: float = 0.5,
    min_y: float = 0.0,
    max_y: float = 1.0,
    half_z: float = 0.5,
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]], list[tuple[float, float]], list[int]]:
    """Return closed-manifold 8-vertex box geometry with outward CCW triangles."""
    positions = [
        (-half_x, min_y, -half_z),  # 0: left  bottom back
        (half_x, min_y, -half_z),   # 1: right bottom back
        (half_x, max_y, -half_z),   # 2: right top    back
        (-half_x, max_y, -half_z),  # 3: left  top    back
        (-half_x, min_y, half_z),   # 4: left  bottom front
        (half_x, min_y, half_z),    # 5: right bottom front
        (half_x, max_y, half_z),    # 6: right top    front
        (-half_x, max_y, half_z),   # 7: left  top    front
    ]
    cy = 0.5 * (min_y + max_y)
    normals = []
    uvs = []
    for x, y, z in positions:
        nx, ny, nz = x, y - cy, z
        length = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
        normals.append((nx / length, ny / length, nz / length))
        u = 0.0 if x < 0 else 1.0
        v = 0.0 if y <= min_y else 1.0
        uvs.append((u, v))

    # Consistent outward CCW winding for +Y up right-handed glTF
    indices = [
        # Front (+Z)
        4, 5, 6, 4, 6, 7,
        # Back (-Z)
        1, 0, 3, 1, 3, 2,
        # Left (-X)
        0, 4, 7, 0, 7, 3,
        # Right (+X)
        5, 1, 2, 5, 2, 6,
        # Top (+Y)
        7, 6, 2, 7, 2, 3,
        # Bottom (-Y)
        0, 1, 5, 0, 5, 4,
    ]
    return positions, normals, uvs, indices


def split_seam_box_geometry(
    half_x: float = 0.5,
    min_y: float = 0.0,
    max_y: float = 1.0,
    half_z: float = 0.5,
    flip_front_face: bool = False,
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]], list[tuple[float, float]], list[int]]:
    """Return 24-vertex split-seam box geometry (matching glTF UV/sharp-normal export)."""
    faces = [
        # (verts CCW from outside, outward normal, is_front)
        (
            [(-half_x, min_y, half_z), (half_x, min_y, half_z), (half_x, max_y, half_z), (-half_x, max_y, half_z)],
            (0.0, 0.0, 1.0),
            True,
        ),
        (
            [(half_x, min_y, -half_z), (-half_x, min_y, -half_z), (-half_x, max_y, -half_z), (half_x, max_y, -half_z)],
            (0.0, 0.0, -1.0),
            False,
        ),
        (
            [(-half_x, min_y, -half_z), (-half_x, min_y, half_z), (-half_x, max_y, half_z), (-half_x, max_y, -half_z)],
            (-1.0, 0.0, 0.0),
            False,
        ),
        (
            [(half_x, min_y, half_z), (half_x, min_y, -half_z), (half_x, max_y, -half_z), (half_x, max_y, half_z)],
            (1.0, 0.0, 0.0),
            False,
        ),
        (
            [(-half_x, max_y, half_z), (half_x, max_y, half_z), (half_x, max_y, -half_z), (-half_x, max_y, -half_z)],
            (0.0, 1.0, 0.0),
            False,
        ),
        (
            [(-half_x, min_y, -half_z), (half_x, min_y, -half_z), (half_x, min_y, half_z), (-half_x, min_y, half_z)],
            (0.0, -1.0, 0.0),
            False,
        ),
    ]
    positions: list[tuple[float, float, float]] = []
    normals: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []
    indices: list[int] = []
    quad_uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]

    for verts, norm, is_front in faces:
        base = len(positions)
        flip = flip_front_face and is_front
        n = (-norm[0], -norm[1], -norm[2]) if flip else norm
        positions.extend(verts)
        normals.extend([n] * 4)
        uvs.extend(quad_uvs)
        if flip:
            indices.extend([base, base + 2, base + 1, base, base + 3, base + 2])
        else:
            indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    return positions, normals, uvs, indices


def prism_geometry(
    segments: int,
    radius: float = 0.4,
    min_y: float = 0.0,
    max_y: float = 2.0,
) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float]], list[tuple[float, float]], list[int]]:
    """Return closed-manifold N-sided prism with exact triangle count = 4 * segments."""
    positions: list[tuple[float, float, float]] = []
    normals: list[tuple[float, float, float]] = []
    uvs: list[tuple[float, float]] = []

    # Bottom ring: 0 .. segments-1
    for i in range(segments):
        a = 2.0 * math.pi * i / segments
        cx, cz = math.cos(a), math.sin(a)
        positions.append((radius * cx, min_y, radius * cz))
        normals.append((cx * 0.7071, -0.7071, cz * 0.7071))
        uvs.append((i / segments, 0.0))

    # Top ring: segments .. 2*segments-1
    for i in range(segments):
        a = 2.0 * math.pi * i / segments
        cx, cz = math.cos(a), math.sin(a)
        positions.append((radius * cx, max_y, radius * cz))
        normals.append((cx * 0.7071, 0.7071, cz * 0.7071))
        uvs.append((i / segments, 1.0))

    bot_center_idx = len(positions)
    positions.append((0.0, min_y, 0.0))
    normals.append((0.0, -1.0, 0.0))
    uvs.append((0.5, 0.5))

    top_center_idx = len(positions)
    positions.append((0.0, max_y, 0.0))
    normals.append((0.0, 1.0, 0.0))
    uvs.append((0.5, 0.5))

    indices: list[int] = []
    for i in range(segments):
        nxt = (i + 1) % segments
        b0, b1 = i, nxt
        t0, t1 = segments + i, segments + nxt
        # Side quad (outward CCW when viewed from outside: a goes CCW from +X to +Z, wait:
        # at a=0 (+X) -> a=pi/2 (+Z), vector b0->b1 points +Z, b0->t0 points +Y.
        # (b1 - b0) x (t0 - b0) = (+Z) x (+Y) = -X (inward!).
        # So outward is (b0, t0, b1) and (b1, t0, t1) -> wait: (+Y) x (+Z) = +X (outward!).
        indices.extend([b0, t0, b1, b1, t0, t1])
        # Top cap (+Y normal): (t0 - center) x (t1 - center) -> (+X) x (+Z) = -Y, so reverse: (top_center, t1, t0)
        indices.extend([top_center_idx, t1, t0])
        # Bottom cap (-Y normal): (bot_center, b0, b1) -> (+X) x (+Z) = -Y (outward!)
        indices.extend([bot_center_idx, b0, b1])

    return positions, normals, uvs, indices


def build_standard_glb(
    positions: list[tuple[float, float, float]],
    normals: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    indices: list[int],
    tex_size: tuple[int, int] | None = (64, 64),
    seed: int = 42,
    node_extra: dict[str, Any] | None = None,
    gltf_extra: dict[str, Any] | None = None,
    num_materials: int = 1,
    external_image_uri: str | None = None,
    morph_deltas: list[tuple[float, float, float]] | None = None,
    magic: int = GLB_MAGIC,
) -> bytes:
    buf = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    def append_bytes(data: bytes, target: int | None = None) -> int:
        while len(buf) % 4 != 0:
            buf.append(0)
        offset = len(buf)
        buf.extend(data)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if target is not None:
            bv["target"] = target
        buffer_views.append(bv)
        return len(buffer_views) - 1

    pos_bytes = b"".join(struct.pack("<3f", *p) for p in positions)
    pos_bv = append_bytes(pos_bytes, ARRAY_BUFFER)
    min_xyz = [min(p[i] for p in positions) for i in range(3)]
    max_xyz = [max(p[i] for p in positions) for i in range(3)]
    pos_acc = len(accessors)
    accessors.append({
        "bufferView": pos_bv,
        "componentType": FLOAT,
        "count": len(positions),
        "type": "VEC3",
        "min": min_xyz,
        "max": max_xyz,
    })

    norm_bytes = b"".join(struct.pack("<3f", *n) for n in normals)
    norm_bv = append_bytes(norm_bytes, ARRAY_BUFFER)
    norm_acc = len(accessors)
    accessors.append({
        "bufferView": norm_bv,
        "componentType": FLOAT,
        "count": len(normals),
        "type": "VEC3",
    })

    uv_bytes = b"".join(struct.pack("<2f", *uv) for uv in uvs)
    uv_bv = append_bytes(uv_bytes, ARRAY_BUFFER)
    uv_acc = len(accessors)
    accessors.append({
        "bufferView": uv_bv,
        "componentType": FLOAT,
        "count": len(uvs),
        "type": "VEC2",
    })

    # Split indices across materials if num_materials > 1
    primitives: list[dict[str, Any]] = []
    tris = len(indices) // 3
    if num_materials <= 1:
        idx_groups = [indices]
    else:
        chunk = max(1, tris // num_materials)
        idx_groups = []
        for m in range(num_materials):
            start = m * chunk * 3
            end = (m + 1) * chunk * 3 if m < num_materials - 1 else len(indices)
            idx_groups.append(indices[start:end])

    morph_acc = None
    if morph_deltas is not None:
        m_bytes = b"".join(struct.pack("<3f", *d) for d in morph_deltas)
        m_bv = append_bytes(m_bytes, ARRAY_BUFFER)
        m_min = [min(d[i] for d in morph_deltas) for i in range(3)]
        m_max = [max(d[i] for d in morph_deltas) for i in range(3)]
        morph_acc = len(accessors)
        accessors.append({
            "bufferView": m_bv,
            "componentType": FLOAT,
            "count": len(morph_deltas),
            "type": "VEC3",
            "min": m_min,
            "max": m_max,
        })

    for mat_idx, grp in enumerate(idx_groups):
        idx_bytes = b"".join(struct.pack("<H", idx) for idx in grp)
        idx_bv = append_bytes(idx_bytes, ELEMENT_ARRAY_BUFFER)
        idx_acc = len(accessors)
        accessors.append({
            "bufferView": idx_bv,
            "componentType": UNSIGNED_SHORT,
            "count": len(grp),
            "type": "SCALAR",
        })
        prim: dict[str, Any] = {
            "attributes": {
                "POSITION": pos_acc,
                "NORMAL": norm_acc,
                "TEXCOORD_0": uv_acc,
            },
            "indices": idx_acc,
            "material": mat_idx,
        }
        if morph_acc is not None and mat_idx == 0:
            prim["targets"] = [{"POSITION": morph_acc}]
        primitives.append(prim)

    images: list[dict[str, Any]] = []
    textures: list[dict[str, Any]] = []
    samplers: list[dict[str, Any]] = []
    if external_image_uri is not None:
        images.append({"uri": external_image_uri, "mimeType": "image/png"})
        samplers.append({"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497})
        textures.append({"sampler": 0, "source": 0})
    elif tex_size is not None:
        png_bytes = make_png_bytes(tex_size[0], tex_size[1], seed=seed)
        img_bv = append_bytes(png_bytes, None)
        images.append({"bufferView": img_bv, "mimeType": "image/png"})
        samplers.append({"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497})
        textures.append({"sampler": 0, "source": 0})

    materials: list[dict[str, Any]] = []
    for m in range(num_materials):
        pbr: dict[str, Any] = {
            "baseColorFactor": [0.7 - 0.15 * m, 0.5 + 0.1 * m, 0.35, 1.0],
            "metallicFactor": 0.1,
            "roughnessFactor": 0.75,
        }
        if textures and m == 0:
            pbr["baseColorTexture"] = {"index": 0}
        materials.append({"name": f"Mat_{m}", "pbrMetallicRoughness": pbr})

    node: dict[str, Any] = {"mesh": 0}
    if node_extra:
        node.update(node_extra)

    mesh_obj: dict[str, Any] = {"primitives": primitives}
    if morph_acc is not None:
        mesh_obj["weights"] = [0.0]

    while len(buf) % 4 != 0:
        buf.append(0)

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "agentic-asset-pipeline-build_fixtures"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [node],
        "meshes": [mesh_obj],
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(buf)}],
    }
    if images:
        gltf["images"] = images
    if textures:
        gltf["textures"] = textures
    if samplers:
        gltf["samplers"] = samplers
    if gltf_extra:
        gltf.update(gltf_extra)

    return pack_glb(gltf, bytes(buf), magic=magic)


def build_rigged_socketed_glb(
    positions: list[tuple[float, float, float]],
    normals: list[tuple[float, float, float]],
    uvs: list[tuple[float, float]],
    indices: list[int],
    bones: list[tuple[str, int | None, tuple[float, float, float]]] | None = None,
    joints_per_vertex: list[tuple[int, int, int, int]] | None = None,
    weights_per_vertex: list[tuple[float, float, float, float]] | None = None,
    sockets: list[dict[str, Any]] | None = None,
    extra_unskinned_box: bool = False,
    multi_skin: bool = False,
    tex_size: tuple[int, int] | None = (64, 64),
    seed: int = 200,
) -> bytes:
    """Build a valid glTF 2.0 GLB with optional skin/joints/weights and socket_* Empty nodes."""
    buf = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    def append_bytes(data: bytes, target: int | None = None) -> int:
        while len(buf) % 4 != 0:
            buf.append(0)
        offset = len(buf)
        buf.extend(data)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if target is not None:
            bv["target"] = target
        buffer_views.append(bv)
        return len(buffer_views) - 1

    def add_prim_buffers(
        p_pos: list[tuple[float, float, float]],
        p_norm: list[tuple[float, float, float]],
        p_uv: list[tuple[float, float]],
        p_idx: list[int],
        p_joints: list[tuple[int, int, int, int]] | None,
        p_weights: list[tuple[float, float, float, float]] | None,
    ) -> dict[str, Any]:
        pos_bv = append_bytes(b"".join(struct.pack("<3f", *p) for p in p_pos), ARRAY_BUFFER)
        pos_acc = len(accessors)
        accessors.append({
            "bufferView": pos_bv,
            "componentType": FLOAT,
            "count": len(p_pos),
            "type": "VEC3",
            "min": [min(p[i] for p in p_pos) for i in range(3)],
            "max": [max(p[i] for p in p_pos) for i in range(3)],
        })

        norm_bv = append_bytes(b"".join(struct.pack("<3f", *n) for n in p_norm), ARRAY_BUFFER)
        norm_acc = len(accessors)
        accessors.append({
            "bufferView": norm_bv,
            "componentType": FLOAT,
            "count": len(p_norm),
            "type": "VEC3",
        })

        uv_bv = append_bytes(b"".join(struct.pack("<2f", *uv) for uv in p_uv), ARRAY_BUFFER)
        uv_acc = len(accessors)
        accessors.append({
            "bufferView": uv_bv,
            "componentType": FLOAT,
            "count": len(p_uv),
            "type": "VEC2",
        })

        attrs: dict[str, int] = {
            "POSITION": pos_acc,
            "NORMAL": norm_acc,
            "TEXCOORD_0": uv_acc,
        }

        if p_joints is not None:
            j_bv = append_bytes(b"".join(struct.pack("<4B", *j) for j in p_joints), ARRAY_BUFFER)
            j_acc = len(accessors)
            accessors.append({
                "bufferView": j_bv,
                "componentType": UNSIGNED_BYTE,
                "count": len(p_joints),
                "type": "VEC4",
            })
            attrs["JOINTS_0"] = j_acc

        if p_weights is not None:
            w_bv = append_bytes(b"".join(struct.pack("<4f", *w) for w in p_weights), ARRAY_BUFFER)
            w_acc = len(accessors)
            accessors.append({
                "bufferView": w_bv,
                "componentType": FLOAT,
                "count": len(p_weights),
                "type": "VEC4",
            })
            attrs["WEIGHTS_0"] = w_acc

        idx_bv = append_bytes(b"".join(struct.pack("<H", i) for i in p_idx), ELEMENT_ARRAY_BUFFER)
        idx_acc = len(accessors)
        accessors.append({
            "bufferView": idx_bv,
            "componentType": UNSIGNED_SHORT,
            "count": len(p_idx),
            "type": "SCALAR",
        })

        return {"attributes": attrs, "indices": idx_acc, "material": 0}

    primitives = [
        add_prim_buffers(positions, normals, uvs, indices, joints_per_vertex, weights_per_vertex)
    ]
    if extra_unskinned_box:
        ep, en, eu, ei = box_geometry(0.15, 0.0, 0.4, 0.15)
        ep_shifted = [(x + 0.35, y, z) for (x, y, z) in ep]
        primitives.append(add_prim_buffers(ep_shifted, en, eu, ei, None, None))

    images: list[dict[str, Any]] = []
    textures: list[dict[str, Any]] = []
    samplers: list[dict[str, Any]] = []
    pbr: dict[str, Any] = {
        "baseColorFactor": [0.65, 0.55, 0.45, 1.0],
        "metallicFactor": 0.1,
        "roughnessFactor": 0.7,
    }
    if tex_size is not None:
        png_bytes = make_png_bytes(tex_size[0], tex_size[1], seed=seed)
        img_bv = append_bytes(png_bytes, None)
        images.append({"bufferView": img_bv, "mimeType": "image/png"})
        samplers.append({"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497})
        textures.append({"sampler": 0, "source": 0})
        pbr["baseColorTexture"] = {"index": 0}

    nodes: list[dict[str, Any]] = []
    scene_nodes: list[int] = [0]

    mesh_node: dict[str, Any] = {"name": "Mesh", "mesh": 0}
    if bones:
        mesh_node["skin"] = 0
    nodes.append(mesh_node)

    skins: list[dict[str, Any]] = []
    joint_node_indices: list[int] = []
    if bones:
        bone_base_idx = len(nodes)
        children_map: dict[int, list[int]] = {i: [] for i in range(len(bones))}
        root_bone_local_indices: list[int] = []
        for i, (bname, parent_i, wpos) in enumerate(bones):
            if parent_i is not None:
                children_map[parent_i].append(bone_base_idx + i)
            else:
                root_bone_local_indices.append(i)

        ibm_bytes = bytearray()
        for i, (bname, parent_i, wpos) in enumerate(bones):
            if parent_i is not None:
                pw = bones[parent_i][2]
                local_t = [wpos[0] - pw[0], wpos[1] - pw[1], wpos[2] - pw[2]]
            else:
                local_t = [wpos[0], wpos[1], wpos[2]]
            bnode: dict[str, Any] = {"name": bname}
            if any(abs(v) > 1e-7 for v in local_t):
                bnode["translation"] = local_t
            if children_map[i]:
                bnode["children"] = children_map[i]
            nodes.append(bnode)
            joint_node_indices.append(bone_base_idx + i)
            # Column-major inverse bind matrix T(-wx, -wy, -wz)
            ibm_bytes.extend(
                struct.pack(
                    "<16f",
                    1.0, 0.0, 0.0, 0.0,
                    0.0, 1.0, 0.0, 0.0,
                    0.0, 0.0, 1.0, 0.0,
                    -float(wpos[0]), -float(wpos[1]), -float(wpos[2]), 1.0,
                )
            )

        for r_i in root_bone_local_indices:
            scene_nodes.append(bone_base_idx + r_i)

        ibm_bv = append_bytes(bytes(ibm_bytes), None)
        ibm_acc = len(accessors)
        accessors.append({
            "bufferView": ibm_bv,
            "componentType": FLOAT,
            "count": len(bones),
            "type": "MAT4",
        })
        skin_obj: dict[str, Any] = {
            "name": "Armature",
            "joints": joint_node_indices,
            "inverseBindMatrices": ibm_acc,
        }
        skins.append(skin_obj)
        if multi_skin:
            skins.append(dict(skin_obj, name="Armature_2"))

    for sock in sockets or []:
        sname = sock["name"]
        node_name = sname if sname.startswith("socket_") else f"socket_{sname}"
        wpos = tuple(float(v) for v in sock.get("pos", (0.0, 0.0, 0.0)))
        p_j = sock.get("parent_joint_idx")
        if bones and p_j is not None and 0 <= p_j < len(joint_node_indices):
            pw = bones[p_j][2]
            local_pos = [wpos[0] - pw[0], wpos[1] - pw[1], wpos[2] - pw[2]]
        else:
            local_pos = list(wpos)
        snode: dict[str, Any] = {
            "name": node_name,
            "translation": local_pos,
        }
        if sock.get("rot") is not None:
            snode["rotation"] = [float(v) for v in sock["rot"]]
        if sock.get("scale") is not None:
            snode["scale"] = [float(v) for v in sock["scale"]]
        if sock.get("extras") is not None:
            snode["extras"] = sock["extras"]

        s_idx = len(nodes)
        nodes.append(snode)
        p_j = sock.get("parent_joint_idx")
        if p_j is not None and 0 <= p_j < len(joint_node_indices):
            pnode = nodes[joint_node_indices[p_j]]
            pnode.setdefault("children", []).append(s_idx)
        else:
            scene_nodes.append(s_idx)

    while len(buf) % 4 != 0:
        buf.append(0)

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "agentic-asset-pipeline-build_fixtures"},
        "scene": 0,
        "scenes": [{"nodes": scene_nodes}],
        "nodes": nodes,
        "meshes": [{"primitives": primitives}],
        "materials": [{"name": "Mat_0", "pbrMetallicRoughness": pbr}],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(buf)}],
    }
    if skins:
        gltf["skins"] = skins
    if images:
        gltf["images"] = images
    if textures:
        gltf["textures"] = textures
    if samplers:
        gltf["samplers"] = samplers

    return pack_glb(gltf, bytes(buf))


def build_3d_fixtures() -> dict[str, Path]:
    written: dict[str, Path] = {}

    def save(name: str, data: bytes) -> None:
        p = OUT_DIR / name
        p.write_bytes(data)
        written[name] = p

    # 1. good_crate.glb (12 tris, 1m x 1m x 1m, bottom-center, 64x64 embedded PNG)
    pos, norm, uv, idx = box_geometry(0.5, 0.0, 1.0, 0.5)
    crate_glb = build_standard_glb(pos, norm, uv, idx, tex_size=(64, 64), seed=101)
    save("good_crate.glb", crate_glb)

    # 2. good_pillar.glb (32 tris, octagonal pillar 2m tall, bottom-center)
    p_pos, p_norm, p_uv, p_idx = prism_geometry(segments=8, radius=0.4, min_y=0.0, max_y=2.0)
    save("good_pillar.glb", build_standard_glb(p_pos, p_norm, p_uv, p_idx, tex_size=(64, 64), seed=102))

    # 3. bad_magic.glb
    save("bad_magic.glb", b"BAD!" + crate_glb[4:])

    # 4. bad_draco.glb (disallowed KHR_draco_mesh_compression in extensionsUsed)
    save(
        "bad_draco.glb",
        build_standard_glb(
            pos,
            norm,
            uv,
            idx,
            tex_size=(64, 64),
            seed=104,
            gltf_extra={"extensionsUsed": ["KHR_draco_mesh_compression"]},
        ),
    )

    # 5. bad_u16_verts.glb (real 65536-vertex POSITION buffer + 12 triangles)
    extra_count = 65536 - len(pos)
    u16_pos = list(pos) + [(0.0, 0.5, 0.0)] * extra_count
    u16_norm = list(norm) + [(0.0, 1.0, 0.0)] * extra_count
    u16_uv = list(uv) + [(0.5, 0.5)] * extra_count
    save("bad_u16_verts.glb", build_standard_glb(u16_pos, u16_norm, u16_uv, idx, tex_size=(64, 64), seed=105))

    # 6. bad_morph.glb
    deltas = [(0.0, 0.05, 0.0) for _ in pos]
    save("bad_morph.glb", build_standard_glb(pos, norm, uv, idx, tex_size=(64, 64), seed=106, morph_deltas=deltas))

    # 7. bad_external_uri.glb
    save(
        "bad_external_uri.glb",
        build_standard_glb(pos, norm, uv, idx, tex_size=None, external_image_uri="missing.png"),
    )

    # 8. bad_empty.glb (valid GLB with zero meshes/geometry)
    empty_gltf = {
        "asset": {"version": "2.0", "generator": "agentic-asset-pipeline-build_fixtures"},
        "scene": 0,
        "scenes": [{"nodes": []}],
    }
    save("bad_empty.glb", pack_glb(empty_gltf, b""))

    # 9. bad_poly_budget.glb (1504 tris > 1500 prop budget)
    hi_pos, hi_norm, hi_uv, hi_idx = prism_geometry(segments=376, radius=0.45, min_y=0.0, max_y=1.0)
    save("bad_poly_budget.glb", build_standard_glb(hi_pos, hi_norm, hi_uv, hi_idx, tex_size=(64, 64), seed=109))

    # 10. bad_unapplied_scale.glb (unapplied node scale)
    s_pos, s_norm, s_uv, s_idx = box_geometry(0.25, 0.0, 0.5, 0.25)
    save(
        "bad_unapplied_scale.glb",
        build_standard_glb(s_pos, s_norm, s_uv, s_idx, tex_size=(64, 64), seed=110, node_extra={"scale": [2.0, 2.0, 2.0]}),
    )

    # 11. bad_pivot.glb (min_y = 1.5 instead of 0.0)
    piv_pos, piv_norm, piv_uv, piv_idx = box_geometry(0.5, 1.5, 2.5, 0.5)
    save("bad_pivot.glb", build_standard_glb(piv_pos, piv_norm, piv_uv, piv_idx, tex_size=(64, 64), seed=111))

    # 12. bad_degenerate.glb (zero-area triangle + loose vertex)
    deg_pos = list(pos) + [
        (0.0, 0.5, 0.0),
        (0.0, 0.5, 0.0),
        (0.0, 0.5, 0.0),
        (0.1, 0.5, 0.1),  # loose vertex
    ]
    deg_norm = list(norm) + [(0.0, 1.0, 0.0)] * 4
    deg_uv = list(uv) + [(0.5, 0.5)] * 4
    deg_idx = list(idx) + [8, 9, 10]
    save("bad_degenerate.glb", build_standard_glb(deg_pos, deg_norm, deg_uv, deg_idx, tex_size=(64, 64), seed=112))

    # 13. bad_npot_tex.glb (60x60 non-POT embedded texture)
    save("bad_npot_tex.glb", build_standard_glb(pos, norm, uv, idx, tex_size=(60, 60), seed=113))

    # 14. bad_mat_budget.glb (3 materials > max_materials=2 for prop, 3 closed manifold boxes)
    mb_pos: list[tuple[float, float, float]] = []
    mb_norm: list[tuple[float, float, float]] = []
    mb_uv: list[tuple[float, float]] = []
    mb_idx: list[int] = []
    for ox in (-0.35, 0.0, 0.35):
        bp, bn, bu, bi = box_geometry(0.12, 0.0, 1.0, 0.2)
        base = len(mb_pos)
        mb_pos.extend((x + ox, y, z) for (x, y, z) in bp)
        mb_norm.extend(bn)
        mb_uv.extend(bu)
        mb_idx.extend(base + i for i in bi)
    save("bad_mat_budget.glb", build_standard_glb(mb_pos, mb_norm, mb_uv, mb_idx, tex_size=(64, 64), seed=114, num_materials=3))

    # 15. bad_flipped_normals.glb (split-seam unit cube with front face winding/normals flipped)
    fn_pos, fn_norm, fn_uv, fn_idx = split_seam_box_geometry(0.5, 0.0, 1.0, 0.5, flip_front_face=True)
    save("bad_flipped_normals.glb", build_standard_glb(fn_pos, fn_norm, fn_uv, fn_idx, tex_size=(64, 64), seed=115))

    # 16. good_rigged_char.glb (22-bone humanoid_core character, 1.8m tall, bottom-center, single skin)
    char_pos, char_norm, char_uv, char_idx = box_geometry(0.25, 0.0, 1.8, 0.18)
    humanoid_bones: list[tuple[str, int | None, tuple[float, float, float]]] = [
        ("root", None, (0.0, 0.0, 0.0)),            # 0
        ("hips", 0, (0.0, 0.92, 0.0)),              # 1
        ("spine", 1, (0.0, 1.04, 0.0)),             # 2
        ("chest", 2, (0.0, 1.22, 0.0)),             # 3
        ("neck", 3, (0.0, 1.44, 0.0)),              # 4
        ("head", 4, (0.0, 1.54, 0.0)),              # 5
        ("shoulder_l", 3, (0.04, 1.40, 0.0)),       # 6
        ("upper_arm_l", 6, (0.18, 1.41, 0.0)),      # 7
        ("lower_arm_l", 7, (0.38, 1.22, 0.0)),      # 8
        ("hand_l", 8, (0.56, 1.06, 0.0)),           # 9
        ("shoulder_r", 3, (-0.04, 1.40, 0.0)),      # 10
        ("upper_arm_r", 10, (-0.18, 1.41, 0.0)),    # 11
        ("lower_arm_r", 11, (-0.38, 1.22, 0.0)),    # 12
        ("hand_r", 12, (-0.56, 1.06, 0.0)),         # 13
        ("thigh_l", 1, (0.095, 0.90, 0.0)),         # 14
        ("shin_l", 14, (0.095, 0.47, 0.0)),         # 15
        ("foot_l", 15, (0.095, 0.07, 0.0)),         # 16
        ("toe_l", 16, (0.095, 0.015, 0.11)),        # 17
        ("thigh_r", 1, (-0.095, 0.90, 0.0)),        # 18
        ("shin_r", 18, (-0.095, 0.47, 0.0)),        # 19
        ("foot_r", 19, (-0.095, 0.07, 0.0)),        # 20
        ("toe_r", 20, (-0.095, 0.015, 0.11)),       # 21
    ]
    char_joints = [(1, 0, 0, 0) if y < 0.9 else (3, 5, 0, 0) for (_, y, _) in char_pos]
    char_weights = [(1.0, 0.0, 0.0, 0.0) if y < 0.9 else (0.5, 0.5, 0.0, 0.0) for (_, y, _) in char_pos]
    char_sockets = [
        {
            "name": "hand_r",
            "pos": (-0.56, 1.06, 0.0),
            "parent_joint_idx": 13,
            "extras": {"socket_type": "equip", "mate_mode": "aligned", "handedness": "right"},
        },
        {
            "name": "head_top",
            "pos": (0.0, 1.80, 0.0),
            "parent_joint_idx": 5,
            "extras": {"socket_type": "equip", "mate_mode": "aligned", "handedness": "none"},
        },
    ]
    save(
        "good_rigged_char.glb",
        build_rigged_socketed_glb(
            char_pos,
            char_norm,
            char_uv,
            char_idx,
            bones=humanoid_bones,
            joints_per_vertex=char_joints,
            weights_per_vertex=char_weights,
            sockets=char_sockets,
            seed=201,
        ),
    )

    # 17. good_socketed_sword.glb (static prop with grip_primary + fx_blade_tip sockets)
    sw_pos, sw_norm, sw_uv, sw_idx = box_geometry(0.06, 0.0, 1.0, 0.03)
    save(
        "good_socketed_sword.glb",
        build_rigged_socketed_glb(
            sw_pos,
            sw_norm,
            sw_uv,
            sw_idx,
            sockets=[
                {
                    "name": "grip_primary",
                    "pos": (0.0, 0.15, 0.0),
                    "extras": {"socket_type": "grip", "mate_mode": "aligned", "provides": ["weapon"]},
                },
                {
                    "name": "fx_blade_tip",
                    "pos": (0.0, 0.98, 0.0),
                    "extras": {"socket_type": "fx", "mate_mode": "aligned", "tags": ["vfx"]},
                },
            ],
            seed=202,
        ),
    )

    # 18. good_hinged_chest.glb (articulated_rigid 4-bone chest + interact_front socket)
    ch_pos, ch_norm, ch_uv, ch_idx = box_geometry(0.45, 0.0, 0.8, 0.35)
    chest_bones: list[tuple[str, int | None, tuple[float, float, float]]] = [
        ("root", None, (0.0, 0.0, 0.0)),
        ("body", 0, (0.0, 0.05, 0.0)),
        ("lid", 1, (0.0, 0.45, -0.35)),
        ("latch", 2, (0.0, 0.45, 0.35)),
    ]
    ch_joints = [(1, 0, 0, 0) if y < 0.45 else (2, 0, 0, 0) for (_, y, _) in ch_pos]
    ch_weights = [(1.0, 0.0, 0.0, 0.0) for _ in ch_pos]
    save(
        "good_hinged_chest.glb",
        build_rigged_socketed_glb(
            ch_pos,
            ch_norm,
            ch_uv,
            ch_idx,
            bones=chest_bones,
            joints_per_vertex=ch_joints,
            weights_per_vertex=ch_weights,
            sockets=[
                {
                    "name": "interact_front",
                    "pos": (0.0, 0.4, 0.38),
                    "extras": {"socket_type": "interact", "mate_mode": "aligned"},
                }
            ],
            seed=203,
        ),
    )

    # Helper simple 2-bone rig
    two_bones: list[tuple[str, int | None, tuple[float, float, float]]] = [
        ("root", None, (0.0, 0.0, 0.0)),
        ("body", 0, (0.0, 0.5, 0.0)),
    ]
    two_j = [(1, 0, 0, 0) for _ in pos]
    two_w = [(1.0, 0.0, 0.0, 0.0) for _ in pos]

    # 19. bad_rig_multi_skin.glb
    save(
        "bad_rig_multi_skin.glb",
        build_rigged_socketed_glb(
            pos, norm, uv, idx, bones=two_bones, joints_per_vertex=two_j, weights_per_vertex=two_w, multi_skin=True, seed=204
        ),
    )

    # 20. bad_rig_over_bones.glb (65 bones > 64 character max_bones)
    over_bones: list[tuple[str, int | None, tuple[float, float, float]]] = [("root", None, (0.0, 0.0, 0.0))]
    for b_i in range(1, 65):
        over_bones.append((f"b_{b_i:02d}", b_i - 1, (0.0, 0.015 * b_i, 0.0)))
    save(
        "bad_rig_over_bones.glb",
        build_rigged_socketed_glb(
            char_pos,
            char_norm,
            char_uv,
            char_idx,
            bones=over_bones,
            joints_per_vertex=[(1, 0, 0, 0) for _ in char_pos],
            weights_per_vertex=[(1.0, 0.0, 0.0, 0.0) for _ in char_pos],
            seed=205,
        ),
    )

    # 21. bad_rig_long_bone_name.glb (> 31 bytes)
    long_bones: list[tuple[str, int | None, tuple[float, float, float]]] = [
        ("root", None, (0.0, 0.0, 0.0)),
        ("this_bone_name_is_far_too_long_for_raylib_32_bytes", 0, (0.0, 0.5, 0.0)),
    ]
    save(
        "bad_rig_long_bone_name.glb",
        build_rigged_socketed_glb(
            pos, norm, uv, idx, bones=long_bones, joints_per_vertex=two_j, weights_per_vertex=two_w, seed=206
        ),
    )

    # 22. bad_rig_unnormalized_weights.glb (weights sum to 1.2)
    bad_w_unnorm = [(0.6, 0.6, 0.0, 0.0) for _ in pos]
    save(
        "bad_rig_unnormalized_weights.glb",
        build_rigged_socketed_glb(
            pos, norm, uv, idx, bones=two_bones, joints_per_vertex=[(0, 1, 0, 0) for _ in pos], weights_per_vertex=bad_w_unnorm, seed=207
        ),
    )

    # 23. bad_rig_unweighted_vert.glb (vertex 0 has zero weights)
    bad_w_zero = [(0.0, 0.0, 0.0, 0.0)] + [(1.0, 0.0, 0.0, 0.0) for _ in pos[1:]]
    save(
        "bad_rig_unweighted_vert.glb",
        build_rigged_socketed_glb(
            pos, norm, uv, idx, bones=two_bones, joints_per_vertex=two_j, weights_per_vertex=bad_w_zero, seed=208
        ),
    )

    # 24. bad_rig_unskinned_prim.glb (primitive 1 lacks JOINTS_0 / WEIGHTS_0)
    left_pos, left_norm, left_uv, left_idx = box_geometry(0.15, 0.0, 1.0, 0.2)
    left_pos = [(x - 0.25, y, z) for (x, y, z) in left_pos]
    save(
        "bad_rig_unskinned_prim.glb",
        build_rigged_socketed_glb(
            left_pos,
            left_norm,
            left_uv,
            left_idx,
            bones=two_bones,
            joints_per_vertex=[(1, 0, 0, 0) for _ in left_pos],
            weights_per_vertex=[(1.0, 0.0, 0.0, 0.0) for _ in left_pos],
            extra_unskinned_box=True,
            seed=209,
        ),
    )

    # 25. bad_rig_neutral_bone.glb (forbidden bone name 'neutral_bone')
    neut_bones: list[tuple[str, int | None, tuple[float, float, float]]] = [
        ("root", None, (0.0, 0.0, 0.0)),
        ("neutral_bone", 0, (0.0, 0.5, 0.0)),
    ]
    save(
        "bad_rig_neutral_bone.glb",
        build_rigged_socketed_glb(
            pos, norm, uv, idx, bones=neut_bones, joints_per_vertex=two_j, weights_per_vertex=two_w, seed=210
        ),
    )

    # 26. bad_socket_bad_parent.glb (valid static GLB with socket declaring nonexistent parent_bone)
    save(
        "bad_socket_bad_parent.glb",
        build_rigged_socketed_glb(
            pos,
            norm,
            uv,
            idx,
            sockets=[
                {
                    "name": "hand_r",
                    "pos": (0.0, 0.5, 0.0),
                    "extras": {"socket_type": "equip", "mate_mode": "aligned", "parent_bone": "nonexistent_bone"},
                }
            ],
            seed=211,
        ),
    )

    # 27. bad_socket_out_of_bounds.glb (socket at x=5.0m well outside 1m box + 0.30m margin)
    save(
        "bad_socket_out_of_bounds.glb",
        build_rigged_socketed_glb(
            pos,
            norm,
            uv,
            idx,
            sockets=[
                {
                    "name": "far_away",
                    "pos": (5.0, 0.5, 0.0),
                    "extras": {"socket_type": "mount", "mate_mode": "aligned"},
                }
            ],
            seed=212,
        ),
    )

    return written


def build_2d_fixtures() -> dict[str, Path]:
    written: dict[str, Path] = {}

    # 1. good_sprite.png (128x128 RGBA clean sprite with crisp opaque shield)
    img = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.polygon([(64, 16), (108, 36), (98, 92), (64, 114), (30, 92), (20, 36)], fill=(60, 120, 200, 255))
    draw.polygon([(64, 24), (98, 40), (90, 86), (64, 104), (38, 86), (30, 40)], fill=(210, 180, 70, 255))
    p = OUT_DIR / "good_sprite.png"
    img.save(p, format="PNG")
    written["good_sprite.png"] = p

    # 2. bad_corrupt.png
    p = OUT_DIR / "bad_corrupt.png"
    p.write_bytes(b"NOT_A_VALID_PNG_STREAM_0000")
    written["bad_corrupt.png"] = p

    # 3. bad_oversize.png (600x600 RGBA > 512x512 sprite limit)
    big = Image.new("RGBA", (600, 600), (0, 0, 0, 0))
    ImageDraw.Draw(big).rectangle([80, 80, 520, 520], fill=(180, 80, 60, 255))
    p = OUT_DIR / "bad_oversize.png"
    big.save(p, format="PNG")
    written["bad_oversize.png"] = p

    # 4. bad_no_alpha.png (128x128 RGB without alpha channel)
    rgb = Image.new("RGB", (128, 128), (20, 20, 25))
    ImageDraw.Draw(rgb).rectangle([24, 24, 104, 104], fill=(220, 140, 40))
    p = OUT_DIR / "bad_no_alpha.png"
    rgb.save(p, format="PNG")
    written["bad_no_alpha.png"] = p

    # 5. bad_empty_alpha.png (128x128 RGBA with 0% coverage)
    empty = Image.new("RGBA", (128, 128), (0, 0, 0, 0))
    p = OUT_DIR / "bad_empty_alpha.png"
    empty.save(p, format="PNG")
    written["bad_empty_alpha.png"] = p

    return written


def _unpack_glb(glb_bytes: bytes) -> tuple[dict[str, Any], bytes]:
    c0_len, _c0_type = struct.unpack("<II", glb_bytes[12:20])
    gltf = json.loads(glb_bytes[20 : 20 + c0_len].decode("utf-8"))
    bin_blob = b""
    offset = 20 + c0_len
    if offset + 8 <= len(glb_bytes):
        b_len, b_type = struct.unpack("<II", glb_bytes[offset : offset + 8])
        if b_type == CHUNK_BIN:
            bin_blob = glb_bytes[offset + 8 : offset + 8 + b_len]
    return gltf, bin_blob


def add_animations_to_glb(
    base_glb_bytes: bytes,
    animations_spec: list[dict[str, Any]],
    reverse_two_bone_skin_order: bool = False,
) -> bytes:
    """Inject glTF 2.0 animations into a rigged/static GLB byte payload."""
    gltf, bin_blob = _unpack_glb(base_glb_bytes)
    buf = bytearray(bin_blob)
    buffer_views: list[dict[str, Any]] = list(gltf.get("bufferViews") or [])
    accessors: list[dict[str, Any]] = list(gltf.get("accessors") or [])
    nodes: list[dict[str, Any]] = gltf.get("nodes") or []
    skins: list[dict[str, Any]] = gltf.get("skins") or []

    def append_bytes(data: bytes) -> int:
        while len(buf) % 4 != 0:
            buf.append(0)
        offset = len(buf)
        buf.extend(data)
        buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data)})
        return len(buffer_views) - 1

    if reverse_two_bone_skin_order and len(skins) == 1:
        skin0 = skins[0]
        orig_joints = list(skin0.get("joints") or [])
        if len(orig_joints) == 2:
            skin0["joints"] = [orig_joints[1], orig_joints[0]]
            # Swap the two 4x4 IBMs so RIG_IBM_FINITE_AND_MATCH stays valid
            ibm_acc = accessors[skin0["inverseBindMatrices"]]
            ibm_bv = buffer_views[ibm_acc["bufferView"]]
            ibm_off = int(ibm_bv.get("byteOffset", 0)) + int(ibm_acc.get("byteOffset", 0))
            m0 = bytes(buf[ibm_off : ibm_off + 64])
            m1 = bytes(buf[ibm_off + 64 : ibm_off + 128])
            buf[ibm_off : ibm_off + 64] = m1
            buf[ibm_off + 64 : ibm_off + 128] = m0
            # Remap JOINTS_0 indices (0 <-> 1) in all primitives so weights/joints match swapped skin
            for mesh in gltf.get("meshes") or []:
                for prim in mesh.get("primitives") or []:
                    j_idx = (prim.get("attributes") or {}).get("JOINTS_0")
                    if isinstance(j_idx, int):
                        j_acc = accessors[j_idx]
                        j_bv = buffer_views[j_acc["bufferView"]]
                        j_off = int(j_bv.get("byteOffset", 0)) + int(j_acc.get("byteOffset", 0))
                        j_cnt = int(j_acc["count"])
                        for vi in range(j_cnt):
                            for slot_i in range(4):
                                cur_v = buf[j_off + vi * 4 + slot_i]
                                if cur_v in (0, 1):
                                    buf[j_off + vi * 4 + slot_i] = 1 - cur_v

    joint_name_to_node: dict[str, int] = {}
    if skins:
        for ji in skins[0].get("joints") or []:
            nname = nodes[int(ji)].get("name")
            if isinstance(nname, str):
                joint_name_to_node[nname] = int(ji)
    all_name_to_node: dict[str, int] = {
        str(n.get("name")): idx for idx, n in enumerate(nodes) if n.get("name")
    }

    gltf_anims: list[dict[str, Any]] = []
    for a_spec in animations_spec:
        samplers_out: list[dict[str, Any]] = []
        channels_out: list[dict[str, Any]] = []
        for ch_spec in a_spec["channels"]:
            times: list[float] = [float(t) for t in ch_spec["times"]]
            in_bv = append_bytes(b"".join(struct.pack("<f", t) for t in times))
            in_acc = len(accessors)
            accessors.append(
                {
                    "bufferView": in_bv,
                    "componentType": FLOAT,
                    "count": len(times),
                    "type": "SCALAR",
                    "min": [min(times)],
                    "max": [max(times)],
                }
            )

            path = str(ch_spec["path"])
            values = ch_spec["values"]
            if path == "rotation":
                out_bv = append_bytes(b"".join(struct.pack("<4f", *(float(x) for x in v)) for v in values))
                out_type = "VEC4"
            else:
                out_bv = append_bytes(b"".join(struct.pack("<3f", *(float(x) for x in v)) for v in values))
                out_type = "VEC3"
            out_acc = len(accessors)
            accessors.append(
                {
                    "bufferView": out_bv,
                    "componentType": FLOAT,
                    "count": len(values),
                    "type": out_type,
                }
            )

            s_idx = len(samplers_out)
            samplers_out.append(
                {
                    "input": in_acc,
                    "output": out_acc,
                    "interpolation": str(ch_spec.get("interpolation", "LINEAR")),
                }
            )

            target_ref = ch_spec["target"]
            if isinstance(target_ref, int):
                t_node = target_ref
            elif target_ref in joint_name_to_node:
                t_node = joint_name_to_node[target_ref]
            else:
                t_node = all_name_to_node[str(target_ref)]

            channels_out.append(
                {
                    "sampler": s_idx,
                    "target": {"node": t_node, "path": path},
                }
            )

        anim_obj: dict[str, Any] = {
            "name": a_spec["name"],
            "channels": channels_out,
            "samplers": samplers_out,
        }
        if "extras" in a_spec:
            anim_obj["extras"] = a_spec["extras"]
        gltf_anims.append(anim_obj)

    while len(buf) % 4 != 0:
        buf.append(0)

    gltf["accessors"] = accessors
    gltf["bufferViews"] = buffer_views
    gltf["buffers"] = [{"byteLength": len(buf)}]
    gltf["animations"] = gltf_anims
    return pack_glb(gltf, bytes(buf))


def build_anim_fixtures() -> dict[str, Path]:
    written: dict[str, Path] = {}

    def save(name: str, data: bytes) -> None:
        p = OUT_DIR / name
        p.write_bytes(data)
        written[name] = p

    def quat_x(deg: float) -> tuple[float, float, float, float]:
        r = math.radians(deg) * 0.5
        return (math.sin(r), 0.0, 0.0, math.cos(r))

    # Base 2-bone valid prop rig
    pos, norm, uv, idx = box_geometry(0.35, 0.0, 0.8, 0.35)
    two_bones: list[tuple[str, int | None, tuple[float, float, float]]] = [
        ("root", None, (0.0, 0.0, 0.0)),
        ("body", 0, (0.0, 0.4, 0.0)),
    ]
    two_j = [(1, 0, 0, 0) for _ in pos]
    two_w = [(1.0, 0.0, 0.0, 0.0) for _ in pos]
    base_two_glb = build_rigged_socketed_glb(
        pos, norm, uv, idx, bones=two_bones, joints_per_vertex=two_j, weights_per_vertex=two_w, seed=300
    )

    good_rig_glb = (OUT_DIR / "good_rigged_char.glb").read_bytes()
    good_chest_glb = (OUT_DIR / "good_hinged_chest.glb").read_bytes()

    # 1. good_anim_rig.glb (valid looping humanoid_core rig animation)
    save(
        "good_anim_rig.glb",
        add_animations_to_glb(
            good_rig_glb,
            [
                {
                    "name": "idle_breathe",
                    "extras": {"fps": 30, "frame_count": 31, "loop": True, "root_motion": False, "events": []},
                    "channels": [
                        {
                            "target": "hips",
                            "path": "rotation",
                            "times": [0.0, 0.5, 1.0],
                            "values": [(0.0, 0.0, 0.0, 1.0), quat_x(3.0), (0.0, 0.0, 0.0, 1.0)],
                        },
                        {
                            "target": "chest",
                            "path": "rotation",
                            "times": [0.0, 0.5, 1.0],
                            "values": [(0.0, 0.0, 0.0, 1.0), quat_x(-4.0), (0.0, 0.0, 0.0, 1.0)],
                        },
                    ],
                }
            ],
        ),
    )

    # 2. good_anim_chest.glb (valid one-shot articulated_rigid lid open)
    save(
        "good_anim_chest.glb",
        add_animations_to_glb(
            good_chest_glb,
            [
                {
                    "name": "open",
                    "extras": {
                        "fps": 30,
                        "frame_count": 25,
                        "loop": False,
                        "root_motion": False,
                        "events": [{"name": "chest_opened", "t_norm": 0.75}],
                    },
                    "channels": [
                        {
                            "target": "lid",
                            "path": "rotation",
                            "times": [0.0, 0.4, 0.8],
                            "values": [(0.0, 0.0, 0.0, 1.0), quat_x(-30.0), quat_x(-45.0)],
                        }
                    ],
                }
            ],
        ),
    )

    # 3. bad_anim_long_name.glb (>31 byte clip name)
    save(
        "bad_anim_long_name.glb",
        add_animations_to_glb(
            base_two_glb,
            [
                {
                    "name": "this_clip_name_is_definitely_longer_than_31_bytes",
                    "extras": {"fps": 30, "frame_count": 16, "loop": False, "root_motion": False, "events": []},
                    "channels": [
                        {
                            "target": "body",
                            "path": "rotation",
                            "times": [0.0, 0.5],
                            "values": [(0.0, 0.0, 0.0, 1.0), quat_x(10.0)],
                        }
                    ],
                }
            ],
        ),
    )

    # 4. bad_anim_non_skin_target.glb (channel targeting non-skin Mesh node)
    save(
        "bad_anim_non_skin_target.glb",
        add_animations_to_glb(
            base_two_glb,
            [
                {
                    "name": "bad_target",
                    "extras": {"fps": 30, "frame_count": 16, "loop": False, "root_motion": False, "events": []},
                    "channels": [
                        {
                            "target": "Mesh",
                            "path": "rotation",
                            "times": [0.0, 0.5],
                            "values": [(0.0, 0.0, 0.0, 1.0), quat_x(10.0)],
                        }
                    ],
                }
            ],
        ),
    )

    # 5. bad_anim_cubicspline.glb (disallowed CUBICSPLINE sampler)
    save(
        "bad_anim_cubicspline.glb",
        add_animations_to_glb(
            base_two_glb,
            [
                {
                    "name": "cubic_clip",
                    "extras": {"fps": 30, "frame_count": 16, "loop": False, "root_motion": False, "events": []},
                    "channels": [
                        {
                            "target": "body",
                            "path": "rotation",
                            "interpolation": "CUBICSPLINE",
                            "times": [0.0, 0.5],
                            "values": [
                                (0.0, 0.0, 0.0, 0.0),
                                (0.0, 0.0, 0.0, 1.0),
                                (0.0, 0.0, 0.0, 0.0),
                                (0.0, 0.0, 0.0, 0.0),
                                quat_x(15.0),
                                (0.0, 0.0, 0.0, 0.0),
                            ],
                        }
                    ],
                }
            ],
        ),
    )

    # 6. bad_anim_non_unit_quat.glb (non-unit quaternion norm = 2.0)
    save(
        "bad_anim_non_unit_quat.glb",
        add_animations_to_glb(
            base_two_glb,
            [
                {
                    "name": "bad_quat",
                    "extras": {"fps": 30, "frame_count": 16, "loop": False, "root_motion": False, "events": []},
                    "channels": [
                        {
                            "target": "body",
                            "path": "rotation",
                            "times": [0.0, 0.5],
                            "values": [(0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 2.0)],
                        }
                    ],
                }
            ],
        ),
    )

    # 7. bad_anim_bone_scale.glb (animated non-unit bone scale)
    save(
        "bad_anim_bone_scale.glb",
        add_animations_to_glb(
            base_two_glb,
            [
                {
                    "name": "bad_scale",
                    "extras": {"fps": 30, "frame_count": 16, "loop": False, "root_motion": False, "events": []},
                    "channels": [
                        {
                            "target": "body",
                            "path": "scale",
                            "times": [0.0, 0.5],
                            "values": [(1.0, 1.0, 1.0), (1.5, 1.5, 1.5)],
                        }
                    ],
                }
            ],
        ),
    )

    # 8. bad_anim_broken_loop.glb (loop=true with 45 deg start/end seam break)
    save(
        "bad_anim_broken_loop.glb",
        add_animations_to_glb(
            base_two_glb,
            [
                {
                    "name": "broken_loop",
                    "extras": {"fps": 30, "frame_count": 31, "loop": True, "root_motion": False, "events": []},
                    "channels": [
                        {
                            "target": "body",
                            "path": "rotation",
                            "times": [0.0, 0.5, 1.0],
                            "values": [(0.0, 0.0, 0.0, 1.0), quat_x(20.0), quat_x(45.0)],
                        }
                    ],
                }
            ],
        ),
    )

    # 9. bad_anim_unsorted_joints.glb (skins[0].joints child placed before parent)
    save(
        "bad_anim_unsorted_joints.glb",
        add_animations_to_glb(
            base_two_glb,
            [
                {
                    "name": "unsorted_rig",
                    "extras": {"fps": 30, "frame_count": 16, "loop": False, "root_motion": False, "events": []},
                    "channels": [
                        {
                            "target": "body",
                            "path": "rotation",
                            "times": [0.0, 0.5],
                            "values": [(0.0, 0.0, 0.0, 1.0), quat_x(10.0)],
                        }
                    ],
                }
            ],
            reverse_two_bone_skin_order=True,
        ),
    )

    # 10. bad_anim_floor_penetration.glb (valid glTF, dips hips -0.5m below y=0 in Blender depsgraph)
    save(
        "bad_anim_floor_penetration.glb",
        add_animations_to_glb(
            good_rig_glb,
            [
                {
                    "name": "floor_dip",
                    "extras": {"fps": 30, "frame_count": 31, "loop": True, "root_motion": False, "events": []},
                    "channels": [
                        {
                            "target": "hips",
                            "path": "translation",
                            "times": [0.0, 0.5, 1.0],
                            "values": [(0.0, 0.92, 0.0), (0.0, 0.42, 0.0), (0.0, 0.92, 0.0)],
                        }
                    ],
                }
            ],
        ),
    )

    return written


def build_calibration_sheets() -> dict[str, Path]:
    CAL_DIR.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    def draw_3d_sheet(name: str, broken: bool) -> None:
        sheet = Image.new("RGB", (512, 256), (34, 38, 44))
        draw = ImageDraw.Draw(sheet)
        labels = ["FRONT", "BACK", "SIDE", "TOP", "3/4 HERO", "WIREFRAME"]
        for i, lbl in enumerate(labels):
            col, row = i % 3, i // 3
            x0, y0 = col * 170 + 2, row * 128 + 2
            x1, y1 = x0 + 164, y0 + 122
            draw.rectangle([x0, y0, x1, y1], fill=(52, 58, 66), outline=(90, 98, 110))
            # Floor grid line
            draw.line([x0 + 12, y1 - 24, x1 - 12, y1 - 24], fill=(80, 130, 90), width=1)
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2 - 4
            if not broken:
                fill = (165, 115, 65) if lbl != "WIREFRAME" else (70, 76, 84)
                outline = (220, 190, 130) if lbl != "WIREFRAME" else (120, 230, 180)
                draw.rectangle([cx - 28, cy - 24, cx + 28, y1 - 24], fill=fill, outline=outline, width=2)
                draw.line([cx - 28, cy - 24, cx + 28, y1 - 24], fill=outline, width=1)
            else:
                # Broken silhouette: floating disconnected pieces + inverted dark face
                draw.polygon([(cx - 32, cy - 35), (cx + 24, cy - 28), (cx + 8, cy + 5)], fill=(18, 18, 22), outline=(220, 70, 70))
                draw.rectangle([cx + 18, cy + 16, cx + 38, cy + 32], fill=(200, 60, 60))
            draw.text((x0 + 6, y0 + 4), lbl, fill=(230, 235, 240))
        p = CAL_DIR / name
        sheet.save(p, format="PNG")
        written[name] = p

    def draw_2d_sheet(name: str, broken: bool) -> None:
        sheet = Image.new("RGB", (256, 256), (30, 30, 30))
        draw = ImageDraw.Draw(sheet)
        swatches = [
            (0, 0, "CHECKER", None),
            (128, 0, "DARK", (30, 30, 30)),
            (0, 128, "LIGHT", (245, 245, 245)),
            (128, 128, "MID", (128, 128, 128)),
        ]
        for sx, sy, lbl, bg in swatches:
            if bg is None:
                for cy in range(sy, sy + 128, 16):
                    for cx in range(sx, sx + 128, 16):
                        c = (200, 200, 200) if ((cx // 16 + cy // 16) % 2 == 0) else (150, 150, 150)
                        draw.rectangle([cx, cy, cx + 15, cy + 15], fill=c)
            else:
                draw.rectangle([sx, sy, sx + 127, sy + 127], fill=bg)
            cx, cy = sx + 64, sy + 64
            if not broken:
                draw.polygon(
                    [(cx, cy - 36), (cx + 30, cy - 18), (cx + 22, cy + 28), (cx, cy + 42), (cx - 22, cy + 28), (cx - 30, cy - 18)],
                    fill=(70, 130, 210),
                    outline=(225, 195, 80),
                )
            else:
                # White halo fringe + cropped bottom edge
                draw.ellipse([cx - 34, cy - 10, cx + 34, sy + 127], fill=(255, 255, 255))
                draw.ellipse([cx - 28, cy - 4, cx + 28, sy + 124], fill=(90, 82, 78))
            draw.text((sx + 4, sy + 4), lbl, fill=(255, 90, 90) if bg == (245, 245, 245) else (235, 235, 235))
        p = CAL_DIR / name
        sheet.save(p, format="PNG")
        written[name] = p

    draw_3d_sheet("cal_3d_good_crate.png", broken=False)
    draw_3d_sheet("cal_3d_bad_broken_normals.png", broken=True)
    draw_2d_sheet("cal_2d_good_shield.png", broken=False)
    draw_2d_sheet("cal_2d_bad_alpha_fringe.png", broken=True)
    return written


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    written_3d = build_3d_fixtures()
    written_anim = build_anim_fixtures()
    written_2d = build_2d_fixtures()
    written_cal = build_calibration_sheets()
    print(
        f"Generated {len(written_3d)} 3D fixtures, {len(written_anim)} animated fixtures, "
        f"{len(written_2d)} 2D fixtures, {len(written_cal)} calibration sheets in {OUT_DIR}"
    )


if __name__ == "__main__":
    main()
