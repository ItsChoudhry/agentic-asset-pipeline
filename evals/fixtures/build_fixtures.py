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
FLOAT = 5126
UNSIGNED_SHORT = 5123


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
        "asset": {"version": "2.0", "generator": "asset-factory-build_fixtures"},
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
        "asset": {"version": "2.0", "generator": "asset-factory-build_fixtures"},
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
    written_2d = build_2d_fixtures()
    written_cal = build_calibration_sheets()
    print(f"Generated {len(written_3d)} 3D fixtures, {len(written_2d)} 2D fixtures, {len(written_cal)} calibration sheets in {OUT_DIR}")


if __name__ == "__main__":
    main()
