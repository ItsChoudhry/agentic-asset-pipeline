#!/usr/bin/env python3
"""Pure-bmesh deformation-ready geometry and vertex-wind builders for Blender 5.3."""

from __future__ import annotations

import math
from typing import Iterable

import bmesh
import bpy
from mathutils import Matrix, Vector


def _link_bmesh_object(
    name: str,
    bm: bmesh.types.BMesh,
    mat: bpy.types.Material | None = None,
) -> bpy.types.Object:
    if len(bm.faces) > 0:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def _orthonormal_frame(tangent: Vector) -> tuple[Vector, Vector, Vector]:
    t = tangent.normalized()
    up = Vector((0.0, 1.0, 0.0)) if abs(t.y) < 0.9 else Vector((1.0, 0.0, 0.0))
    u = up.cross(t).normalized()
    v = t.cross(u).normalized()
    return u, v, t


def _add_ring(
    bm: bmesh.types.BMesh,
    center: Vector,
    u: Vector,
    v: Vector,
    rx: float,
    ry: float,
    segments: int,
) -> list[bmesh.types.BMVert]:
    ring: list[bmesh.types.BMVert] = []
    for i in range(segments):
        ang = (2.0 * math.pi * i) / segments
        pt = center + u * (math.cos(ang) * rx) + v * (math.sin(ang) * ry)
        ring.append(bm.verts.new(pt))
    return ring


def _bridge_rings(
    bm: bmesh.types.BMesh,
    r0: list[bmesh.types.BMVert],
    r1: list[bmesh.types.BMVert],
) -> None:
    n = len(r0)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((r0[i], r0[j], r1[j], r1[i]))


def _cap_ring(
    bm: bmesh.types.BMesh,
    ring: list[bmesh.types.BMVert],
    center: Vector,
    flip: bool = False,
) -> None:
    cvert = bm.verts.new(center)
    n = len(ring)
    for i in range(n):
        j = (i + 1) % n
        if flip:
            bm.faces.new((cvert, ring[j], ring[i]))
        else:
            bm.faces.new((cvert, ring[i], ring[j]))


def build_jointed_limb(
    name: str = "Limb",
    start: tuple[float, float, float] | Vector = (0.0, 0.0, 0.0),
    mid: tuple[float, float, float] | Vector = (0.0, 0.0, -0.4),
    end: tuple[float, float, float] | Vector = (0.0, 0.0, -0.8),
    radius_top: float = 0.07,
    radius_mid: float = 0.055,
    radius_bot: float = 0.045,
    segments: int = 8,
    joint_loops: int = 3,
    joint_style: str = "accordion",
    cap_ends: bool = True,
    mat: bpy.types.Material | None = None,
) -> bpy.types.Object:
    """Build a segmented limb with 3-loop accordion or diamond-fan topology at mid-joint."""
    p_start = Vector(start)
    p_mid = Vector(mid)
    p_end = Vector(end)
    d1 = p_mid - p_start
    d2 = p_end - p_mid
    l1 = d1.length
    l2 = d2.length
    if l1 < 1e-4 or l2 < 1e-4:
        raise ValueError("Limb segments must have length >= 1e-4")

    t1 = d1.normalized()
    t2 = d2.normalized()
    t_mid = (t1 + t2).normalized() if (t1 + t2).length > 1e-4 else t1

    segs = max(6, int(segments))
    loop_gap = min(l1, l2) * 0.14
    # Build sample stations: (pos, tangent, radius)
    stations: list[tuple[Vector, Vector, float]] = [
        (p_start, t1, float(radius_top)),
        (p_start + d1 * 0.5, t1, 0.5 * (radius_top + radius_mid)),
    ]
    n_jloops = max(1, int(joint_loops))
    if n_jloops >= 3:
        stations.append((p_mid - t1 * loop_gap, (t1 + t_mid).normalized(), float(radius_mid) * 1.02))
        stations.append((p_mid, t_mid, float(radius_mid) * (1.05 if joint_style == "accordion" else 1.0)))
        stations.append((p_mid + t2 * loop_gap, (t2 + t_mid).normalized(), float(radius_mid) * 1.02))
    else:
        stations.append((p_mid, t_mid, float(radius_mid)))

    stations.extend([
        (p_mid + d2 * 0.5, t2, 0.5 * (radius_mid + radius_bot)),
        (p_end, t2, float(radius_bot)),
    ])

    bm = bmesh.new()
    rings: list[list[bmesh.types.BMVert]] = []
    # Keep consistent frame along limb via parallel transport
    u_prev, v_prev, t_prev = _orthonormal_frame(stations[0][1])
    for idx, (pos, tang, rad) in enumerate(stations):
        if idx > 0:
            rot = t_prev.rotation_difference(tang)
            u_prev = (rot @ u_prev).normalized()
            v_prev = tang.cross(u_prev).normalized()
            t_prev = tang
        rings.append(_add_ring(bm, pos, u_prev, v_prev, rad, rad, segs))

    for idx in range(len(rings) - 1):
        _bridge_rings(bm, rings[idx], rings[idx + 1])

    if cap_ends:
        _cap_ring(bm, rings[0], p_start, flip=True)
        _cap_ring(bm, rings[-1], p_end, flip=False)

    if joint_style == "diamond_fan" and n_jloops >= 3:
        # Collapse inner-bend vertices across the 3-loop joint cluster for 3-to-1 fan topology
        j_idx = 3  # center mid ring
        r_prev = rings[j_idx - 1]
        r_mid = rings[j_idx]
        r_next = rings[j_idx + 1]
        # Inner bend side approximates +t1 x (t1 x t2) or -Y_bl for knee/elbow
        bend_dir = (t2 - t1)
        if bend_dir.length < 1e-4:
            bend_dir = u_prev
        else:
            bend_dir.normalize()
        # Pick the vertex index facing opposite bend_dir (inner crease)
        inner_i = min(range(segs), key=lambda k: (r_mid[k].co - p_mid).dot(bend_dir))
        merge_verts = [v for v in (r_mid[inner_i], r_prev[inner_i], r_next[inner_i]) if v.is_valid]
        if len(merge_verts) >= 2:
            bmesh.ops.pointmerge(bm, verts=merge_verts, merge_co=merge_verts[0].co)

    return _link_bmesh_object(name, bm, mat=mat)


def build_torso_with_shoulder_loops(
    name: str = "Torso",
    waist_z: float = 0.92,
    chest_z: float = 1.38,
    shoulder_z: float = 1.46,
    waist_rx: float = 0.14,
    waist_ry: float = 0.10,
    chest_rx: float = 0.19,
    chest_ry: float = 0.12,
    shoulder_width: float = 0.38,
    segments: int = 12,
    mat: bpy.types.Material | None = None,
) -> bpy.types.Object:
    """Build a low-poly torso with hip-to-shoulder loops and extruded shoulder sockets."""
    segs = max(8, int(segments))
    if segs % 2 != 0:
        segs += 1
    bm = bmesh.new()

    h_span = max(shoulder_z - waist_z, 0.1)
    levels = [
        (waist_z, waist_rx, waist_ry),
        (waist_z + 0.32 * h_span, 0.5 * (waist_rx + chest_rx), 0.5 * (waist_ry + chest_ry)),
        (chest_z, chest_rx, chest_ry),
        (shoulder_z, max(chest_rx, shoulder_width * 0.48), chest_ry * 0.88),
        (shoulder_z + 0.05 * h_span, waist_rx * 0.55, waist_ry * 0.65),
    ]

    u = Vector((1.0, 0.0, 0.0))
    v = Vector((0.0, 1.0, 0.0))
    rings = [_add_ring(bm, Vector((0.0, 0.0, z)), u, v, rx, ry, segs) for z, rx, ry in levels]
    for i in range(len(rings) - 1):
        _bridge_rings(bm, rings[i], rings[i + 1])

    _cap_ring(bm, rings[0], Vector((0.0, 0.0, waist_z)), flip=True)
    _cap_ring(bm, rings[-1], Vector((0.0, 0.0, levels[-1][0])), flip=False)

    # Add shoulder-loop reliefs between chest and shoulder rings on ±X sides
    bm.faces.ensure_lookup_table()
    chest_mid_z = 0.5 * (chest_z + shoulder_z)
    side_faces = [
        f
        for f in bm.faces
        if abs(f.calc_center_median().z - chest_mid_z) < 0.45 * abs(shoulder_z - chest_z) + 0.03
        and abs(f.normal.x) > 0.65
    ]
    if side_faces:
        res = bmesh.ops.inset_individual(bm, faces=side_faces, thickness=0.015, depth=0.012)
        _ = res

    return _link_bmesh_object(name, bm, mat=mat)


def build_cloth_strip(
    name: str = "ClothStrip",
    top_center: tuple[float, float, float] | Vector = (0.0, 0.12, 1.42),
    width_top: float = 0.34,
    width_bot: float = 0.46,
    length: float = 0.95,
    cols: int = 4,
    rows: int = 6,
    thickness: float = 0.014,
    drape_offset_y: float = 0.08,
    mat: bpy.types.Material | None = None,
) -> bpy.types.Object:
    """Build a quad-grid cloth strip (cape/skirt) aligned to an FK chain with optional thickness."""
    c_cnt = max(1, int(cols))
    r_cnt = max(1, int(rows))
    top_c = Vector(top_center)
    bm = bmesh.new()

    front_grid: list[list[bmesh.types.BMVert]] = []
    for r in range(r_cnt + 1):
        t = r / r_cnt
        w = width_top * (1.0 - t) + width_bot * t
        z = top_c.z - t * float(length)
        y = top_c.y + float(drape_offset_y) * (t ** 1.2)
        row_verts: list[bmesh.types.BMVert] = []
        for c in range(c_cnt + 1):
            u = c / c_cnt - 0.5
            x = top_c.x + u * w
            row_verts.append(bm.verts.new((x, y, z)))
        front_grid.append(row_verts)

    for r in range(r_cnt):
        for c in range(c_cnt):
            bm.faces.new((
                front_grid[r][c],
                front_grid[r][c + 1],
                front_grid[r + 1][c + 1],
                front_grid[r + 1][c],
            ))

    if thickness > 1e-5:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        back_grid: list[list[bmesh.types.BMVert]] = []
        for r in range(r_cnt + 1):
            row_b: list[bmesh.types.BMVert] = []
            for c in range(c_cnt + 1):
                fv = front_grid[r][c]
                n = fv.normal if fv.normal.length > 1e-6 else Vector((0.0, 1.0, 0.0))
                row_b.append(bm.verts.new(fv.co - n * float(thickness)))
            back_grid.append(row_b)

        for r in range(r_cnt):
            for c in range(c_cnt):
                bm.faces.new((
                    back_grid[r][c + 1],
                    back_grid[r][c],
                    back_grid[r + 1][c],
                    back_grid[r + 1][c + 1],
                ))

        # Stitch perimeter quads
        for c in range(c_cnt):
            bm.faces.new((front_grid[0][c + 1], front_grid[0][c], back_grid[0][c], back_grid[0][c + 1]))
            bm.faces.new((front_grid[r_cnt][c], front_grid[r_cnt][c + 1], back_grid[r_cnt][c + 1], back_grid[r_cnt][c]))
        for r in range(r_cnt):
            bm.faces.new((front_grid[r][0], front_grid[r + 1][0], back_grid[r + 1][0], back_grid[r][0]))
            bm.faces.new((front_grid[r + 1][c_cnt], front_grid[r][c_cnt], back_grid[r][c_cnt], back_grid[r + 1][c_cnt]))

    return _link_bmesh_object(name, bm, mat=mat)


def paint_foliage_wind_colors(
    mesh_obj: bpy.types.Object,
    primary_axis: str = "Z",
    flutter_freq: float = 1.0,
    tip_radius: float | None = None,
    phase_seed: float = 0.0,
    attr_name: str = "Color",
) -> bpy.types.Attribute:
    """Paint Crytek/GPU Gems 3 RGBA COLOR_0 wind weights on POINT domain and mark active."""
    if mesh_obj.type != "MESH" or mesh_obj.data is None:
        raise ValueError(f"Expected MESH object, got '{mesh_obj.type}'")

    mesh = mesh_obj.data
    verts = mesh.vertices
    if len(verts) == 0:
        raise ValueError(f"Mesh '{mesh_obj.name}' has 0 vertices")

    axis_map = {"X": 0, "Y": 1, "Z": 2}
    ax_idx = axis_map.get(primary_axis.upper())
    if ax_idx is None:
        raise ValueError(f"Invalid primary_axis '{primary_axis}' (expected X, Y, or Z)")

    ax_vals = [v.co[ax_idx] for v in verts]
    min_ax = min(ax_vals)
    max_ax = max(ax_vals)
    span_ax = max(max_ax - min_ax, 1e-5)

    other_axes = [i for i in (0, 1, 2) if i != ax_idx]
    cx = sum(v.co[other_axes[0]] for v in verts) / len(verts)
    cy = sum(v.co[other_axes[1]] for v in verts) / len(verts)
    rad_dists = [
        math.hypot(v.co[other_axes[0]] - cx, v.co[other_axes[1]] - cy)
        for v in verts
    ]
    max_rad = float(tip_radius) if (tip_radius is not None and tip_radius > 1e-5) else max(max(rad_dists), 1e-5)

    existing = mesh.color_attributes.get(attr_name)
    if existing is not None:
        mesh.color_attributes.remove(existing)
    ca = mesh.color_attributes.new(name=attr_name, type="FLOAT_COLOR", domain="POINT")

    freq = float(flutter_freq)
    seed = float(phase_seed)
    for idx, v in enumerate(verts):
        h = max(0.0, min(1.0, (v.co[ax_idx] - min_ax) / span_ax))
        rad = max(0.0, min(1.0, rad_dists[idx] / max_rad))

        # R: primary trunk/branch sway phase
        r_val = 0.5 + 0.5 * math.sin(seed + v.co.x * 1.7 + v.co.y * 2.3)
        # G: branch/leaf flutter phase
        g_val = 0.5 + 0.5 * math.cos((v.co.x * 5.3 + v.co.y * 4.7 + v.co.z * 3.1) * freq + seed)
        # B: tip flutter amplitude
        b_val = max(0.0, min(1.0, rad * (0.25 + 0.75 * h)))
        # A: vertical stiffness / height gradient (0 anchored at base, 1 at tips)
        a_val = max(0.0, min(1.0, h ** 1.2))

        ca.data[idx].color = (
            max(0.0, min(1.0, r_val)),
            max(0.0, min(1.0, g_val)),
            b_val,
            a_val,
        )

    ca_idx = list(mesh.color_attributes).index(ca)
    mesh.color_attributes.active_color = ca
    mesh.color_attributes.active_color_index = ca_idx
    mesh.color_attributes.render_color_index = ca_idx
    mesh.update()
    return ca
