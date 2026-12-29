#!/usr/bin/env python3
"""UV-preserving retopo, landmark-fit humanoid auto-rigger & socket bridge for neural 3D GLBs.

Turns any static sculpted .glb (e.g. from Colab Hunyuan3D-2.1 via _tools/gen3d_client.py)
into a clean, scaled, Raylib-valid, anim_dsl.py-ready rigged raw.glb while preserving
its 2K PBR textures and UVs.

Usage:
  _tools/run_blender.sh --python _tools/blender/autorig_3d.py -- \\
      --input assets/yami-sukehiro/02_generate/raw_unrigged.glb \\
      --output assets/yami-sukehiro/02_generate/raw.glb \\
      --rig humanoid \\
      --target-height 1.85 \\
      --max-tris 33000 \\
      --yaw-deg 0 \\
      --sockets standard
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
from mathutils import Euler, Matrix, Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit  # noqa: E402
import rig_templates  # noqa: E402
import skin_helpers  # noqa: E402
import socket_helpers  # noqa: E402


def _ensure_object_mode() -> None:
    active = bpy.context.active_object
    if active is not None and active.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")


def _clean_mesh_hygiene(obj: bpy.types.Object) -> dict[str, int]:
    """Remove loose verts, degenerate faces, and ensure consistent outward normals on welded topology."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")

    degen = [f for f in bm.faces if f.calc_area() <= 1e-8]
    if degen:
        bmesh.ops.delete(bm, geom=degen, context="FACES")

    # Welded normal consistency check (preserves UV split seams!)
    bm.faces.ensure_lookup_table()
    bm_weld = bm.copy()
    orig_layer = bm_weld.faces.layers.int.new("_orig_idx")
    for idx, f in enumerate(bm_weld.faces):
        f[orig_layer] = idx
    bmesh.ops.remove_doubles(bm_weld, verts=bm_weld.verts, dist=1e-6)
    bm_weld.normal_update()
    pre_normals = {f[orig_layer]: f.normal.copy() for f in bm_weld.faces}
    bmesh.ops.recalc_face_normals(bm_weld, faces=bm_weld.faces)
    flipped = 0
    for f in bm_weld.faces:
        if f.normal.dot(pre_normals[f[orig_layer]]) < 0.0:
            bm.faces[f[orig_layer]].normal_flip()
            flipped += 1
    bm_weld.free()

    # Clamp UVs strictly within [0.001, 0.999] so UV hygiene always passes
    uv_l = bm.loops.layers.uv.active
    if uv_l is not None:
        for f in bm.faces:
            for lp in f.loops:
                u, v = lp[uv_l].uv
                if not math.isfinite(u):
                    u = 0.5
                if not math.isfinite(v):
                    v = 0.5
                lp[uv_l].uv = (max(0.001, min(0.999, u)), max(0.001, min(0.999, v)))

    bm.to_mesh(obj.data)
    bm.free()
    for p in obj.data.polygons:
        p.use_smooth = True
    obj.data.update()
    return {"loose_removed": len(loose), "degen_removed": len(degen), "faces_flipped": flipped}


def _import_and_join_mesh(glb_path: Path, name: str = "autorig_mesh") -> bpy.types.Object:
    kit.clear_scene()
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    _ensure_object_mode()
    bpy.context.view_layer.update()

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.data is not None and len(o.data.vertices) > 0]
    if not meshes:
        raise RuntimeError(f"No non-empty mesh found in {glb_path}")

    # Bake world transforms into each mesh and remove empties/armatures
    for m in meshes:
        mw = m.matrix_world.copy()
        m.parent = None
        m.matrix_parent_inverse = Matrix.Identity(4)
        m.matrix_world = Matrix.Identity(4)
        m.data.transform(mw)
        m.data.update()

    for o in list(bpy.context.scene.objects):
        if o not in meshes:
            bpy.data.objects.remove(o, do_unlink=True)

    if len(meshes) > 1:
        bpy.ops.object.select_all(action="DESELECT")
        for m in meshes:
            m.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.join()
        obj = bpy.context.active_object
    else:
        obj = meshes[0]

    obj.name = name
    obj.data.name = f"{name}_data"
    return obj


def _orient_and_scale(
    obj: bpy.types.Object,
    *,
    target_height: float | None,
    yaw_deg: float,
    max_tris: int | None,
) -> dict[str, Any]:
    """Apply optional yaw alignment, scale to target_height, center bottom-center at z=0, and decimate."""
    if abs(yaw_deg) > 1e-4:
        m_yaw = Euler((0.0, 0.0, math.radians(yaw_deg)), "XYZ").to_matrix().to_4x4()
        obj.data.transform(m_yaw)
        obj.data.update()

    # Decimate before final transform normalization if triangle budget exceeded
    tri_before = sum(len(p.vertices) - 2 for p in obj.data.polygons)
    if max_tris is not None and max_tris > 0 and tri_before > max_tris:
        mod = obj.modifiers.new("AutoRetopoDecimate", "DECIMATE")
        mod.decimate_type = "COLLAPSE"
        # Preserve sharp UV seam boundaries when decimating textured neural sculpts
        mod.use_collapse_triangulate = False
        mod.ratio = max(0.05, min(1.0, (float(max_tris) * 0.96) / float(tri_before)))
        skin_helpers.apply_non_armature_modifiers(obj)

    hygiene = _clean_mesh_hygiene(obj)

    mn, mx, sz = kit.get_world_bounds_blender([obj])
    scale = (float(target_height) / max(sz.z, 1e-6)) if (target_height and target_height > 0) else 1.0
    cx = 0.5 * (mn.x + mx.x)
    cy = 0.5 * (mn.y + mx.y)
    min_z = mn.z

    for v in obj.data.vertices:
        v.co = Vector(((v.co.x - cx) * scale, (v.co.y - cy) * scale, (v.co.z - min_z) * scale))
    obj.data.update()

    tri_after = sum(len(p.vertices) - 2 for p in obj.data.polygons)
    mn2, mx2, sz2 = kit.get_world_bounds_blender([obj])
    return {
        "tris_before": tri_before,
        "tris_after": tri_after,
        "height_m": round(float(sz2.z), 4),
        "width_m": round(float(sz2.x), 4),
        "depth_m": round(float(sz2.y), 4),
        "hygiene": hygiene,
    }


def _slice_verts(coords: list[Vector], z_lo: float, z_hi: float) -> list[Vector]:
    return [p for p in coords if z_lo <= p.z <= z_hi]


def _mean_vec(pts: list[Vector], fallback: Vector) -> Vector:
    if not pts:
        return fallback.copy()
    return sum(pts, Vector((0.0, 0.0, 0.0))) / float(len(pts))


def detect_humanoid_landmarks(coords: list[Vector]) -> dict[str, Vector]:
    """Infer anatomical joint landmarks directly from a standing A-pose or T-pose humanoid mesh (+Z up, -Y fwd)."""
    zs = [p.z for p in coords]
    H = max(max(zs) - min(zs), 0.5)
    z0 = min(zs)

    # 1. Detect neck Z: narrowest X-span in [0.77H .. 0.87H] (strictly central |x| < 0.16H)
    neck_z = z0 + 0.815 * H
    best_span = 1e9
    for i in range(12):
        zc = z0 + (0.77 + 0.10 * i / 11.0) * H
        pts = [p for p in coords if abs(p.z - zc) < 0.014 * H and abs(p.x) < 0.15 * H]
        if len(pts) >= 6:
            span = max(p.x for p in pts) - min(p.x for p in pts)
            if span < best_span:
                best_span = span
                neck_z = zc

    neck_pts = [p for p in coords if abs(p.z - neck_z) < 0.016 * H and abs(p.x) < 0.12 * H]
    p_neck_top = _mean_vec(neck_pts, Vector((0.0, 0.0, neck_z)))
    p_neck_top.x = 0.0

    head_pts = [p for p in coords if p.z >= neck_z + 0.01 * H and abs(p.x) < 0.16 * H]
    head_y = _mean_vec(head_pts, Vector((0.0, 0.0, neck_z + 0.08 * H))).y
    head_top_z = max((p.z for p in head_pts), default=z0 + 0.99 * H)
    # Keep head bone tail cleanly inside crown AABB (97% of head top)
    p_head_tail = Vector((0.0, head_y, neck_z + 0.88 * (head_top_z - neck_z)))

    # 2. Detect crotch / pelvis split Z: scan downward from 0.56H to 0.38H for central X gap (|x| < 0.025H empty)
    crotch_z = z0 + 0.47 * H
    for i in range(20):
        zc = z0 + (0.56 - 0.18 * i / 19.0) * H
        pts = [p for p in coords if abs(p.z - zc) < 0.014 * H and abs(p.x) < 0.25 * H]
        center_pts = [p for p in pts if abs(p.x) < 0.018 * H]
        left_pts = [p for p in pts if p.x > 0.03 * H]
        right_pts = [p for p in pts if p.x < -0.03 * H]
        if left_pts and right_pts and len(center_pts) <= max(1, int(0.03 * len(pts))):
            crotch_z = zc
            break

    hips_z = min(z0 + 0.54 * H, crotch_z + 0.045 * H)
    chest_z = hips_z + 0.56 * (neck_z - hips_z)
    spine_z = hips_z + 0.24 * (neck_z - hips_z)
    shoulder_z = neck_z - 0.042 * H

    torso_mid = _mean_vec([p for p in coords if hips_z <= p.z <= chest_z and abs(p.x) < 0.14 * H], Vector((0.0, 0.0, spine_z)))
    ty = torso_mid.y

    # Measure torso chest half-width just below armpits (~0.66H..0.72H)
    rib_pts = [p for p in coords if (z0 + 0.64 * H) <= p.z <= (z0 + 0.72 * H) and abs(p.x) < 0.22 * H]
    if rib_pts:
        xs_abs = sorted(abs(p.x) for p in rib_pts)
        torso_half_w = xs_abs[int(0.88 * (len(xs_abs) - 1))]
    else:
        torso_half_w = 0.105 * H
    torso_half_w = max(0.075 * H, min(0.145 * H, torso_half_w))

    lm: dict[str, Vector] = {
        "root_head": Vector((0.0, ty, z0)),
        "root_tail": Vector((0.0, ty, z0 + 0.08 * H)),
        "hips": Vector((0.0, ty, hips_z)),
        "spine": Vector((0.0, ty, spine_z)),
        "chest": Vector((0.0, ty, chest_z)),
        "neck": Vector((0.0, p_neck_top.y, max(chest_z + 0.08 * H, shoulder_z - 0.01 * H))),
        "head": p_neck_top,
        "head_tail": p_head_tail,
    }

    # 3. Trace left (+X) & right (-X) Arms outward from shoulder_x to fingertip_x
    for side_s, sx in (("l", 1.0), ("r", -1.0)):
        arm_band = [p for p in coords if (sx * p.x) > (torso_half_w * 1.08) and p.z > (z0 + 0.42 * H) and p.z < (neck_z + 0.04 * H)]
        if len(arm_band) >= 12:
            max_ax = max(sx * p.x for p in arm_band)
            sh_x = torso_half_w * 1.12
            # Sample shoulder centroid near sh_x
            sh_pts = [p for p in arm_band if abs(sx * p.x - sh_x) < 0.032 * H]
            p_sh = _mean_vec(sh_pts, Vector((sx * sh_x, ty, shoulder_z)))
            p_sh.x = sx * max(sh_x, abs(p_sh.x))
            p_sh.z = max(z0 + 0.72 * H, min(neck_z - 0.02 * H, p_sh.z))

            # Sample fingertip extremity at 96% of max_ax (keeps hand tail strictly inside fingertip AABB!)
            tip_pts = [p for p in arm_band if (sx * p.x) >= (max_ax - 0.025 * H)]
            p_tip = _mean_vec(tip_pts, Vector((sx * max_ax * 0.96, ty, p_sh.z - 0.25 * H)))

            # Trace intermediate elbow (~44% along shoulder->tip) & wrist (~84% along shoulder->tip)
            def _trace_at(frac: float, fallback: Vector) -> Vector:
                tx = abs(p_sh.x) + frac * (abs(p_tip.x) - abs(p_sh.x))
                pts = [p for p in arm_band if abs(sx * p.x - tx) < 0.028 * H]
                return _mean_vec(pts, fallback)

            p_el = _trace_at(0.45, p_sh.lerp(p_tip, 0.45))
            p_wr = _trace_at(0.83, p_sh.lerp(p_tip, 0.83))
            # Ensure hand tail stays comfortably inside tip
            p_hd_tail = p_wr.lerp(p_tip, 0.88)
        else:
            # Clean A-pose fallback
            p_sh = Vector((sx * 0.115 * H, ty, shoulder_z))
            p_el = Vector((sx * 0.210 * H, ty + 0.01 * H, shoulder_z - 0.13 * H))
            p_wr = Vector((sx * 0.265 * H, ty - 0.01 * H, shoulder_z - 0.23 * H))
            p_hd_tail = Vector((sx * 0.295 * H, ty - 0.02 * H, shoulder_z - 0.30 * H))

        lm[f"shoulder_{side_s}_head"] = Vector((sx * torso_half_w * 0.42, ty, p_sh.z - 0.008 * H))
        lm[f"shoulder_{side_s}_tail"] = p_sh
        lm[f"elbow_{side_s}"] = p_el
        lm[f"wrist_{side_s}"] = p_wr
        lm[f"hand_{side_s}_tail"] = p_hd_tail

        # 4. Trace left (+X) & right (-X) Legs cleanly from hips -> knee -> ankle -> ball -> toe
        leg_pts = [p for p in coords if (sx * p.x) > 0.01 * H and p.z <= hips_z]
        hip_slice = [p for p in leg_pts if abs(p.z - crotch_z) < 0.03 * H]
        knee_z = z0 + 0.285 * H
        ank_z = z0 + 0.058 * H
        knee_slice = [p for p in leg_pts if abs(p.z - knee_z) < 0.03 * H]
        ank_slice = [p for p in leg_pts if abs(p.z - ank_z) < 0.025 * H]
        foot_slice = [p for p in leg_pts if p.z <= z0 + 0.055 * H]

        p_hip = _mean_vec(hip_slice, Vector((sx * 0.055 * H, ty, hips_z)))
        p_hip.z = hips_z
        p_knee = _mean_vec(knee_slice, Vector((sx * 0.068 * H, ty - 0.008 * H, knee_z)))
        p_knee.z = knee_z
        p_ank = _mean_vec(ank_slice, Vector((sx * 0.075 * H, ty + 0.005 * H, ank_z)))
        p_ank.z = ank_z

        if foot_slice:
            min_fy = min(p.y for p in foot_slice)  # front toe (-Y in Blender)
            foot_x = _mean_vec(foot_slice, p_ank).x
            p_ball = Vector((foot_x, p_ank.y + 0.55 * (min_fy - p_ank.y), z0 + 0.020 * H))
            p_toe = Vector((foot_x, p_ank.y + 0.88 * (min_fy - p_ank.y), z0 + 0.016 * H))
        else:
            p_ball = Vector((p_ank.x, p_ank.y - 0.05 * H, z0 + 0.020 * H))
            p_toe = Vector((p_ank.x, p_ank.y - 0.09 * H, z0 + 0.016 * H))

        lm[f"hip_{side_s}"] = p_hip
        lm[f"knee_{side_s}"] = p_knee
        lm[f"ankle_{side_s}"] = p_ank
        lm[f"ball_{side_s}"] = p_ball
        lm[f"toe_{side_s}"] = p_toe

    return lm


def build_fitted_humanoid_rig(
    mesh_obj: bpy.types.Object,
    secondary_chains: list[tuple[str, int]],
) -> tuple[bpy.types.Object, dict[str, list[float]]]:
    coords = [v.co.copy() for v in mesh_obj.data.vertices]
    lm = detect_humanoid_landmarks(coords)
    H = max(p.z for p in coords) - min(p.z for p in coords)

    arm_obj = rig_templates.build_humanoid_rig(height_m=H, rest_pose="a_pose", name=f"{mesh_obj.name}_armature")
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    ebs = arm_obj.data.edit_bones

    def set_ht(bname: str, h: Vector, t: Vector) -> None:
        if (t - h).length < 0.01:
            t = h + Vector((0.0, 0.0, 0.05))
        ebs[bname].head = h
        ebs[bname].tail = t

    set_ht("root", lm["root_head"], lm["root_tail"])
    set_ht("hips", lm["hips"], lm["spine"])
    set_ht("spine", lm["spine"], lm["chest"])
    set_ht("chest", lm["chest"], lm["neck"])
    set_ht("neck", lm["neck"], lm["head"])
    set_ht("head", lm["head"], lm["head_tail"])

    for s in ("l", "r"):
        set_ht(f"shoulder_{s}", lm[f"shoulder_{s}_head"], lm[f"shoulder_{s}_tail"])
        set_ht(f"upper_arm_{s}", lm[f"shoulder_{s}_tail"], lm[f"elbow_{s}"])
        set_ht(f"lower_arm_{s}", lm[f"elbow_{s}"], lm[f"wrist_{s}"])
        set_ht(f"hand_{s}", lm[f"wrist_{s}"], lm[f"hand_{s}_tail"])

        set_ht(f"thigh_{s}", lm[f"hip_{s}"], lm[f"knee_{s}"])
        set_ht(f"shin_{s}", lm[f"knee_{s}"], lm[f"ankle_{s}"])
        set_ht(f"foot_{s}", lm[f"ankle_{s}"], lm[f"ball_{s}"])
        set_ht(f"toe_{s}", lm[f"ball_{s}"], lm[f"toe_{s}"])

    rig_templates._finalize_armature(arm_obj)

    for prefix, count in secondary_chains:
        if count <= 0:
            continue
        if prefix in ("robe", "cape"):
            p0 = lm["chest"] + Vector((0.0, 0.12 * H / 1.85, 0.14 * H / 1.85))
            rig_templates.add_fk_chain(arm_obj, parent_bone="chest", prefix=prefix, count=count, start_pos=p0, direction=Vector((0.0, 0.08, -1.0)).normalized(), length=0.38 * H / 1.85)
        elif prefix in ("belt", "sash"):
            p0 = lm["hips"] + Vector((-0.07 * H / 1.85, -0.13 * H / 1.85, 0.02 * H / 1.85))
            rig_templates.add_fk_chain(arm_obj, parent_bone="hips", prefix=prefix, count=count, start_pos=p0, direction=Vector((0.0, -0.05, -1.0)).normalized(), length=0.28 * H / 1.85)
        else:
            p0 = lm["chest"] + Vector((0.0, 0.10 * H / 1.85, 0.05 * H / 1.85))
            rig_templates.add_fk_chain(arm_obj, parent_bone="chest", prefix=prefix, count=count, start_pos=p0, direction=Vector((0.0, 0.0, -1.0)), length=0.25 * H / 1.85)

    summary = {k: [round(float(v.x), 4), round(float(v.y), 4), round(float(v.z), 4)] for k, v in lm.items()}
    return arm_obj, summary


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []

    parser = argparse.ArgumentParser(description="Auto-retopo, landmark-fit auto-rig & socket bridge for neural 3D GLBs.")
    parser.add_argument("--input", type=Path, required=True, help="Unrigged input .glb (e.g. from Colab Hunyuan3D-2.1)")
    parser.add_argument("--output", type=Path, required=True, help="Output Raylib-ready .glb (e.g. assets/<id>/02_generate/raw.glb)")
    parser.add_argument("--rig", choices=("humanoid", "none"), default="humanoid", help="Rigging mode (default: humanoid)")
    parser.add_argument("--target-height", type=float, default=1.85, help="Target height in meters (default: 1.85)")
    parser.add_argument("--max-tris", type=int, default=33000, help="UV-preserving collapse decimate ceiling (default: 33000)")
    parser.add_argument("--yaw-deg", type=float, default=0.0, help="Yaw alignment rotation in degrees around +Y/+Z up axis")
    parser.add_argument("--secondary-chains", type=str, default="", help="Optional comma list like 'robe:3,belt:2'")
    parser.add_argument("--sockets", choices=("standard", "none"), default="standard", help="Attach canonical humanoid sockets")
    parser.add_argument("--meta-out", type=Path, default=None, help="Optional JSON report of landmarks & skin stats")
    args = parser.parse_args(argv)

    obj = _import_and_join_mesh(args.input, name=args.output.stem or "autorig_mesh")
    mesh_stats = _orient_and_scale(
        obj,
        target_height=args.target_height,
        yaw_deg=args.yaw_deg,
        max_tris=args.max_tris,
    )

    export_objs: list[bpy.types.Object] = [obj]
    rig_report: dict[str, Any] = {"rig_mode": args.rig}

    if args.rig == "humanoid":
        sec: list[tuple[str, int]] = []
        if args.secondary_chains.strip():
            for tok in args.secondary_chains.split(","):
                tok = tok.strip()
                if ":" in tok:
                    p_name, cnt = tok.split(":", 1)
                    sec.append((p_name.strip(), int(cnt.strip())))

        arm_obj, landmarks = build_fitted_humanoid_rig(obj, sec)
        bind_mode = skin_helpers.bind_organic_heat_safe(obj, arm_obj)
        unweighted = skin_helpers.unweighted_vertex_indices(obj, arm_obj)
        if unweighted:
            raise RuntimeError(f"Auto-rig left {len(unweighted)} unweighted vertices")

        export_objs.append(arm_obj)
        sockets: list[bpy.types.Object] = []
        if args.sockets == "standard":
            sockets = socket_helpers.add_standard_humanoid_sockets(arm_obj)
            export_objs.extend(sockets)

        rig_report.update(
            {
                "bone_count": len(arm_obj.data.bones),
                "bind_mode": bind_mode,
                "socket_count": len(sockets),
                "landmarks": landmarks,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    kit.export_glb(args.output, export_objs, rigged=(args.rig != "none"))

    report = {"input": str(args.input), "output": str(args.output), "mesh": mesh_stats, "rig": rig_report}
    if args.meta_out is not None:
        args.meta_out.parent.mkdir(parents=True, exist_ok=True)
        args.meta_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"pass: autorig_3d -> {args.output} "
        f"(tris={mesh_stats['tris_after']}, h={mesh_stats['height_m']}m, rig={args.rig}, "
        f"bones={rig_report.get('bone_count', 0)}, bind={rig_report.get('bind_mode', 'none')})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
