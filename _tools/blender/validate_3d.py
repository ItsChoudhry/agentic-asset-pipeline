#!/usr/bin/env python3
"""Deterministic 3D Raylib validator (GLB container + Blender mesh/material/texture checks)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy

BLENDER_DIR = Path(__file__).resolve().parent
TOOLS_DIR = BLENDER_DIR.parent
sys.path.insert(0, str(BLENDER_DIR))
sys.path.insert(0, str(TOOLS_DIR))

import kit  # noqa: E402
import validate_gltf  # noqa: E402


def _make_check(
    rule_id: str,
    passed: bool,
    message: str,
    actual: Any = None,
    limit: Any = None,
) -> dict[str, Any]:
    return {
        "rule_id": rule_id,
        "passed": bool(passed),
        "message": message,
        "actual": actual,
        "limit": limit,
    }


def _material_uses_image(mat: bpy.types.Material | None) -> bool:
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return False
    for node in mat.node_tree.nodes:
        if node.type == "TEX_IMAGE" and getattr(node, "image", None) is not None:
            return True
    return False


def _gltf_node_unapplied_transforms(gltf_json: dict[str, Any] | None) -> list[str]:
    if not gltf_json:
        return []
    issues: list[str] = []
    identity_mat = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    for idx, node in enumerate(gltf_json.get("nodes") or []):
        name = node.get("name", f"node[{idx}]")
        if "translation" in node:
            t = node["translation"]
            if any(abs(float(v)) > 1e-4 for v in t):
                issues.append(f"{name}.translation={t}")
        if "scale" in node:
            s = node["scale"]
            if any(abs(float(v) - 1.0) > 1e-4 for v in s):
                issues.append(f"{name}.scale={s}")
        if "rotation" in node:
            r = node["rotation"]
            # Identity quaternion is [0, 0, 0, 1] (or [0, 0, 0, -1])
            if (
                abs(float(r[0])) > 1e-4
                or abs(float(r[1])) > 1e-4
                or abs(float(r[2])) > 1e-4
                or abs(abs(float(r[3])) - 1.0) > 1e-4
            ):
                issues.append(f"{name}.rotation={r}")
        if "matrix" in node:
            m = node["matrix"]
            if any(abs(float(a) - b) > 1e-4 for a, b in zip(m, identity_mat)):
                issues.append(f"{name}.matrix!=I")
    return issues


def _write_metrics(out_path: Path | None, metrics: dict[str, Any]) -> None:
    payload = json.dumps(metrics, indent=2)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a normalized .glb asset against 3D Raylib rules."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input .glb path")
    parser.add_argument(
        "--asset-dir",
        type=Path,
        default=None,
        help="Optional assets/<id> directory for reading CONTEXT.md and 01_brief/prompt.md",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="Profile name override (default: from CONTEXT.md or default-lowpoly)",
    )
    parser.add_argument(
        "--category",
        default=None,
        help="Category override (default: from CONTEXT.md or prop)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output metrics.json path (default: print to stdout)",
    )
    args = parser.parse_args(kit.parse_blender_argv(argv))

    context_fm: dict[str, Any] = {}
    prompt_fm: dict[str, Any] = {}
    if args.asset_dir is not None:
        context_fm = kit.parse_yaml_frontmatter(args.asset_dir / "CONTEXT.md")
        prompt_fm = kit.parse_yaml_frontmatter(args.asset_dir / "01_brief" / "prompt.md")

    asset_id = str(context_fm.get("id") or (args.asset_dir.name if args.asset_dir else args.input.stem))
    profile_name = str(args.profile or context_fm.get("profile") or "default-lowpoly")
    category = str(args.category or context_fm.get("category") or "prop")
    pivot = str(context_fm.get("pivot") or "bottom-center")

    # Target dimensions/height: asset CONTEXT.md overrides 01_brief/prompt.md
    if context_fm.get("target_height_m") is not None or context_fm.get("target_dimensions_m") is not None:
        target_height_m = context_fm.get("target_height_m")
        target_dimensions_m = context_fm.get("target_dimensions_m")
    else:
        target_height_m = prompt_fm.get("target_height_m")
        target_dimensions_m = prompt_fm.get("target_dimensions_m")

    try:
        target_file = (
            str(args.input.resolve().relative_to(args.asset_dir.resolve()))
            if args.asset_dir is not None
            else str(args.input)
        )
    except ValueError:
        target_file = str(args.input)

    repo_root = kit.find_repo_root()
    profile = kit.load_profile(profile_name, repo_root=repo_root)
    coord_cfg = profile.get("coordinate_system", {})
    if not context_fm.get("pivot") and coord_cfg.get("default_pivot"):
        pivot = str(coord_cfg["default_pivot"])

    budgets_all = profile.get("budgets_3d", {})
    budget = budgets_all.get(category, budgets_all.get("prop", {}))
    raylib_cfg = profile.get("raylib_gltf", {})

    max_triangles = int(budget.get("max_triangles", 1500))
    max_materials = int(budget.get("max_materials", 2))
    max_texture_size = int(budget.get("max_texture_size", 512))
    require_pot = bool(budget.get("require_power_of_two_textures", True))
    dim_tol_pct = float(budget.get("dimension_tolerance_pct", 5.0))
    max_degen_ratio = float(raylib_cfg.get("max_degenerate_face_ratio", 0.005))

    # 1. Run GLB container checks first
    gltf_checks, gltf_stats, gltf_json = validate_gltf.run_gltf_checks(args.input, profile)
    file_bytes = int(gltf_stats.get("file_bytes", 0))
    gltf_binary_ok = next(
        (c["passed"] for c in gltf_checks if c["rule_id"] == "GLTF_VALID_BINARY"), False
    )

    zero_stats = {
        "triangles": 0,
        "vertices": 0,
        "meshes": 0,
        "materials": 0,
        "max_texture_px": 0,
        "file_bytes": file_bytes,
        "bounds": {
            "min": [0.0, 0.0, 0.0],
            "max": [0.0, 0.0, 0.0],
            "size": [0.0, 0.0, 0.0],
        },
    }

    if not gltf_binary_ok:
        checks = gltf_checks + [
            _make_check(
                "MESH_NON_EMPTY",
                False,
                "Cannot import mesh because GLTF_VALID_BINARY failed",
                actual=0,
                limit=1,
            )
        ]
        metrics = {
            "schema_version": "1.0.0",
            "asset_id": asset_id,
            "kind": "3d",
            "category": category,
            "profile": profile_name,
            "target_file": target_file,
            "passed": False,
            "checks": checks,
            "stats": zero_stats,
        }
        _write_metrics(args.out, metrics)
        return 1

    # 2. Import GLB in Blender inside try/except
    kit.clear_scene()
    try:
        kit.import_glb(args.input)
    except Exception as exc:
        checks = gltf_checks + [
            _make_check(
                "MESH_NON_EMPTY",
                False,
                f"Blender glTF import failed: {exc}",
                actual=0,
                limit=1,
            )
        ]
        metrics = {
            "schema_version": "1.0.0",
            "asset_id": asset_id,
            "kind": "3d",
            "category": category,
            "profile": profile_name,
            "target_file": target_file,
            "passed": False,
            "checks": checks,
            "stats": zero_stats,
        }
        _write_metrics(args.out, metrics)
        return 1

    meshes = kit.get_mesh_objects()
    total_tris = 0
    total_verts = 0
    all_finite = True

    for obj in meshes:
        mesh = obj.data
        if mesh is None:
            continue
        total_verts += len(mesh.vertices)
        for v in mesh.vertices:
            if not (math.isfinite(v.co.x) and math.isfinite(v.co.y) and math.isfinite(v.co.z)):
                all_finite = False
        for poly in mesh.polygons:
            if len(poly.vertices) >= 3:
                total_tris += len(poly.vertices) - 2

    mesh_checks: list[dict[str, Any]] = []

    # MESH_NON_EMPTY
    non_empty_ok = len(meshes) >= 1 and total_tris > 0 and all_finite
    mesh_checks.append(
        _make_check(
            "MESH_NON_EMPTY",
            non_empty_ok,
            f"{len(meshes)} mesh(es), {total_tris} tri(s), finite={all_finite}",
            actual={"meshes": len(meshes), "triangles": total_tris, "finite": all_finite},
            limit={"min_meshes": 1, "min_triangles": 1, "finite": True},
        )
    )

    # MESH_POLY_BUDGET
    poly_ok = total_tris <= max_triangles
    mesh_checks.append(
        _make_check(
            "MESH_POLY_BUDGET",
            poly_ok,
            f"Triangle count {total_tris} <= {max_triangles}",
            actual=total_tris,
            limit=max_triangles,
        )
    )

    # MESH_TRANSFORMS_APPLIED
    bad_transforms: list[str] = []
    for obj in bpy.context.scene.objects:
        if obj.parent is not None:
            # Check if parent adds non-identity or hierarchy exists
            pm = obj.parent.matrix_world
            is_parent_id = all(
                abs(pm[r][c] - (1.0 if r == c else 0.0)) <= 1e-4
                for r in range(4)
                for c in range(4)
            )
            if not is_parent_id:
                bad_transforms.append(f"{obj.name}.parent({obj.parent.name})!=I")
        loc_err = max(abs(c) for c in obj.location)
        scl_err = max(abs(s - 1.0) for s in obj.scale)
        eul = (
            obj.rotation_quaternion.to_euler()
            if obj.rotation_mode == "QUATERNION"
            else obj.rotation_euler
        )
        rot_err = max(abs(a) for a in eul)
        if loc_err > 1e-4:
            bad_transforms.append(f"{obj.name}.location={tuple(round(x, 5) for x in obj.location)}")
        if scl_err > 1e-4:
            bad_transforms.append(f"{obj.name}.scale={tuple(round(x, 5) for x in obj.scale)}")
        if rot_err > 1e-4:
            bad_transforms.append(f"{obj.name}.rotation={tuple(round(x, 5) for x in eul)}")

    bad_transforms.extend(_gltf_node_unapplied_transforms(gltf_json))
    # Deduplicate preserving order
    bad_transforms = list(dict.fromkeys(bad_transforms))
    transforms_ok = len(bad_transforms) == 0
    mesh_checks.append(
        _make_check(
            "MESH_TRANSFORMS_APPLIED",
            transforms_ok,
            "All node/object transforms applied"
            if transforms_ok
            else f"Unapplied transforms: {', '.join(bad_transforms)}",
            actual=bad_transforms,
            limit=[],
        )
    )

    # World bounds in Y-up
    mn_yup, mx_yup, sz_yup = kit.get_world_bounds_yup(meshes)
    bounds_dict = {"min": mn_yup, "max": mx_yup, "size": sz_yup}

    # MESH_SCALE_MATCH
    scale_ok = True
    scale_msg = "no target dimension declared"
    scale_actual: Any = sz_yup
    scale_limit: Any = None
    if target_height_m is not None and float(target_height_m) > 0:
        th = float(target_height_m)
        err_pct = abs(sz_yup[1] - th) / th * 100.0
        scale_ok = err_pct <= dim_tol_pct
        scale_msg = f"Y-up height {sz_yup[1]:.4f}m vs target {th:.4f}m (err {err_pct:.2f}% <= {dim_tol_pct:.1f}%)"
        scale_actual = round(err_pct, 4)
        scale_limit = dim_tol_pct
    elif (
        isinstance(target_dimensions_m, list)
        and len(target_dimensions_m) == 3
        and max(float(x) for x in target_dimensions_m) > 0
    ):
        td = [float(x) for x in target_dimensions_m]
        target_max = max(td)
        actual_max = max(sz_yup)
        err_pct = abs(actual_max - target_max) / target_max * 100.0
        scale_ok = err_pct <= dim_tol_pct
        scale_msg = f"Max extent {actual_max:.4f}m vs target {target_max:.4f}m (err {err_pct:.2f}% <= {dim_tol_pct:.1f}%)"
        scale_actual = round(err_pct, 4)
        scale_limit = dim_tol_pct

    mesh_checks.append(
        _make_check("MESH_SCALE_MATCH", scale_ok, scale_msg, actual=scale_actual, limit=scale_limit)
    )

    # MESH_PIVOT_ANCHOR
    cx = (mn_yup[0] + mx_yup[0]) * 0.5
    cy = (mn_yup[1] + mx_yup[1]) * 0.5
    cz = (mn_yup[2] + mx_yup[2]) * 0.5
    if not meshes or total_verts == 0:
        pivot_ok = False
        pivot_msg = "No vertices for pivot check"
    elif pivot == "bottom-center":
        pivot_ok = abs(mn_yup[1]) <= 0.01 and abs(cx) <= 0.02 and abs(cz) <= 0.02
        pivot_msg = f"bottom-center check: min_y={mn_yup[1]:.4f}, cx={cx:.4f}, cz={cz:.4f}"
    elif pivot == "center":
        pivot_ok = abs(cx) <= 0.02 and abs(cy) <= 0.02 and abs(cz) <= 0.02
        pivot_msg = f"center check: cx={cx:.4f}, cy={cy:.4f}, cz={cz:.4f}"
    else:
        pivot_ok = True
        pivot_msg = f"custom pivot '{pivot}' accepted"

    mesh_checks.append(
        _make_check(
            "MESH_PIVOT_ANCHOR",
            pivot_ok,
            pivot_msg,
            actual={"min_y": mn_yup[1], "center": [round(cx, 4), round(cy, 4), round(cz, 4)]},
            limit=pivot,
        )
    )

    # MESH_HYGIENE_DEGENERATE & MESH_HYGIENE_NORMALS
    loose_verts = 0
    degen_faces = 0
    total_faces = 0
    non_contiguous_edges = 0
    for obj in meshes:
        if obj.data is None:
            continue
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        loose_verts += sum(1 for v in bm.verts if not v.link_faces)
        total_faces += len(bm.faces)
        degen_faces += sum(1 for f in bm.faces if f.calc_area() <= 1e-8)

        bm_weld = bm.copy()
        bmesh.ops.remove_doubles(bm_weld, verts=bm_weld.verts, dist=1e-6)
        non_contiguous_edges += sum(
            1 for e in bm_weld.edges if e.is_manifold and not e.is_contiguous
        )
        bm_weld.free()
        bm.free()

    degen_ratio = degen_faces / max(total_faces, 1)
    degen_ok = loose_verts == 0 and degen_ratio <= max_degen_ratio
    mesh_checks.append(
        _make_check(
            "MESH_HYGIENE_DEGENERATE",
            degen_ok,
            f"loose_verts={loose_verts}, degenerate_ratio={degen_ratio:.6f} <= {max_degen_ratio}",
            actual={"loose_verts": loose_verts, "degenerate_ratio": round(degen_ratio, 6)},
            limit={"loose_verts": 0, "max_degenerate_face_ratio": max_degen_ratio},
        )
    )

    normals_ok = non_contiguous_edges == 0
    mesh_checks.append(
        _make_check(
            "MESH_HYGIENE_NORMALS",
            normals_ok,
            "Consistent face winding across manifold edges"
            if normals_ok
            else f"Found {non_contiguous_edges} non-contiguous manifold edge(s) (flipped normals)",
            actual=non_contiguous_edges,
            limit=0,
        )
    )

    # MESH_UV_HYGIENE
    uv_errors: list[str] = []
    any_textured = False
    for obj in meshes:
        if obj.data is None:
            continue
        obj_textured = any(_material_uses_image(m) for m in obj.data.materials)
        if not obj_textured:
            continue
        any_textured = True
        if len(obj.data.uv_layers) < 1:
            uv_errors.append(f"{obj.name}: missing UVMap for textured material")
            continue
        uv_layer = obj.data.uv_layers.active.data
        for datum in uv_layer:
            u, v = datum.uv[0], datum.uv[1]
            if not (math.isfinite(u) and math.isfinite(v)):
                uv_errors.append(f"{obj.name}: non-finite UV ({u}, {v})")
                break
            if u < -0.01 or u > 1.01 or v < -0.01 or v > 1.01:
                uv_errors.append(f"{obj.name}: UV out of [0,1] bounds ({u:.3f}, {v:.3f})")
                break

    uv_ok = len(uv_errors) == 0
    mesh_checks.append(
        _make_check(
            "MESH_UV_HYGIENE",
            uv_ok,
            "Valid UVs within [0, 1]"
            if (uv_ok and any_textured)
            else ("No textured materials; UV check passed" if uv_ok else "; ".join(uv_errors)),
            actual=uv_errors,
            limit="UVs in [-0.01, 1.01]" if any_textured else None,
        )
    )

    # TEX_BUDGET_AND_POT
    tex_errors: list[str] = []
    max_tex_px = 0
    for img in bpy.data.images:
        if img.name in ("Render Result", "Viewer Node"):
            continue
        if img.source == "GENERATED":
            continue
        w, h = int(img.size[0]), int(img.size[1])
        if w <= 0 or h <= 0:
            continue
        max_tex_px = max(max_tex_px, w, h)
        if max(w, h) > max_texture_size:
            tex_errors.append(f"{img.name}: {w}x{h} exceeds max {max_texture_size}")
        if require_pot and (((w & (w - 1)) != 0) or ((h & (h - 1)) != 0)):
            tex_errors.append(f"{img.name}: {w}x{h} is not power-of-two")

    tex_ok = len(tex_errors) == 0
    mesh_checks.append(
        _make_check(
            "TEX_BUDGET_AND_POT",
            tex_ok,
            f"Max texture {max_tex_px}px <= {max_texture_size}px (POT={require_pot})"
            if tex_ok
            else "; ".join(tex_errors),
            actual={"max_texture_px": max_tex_px, "errors": tex_errors},
            limit={"max_texture_size": max_texture_size, "pot": require_pot},
        )
    )

    # MAT_COUNT_BUDGET
    unique_mats = {
        mat
        for obj in meshes
        if obj.data is not None
        for mat in obj.data.materials
        if mat is not None
    }
    mat_count = len(unique_mats)
    mat_ok = mat_count <= max_materials
    mesh_checks.append(
        _make_check(
            "MAT_COUNT_BUDGET",
            mat_ok,
            f"Material count {mat_count} <= {max_materials}",
            actual=mat_count,
            limit=max_materials,
        )
    )

    all_checks = gltf_checks + mesh_checks
    passed = all(c["passed"] for c in all_checks)
    metrics = {
        "schema_version": "1.0.0",
        "asset_id": asset_id,
        "kind": "3d",
        "category": category,
        "profile": profile_name,
        "target_file": target_file,
        "passed": passed,
        "checks": all_checks,
        "stats": {
            "triangles": total_tris,
            "vertices": total_verts,
            "meshes": len(meshes),
            "materials": mat_count,
            "max_texture_px": max_tex_px,
            "file_bytes": file_bytes,
            "bounds": bounds_dict,
        },
    }
    _write_metrics(args.out, metrics)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
