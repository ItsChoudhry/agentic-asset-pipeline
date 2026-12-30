#!/usr/bin/env python3
"""Deterministic 3D Raylib validator (GLB container, rig, socket, mesh, material, texture checks)."""

from __future__ import annotations

import argparse
import json
import math
import re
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
import rlvr_rewards  # noqa: E402
import socket_helpers  # noqa: E402
import validate_gltf  # noqa: E402

_SOCKET_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")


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


def _is_identity_mat4(mat: Any, tol: float = 1e-4) -> bool:
    return all(
        abs(float(mat[r][c]) - (1.0 if r == c else 0.0)) <= tol
        for r in range(4)
        for c in range(4)
    )


def _gltf_node_unapplied_transforms(gltf_json: dict[str, Any] | None) -> list[str]:
    if not gltf_json:
        return []
    exempt_indices: set[int] = set()
    for skin in gltf_json.get("skins") or []:
        for j in skin.get("joints") or []:
            exempt_indices.add(int(j))
    nodes = gltf_json.get("nodes") or []
    for idx, node in enumerate(nodes):
        if str(node.get("name", "")).startswith("socket_"):
            exempt_indices.add(idx)

    issues: list[str] = []
    identity_mat = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    for idx, node in enumerate(nodes):
        if idx in exempt_indices:
            continue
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


def _as_str_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str):
        val = raw.strip()
        if not val or val.lower() in ("none", "null", "[]"):
            return []
        return [s.strip() for s in val.split(",") if s.strip()]
    return []


def _write_metrics(out_path: Path | None, metrics: dict[str, Any]) -> None:
    payload = json.dumps(metrics, indent=2)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a normalized .glb asset against 3D Raylib, rig, and socket rules."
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
        "--rig-archetype",
        default=None,
        help="Optional rig_archetype override (default: from CONTEXT.md / prompt.md)",
    )
    parser.add_argument(
        "--sockets",
        default=None,
        help="Optional comma-separated declared socket names override",
    )
    parser.add_argument(
        "--check-animations",
        action="store_true",
        help="Enable animation checks (auto-enabled when GLB has animations or --expect-animations)",
    )
    parser.add_argument(
        "--expect-animations",
        action="store_true",
        help="Require >= 1 animation clip and run ANIM_* checks",
    )
    parser.add_argument(
        "--clip-meta",
        type=Path,
        default=None,
        help="Optional clip_meta.json or clips_meta.json for animation metadata precedence",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional manifest.json for ANIM_MANIFEST_SYNC and clip metadata",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output metrics.json path (default: print to stdout)",
    )
    parser.add_argument(
        "--strict-rlvr",
        action="store_true",
        help="Enforce SOTA RLVR geometric/skinning/motion checks as hard gates regardless of profile",
    )
    args = parser.parse_args(kit.parse_blender_argv(argv))

    clip_meta_data: Any = None
    if args.clip_meta is not None:
        if not args.clip_meta.is_file():
            print(f"error: --clip-meta file not found: {args.clip_meta}", file=sys.stderr)
            return 1
        clip_meta_data = json.loads(args.clip_meta.read_text(encoding="utf-8"))

    manifest_data: dict[str, Any] | None = None
    export_dir: Path | None = None
    if args.manifest is not None:
        if not args.manifest.is_file():
            print(f"error: --manifest file not found: {args.manifest}", file=sys.stderr)
            return 1
        manifest_data = json.loads(args.manifest.read_text(encoding="utf-8"))
        export_dir = args.manifest.resolve().parent

    context_fm: dict[str, Any] = {}
    prompt_fm: dict[str, Any] = {}
    if args.asset_dir is not None:
        context_fm = kit.parse_yaml_frontmatter(args.asset_dir / "CONTEXT.md")
        prompt_fm = kit.parse_yaml_frontmatter(args.asset_dir / "01_brief" / "prompt.md")

    asset_id = str(context_fm.get("id") or (args.asset_dir.name if args.asset_dir else args.input.stem))
    profile_name = str(args.profile or context_fm.get("profile") or "default-lowpoly")
    category = str(args.category or context_fm.get("category") or "prop")
    pivot = str(context_fm.get("pivot") or "bottom-center")

    raw_rig_arch = (
        args.rig_archetype
        if args.rig_archetype is not None
        else (context_fm.get("rig_archetype") if "rig_archetype" in context_fm else prompt_fm.get("rig_archetype"))
    )
    rig_archetype: str | None = str(raw_rig_arch).strip() if raw_rig_arch is not None else None
    rest_pose = str(context_fm.get("rest_pose") or prompt_fm.get("rest_pose") or "rest")
    secondary_chains = _as_str_list(
        context_fm.get("secondary_chains")
        if "secondary_chains" in context_fm
        else prompt_fm.get("secondary_chains")
    )
    raw_sockets = (
        args.sockets
        if args.sockets is not None
        else (context_fm.get("sockets") if "sockets" in context_fm else prompt_fm.get("sockets"))
    )
    brief_sockets = [
        s[len("socket_") :] if s.startswith("socket_") else s
        for s in _as_str_list(raw_sockets)
    ]
    foliage_mode_raw = context_fm.get("foliage_mode") or prompt_fm.get("foliage_mode")
    if foliage_mode_raw is None and rig_archetype in ("foliage_vertex_wind", "foliage_bones"):
        foliage_mode_raw = rig_archetype
    foliage_mode: str | None = str(foliage_mode_raw).strip() if foliage_mode_raw else None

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
    rigging_cfg = profile.get("rigging_3d", {})
    sockets_cfg = profile.get("sockets_3d", {})

    default_foliage_mode = str(rigging_cfg.get("default_foliage_mode", "foliage_vertex_wind")).strip().lower()
    allowed_foliage_modes = [
        str(m).strip().lower()
        for m in rigging_cfg.get("allowed_foliage_modes", ["foliage_vertex_wind", "foliage_bones"])
    ]
    if rig_archetype and rig_archetype.lower() == "foliage":
        rig_archetype = default_foliage_mode
    if foliage_mode is None and rig_archetype and rig_archetype.lower().startswith("foliage_"):
        foliage_mode = rig_archetype.lower()

    max_triangles = int(budget.get("max_triangles", 1500))
    max_materials = int(budget.get("max_materials", 2))
    max_texture_size = int(budget.get("max_texture_size", 512))
    require_pot = bool(budget.get("require_power_of_two_textures", True))
    dim_tol_pct = float(budget.get("dimension_tolerance_pct", 5.0))
    max_degen_ratio = float(raylib_cfg.get("max_degenerate_face_ratio", 0.005))

    socket_bounds_margin_ratio = float(sockets_cfg.get("socket_bounds_margin_ratio", 0.30))
    max_socket_name_len = int(sockets_cfg.get("max_socket_name_len", 63))
    raw_bake = (
        context_fm.get("bake_socket_bones")
        if "bake_socket_bones" in context_fm
        else prompt_fm.get("bake_socket_bones")
    )
    bake_socket_bones = (
        bool(raw_bake)
        if raw_bake is not None
        else bool(sockets_cfg.get("bake_socket_bones", False))
    )
    socket_storage = str(sockets_cfg.get("socket_storage", "manifest_and_gltf_empty"))

    # 1. Run GLB container + RIG_* + ANIM_* checks first
    gltf_checks, gltf_stats, gltf_json = validate_gltf.run_gltf_checks(
        args.input,
        profile,
        category=category,
        rig_archetype=rig_archetype,
        expect_animations=bool(args.expect_animations),
        clip_meta=clip_meta_data,
        manifest_data=manifest_data,
        export_dir=export_dir,
    )
    declared_foliage = (
        foliage_mode.lower()
        if foliage_mode
        else (rig_archetype.lower() if (rig_archetype and rig_archetype.lower().startswith("foliage_")) else None)
    )
    if declared_foliage is not None and declared_foliage not in allowed_foliage_modes:
        fol_msg = (
            f"Foliage mode '{declared_foliage}' is not in "
            f"profile.rigging_3d.allowed_foliage_modes {allowed_foliage_modes}"
        )
        existing_rig_chk = next((c for c in gltf_checks if c["rule_id"] == "RIG_SINGLE_SKIN"), None)
        if existing_rig_chk is not None:
            if existing_rig_chk["passed"]:
                existing_rig_chk["passed"] = False
                existing_rig_chk["message"] = fol_msg
                existing_rig_chk["actual"] = declared_foliage
                existing_rig_chk["limit"] = allowed_foliage_modes
        else:
            gltf_checks.append(
                _make_check(
                    "RIG_SINGLE_SKIN",
                    False,
                    fol_msg,
                    actual=declared_foliage,
                    limit=allowed_foliage_modes,
                )
            )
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
        "bone_count": 0,
        "socket_count": 0,
        "has_vertex_color": False,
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

    gltf_anims = (gltf_json or {}).get("animations") or []
    anim_checks_enabled = len(gltf_anims) > 0 or bool(args.expect_animations) or (
        bool(args.check_animations) and len(gltf_anims) > 0
    )

    # Resolve FPS from --clip-meta / animations[0].extras / 30 BEFORE kit.import_glb()
    import_fps = 30
    if gltf_anims:
        meta0 = validate_gltf.resolve_clip_metadata(
            0,
            gltf_anims[0] if isinstance(gltf_anims[0], dict) else {},
            clip_meta_data,
            manifest_data,
            default_fps=30.0,
        )
        try:
            import_fps = max(1, int(round(float(meta0.get("fps") or 30))))
        except (TypeError, ValueError):
            import_fps = 30
    elif isinstance(clip_meta_data, dict):
        raw_cm_fps = clip_meta_data.get("fps")
        if raw_cm_fps is None and isinstance(clip_meta_data.get("clips"), list) and clip_meta_data["clips"]:
            raw_cm_fps = clip_meta_data["clips"][0].get("fps")
        if raw_cm_fps is not None:
            import_fps = max(1, int(round(float(raw_cm_fps))))

    # 2. Import GLB in Blender inside try/except
    kit.clear_scene()
    bpy.context.scene.render.fps = int(import_fps)
    bpy.context.scene.render.fps_base = 1.0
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
    has_vertex_color = False

    for obj in meshes:
        mesh = obj.data
        if mesh is None:
            continue
        if len(getattr(mesh, "color_attributes", [])) > 0:
            has_vertex_color = True
        total_verts += len(mesh.vertices)
        for v in mesh.vertices:
            if not (math.isfinite(v.co.x) and math.isfinite(v.co.y) and math.isfinite(v.co.z)):
                all_finite = False
        for poly in mesh.polygons:
            if len(poly.vertices) >= 3:
                total_tris += len(poly.vertices) - 2

    if not has_vertex_color and gltf_json:
        for mesh_j in gltf_json.get("meshes") or []:
            for prim_j in mesh_j.get("primitives") or []:
                if "COLOR_0" in (prim_j.get("attributes") or {}):
                    has_vertex_color = True
                    break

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
        if obj.type == "EMPTY" and obj.name.startswith("socket_"):
            # socket_* Empties are exempt from (0,0,0) location/rotation checks;
            # parent armature world transform is checked on the ARMATURE object itself.
            continue

        if obj.parent is not None:
            if not _is_identity_mat4(obj.parent.matrix_world):
                bad_transforms.append(f"{obj.name}.parent({obj.parent.name})!=I")
            if obj.type == "MESH" and obj.parent.type == "ARMATURE":
                if not _is_identity_mat4(obj.matrix_world):
                    bad_transforms.append(f"{obj.name}.matrix_world!=I")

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

    # 3. Extract rig + socket metadata & run SOCKET_* checks if applicable
    rig_meta, sockets_meta = socket_helpers.extract_rig_and_socket_metadata(
        bpy.context.scene,
        gltf_json=gltf_json,
        archetype=rig_archetype,
        rest_pose=rest_pose,
        secondary_chains=secondary_chains,
        foliage_mode=foliage_mode,
        bake_socket_bones=bake_socket_bones,
        socket_storage=socket_storage,
    )

    socket_empties = sorted(kit.get_socket_objects(), key=lambda o: o.name)
    gltf_nodes = (gltf_json or {}).get("nodes") or []
    joint_and_skel_indices: set[int] = set()
    for skin in (gltf_json or {}).get("skins") or []:
        for j in skin.get("joints") or []:
            joint_and_skel_indices.add(int(j))
        if skin.get("skeleton") is not None:
            joint_and_skel_indices.add(int(skin["skeleton"]))

    gltf_socket_nodes = [
        (idx, node)
        for idx, node in enumerate(gltf_nodes)
        if str(node.get("name", "")).startswith("socket_")
        and idx not in joint_and_skel_indices
        and "mesh" not in node
        and "skin" not in node
    ]

    socket_checks: list[dict[str, Any]] = []
    if socket_empties or gltf_socket_nodes or brief_sockets:
        # SOCKET_SPEC_COMPLETE
        spec_errors: list[str] = []
        seen_gltf_socket_names: set[str] = set()
        gltf_socket_by_name: dict[str, dict[str, Any]] = {}
        for idx, gnode in gltf_socket_nodes:
            raw_gname = str(gnode.get("name", ""))
            clean_gname = raw_gname[len("socket_") :] if raw_gname.startswith("socket_") else raw_gname
            if not clean_gname or not _SOCKET_NAME_RE.match(clean_gname):
                spec_errors.append(
                    f"glTF socket '{raw_gname}' name '{clean_gname}' is not ASCII snake_case"
                )
            if len(clean_gname.encode("utf-8")) > max_socket_name_len:
                spec_errors.append(
                    f"glTF socket '{clean_gname}' exceeds max length {max_socket_name_len}"
                )
            if clean_gname in seen_gltf_socket_names:
                spec_errors.append(f"duplicate glTF socket node '{raw_gname}'")
            seen_gltf_socket_names.add(clean_gname)
            gltf_socket_by_name[clean_gname] = gnode

        found_names: set[str] = set()
        for emp in socket_empties:
            clean_name = emp.name[len("socket_") :] if emp.name.startswith("socket_") else emp.name
            found_names.add(clean_name)
            if not clean_name or not _SOCKET_NAME_RE.match(clean_name):
                spec_errors.append(f"socket '{emp.name}' name '{clean_name}' is not ASCII snake_case")
            if len(clean_name.encode("utf-8")) > max_socket_name_len:
                spec_errors.append(
                    f"socket '{clean_name}' exceeds max length {max_socket_name_len}"
                )
            raw_stype = emp.get("socket_type", "mount")
            stype = str(raw_stype) if raw_stype is not None else ""
            if not stype or not _SOCKET_NAME_RE.match(stype):
                spec_errors.append(f"socket '{clean_name}' invalid socket_type '{raw_stype}'")
            default_mate = socket_helpers.SOCKET_TYPE_REGISTRY.get(stype, {"mate_mode": "aligned"})["mate_mode"]
            raw_mate = emp.get("mate_mode", default_mate)
            mate_mode = str(raw_mate) if raw_mate is not None else ""
            if mate_mode not in ("aligned", "opposing"):
                spec_errors.append(f"socket '{clean_name}' invalid mate_mode '{raw_mate}'")

        for bname in brief_sockets:
            if bname not in found_names and bname not in seen_gltf_socket_names:
                spec_errors.append(f"brief-declared socket 'socket_{bname}' missing from GLB")

        socket_checks.append(
            _make_check(
                "SOCKET_SPEC_COMPLETE",
                len(spec_errors) == 0,
                "All declared and present sockets have valid names, types, and mate modes"
                if not spec_errors
                else "; ".join(spec_errors),
                actual=sorted(found_names | seen_gltf_socket_names),
                limit={"brief_sockets": brief_sockets, "max_socket_name_len": max_socket_name_len},
            )
        )

        # SOCKET_PARENT_EXISTS
        parent_errors: list[str] = []
        skins = (gltf_json or {}).get("skins") or []
        skin_joint_names: set[str] = set()
        if len(skins) == 1:
            for j in skins[0].get("joints") or []:
                ji = int(j)
                if 0 <= ji < len(gltf_nodes):
                    jname = gltf_nodes[ji].get("name")
                    if jname:
                        skin_joint_names.add(str(jname))

        for emp in socket_empties:
            clean_name = emp.name[len("socket_") :] if emp.name.startswith("socket_") else emp.name
            blender_pb = (
                str(emp.parent_bone)
                if (emp.parent is not None and emp.parent.type == "ARMATURE" and emp.parent_type == "BONE" and emp.parent_bone)
                else None
            )
            extra_pb = emp.get("parent_bone", None)
            if extra_pb == "":
                extra_pb = None
            gnode = gltf_socket_by_name.get(clean_name)
            if gnode is None:
                gnode = next(
                    (v for k, v in gltf_socket_by_name.items() if k.startswith(clean_name)),
                    {},
                )
            g_extra_pb = (gnode.get("extras") or {}).get("parent_bone", None)
            if g_extra_pb == "":
                g_extra_pb = None
            declared_pb = extra_pb if extra_pb is not None else g_extra_pb

            if len(skins) == 0:
                if declared_pb is not None or blender_pb is not None:
                    parent_errors.append(
                        f"socket '{clean_name}' has parent_bone '{declared_pb or blender_pb}' when len(skins)==0 (must be null)"
                    )
            else:
                if declared_pb is not None:
                    dpb = str(declared_pb)
                    if len(skins) != 1 or dpb not in skin_joint_names:
                        parent_errors.append(
                            f"socket '{clean_name}' declared parent_bone '{dpb}' not in skin.joints"
                        )
                    elif blender_pb != dpb:
                        parent_errors.append(
                            f"socket '{clean_name}' Blender parent ({emp.parent_type}, '{blender_pb}') != '{dpb}'"
                        )
                if blender_pb is not None:
                    if len(skins) != 1 or blender_pb not in skin_joint_names:
                        parent_errors.append(
                            f"socket '{clean_name}' Blender parent_bone '{blender_pb}' not in skin.joints"
                        )

        socket_checks.append(
            _make_check(
                "SOCKET_PARENT_EXISTS",
                len(parent_errors) == 0,
                "All socket parent_bone bindings valid"
                if not parent_errors
                else "; ".join(parent_errors),
                actual=parent_errors,
                limit=sorted(skin_joint_names) if len(skins) == 1 else None,
            )
        )

        # SOCKET_TRANSFORM_VALID
        tf_errors: list[str] = []
        for s_meta in sockets_meta:
            sname = s_meta["name"]
            mb = s_meta["model_bind"]
            pos = mb["position"]
            rot = mb["rotation_quat"]
            scl = mb["scale"]
            if not all(math.isfinite(float(v)) for v in pos):
                tf_errors.append(f"socket '{sname}' non-finite position {pos}")
            if not all(math.isfinite(float(v)) for v in rot):
                tf_errors.append(f"socket '{sname}' non-finite rotation_quat {rot}")
            else:
                rnorm = math.sqrt(sum(float(v) * float(v) for v in rot))
                if abs(rnorm - 1.0) > 1e-3:
                    tf_errors.append(f"socket '{sname}' rotation_quat norm={rnorm:.6f} != 1.0")
            if not all(math.isfinite(float(v)) for v in scl) or any(
                abs(float(v) - 1.0) > 1e-3 for v in scl
            ):
                tf_errors.append(f"socket '{sname}' model_bind scale {scl} != (1,1,1)")

        for emp in socket_empties:
            if any(abs(float(s) - 1.0) > 1e-3 for s in emp.scale):
                tf_errors.append(
                    f"socket '{emp.name}' Blender scale {tuple(round(float(x), 5) for x in emp.scale)} != (1,1,1)"
                )

        for _, gnode in gltf_socket_nodes:
            gname = str(gnode.get("name", "socket"))
            if "scale" in gnode:
                gs = gnode["scale"]
                if any(abs(float(v) - 1.0) > 1e-3 for v in gs):
                    tf_errors.append(f"glTF node '{gname}' scale {gs} != (1,1,1)")
            if "matrix" in gnode:
                gm = [float(v) for v in gnode["matrix"]]
                sx = math.sqrt(gm[0] * gm[0] + gm[1] * gm[1] + gm[2] * gm[2])
                sy = math.sqrt(gm[4] * gm[4] + gm[5] * gm[5] + gm[6] * gm[6])
                sz = math.sqrt(gm[8] * gm[8] + gm[9] * gm[9] + gm[10] * gm[10])
                if any(abs(sv - 1.0) > 1e-3 for sv in (sx, sy, sz)):
                    tf_errors.append(f"glTF node '{gname}' matrix scale {[sx, sy, sz]} != (1,1,1)")

        socket_checks.append(
            _make_check(
                "SOCKET_TRANSFORM_VALID",
                len(tf_errors) == 0,
                "All socket transforms finite, unit-quaternion, and unit-scale"
                if not tf_errors
                else "; ".join(tf_errors),
                actual=tf_errors,
                limit=[],
            )
        )

        # SOCKET_BOUNDS_SANITY
        margin = max(max(sz_yup) if sz_yup else 0.0, 0.25) * socket_bounds_margin_ratio
        bounds_errors: list[str] = []
        min_allowed = [round(mn_yup[i] - margin, 6) for i in range(3)]
        max_allowed = [round(mx_yup[i] + margin, 6) for i in range(3)]
        for s_meta in sockets_meta:
            sname = s_meta["name"]
            pos = s_meta["model_bind"]["position"]
            for axis_i, axis_lbl in ((0, "X"), (1, "Y"), (2, "Z")):
                if pos[axis_i] < mn_yup[axis_i] - margin - 1e-6 or pos[axis_i] > mx_yup[axis_i] + margin + 1e-6:
                    bounds_errors.append(
                        f"socket '{sname}' {axis_lbl}={pos[axis_i]:.4f} outside "
                        f"[{min_allowed[axis_i]:.4f}, {max_allowed[axis_i]:.4f}]"
                    )

        socket_checks.append(
            _make_check(
                "SOCKET_BOUNDS_SANITY",
                len(bounds_errors) == 0,
                f"All sockets within mesh AABB + {margin:.4f}m margin"
                if not bounds_errors
                else "; ".join(bounds_errors),
                actual=bounds_errors,
                limit={"min_allowed": min_allowed, "max_allowed": max_allowed, "margin": round(margin, 6)},
            )
        )

    # 4. ANIM_FLOOR_CONTACT_SANITY & extensions_preview.animations (only when animated / --expect-animations)
    anim_blender_checks: list[dict[str, Any]] = []
    anims_preview: list[dict[str, Any]] = []
    if anim_checks_enabled:
        anim_cfg = profile.get("animations_3d", {})
        floor_tol_m = float(anim_cfg.get("floor_penetration_tolerance_m", 0.03))
        max_bounds_ratio = float(anim_cfg.get("max_bounds_expansion_ratio", 3.5))
        rest_max_extent = max(sz_yup) if sz_yup else 0.0

        if len(gltf_anims) == 0:
            anim_blender_checks.append(
                _make_check(
                    "ANIM_FLOOR_CONTACT_SANITY",
                    False,
                    "Cannot evaluate animation floor contact: 0 animations in GLB",
                    actual=0,
                    limit={"min_clips": 1},
                )
            )
        else:
            scene = bpy.context.scene
            arms = kit.get_armature_objects(scene)
            arm_obj = arms[0] if arms else None
            accessors_json = (gltf_json or {}).get("accessors") or []

            # Mute NLA tracks so each Action can be evaluated in isolation
            for s_obj in scene.objects:
                ad = getattr(s_obj, "animation_data", None)
                if ad is not None:
                    for tr in ad.nla_tracks:
                        tr.mute = True

            non_finite_verts = False
            worst_min_y = float("inf")
            worst_bounds_ratio = 0.0
            floor_errors: list[str] = []
            bounds_errors: list[str] = []

            actions_by_name = {act.name: act for act in bpy.data.actions}

            for a_idx, g_anim in enumerate(gltf_anims):
                if not isinstance(g_anim, dict):
                    continue
                clip_name = str(g_anim.get("name") or f"clip_{a_idx}")

                glb_dur = 0.0
                for samp in g_anim.get("samplers") or []:
                    in_idx = samp.get("input") if isinstance(samp, dict) else None
                    if isinstance(in_idx, int) and 0 <= in_idx < len(accessors_json):
                        mx = accessors_json[in_idx].get("max")
                        if isinstance(mx, list) and mx:
                            glb_dur = max(glb_dur, float(mx[0]))

                meta = validate_gltf.resolve_clip_metadata(
                    a_idx,
                    g_anim,
                    clip_meta_data,
                    manifest_data,
                    default_fps=float(import_fps),
                )
                clip_fps = meta["fps"]
                clip_fc = int(
                    meta["frame_count"]
                    or max(2, int(round(glb_dur * float(clip_fps))) + 1)
                )
                anims_preview.append(
                    {
                        "name": clip_name,
                        "index": a_idx,
                        "duration_sec": round(glb_dur, 6),
                        "fps": clip_fps,
                        "frame_count": clip_fc,
                        "loop": bool(meta["loop"]),
                        "root_motion": bool(meta["root_motion"]),
                        "root_motion_bone": meta["root_motion_bone"],
                        "root_motion_delta": meta["root_motion_delta"],
                        "events": list(meta["events"] or []),
                    }
                )

                target_action = actions_by_name.get(clip_name)
                if target_action is None and 0 <= a_idx < len(bpy.data.actions):
                    target_action = bpy.data.actions[a_idx]

                if arm_obj is not None and arm_obj.pose is not None:
                    for pb in arm_obj.pose.bones:
                        pb.location = (0.0, 0.0, 0.0)
                        pb.rotation_mode = "QUATERNION"
                        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
                        pb.scale = (1.0, 1.0, 1.0)

                fr0 = 0.0
                fr1 = max(1.0, glb_dur * float(import_fps))
                if target_action is not None:
                    target_obj = arm_obj
                    if target_obj is None:
                        for s_obj in scene.objects:
                            if getattr(s_obj, "animation_data", None) is not None:
                                target_obj = s_obj
                                break
                    if target_obj is not None:
                        ad = target_obj.animation_data_create()
                        ad.action = target_action
                        for sl in target_action.slots:
                            if sl.target_id_type == target_obj.id_type:
                                ad.action_slot = sl
                                break
                    fr0 = float(target_action.frame_range[0])
                    fr1 = max(float(target_action.frame_range[1]), fr0 + glb_dur * float(import_fps))

                sample_count = max(9, min(33, clip_fc))
                clip_min_y = float("inf")
                clip_max_ratio = 0.0

                for si in range(sample_count):
                    t_norm = si / float(sample_count - 1)
                    f = fr0 + t_norm * (fr1 - fr0)
                    int_f = math.floor(f)
                    sub = f - int_f
                    if sub > 0.999999:
                        int_f += 1
                        sub = 0.0
                    scene.frame_set(int(int_f), subframe=float(sub))
                    bpy.context.view_layer.update()

                    depsgraph = bpy.context.evaluated_depsgraph_get()
                    xs: list[float] = []
                    ys: list[float] = []
                    zs: list[float] = []
                    for m_obj in meshes:
                        ev = m_obj.evaluated_get(depsgraph)
                        me = ev.to_mesh()
                        mw = ev.matrix_world
                        for v in me.vertices:
                            w = mw @ v.co
                            if not (math.isfinite(w.x) and math.isfinite(w.y) and math.isfinite(w.z)):
                                non_finite_verts = True
                            else:
                                xs.append(w.x)
                                ys.append(w.z)
                                zs.append(-w.y)
                        ev.to_mesh_clear()

                    if ys:
                        f_min_y = min(ys)
                        clip_min_y = min(clip_min_y, f_min_y)
                        worst_min_y = min(worst_min_y, f_min_y)
                        f_ext = max(max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs))
                        if rest_max_extent > 1e-4:
                            ratio = f_ext / rest_max_extent
                            clip_max_ratio = max(clip_max_ratio, ratio)
                            worst_bounds_ratio = max(worst_bounds_ratio, ratio)

                if pivot == "bottom-center" and clip_min_y < -floor_tol_m:
                    floor_errors.append(
                        f"clip '{clip_name}' min_y={clip_min_y:.4f}m < -{floor_tol_m:.4f}m"
                    )
                if rest_max_extent > 1e-4 and clip_max_ratio > max_bounds_ratio:
                    bounds_errors.append(
                        f"clip '{clip_name}' bounds expansion {clip_max_ratio:.3f}x > {max_bounds_ratio:.3f}x"
                    )

            sanity_errs: list[str] = []
            if non_finite_verts:
                sanity_errs.append("non-finite deformed world vertices encountered")
            sanity_errs.extend(floor_errors)
            sanity_errs.extend(bounds_errors)

            anim_blender_checks.append(
                _make_check(
                    "ANIM_FLOOR_CONTACT_SANITY",
                    len(sanity_errs) == 0,
                    f"Animated bounds expansion {worst_bounds_ratio:.2f}x <= {max_bounds_ratio:.2f}x and min_y={worst_min_y:.4f}m"
                    if not sanity_errs
                    else "; ".join(sanity_errs),
                    actual={
                        "min_y_yup": round(worst_min_y, 6) if math.isfinite(worst_min_y) else None,
                        "bounds_expansion_ratio": round(worst_bounds_ratio, 4),
                        "non_finite_verts": non_finite_verts,
                        "errors": sanity_errs,
                    },
                    limit={
                        "floor_penetration_tolerance_m": floor_tol_m if pivot == "bottom-center" else None,
                        "max_bounds_expansion_ratio": max_bounds_ratio,
                    },
                )
            )

    # 5. SOTA 3D RLVR Verifiable Reward Oracle (SkinTokens + HY-Motion/GVHMR + TRELLIS.2/AR3D-R1)
    rlvr_cfg = profile.get("rlvr_gates", {})
    enforce_rlvr = bool(args.strict_rlvr or rlvr_cfg.get("enforce", False))
    rlvr_checks: list[dict[str, Any]] = []
    rlvr_detail: dict[str, Any] = {}
    coarse_geom_r = 1.0
    fine_tex_r = 1.0
    rig_r: float | None = None
    motion_r: float | None = None

    try:
        import numpy as np

        all_verts_yup: list[list[float]] = []
        all_tris: list[list[int]] = []
        all_part_ids: list[int] = []
        all_edges: list[list[int]] = []
        all_uvs: list[list[float]] = []
        has_all_uvs = True
        v_offset = 0

        for obj_idx, m_obj in enumerate(meshes):
            me = m_obj.data
            if me is None or len(me.vertices) == 0:
                continue
            mw = m_obj.matrix_world
            n_v = len(me.vertices)
            for v in me.vertices:
                w = mw @ v.co
                all_verts_yup.append([float(w.x), float(w.z), float(-w.y)])
            for e in me.edges:
                all_edges.append([v_offset + int(e.vertices[0]), v_offset + int(e.vertices[1])])
            me.calc_loop_triangles()
            uv_layer = me.uv_layers.active.data if me.uv_layers and me.uv_layers.active else None
            if uv_layer is None:
                has_all_uvs = False
            local_uvs = [[0.0, 0.0] for _ in range(n_v)]
            for lt in me.loop_triangles:
                vi0, vi1, vi2 = int(lt.vertices[0]), int(lt.vertices[1]), int(lt.vertices[2])
                all_tris.append([v_offset + vi0, v_offset + vi1, v_offset + vi2])
                all_part_ids.append(obj_idx * 100 + int(lt.material_index))
                if uv_layer is not None:
                    for k_l, l_idx in enumerate(lt.loops):
                        vi_local = int(lt.vertices[k_l])
                        u_co = uv_layer[l_idx].uv
                        local_uvs[vi_local] = [float(u_co.x), float(u_co.y)]
            all_uvs.extend(local_uvs)
            v_offset += n_v

        verts_np = np.asarray(all_verts_yup, dtype=np.float64) if all_verts_yup else np.zeros((0, 3))
        tris_np = np.asarray(all_tris, dtype=np.int32) if all_tris else np.zeros((0, 3), dtype=np.int32)
        part_ids_np = np.asarray(all_part_ids, dtype=np.int32) if all_part_ids else None
        edges_np = np.asarray(all_edges, dtype=np.int32) if all_edges else np.zeros((0, 2), dtype=np.int32)
        uvs_np = np.asarray(all_uvs, dtype=np.float64) if (has_all_uvs and len(all_uvs) == len(all_verts_yup)) else None

        # Collect material roughness values and sampled base-color albedo pixels (including per-part skin cohesion)
        mat_roughnesses: list[float] = []
        albedo_samples: list[np.ndarray] = []
        face_skin_samples: list[np.ndarray] = []
        body_skin_samples: list[np.ndarray] = []
        seen_mat_names: set[str] = set()
        for m_obj in meshes:
            if m_obj.data is None:
                continue
            for mat in m_obj.data.materials:
                if mat is None or mat.name in seen_mat_names:
                    continue
                seen_mat_names.add(mat.name)
                if mat.use_nodes and mat.node_tree is not None:
                    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                    if bsdf is not None:
                        r_in = bsdf.inputs.get("Roughness")
                        if r_in is not None and not r_in.is_linked:
                            mat_roughnesses.append(float(r_in.default_value))
                        bc_in = bsdf.inputs.get("Base Color")
                        if bc_in is not None and bc_in.is_linked:
                            visited_n: set[str] = set()
                            stack_n = [bc_in.links[0].from_node]
                            while stack_n:
                                cur_n = stack_n.pop()
                                if cur_n.name in visited_n:
                                    continue
                                visited_n.add(cur_n.name)
                                if cur_n.type == "TEX_IMAGE" and getattr(cur_n, "image", None) is not None:
                                    img = cur_n.image
                                    px = img.pixels
                                    n_f = len(px)
                                    if n_f >= 4:
                                        buf = np.empty(n_f, dtype=np.float32)
                                        px.foreach_get(buf)
                                        rgba = buf.reshape((-1, 4))
                                        step = max(1, len(rgba) // 1024)
                                        sub = rgba[::step]
                                        opaque = sub[sub[:, 3] > 0.5]
                                        if opaque.shape[0] > 0:
                                            rgb_part = opaque[:, :3]
                                            albedo_samples.append(rgb_part)
                                            mlow = mat.name.lower()
                                            if "face" in mlow or "head" in mlow:
                                                face_skin_samples.append(rgb_part)
                                            elif "skin" in mlow or "body" in mlow:
                                                body_skin_samples.append(rgb_part)
                                    break
                                for inp in cur_n.inputs:
                                    if inp.is_linked:
                                        stack_n.append(inp.links[0].from_node)

        albedo_np = np.concatenate(albedo_samples, axis=0) if albedo_samples else None
        face_rgb_np = np.concatenate(face_skin_samples, axis=0) if face_skin_samples else None
        body_rgb_np = np.concatenate(body_skin_samples, axis=0) if body_skin_samples else None
        gen_profiles_cfg = profile.get("generation_profiles", {})
        cat_gp_key = "object" if category == "prop" else category
        cat_gp_cfg = gen_profiles_cfg.get(cat_gp_key) or gen_profiles_cfg.get(category) or {}
        sym_mode = str(cat_gp_cfg.get("symmetry_mode") or "") or None
        mt_res = rlvr_rewards.evaluate_mesh_and_texture_rewards(
            verts_np,
            tris_np,
            uvs_np,
            category=category,
            rig_archetype=rig_archetype,
            part_ids=part_ids_np,
            symmetry_mode=sym_mode,
            material_roughnesses=mat_roughnesses,
            albedo_rgb_samples=albedo_np,
            face_skin_rgb=face_rgb_np,
            body_skin_rgb=body_rgb_np,
            thresholds=rlvr_cfg,
        )
        rlvr_detail["mesh_texture"] = mt_res["rewards"]
        rlvr_detail["geometric_precision"] = {
            k: mt_res["rewards"][k]
            for k in ("R_clipping", "R_manifold_distortion", "R_orientation", "R_feature_prominence", "geometric_precision_reward")
            if k in mt_res["rewards"]
        }
        coarse_geom_r = float(mt_res["rewards"]["coarse_geometry_reward"])
        fine_tex_r = float(mt_res["rewards"]["fine_texture_reward"])
        if enforce_rlvr:
            rlvr_checks.extend(mt_res["checks"])

        # SkinTokens 4-term geometric rig rewards when bone-bearing armature is present
        arm_objs = kit.get_armature_objects(bpy.context.scene)
        if arm_objs and len(arm_objs[0].data.bones) > 0 and verts_np.shape[0] > 0:
            arm_o = arm_objs[0]
            amw = arm_o.matrix_world
            b_list = list(arm_o.data.bones)
            b_names = [b.name for b in b_list]
            b_name_to_idx = {n: i for i, n in enumerate(b_names)}
            b_heads = []
            b_tails = []
            b_parents = []
            for b in b_list:
                h_w = amw @ b.head_local
                t_w = amw @ b.tail_local
                b_heads.append([float(h_w.x), float(h_w.z), float(-h_w.y)])
                b_tails.append([float(t_w.x), float(t_w.z), float(-t_w.y)])
                b_parents.append(b_name_to_idx.get(b.parent.name, -1) if b.parent else -1)

            # Extract per-vertex top-4 joint indices & weights across all meshes
            j_idx_arr = np.zeros((verts_np.shape[0], 4), dtype=np.int32)
            j_wgt_arr = np.zeros((verts_np.shape[0], 4), dtype=np.float64)
            v_cursor = 0
            for m_obj in meshes:
                me = m_obj.data
                if me is None or len(me.vertices) == 0:
                    continue
                vg_to_bidx = {
                    vg.index: b_name_to_idx[vg.name]
                    for vg in m_obj.vertex_groups
                    if vg.name in b_name_to_idx
                }
                for vi, v in enumerate(me.vertices):
                    pairs = [
                        (vg_to_bidx[g.group], float(g.weight))
                        for g in v.groups
                        if g.group in vg_to_bidx and float(g.weight) > 1e-6
                    ]
                    if pairs:
                        pairs.sort(key=lambda p: p[1], reverse=True)
                        pairs = pairs[:4]
                        w_tot = sum(p[1] for p in pairs) or 1.0
                        for k_i, (bi_k, bw_k) in enumerate(pairs):
                            j_idx_arr[v_cursor + vi, k_i] = bi_k
                            j_wgt_arr[v_cursor + vi, k_i] = bw_k / w_tot
                v_cursor += len(me.vertices)

            skin_method_tag = None
            if arm_o.get("skin_method"):
                skin_method_tag = str(arm_o.get("skin_method"))
            elif context_fm.get("skin_method"):
                skin_method_tag = str(context_fm.get("skin_method"))

            rig_res = rlvr_rewards.evaluate_rig_rewards(
                verts_np,
                edges_np,
                b_names,
                np.asarray(b_heads, dtype=np.float64),
                np.asarray(b_tails, dtype=np.float64),
                b_parents,
                j_idx_arr,
                j_wgt_arr,
                skin_method=skin_method_tag,
                tris=tris_np,
                part_ids=part_ids_np,
                thresholds=rlvr_cfg,
            )
            rlvr_detail["rigging"] = rig_res["rewards"]
            rig_r = float(rig_res["rewards"]["rigging_reward"])
            if enforce_rlvr:
                rlvr_checks.extend(rig_res["checks"])

        # HY-Motion 1.0 / GVHMR motion physics rewards when animated
        if anim_checks_enabled and arm_objs and len(gltf_anims) > 0:
            arm_o = arm_objs[0]
            scene_r = bpy.context.scene
            eval_fps = float(import_fps)
            # Sample first/active clip world-space joint positions for physics evaluation
            active_act = (
                arm_o.animation_data.action
                if (arm_o.animation_data and arm_o.animation_data.action)
                else (bpy.data.actions[0] if bpy.data.actions else None)
            )
            if active_act is not None:
                fr_a = int(round(active_act.frame_range[0]))
                fr_b = max(fr_a + 1, int(round(active_act.frame_range[1])))
                n_frames = min(120, fr_b - fr_a + 1)
                frame_indices = np.linspace(fr_a, fr_b, n_frames)
                tracked_bones = [
                    pb.name
                    for pb in arm_o.pose.bones
                    if any(
                        tok in pb.name.lower()
                        for tok in ("hips", "pelvis", "root", "foot", "ankle", "toe", "hand", "head")
                    )
                ]
                tracks: dict[str, list[list[float]]] = {bn: [] for bn in tracked_bones}
                for f_val in frame_indices:
                    scene_r.frame_set(int(math.floor(f_val)), subframe=float(f_val - math.floor(f_val)))
                    bpy.context.view_layer.update()
                    amw = arm_o.matrix_world
                    for bn in tracked_bones:
                        pb = arm_o.pose.bones[bn]
                        pt = amw @ pb.tail
                        tracks[bn].append([float(pt.x), float(pt.z), float(-pt.y)])
                tracks_np = {bn: np.asarray(pts, dtype=np.float64) for bn, pts in tracks.items()}
                eff_fps = eval_fps * (n_frames - 1) / max(1.0, float(fr_b - fr_a))
                mot_res = rlvr_rewards.evaluate_motion_rewards(
                    tracks_np,
                    fps=eff_fps,
                    thresholds=rlvr_cfg,
                )
                rlvr_detail["motion"] = mot_res["rewards"]
                motion_r = float(mot_res["rewards"]["motion_reward"])
                if enforce_rlvr:
                    rlvr_checks.extend(mot_res["checks"])
    except Exception as exc:
        rlvr_detail["error"] = str(exc)

    all_checks = gltf_checks + mesh_checks + socket_checks + anim_blender_checks + rlvr_checks
    passed = all(c["passed"] for c in all_checks)
    pass_ratio = (
        sum(1 for c in all_checks if c["passed"]) / float(len(all_checks))
        if all_checks
        else 0.0
    )
    rlvr_summary = rlvr_rewards.aggregate_hierarchical_reward(
        hard_checks_passed=passed,
        deterministic_pass_ratio=pass_ratio,
        coarse_geometry_reward=coarse_geom_r,
        fine_texture_reward=fine_tex_r,
        rigging_reward=rig_r,
        motion_reward=motion_r,
    )
    rlvr_summary["details"] = rlvr_detail
    rlvr_summary["gates_enforced"] = enforce_rlvr
    bone_count = (
        int(rig_meta["bone_count"])
        if rig_meta is not None
        else int(gltf_stats.get("bone_count", 0))
    )

    stats_out: dict[str, Any] = {
        "triangles": total_tris,
        "vertices": total_verts,
        "meshes": len(meshes),
        "materials": mat_count,
        "max_texture_px": max_tex_px,
        "file_bytes": file_bytes,
        "bone_count": bone_count,
        "socket_count": len(sockets_meta),
        "has_vertex_color": has_vertex_color,
        "bounds": bounds_dict,
    }
    ext_preview_out: dict[str, Any] = {
        "rig": rig_meta,
        "sockets": sockets_meta,
    }
    if anim_checks_enabled:
        stats_out["clip_count"] = len(gltf_anims)
        ext_preview_out["animations"] = anims_preview

    metrics = {
        "schema_version": "1.0.0",
        "asset_id": asset_id,
        "kind": "3d",
        "category": category,
        "profile": profile_name,
        "target_file": target_file,
        "passed": passed,
        "checks": all_checks,
        "stats": stats_out,
        "extensions_preview": ext_preview_out,
        "rlvr_rewards": rlvr_summary,
    }
    _write_metrics(args.out, metrics)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
