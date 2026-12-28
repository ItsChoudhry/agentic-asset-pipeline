#!/usr/bin/env python3
"""Render 3x3 Rig & Socket Visual QA sheet (X-ray skeleton, socket gizmos, ROM poses, telemetry)."""

from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# Fallback matching SPEC.md §2.4 so Wave 2c runs independently of Wave 2a's socket_helpers.py
_FALLBACK_SOCKET_TYPE_REGISTRY: dict[str, dict[str, str]] = {
    "equip": {
        "mate_mode": "aligned",
        "proxy": "blade",
        "description": "Character hand/body equipment mount",
    },
    "grip": {
        "mate_mode": "aligned",
        "proxy": "grip",
        "description": "Handheld prop grip origin",
    },
    "mount": {
        "mate_mode": "aligned",
        "proxy": "cube",
        "description": "Surface or prop attachment mount",
    },
    "snap": {
        "mate_mode": "opposing",
        "proxy": "snap_plate",
        "description": "Modular kit port (+Z outward normal)",
    },
    "fx": {
        "mate_mode": "aligned",
        "proxy": "fx_spark",
        "description": "VFX/particle emitter anchor",
    },
    "interact": {
        "mate_mode": "aligned",
        "proxy": "reticle",
        "description": "Player interaction/prompt target",
    },
    "seat": {
        "mate_mode": "aligned",
        "proxy": "seat_pad",
        "description": "Character sit/ride anchor",
    },
    "camera": {
        "mate_mode": "aligned",
        "proxy": "cam_frustum",
        "description": "Camera framing/look anchor",
    },
    "aim": {
        "mate_mode": "aligned",
        "proxy": "reticle",
        "description": "Muzzle/aim direction (+Z forward)",
    },
}


def _load_socket_type_registry() -> dict[str, dict[str, str]]:
    blender_dir = Path(__file__).resolve().parent
    if str(blender_dir) not in sys.path:
        sys.path.insert(0, str(blender_dir))
    try:
        import socket_helpers  # type: ignore

        reg = getattr(socket_helpers, "SOCKET_TYPE_REGISTRY", None)
        if isinstance(reg, dict) and reg:
            return reg
    except Exception:
        pass
    return _FALLBACK_SOCKET_TYPE_REGISTRY


def _read_glb_json(glb_path: Path) -> dict[str, Any]:
    try:
        data = glb_path.read_bytes()
    except OSError:
        return {}
    if len(data) < 20 or data[:4] != b"glTF":
        return {}
    offset = 12
    total_len = len(data)
    while offset + 8 <= total_len:
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        if chunk_type == 0x4E4F534A:  # JSON
            raw = data[offset : offset + chunk_len]
            try:
                return json.loads(raw.decode("utf-8"))
            except Exception:
                return {}
        offset += chunk_len
    return {}


def _run_composite_mode(argv: list[str]) -> int:
    """Pillow-only compositing entrypoint invoked via <repo_root>/.venv/bin/python."""
    from PIL import Image, ImageDraw, ImageFont

    parser = argparse.ArgumentParser(description="Composite rig eval tiles via Pillow.")
    parser.add_argument("--_composite", action="store_true")
    parser.add_argument("--tiles-json", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--telemetry-json", type=str, default="{}")
    args = parser.parse_args(argv)

    tiles: list[dict[str, str]] = json.loads(args.tiles_json.read_text(encoding="utf-8"))
    tel: dict[str, Any] = json.loads(args.telemetry_json)

    tile_sz = args.tile_size
    pad = 8
    label_h = 22
    header_h = 34
    cols = 3
    rows = 3

    cell_w = tile_sz
    cell_h = tile_sz + label_h
    sheet_w = pad + cols * (cell_w + pad)
    sheet_h = header_h + pad + rows * (cell_h + pad)

    canvas = Image.new("RGB", (sheet_w, sheet_h), (24, 26, 30))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    title = (
        f"Rig & Socket Eval | {tel.get('name', 'asset')} | "
        f"arch={tel.get('archetype', 'none')} | "
        f"bones={tel.get('bone_count', 0)}/{tel.get('bone_budget', '?')} | "
        f"sockets={len(tel.get('sockets', []))}"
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
        draw.text((x0 + 6, y0 + tile_sz + 5), item["label"][:38], fill=(225, 230, 235), font=font)

    # Tile 9: Rig & Socket Telemetry Card
    idx = 8
    r = idx // cols
    c = idx % cols
    x0 = pad + c * (cell_w + pad)
    y0 = header_h + pad + r * (cell_h + pad)
    draw.rectangle([x0, y0, x0 + tile_sz - 1, y0 + tile_sz - 1], fill=(30, 33, 39))

    line_h = max(14, min(18, tile_sz // 15))
    y_cur = y0 + 10
    max_chars = max(24, (tile_sz - 16) // 6)

    def _put_line(text: str, color: tuple[int, int, int] = (212, 220, 228)) -> None:
        nonlocal y_cur
        if y_cur + line_h > y0 + tile_sz - 6:
            return
        draw.text((x0 + 8, y_cur), text[:max_chars], fill=color, font=font)
        y_cur += line_h

    _put_line("Telemetry Summary", (245, 220, 120))
    _put_line(f"Archetype : {tel.get('archetype', 'none')}")
    _put_line(f"Profile   : {tel.get('profile', 'default-lowpoly')} ({tel.get('category', 'prop')})")
    _put_line(f"Bones     : {tel.get('bone_count', 0)} / {tel.get('bone_budget', '?')}")
    _put_line(f"Max Infl  : {tel.get('max_influences', 0)} / {tel.get('max_influences_limit', 4)}")
    _put_line(f"COLOR_0   : {'yes' if tel.get('has_vertex_color') else 'no'}")
    sockets = tel.get("sockets", [])
    _put_line(f"Sockets   : {len(sockets)}", (140, 210, 255))

    if sockets:
        _put_line("name         | parent      | mate", (165, 175, 185))
        for sock in sockets:
            if y_cur + line_h > y0 + tile_sz - 6:
                _put_line("... (+more)", (165, 175, 185))
                break
            sname = str(sock.get("name", "?"))[:12]
            pbone = str(sock.get("parent_bone") or "-")[:11]
            mmode = str(sock.get("mate_mode", "aligned"))[:8]
            _put_line(f"{sname:<12} | {pbone:<11} | {mmode}")
    else:
        _put_line("  (no sockets)", (150, 158, 168))

    draw.rectangle([x0, y0 + tile_sz, x0 + cell_w - 1, y0 + cell_h - 1], fill=(38, 42, 48))
    draw.text((x0 + 6, y0 + tile_sz + 5), "Rig & Socket Telemetry", fill=(225, 230, 235), font=font)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out, format="PNG")
    return 0


def _blender_main() -> int:
    import bmesh
    import bpy
    from mathutils import Matrix, Quaternion, Vector

    blender_dir = Path(__file__).resolve().parent
    if str(blender_dir) not in sys.path:
        sys.path.insert(0, str(blender_dir))
    import kit  # noqa: E402

    parser = argparse.ArgumentParser(
        description="Render 3x3 Rig & Socket Visual QA sheet via BLENDER_WORKBENCH."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input .glb path")
    parser.add_argument("--out", type=Path, required=True, help="Output rig_eval_sheet.png path")
    parser.add_argument("--asset-dir", type=Path, default=None, help="Optional assets/<id> dir")
    parser.add_argument("--metrics", type=Path, default=None, help="Optional metrics.json path")
    parser.add_argument("--tile-size", type=int, default=256, help="Tile resolution (default: 256)")
    args = parser.parse_args(kit.parse_blender_argv())

    if not args.input.is_file():
        print(f"fail: missing input GLB {args.input}", file=sys.stderr)
        return 1

    # Read-only inspection of GLB JSON and optional metadata files
    glb_json = _read_glb_json(args.input)
    metrics_data: dict[str, Any] = {}
    if args.metrics is not None and args.metrics.is_file():
        try:
            metrics_data = json.loads(args.metrics.read_text(encoding="utf-8"))
        except Exception:
            metrics_data = {}

    context_fm: dict[str, Any] = {}
    prompt_fm: dict[str, Any] = {}
    if args.asset_dir is not None:
        context_fm = kit.parse_yaml_frontmatter(args.asset_dir / "CONTEXT.md")
        prompt_fm = kit.parse_yaml_frontmatter(args.asset_dir / "01_brief" / "prompt.md")

    asset_name = str(
        context_fm.get("id")
        or metrics_data.get("asset_id")
        or (args.asset_dir.name if args.asset_dir else args.input.stem)
    )
    profile_name = str(
        metrics_data.get("profile") or context_fm.get("profile") or "default-lowpoly"
    )
    category = str(metrics_data.get("category") or context_fm.get("category") or "prop")

    repo_root = kit.find_repo_root()
    try:
        profile = kit.load_profile(profile_name, repo_root=repo_root)
    except FileNotFoundError:
        profile = kit.load_profile("default-lowpoly", repo_root=repo_root)

    budgets_3d = profile.get("budgets_3d", {})
    cat_budget = budgets_3d.get(category, budgets_3d.get("prop", {}))
    rig_cfg = profile.get("rigging_3d", {})
    bone_budget = min(
        int(cat_budget.get("max_bones", 32)),
        int(rig_cfg.get("hard_max_bones", 255)),
    )
    max_influences_limit = int(rig_cfg.get("max_influences_per_vertex", 4))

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

    # Strip glTF_not_exported helper meshes (e.g. Icosphere bone shapes)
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

    armatures = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
    arm_obj = armatures[0] if armatures else None

    # Sync Principled BSDF Base Color -> diffuse_color for Workbench TEXTURE/MATERIAL mode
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

    # Detect vertex colors (COLOR_0) & max vertex influences
    has_vertex_color = any(
        bool(obj.data and len(obj.data.color_attributes) > 0) for obj in meshes
    )
    if not has_vertex_color:
        for gm in glb_json.get("meshes") or []:
            for prim in gm.get("primitives") or []:
                if "COLOR_0" in (prim.get("attributes") or {}):
                    has_vertex_color = True
                    break

    max_influences = 0
    if arm_obj is not None:
        deform_names = {b.name for b in arm_obj.data.bones}
        for obj in meshes:
            if obj.data is None:
                continue
            deform_vg_indices = {
                vg.index for vg in obj.vertex_groups if vg.name in deform_names
            }
            for v in obj.data.vertices:
                cnt = sum(
                    1
                    for g in v.groups
                    if g.group in deform_vg_indices and g.weight > 1e-5
                )
                if cnt > max_influences:
                    max_influences = cnt
        for gm in glb_json.get("meshes") or []:
            for prim in gm.get("primitives") or []:
                attrs = prim.get("attributes") or {}
                if "JOINTS_1" in attrs or "WEIGHTS_1" in attrs:
                    max_influences = max(max_influences, 5)

    # Determine archetype
    ext_preview = metrics_data.get("extensions_preview") or {}
    rig_preview = ext_preview.get("rig") if isinstance(ext_preview, dict) else None
    declared_arch = (
        (rig_preview.get("archetype") if isinstance(rig_preview, dict) else None)
        or context_fm.get("rig_archetype")
        or prompt_fm.get("rig_archetype")
    )

    def _infer_archetype() -> str:
        if declared_arch and str(declared_arch).lower() not in ("", "none", "null"):
            return str(declared_arch)
        if arm_obj is not None:
            bnames = {b.name.lower() for b in arm_obj.data.bones}
            joined = " ".join(bnames)
            if any(k in joined for k in ("upper_arm", "thigh", "hips")):
                if "wing" in joined:
                    return "winged_biped"
                return "humanoid_core"
            if any(k in joined for k in ("front_leg", "hind_leg", "paw", "hoof")):
                return "quadruped"
            if any(k in joined for k in ("wing", "feather")):
                return "winged_biped"
            if any(k in joined for k in ("rotor", "wheel", "windmill", "sail", "turret")):
                return "kinetic_structure"
            if any(k in joined for k in ("lid", "door", "hinge", "latch", "drawer")):
                return "articulated_rigid"
            if any(k in joined for k in ("trunk", "branch", "foliage")):
                return "foliage_bones"
            if any(k in joined for k in ("chain", "cape", "tail", "rope")):
                return "soft_chain"
            return "articulated_rigid"
        if has_vertex_color:
            return "foliage_vertex_wind"
        return "none"

    archetype = _infer_archetype()

    # Collect sockets from Blender Empties + fallback from GLB extras / metrics preview
    socket_registry = _load_socket_type_registry()
    node_extras_by_name: dict[str, dict[str, Any]] = {}
    for gnode in glb_json.get("nodes") or []:
        gname = gnode.get("name", "")
        if gname and isinstance(gnode.get("extras"), dict):
            node_extras_by_name[gname] = gnode["extras"]

    # P = R_X(-pi/2), so P_inv = R_X(+pi/2) maps glTF +Y-up local coords into Blender Z-up
    P_INV = Matrix.Rotation(math.pi / 2.0, 4, "X")
    P_FWD = Matrix.Rotation(-math.pi / 2.0, 4, "X")

    sockets_info: list[dict[str, Any]] = []
    seen_sock_names: set[str] = set()

    for emp in sorted(bpy.context.scene.objects, key=lambda o: o.name):
        if emp.type != "EMPTY" or not emp.name.startswith("socket_"):
            continue
        raw_name = emp.name
        clean_name = raw_name[len("socket_") :]
        if "." in clean_name and clean_name.rsplit(".", 1)[1].isdigit():
            clean_name = clean_name.rsplit(".", 1)[0]
        if clean_name in seen_sock_names:
            continue
        seen_sock_names.add(clean_name)

        extras = node_extras_by_name.get(raw_name, node_extras_by_name.get(f"socket_{clean_name}", {}))
        stype = str(
            emp.get("socket_type")
            or emp.get("type")
            or extras.get("socket_type")
            or extras.get("type")
            or ""
        ).lower()
        if not stype:
            if clean_name.startswith(("hand_", "equip_", "back_", "head_")):
                stype = "equip"
            elif clean_name.startswith("grip"):
                stype = "grip"
            elif clean_name.startswith("snap"):
                stype = "snap"
            elif clean_name.startswith("fx"):
                stype = "fx"
            elif clean_name.startswith("interact"):
                stype = "interact"
            elif clean_name.startswith("seat"):
                stype = "seat"
            elif clean_name.startswith("cam"):
                stype = "camera"
            elif clean_name.startswith("aim"):
                stype = "aim"
            else:
                stype = "mount"

        reg_entry = socket_registry.get(stype, {"mate_mode": "aligned", "proxy": "cube"})
        mate_mode = str(
            emp.get("mate_mode") or extras.get("mate_mode") or reg_entry.get("mate_mode", "aligned")
        )
        parent_bone = emp.parent_bone if (emp.parent is not None and emp.parent_type == "BONE" and emp.parent_bone) else None
        if parent_bone is None and extras.get("parent_bone"):
            parent_bone = str(extras["parent_bone"])

        sockets_info.append(
            {
                "name": clean_name,
                "type": stype,
                "mate_mode": mate_mode,
                "parent_bone": parent_bone,
                "matrix_bl": emp.matrix_world.copy(),
            }
        )

    # Supplement from metrics.extensions_preview.sockets if Empties were stripped
    if not sockets_info and isinstance(ext_preview, dict):
        for s in ext_preview.get("sockets") or []:
            if not isinstance(s, dict):
                continue
            sname = str(s.get("name", ""))
            if not sname or sname in seen_sock_names:
                continue
            seen_sock_names.add(sname)
            mb = s.get("model_bind") or {}
            pos = mb.get("position") or [0.0, 0.0, 0.0]
            rq = mb.get("rotation_quat") or [0.0, 0.0, 0.0, 1.0]
            # glTF [x,y,z,w] -> Blender Quaternion((w,x,y,z))
            m_yup = Matrix.Translation(Vector(pos)) @ Quaternion((rq[3], rq[0], rq[1], rq[2])).to_matrix().to_4x4()
            m_bl = P_INV @ m_yup @ P_FWD
            stype = str(s.get("type", "mount")).lower()
            reg_entry = socket_registry.get(stype, {"mate_mode": "aligned", "proxy": "cube"})
            sockets_info.append(
                {
                    "name": sname,
                    "type": stype,
                    "mate_mode": str(s.get("mate_mode") or reg_entry.get("mate_mode", "aligned")),
                    "parent_bone": s.get("parent_bone"),
                    "matrix_bl": m_bl,
                }
            )

    mn_bl, mx_bl, sz_bl = kit.get_world_bounds_blender(meshes)
    center = (mn_bl + mx_bl) * 0.5
    radius = max(sz_bl.length * 0.5, 0.25)

    # Build subtle 1m floor scale grid
    grid_mesh = bpy.data.meshes.new("RigEvalGridMesh")
    bm = bmesh.new()
    extent_i = int(max(1.5, math.ceil(max(abs(mn_bl.x), abs(mx_bl.x), abs(mn_bl.y), abs(mx_bl.y)) + 0.5)))
    half_w = 0.005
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
        w = half_w * (1.5 if is_major else 0.8)
        m_idx = 1 if abs(abs(coord) - 0.5) < 1e-4 else 0
        _add_strip(-extent_i, coord - w, extent_i, coord + w, m_idx)
        _add_strip(coord - w, -extent_i, coord + w, extent_i, m_idx)
        coord += 0.5
    bm.to_mesh(grid_mesh)
    bm.free()
    grid_mat_minor = bpy.data.materials.new("RigGridMinor")
    grid_mat_minor.diffuse_color = (0.30, 0.32, 0.36, 1.0)
    grid_mat_major = bpy.data.materials.new("RigGridMajor")
    grid_mat_major.diffuse_color = (0.28, 0.50, 0.76, 1.0)
    grid_mesh.materials.append(grid_mat_minor)
    grid_mesh.materials.append(grid_mat_major)
    grid_obj = bpy.data.objects.new("RigEvalGrid", grid_mesh)
    bpy.context.scene.collection.objects.link(grid_obj)

    # Camera setup
    target_empty = bpy.data.objects.new("RigEvalTarget", None)
    target_empty.location = center
    bpy.context.scene.collection.objects.link(target_empty)

    cam_data = bpy.data.cameras.new("RigEvalCam")
    cam_data.lens = 50.0
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.01
    cam_data.clip_end = 1000.0
    cam_obj = bpy.data.objects.new("RigEvalCam", cam_data)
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
    shading.color_type = "MATERIAL"
    shading.background_type = "VIEWPORT"
    shading.background_color = (0.14, 0.15, 0.18)
    shading.show_cavity = True

    dist = radius * 3.1 + 0.35
    created_temp_objs: list[bpy.types.Object] = []

    def _cleanup_temp(objs: list[bpy.types.Object]) -> None:
        for o in objs:
            if o.name in bpy.data.objects:
                bpy.data.objects.remove(o, do_unlink=True)
        objs.clear()

    def _make_mat(name: str, rgba: tuple[float, float, float, float]) -> bpy.types.Material:
        mat = bpy.data.materials.new(name)
        mat.diffuse_color = rgba
        return mat

    # Helper: construct visible bone stick/octahedron + joint sphere mesh from armature
    def _build_bone_overlay_obj() -> bpy.types.Object | None:
        if arm_obj is None or not arm_obj.data.bones:
            return None
        bm_b = bmesh.new()
        mat_core = _make_mat("BoneCore", (1.0, 0.85, 0.15, 1.0))
        mat_left = _make_mat("BoneLeft", (0.18, 0.62, 1.0, 1.0))
        mat_right = _make_mat("BoneRight", (1.0, 0.35, 0.18, 1.0))
        mat_chain = _make_mat("BoneChain", (0.95, 0.25, 0.88, 1.0))
        bmesh_data = bpy.data.meshes.new("RigEvalBones")
        for m in (mat_core, mat_left, mat_right, mat_chain):
            bmesh_data.materials.append(m)

        arm_mw = arm_obj.matrix_world
        for bone in arm_obj.data.bones:
            bname = bone.name.lower()
            if any(k in bname for k in ("cape", "tail", "hair", "skirt", "ribbon", "wing")):
                m_idx = 3
            elif bname.endswith("_l") or bname.endswith(".l"):
                m_idx = 1
            elif bname.endswith("_r") or bname.endswith(".r"):
                m_idx = 2
            else:
                m_idx = 0

            # Use posed matrix if in POSE mode, else rest matrix_local
            if arm_obj.data.pose_position == "POSE" and bone.name in arm_obj.pose.bones:
                bmat = arm_mw @ arm_obj.pose.bones[bone.name].matrix
            else:
                bmat = arm_mw @ bone.matrix_local

            blen = max(float(bone.length), 0.03)
            w = max(0.010, min(0.035, blen * 0.14))
            mid_y = blen * 0.22

            # Octahedral bone prism in bone local space (+Y along bone)
            pts_local = [
                Vector((0.0, 0.0, 0.0)),
                Vector((-w, mid_y, -w)),
                Vector((w, mid_y, -w)),
                Vector((w, mid_y, w)),
                Vector((-w, mid_y, w)),
                Vector((0.0, blen, 0.0)),
            ]
            verts = [bm_b.verts.new(bmat @ p) for p in pts_local]
            faces_idx = [
                (0, 2, 1),
                (0, 3, 2),
                (0, 4, 3),
                (0, 1, 4),
                (5, 1, 2),
                (5, 2, 3),
                (5, 3, 4),
                (5, 4, 1),
            ]
            for fidx in faces_idx:
                f = bm_b.faces.new([verts[i] for i in fidx])
                f.material_index = m_idx

            # Small head joint marker sphere
            j_res = bmesh.ops.create_icosphere(
                bm_b, subdivisions=1, radius=w * 0.95, matrix=Matrix.Translation(bmat @ Vector((0, 0, 0)))
            )
            for v in j_res["verts"]:
                for lf in v.link_faces:
                    lf.material_index = m_idx

        bmesh.ops.recalc_face_normals(bm_b, faces=bm_b.faces)
        bm_b.to_mesh(bmesh_data)
        bm_b.free()
        b_obj = bpy.data.objects.new("RigEvalBoneOverlay", bmesh_data)
        bpy.context.scene.collection.objects.link(b_obj)
        return b_obj

    # Helper: construct RGB axis gizmos + semantic proxies for all sockets
    def _build_socket_gizmos_obj() -> bpy.types.Object | None:
        if not sockets_info:
            return None
        bm_s = bmesh.new()
        smesh = bpy.data.meshes.new("RigEvalSockets")
        mat_x = _make_mat("SockX", (0.96, 0.14, 0.14, 1.0))  # +X Red
        mat_y = _make_mat("SockY", (0.14, 0.92, 0.22, 1.0))  # +Y Green
        mat_z = _make_mat("SockZ", (0.16, 0.48, 1.00, 1.0))  # +Z Blue
        mat_proxy = _make_mat("SockProxy", (0.78, 0.84, 0.92, 1.0))
        mat_accent = _make_mat("SockAccent", (0.95, 0.72, 0.20, 1.0))
        for m in (mat_x, mat_y, mat_z, mat_proxy, mat_accent):
            smesh.materials.append(m)

        g_scale = max(0.10, min(0.28, radius * 0.26))
        shaft_r = g_scale * 0.045
        tip_r = g_scale * 0.11
        shaft_len = g_scale * 0.72
        tip_len = g_scale * 0.28

        def _tag_faces(verts: list[Any], mat_idx: int) -> None:
            seen_f: set[Any] = set()
            for v in verts:
                for f in v.link_faces:
                    if f not in seen_f:
                        seen_f.add(f)
                        f.material_index = mat_idx

        def _add_arrow(xform_bl: Matrix, axis_dir_yup: Vector, mat_idx: int) -> None:
            rot_q = Vector((0.0, 0.0, 1.0)).rotation_difference(axis_dir_yup).to_matrix().to_4x4()
            m_shaft = xform_bl @ rot_q @ Matrix.Translation((0.0, 0.0, shaft_len * 0.5))
            res_s = bmesh.ops.create_cone(
                bm_s,
                cap_ends=True,
                cap_tris=False,
                segments=10,
                radius1=shaft_r,
                radius2=shaft_r,
                depth=shaft_len,
                matrix=m_shaft,
            )
            _tag_faces(res_s["verts"], mat_idx)
            m_tip = xform_bl @ rot_q @ Matrix.Translation((0.0, 0.0, shaft_len + tip_len * 0.5))
            res_t = bmesh.ops.create_cone(
                bm_s,
                cap_ends=True,
                cap_tris=False,
                segments=10,
                radius1=tip_r,
                radius2=0.0,
                depth=tip_len,
                matrix=m_tip,
            )
            _tag_faces(res_t["verts"], mat_idx)

        def _add_proxy(xform_bl: Matrix, proxy_kind: str) -> None:
            ps = g_scale * 0.65
            if proxy_kind == "blade":
                # Crossguard + tapered blade along +Y_yup
                res_g = bmesh.ops.create_cube(
                    bm_s,
                    size=1.0,
                    matrix=xform_bl @ Matrix.Translation((0.0, ps * 0.12, 0.0)) @ Matrix.Diagonal((ps * 0.75, ps * 0.10, ps * 0.16, 1.0)),
                )
                _tag_faces(res_g["verts"], 4)
                res_b = bmesh.ops.create_cone(
                    bm_s,
                    cap_ends=True,
                    cap_tris=False,
                    segments=4,
                    radius1=ps * 0.16,
                    radius2=0.01 * ps,
                    depth=ps * 1.4,
                    matrix=xform_bl
                    @ Matrix.Translation((0.0, ps * 0.88, 0.0))
                    @ Matrix.Rotation(-math.pi / 2.0, 4, "X")
                    @ Matrix.Diagonal((1.0, 0.35, 1.0, 1.0)),
                )
                _tag_faces(res_b["verts"], 3)
            elif proxy_kind == "shield":
                res_sh = bmesh.ops.create_cone(
                    bm_s,
                    cap_ends=True,
                    cap_tris=False,
                    segments=8,
                    radius1=ps * 0.62,
                    radius2=ps * 0.56,
                    depth=ps * 0.12,
                    matrix=xform_bl @ Matrix.Translation((0.0, 0.0, ps * 0.12)),
                )
                _tag_faces(res_sh["verts"], 3)
            elif proxy_kind == "crown":
                for i in range(6):
                    ang = i * (2.0 * math.pi / 6.0)
                    px = math.cos(ang) * ps * 0.38
                    pz = math.sin(ang) * ps * 0.38
                    res_p = bmesh.ops.create_cone(
                        bm_s,
                        cap_ends=True,
                        cap_tris=False,
                        segments=4,
                        radius1=ps * 0.11,
                        radius2=0.0,
                        depth=ps * 0.42,
                        matrix=xform_bl @ Matrix.Translation((px, ps * 0.22, pz)) @ Matrix.Rotation(-math.pi / 2.0, 4, "X"),
                    )
                    _tag_faces(res_p["verts"], 4)
            elif proxy_kind == "grip":
                res_gr = bmesh.ops.create_cone(
                    bm_s,
                    cap_ends=True,
                    cap_tris=False,
                    segments=10,
                    radius1=ps * 0.12,
                    radius2=ps * 0.12,
                    depth=ps * 0.8,
                    matrix=xform_bl @ Matrix.Rotation(-math.pi / 2.0, 4, "X"),
                )
                _tag_faces(res_gr["verts"], 4)
            elif proxy_kind == "snap_plate":
                res_sp = bmesh.ops.create_cube(
                    bm_s,
                    size=1.0,
                    matrix=xform_bl @ Matrix.Translation((0.0, 0.0, ps * 0.04)) @ Matrix.Diagonal((ps * 0.85, ps * 0.85, ps * 0.08, 1.0)),
                )
                _tag_faces(res_sp["verts"], 3)
            elif proxy_kind == "fx_spark":
                res_fx = bmesh.ops.create_icosphere(
                    bm_s, subdivisions=1, radius=ps * 0.25, matrix=xform_bl
                )
                _tag_faces(res_fx["verts"], 4)
            elif proxy_kind == "seat_pad":
                res_st = bmesh.ops.create_cube(
                    bm_s,
                    size=1.0,
                    matrix=xform_bl @ Matrix.Translation((0.0, ps * 0.08, 0.0)) @ Matrix.Diagonal((ps * 0.75, ps * 0.14, ps * 0.75, 1.0)),
                )
                _tag_faces(res_st["verts"], 4)
            elif proxy_kind == "cam_frustum":
                res_cm = bmesh.ops.create_cone(
                    bm_s,
                    cap_ends=True,
                    cap_tris=False,
                    segments=4,
                    radius1=ps * 0.08,
                    radius2=ps * 0.42,
                    depth=ps * 0.65,
                    matrix=xform_bl @ Matrix.Translation((0.0, 0.0, ps * 0.35)),
                )
                _tag_faces(res_cm["verts"], 3)
            elif proxy_kind == "reticle":
                res_r1 = bmesh.ops.create_cube(
                    bm_s,
                    size=1.0,
                    matrix=xform_bl @ Matrix.Diagonal((ps * 0.75, ps * 0.08, ps * 0.08, 1.0)),
                )
                _tag_faces(res_r1["verts"], 4)
                res_r2 = bmesh.ops.create_cube(
                    bm_s,
                    size=1.0,
                    matrix=xform_bl @ Matrix.Diagonal((ps * 0.08, ps * 0.75, ps * 0.08, 1.0)),
                )
                _tag_faces(res_r2["verts"], 4)
            else:  # cube
                res_cb = bmesh.ops.create_cube(
                    bm_s,
                    size=ps * 0.45,
                    matrix=xform_bl,
                )
                _tag_faces(res_cb["verts"], 3)

        for sock in sockets_info:
            m_bl = sock["matrix_bl"]
            # Strip scale while keeping exact world location and rotation
            loc, rot, _ = m_bl.decompose()
            m_norm = Matrix.Translation(loc) @ rot.to_matrix().to_4x4()
            # Socket glTF +Y-up local basis mapped into Blender world: M_bl @ P_inv
            m_yup_in_bl = m_norm @ P_INV

            _add_arrow(m_yup_in_bl, Vector((1.0, 0.0, 0.0)), 0)  # +X Red
            _add_arrow(m_yup_in_bl, Vector((0.0, 1.0, 0.0)), 1)  # +Y Green
            _add_arrow(m_yup_in_bl, Vector((0.0, 0.0, 1.0)), 2)  # +Z Blue

            sname = sock["name"]
            stype = sock["type"]
            if "shield" in sname or sname == "hand_l":
                proxy_kind = "shield"
            elif "crown" in sname or sname == "head_top":
                proxy_kind = "crown"
            else:
                proxy_kind = socket_registry.get(stype, {}).get("proxy", "cube")
            _add_proxy(m_yup_in_bl, proxy_kind)

        bmesh.ops.recalc_face_normals(bm_s, faces=bm_s.faces)
        bm_s.to_mesh(smesh)
        bm_s.free()
        s_obj = bpy.data.objects.new("RigEvalSocketGizmos", smesh)
        bpy.context.scene.collection.objects.link(s_obj)
        return s_obj

    # Helper: world-axis pose rotation invariant to bone roll
    def _rotate_bone_world(pb: Any, axis_w: Vector, deg: float) -> None:
        if axis_w.length < 1e-6 or abs(deg) < 1e-6:
            return
        arm_mw_3 = arm_obj.matrix_world.to_3x3()
        bone_rot_3 = arm_mw_3 @ pb.bone.matrix_local.to_3x3()
        axis_local = (bone_rot_3.inverted() @ axis_w.normalized()).normalized()
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = pb.rotation_quaternion @ Quaternion(axis_local, math.radians(deg))

    def _rotate_bone_local_twist(pb: Any, deg: float) -> None:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = pb.rotation_quaternion @ Quaternion(Vector((0.0, 1.0, 0.0)), math.radians(deg))

    def _reset_pose() -> None:
        if arm_obj is None:
            return
        arm_obj.data.pose_position = "POSE"
        for pb in arm_obj.pose.bones:
            pb.location = (0.0, 0.0, 0.0)
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
            pb.scale = (1.0, 1.0, 1.0)

    def _find_bones(*substrs: str) -> list[Any]:
        if arm_obj is None:
            return []
        hits: list[Any] = []
        for pb in arm_obj.pose.bones:
            low = pb.name.lower()
            if any(s in low for s in substrs):
                hits.append(pb)
        return hits

    def _find_bone_exact_or_sub(name: str) -> Any | None:
        if arm_obj is None:
            return None
        for pb in arm_obj.pose.bones:
            if pb.name.lower() == name.lower():
                return pb
        for pb in arm_obj.pose.bones:
            if name.lower() in pb.name.lower():
                return pb
        return None

    def _apply_stress_pose(pose_id: str) -> tuple[Vector, float] | None:
        """Apply archetype pose; optionally returns (focus_center, focus_dist) override."""
        _reset_pose()
        if arm_obj is None:
            return None

        arm_mw_3 = arm_obj.matrix_world.to_3x3()

        if archetype.startswith("humanoid"):
            if pose_id == "reach":
                for side, sign in (("l", 1.0), ("r", -1.0)):
                    ua = _find_bone_exact_or_sub(f"upper_arm_{side}")
                    if ua:
                        bdir = (arm_mw_3 @ (ua.bone.tail_local - ua.bone.head_local)).normalized()
                        ax = bdir.cross(Vector((0.0, 0.0, 1.0)))
                        if ax.length < 1e-4:
                            ax = Vector((0.0, -sign, 0.0))
                        ang_from_down = math.degrees(bdir.angle(Vector((0.0, 0.0, -1.0))))
                        delta_deg = max(35.0, 140.0 - ang_from_down)
                        _rotate_bone_world(ua, ax, delta_deg)
                    la = _find_bone_exact_or_sub(f"lower_arm_{side}")
                    if la:
                        _rotate_bone_world(la, Vector((1.0, 0.0, 0.0)), -15.0)
                sp = _find_bone_exact_or_sub("spine")
                if sp:
                    _rotate_bone_world(sp, Vector((1.0, 0.0, 0.0)), -8.0)
            elif pose_id == "squat":
                hips = _find_bone_exact_or_sub("hips")
                if hips:
                    # Translate hips down in hips-local space
                    h_mat = arm_mw_3 @ hips.bone.matrix_local.to_3x3()
                    hips.location = h_mat.inverted() @ Vector((0.0, 0.0, -0.26 * max(sz_bl.z, 0.8)))
                sp = _find_bone_exact_or_sub("spine")
                if sp:
                    _rotate_bone_world(sp, Vector((-1.0, 0.0, 0.0)), 14.0)
                for side in ("l", "r"):
                    th = _find_bone_exact_or_sub(f"thigh_{side}")
                    sh = _find_bone_exact_or_sub(f"shin_{side}")
                    ft = _find_bone_exact_or_sub(f"foot_{side}")
                    ua = _find_bone_exact_or_sub(f"upper_arm_{side}")
                    la = _find_bone_exact_or_sub(f"lower_arm_{side}")
                    if th:
                        _rotate_bone_world(th, Vector((-1.0, 0.0, 0.0)), 85.0)
                    if sh:
                        _rotate_bone_world(sh, Vector((1.0, 0.0, 0.0)), 105.0)
                    if ft:
                        _rotate_bone_world(ft, Vector((-1.0, 0.0, 0.0)), 25.0)
                    if ua:
                        _rotate_bone_world(ua, Vector((-1.0, 0.0, 0.0)), 45.0)
                    if la:
                        _rotate_bone_world(la, Vector((-1.0, 0.0, 0.0)), 95.0)
            elif pose_id == "twist":
                sp = _find_bone_exact_or_sub("spine")
                ch = _find_bone_exact_or_sub("chest")
                hd = _find_bone_exact_or_sub("head")
                if sp:
                    _rotate_bone_world(sp, Vector((0.0, 0.0, 1.0)), 25.0)
                if ch:
                    _rotate_bone_world(ch, Vector((0.0, 0.0, 1.0)), 25.0)
                if hd:
                    _rotate_bone_world(hd, Vector((0.0, 0.0, 1.0)), -30.0)
                for side, sign in (("l", 1.0), ("r", -1.0)):
                    ua = _find_bone_exact_or_sub(f"upper_arm_{side}")
                    la = _find_bone_exact_or_sub(f"lower_arm_{side}")
                    ha = _find_bone_exact_or_sub(f"hand_{side}")
                    if ua:
                        _rotate_bone_world(ua, Vector((0.0, sign, 0.0)), 45.0)
                    if la:
                        _rotate_bone_local_twist(la, 90.0 * sign)
                    if ha:
                        _rotate_bone_local_twist(ha, 45.0 * sign)
            elif pose_id == "stride":
                th_l = _find_bone_exact_or_sub("thigh_l")
                th_r = _find_bone_exact_or_sub("thigh_r")
                sh_l = _find_bone_exact_or_sub("shin_l")
                sh_r = _find_bone_exact_or_sub("shin_r")
                ua_l = _find_bone_exact_or_sub("upper_arm_l")
                ua_r = _find_bone_exact_or_sub("upper_arm_r")
                la_l = _find_bone_exact_or_sub("lower_arm_l")
                la_r = _find_bone_exact_or_sub("lower_arm_r")
                if th_l:
                    _rotate_bone_world(th_l, Vector((-1.0, 0.0, 0.0)), 42.0)
                if th_r:
                    _rotate_bone_world(th_r, Vector((1.0, 0.0, 0.0)), 38.0)
                if sh_l:
                    _rotate_bone_world(sh_l, Vector((1.0, 0.0, 0.0)), 35.0)
                if sh_r:
                    _rotate_bone_world(sh_r, Vector((1.0, 0.0, 0.0)), 50.0)
                if ua_l:
                    _rotate_bone_world(ua_l, Vector((1.0, 0.0, 0.0)), 35.0)
                if ua_r:
                    _rotate_bone_world(ua_r, Vector((-1.0, 0.0, 0.0)), 40.0)
                if la_l:
                    _rotate_bone_world(la_l, Vector((-1.0, 0.0, 0.0)), 45.0)
                if la_r:
                    _rotate_bone_world(la_r, Vector((-1.0, 0.0, 0.0)), 55.0)
                for idx_c, pb in enumerate(_find_bones("cape", "tail", "hair", "skirt", "ribbon")):
                    _rotate_bone_world(pb, Vector((-1.0, 0.0, 0.0)), 24.0 + (idx_c % 3) * 8.0)

        elif archetype in ("quadruped", "winged_biped", "multi_limbed", "serpentine"):
            movables = [pb for pb in arm_obj.pose.bones if pb.name.lower() != "root"]
            if pose_id == "ext":
                for pb in _find_bones("wing"):
                    _rotate_bone_world(pb, Vector((0.0, 1.0, 0.0)), 45.0 if "_l" in pb.name.lower() else -45.0)
                for pb in _find_bones("neck", "head"):
                    _rotate_bone_world(pb, Vector((-1.0, 0.0, 0.0)), 20.0)
                for pb in _find_bones("thigh", "leg", "hind", "front"):
                    _rotate_bone_world(pb, Vector((-1.0, 0.0, 0.0)), 25.0)
            elif pose_id == "crouch":
                for pb in _find_bones("shin", "knee", "hock", "lower"):
                    _rotate_bone_world(pb, Vector((1.0, 0.0, 0.0)), 85.0)
                for pb in _find_bones("thigh", "upper"):
                    _rotate_bone_world(pb, Vector((-1.0, 0.0, 0.0)), 65.0)
                for pb in _find_bones("wing"):
                    _rotate_bone_world(pb, Vector((0.0, 1.0, 0.0)), -55.0 if "_l" in pb.name.lower() else 55.0)
            elif pose_id == "art":
                for pb in _find_bones("head", "neck"):
                    _rotate_bone_world(pb, Vector((0.0, 0.0, 1.0)), 35.0)
                for i, pb in enumerate(_find_bones("tail", "spine", "seg")):
                    _rotate_bone_world(pb, Vector((0.0, 0.0, 1.0)), 22.0 if i % 2 == 0 else -18.0)
                for pb in _find_bones("wing"):
                    _rotate_bone_world(pb, Vector((1.0, 0.0, 0.0)), 40.0)
            else:  # dynamic fallback
                for i, pb in enumerate(movables):
                    _rotate_bone_world(pb, Vector((1.0, 0.0, 0.0)), 25.0 if i % 2 == 0 else -25.0)

        elif archetype in ("articulated_rigid", "kinetic_structure", "vehicle", "turret", "mech", "floating_drone"):
            # Identify active moving bones (prefer leaf/named moving bones over static chassis/tower/body)
            static_names = {"root", "body", "chassis", "tower", "base", "hull", "frame"}
            movables = [pb for pb in arm_obj.pose.bones if pb.name.lower() not in static_names]
            if not movables:
                movables = [pb for pb in arm_obj.pose.bones if pb.parent is not None] or list(arm_obj.pose.bones)
            angle = {"rest": 0.0, "mid": 45.0, "active": 100.0, "closeup": 75.0}.get(pose_id, 45.0)
            for pb in movables:
                low = pb.name.lower()
                if any(k in low for k in ("rotor", "blade", "wheel", "axle", "propeller", "fan")):
                    # Spin around bone's forward/local Y axis or Blender -Y (glTF +Z)
                    _rotate_bone_world(pb, Vector((0.0, -1.0, 0.0)), angle)
                elif any(k in low for k in ("turret", "yaw", "swivel", "door")):
                    _rotate_bone_world(pb, Vector((0.0, 0.0, 1.0)), angle)
                else:
                    # Hinge (lid, latch, arm) around X
                    _rotate_bone_world(pb, Vector((-1.0, 0.0, 0.0)), angle)
            if pose_id == "closeup" and movables:
                focus_b = movables[0]
                focus_pos = arm_obj.matrix_world @ focus_b.bone.head_local
                return (focus_pos, max(radius * 1.45, 0.35))

        else:  # soft_chain / foliage_bones / generic fallback
            movables = [pb for pb in arm_obj.pose.bones if pb.name.lower() != "root"] or list(arm_obj.pose.bones)
            if pose_id == "rest":
                pass
            elif pose_id == "scurve":
                for i, pb in enumerate(movables):
                    sign = 1.0 if (i % 2 == 0) else -1.0
                    _rotate_bone_world(pb, Vector((1.0, 0.0, 0.0)), sign * 28.0)
            elif pose_id == "gust":
                for i, pb in enumerate(movables):
                    _rotate_bone_world(pb, Vector((0.0, 1.0, 0.0)), 60.0 / max(len(movables), 1) * 1.5)
            else:
                for i, pb in enumerate(movables):
                    _rotate_bone_world(pb, Vector((0.0, 0.0, 1.0)), 30.0 if i % 2 == 0 else -20.0)
        return None

    def _bake_deformed_copies() -> list[bpy.types.Object]:
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        copies: list[bpy.types.Object] = []
        for obj in meshes:
            ev_obj = obj.evaluated_get(depsgraph)
            mesh_copy = bpy.data.meshes.new_from_object(
                ev_obj, preserve_all_data_layers=True, depsgraph=depsgraph
            )
            c_obj = bpy.data.objects.new(f"RigEvalPose_{obj.name}", mesh_copy)
            c_obj.matrix_world = obj.matrix_world.copy()
            bpy.context.scene.collection.objects.link(c_obj)
            copies.append(c_obj)
        return copies

    def _render_tile(tmp_dir: Path, fname: str, label: str, cam_dir: Vector, cam_center: Vector | None = None, cam_dist: float | None = None) -> dict[str, str]:
        target_empty.location = cam_center if cam_center is not None else center
        d = cam_dist if cam_dist is not None else dist
        cam_obj.location = target_empty.location + cam_dir.normalized() * d
        bpy.context.view_layer.update()
        out_png = tmp_dir / fname
        scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        return {"label": label, "path": str(out_png)}

    with tempfile.TemporaryDirectory(prefix="af_rigeval_") as tmp_str:
        tmp_dir = Path(tmp_str)
        tiles_manifest: list[dict[str, str]] = []

        front_dir = Vector((0.0, -1.0, 0.08)).normalized()
        side_dir = Vector((1.0, 0.0, 0.08)).normalized()
        hero_f_dir = Vector((0.75, -0.85, 0.55)).normalized()
        hero_b_dir = Vector((-0.75, 0.85, 0.55)).normalized()

        # ------------------------------------------------------------------
        # Tiles 1-2: X-Ray Rest Skeleton (or Rest Silhouette if no bones)
        # ------------------------------------------------------------------
        if arm_obj is not None:
            arm_obj.data.pose_position = "REST"
            bpy.context.view_layer.update()
            wire_mat = _make_mat("XRayWire", (0.28, 0.34, 0.42, 1.0))
            xray_shells: list[bpy.types.Object] = []
            for obj in meshes:
                wobj = obj.copy()
                wobj.data = obj.data.copy()
                wobj.hide_render = False
                obj.hide_render = True
                wobj.data.materials.clear()
                wobj.data.materials.append(wire_mat)
                mod = wobj.modifiers.new(name="XRayWireframe", type="WIREFRAME")
                mod.thickness = max(0.0018, radius * 0.005)
                mod.use_replace = True
                bpy.context.scene.collection.objects.link(wobj)
                xray_shells.append(wobj)
            bone_overlay = _build_bone_overlay_obj()
            if bone_overlay is not None:
                xray_shells.append(bone_overlay)
            shading.light = "STUDIO"
            shading.color_type = "MATERIAL"
            tiles_manifest.append(_render_tile(tmp_dir, "tile1_xray_front.png", "1. X-Ray Skeleton Front", front_dir))
            tiles_manifest.append(_render_tile(tmp_dir, "tile2_xray_side.png", "2. X-Ray Skeleton Side", side_dir))
            _cleanup_temp(xray_shells)
            for obj in meshes:
                obj.hide_render = False
        else:
            shading.light = "STUDIO"
            shading.color_type = "TEXTURE"
            tiles_manifest.append(_render_tile(tmp_dir, "tile1_rest_front.png", "1. Rest Mesh Front", front_dir))
            tiles_manifest.append(_render_tile(tmp_dir, "tile2_rest_side.png", "2. Rest Mesh Side", side_dir))

        # ------------------------------------------------------------------
        # Tiles 3-4: Socket Gizmos & Semantic Proxies (Front 3/4 + Back 3/4)
        # ------------------------------------------------------------------
        if arm_obj is not None:
            arm_obj.data.pose_position = "REST"
            bpy.context.view_layer.update()
        sock_obj = _build_socket_gizmos_obj()
        if sock_obj is not None:
            created_temp_objs.append(sock_obj)
        shading.light = "STUDIO"
        shading.color_type = "TEXTURE"
        sock_lbl_suffix = f"({len(sockets_info)})" if sockets_info else "(None)"
        tiles_manifest.append(_render_tile(tmp_dir, "tile3_sockets_f.png", f"3. Sockets Front 3/4 {sock_lbl_suffix}", hero_f_dir))
        tiles_manifest.append(_render_tile(tmp_dir, "tile4_sockets_b.png", f"4. Sockets Back 3/4 {sock_lbl_suffix}", hero_b_dir))
        _cleanup_temp(created_temp_objs)

        # ------------------------------------------------------------------
        # Tiles 5-8: Archetype ROM Stress Poses / Wind Channels / Close-ups
        # ------------------------------------------------------------------
        if arm_obj is not None:
            if archetype.startswith("humanoid"):
                pose_specs = [
                    ("reach", "5. Overhead Reach (+140d)", hero_f_dir),
                    ("squat", "6. Deep Squat (95d)", Vector((0.88, -0.55, 0.32)).normalized()),
                    ("twist", "7. Torso+Wrist Twist (45/90)", Vector((-0.60, -0.80, 0.45)).normalized()),
                    ("stride", "8. Stride + Chain Bend", side_dir),
                ]
            elif archetype in ("quadruped", "winged_biped", "multi_limbed", "serpentine"):
                pose_specs = [
                    ("ext", "5. Extension Pose", hero_f_dir),
                    ("crouch", "6. Crouch / Flex", side_dir),
                    ("art", "7. Head/Tail/Wing Artic", Vector((-0.70, -0.70, 0.50)).normalized()),
                    ("dyn", "8. Dynamic Stride/Flap", Vector((0.85, -0.45, 0.35)).normalized()),
                ]
            elif archetype in ("articulated_rigid", "kinetic_structure", "vehicle", "turret", "mech", "floating_drone"):
                pose_specs = [
                    ("rest", "5. Rest Pose (0d)", hero_f_dir),
                    ("mid", "6. Mid ROM (45d)", hero_f_dir),
                    ("active", "7. Active ROM (100d)", hero_f_dir),
                    ("closeup", "8. Hinge/Axle Close-up", Vector((0.55, -0.85, 0.40)).normalized()),
                ]
            else:
                pose_specs = [
                    ("rest", "5. Rest Hang (0d)", hero_f_dir),
                    ("scurve", "6. Wind S-Curve", side_dir),
                    ("gust", "7. Gust Bend (60d)", front_dir),
                    ("twist", "8. Side Twist / Detail", Vector((-0.65, -0.75, 0.45)).normalized()),
                ]

            shading.light = "STUDIO"
            shading.color_type = "TEXTURE"
            for idx_p, (pid, plabel, pdir) in enumerate(pose_specs, start=5):
                focus_override = _apply_stress_pose(pid)
                posed_copies = _bake_deformed_copies()
                for obj in meshes:
                    obj.hide_render = True
                f_center = focus_override[0] if focus_override else center
                f_dist = focus_override[1] if focus_override else dist
                tiles_manifest.append(
                    _render_tile(tmp_dir, f"tile{idx_p}_{pid}.png", plabel, pdir, cam_center=f_center, cam_dist=f_dist)
                )
                _cleanup_temp(posed_copies)
                for obj in meshes:
                    obj.hide_render = False
            _reset_pose()
            arm_obj.data.pose_position = "REST"

        elif has_vertex_color:
            # Decompose COLOR_0 RGBA into 4 separate flat vertex-color heatmap views
            channels = [
                (0, "5. Wind R: Trunk Sway"),
                (1, "6. Wind G: Branch Flutter"),
                (2, "7. Wind B: Leaf Tip"),
                (3, "8. Wind A: Stiffness/Grad"),
            ]
            shading.light = "FLAT"
            shading.color_type = "VERTEX"
            for ch_idx, ch_label in channels:
                ch_objs: list[bpy.types.Object] = []
                for obj in meshes:
                    cobj = obj.copy()
                    cobj.data = obj.data.copy()
                    cobj.hide_render = False
                    obj.hide_render = True
                    m = cobj.data
                    ca = m.color_attributes.active_color or (m.color_attributes[0] if m.color_attributes else None)
                    vals: list[float] = []
                    if ca is not None:
                        vals = [float(ca.data[i].color[ch_idx]) for i in range(len(ca.data))]
                        target_ca = m.color_attributes.new(name=f"WindVis_{ch_idx}", type="FLOAT_COLOR", domain=ca.domain)
                        for i, v in enumerate(vals):
                            v = max(0.0, min(1.0, v))
                            # High-contrast heatmap: 0=deep blue -> 0.5=teal -> 1=bright yellow
                            if v < 0.5:
                                t = v * 2.0
                                rgb = (0.08 + 0.07 * t, 0.16 + 0.56 * t, 0.50 - 0.05 * t)
                            else:
                                t = (v - 0.5) * 2.0
                                rgb = (0.15 + 0.85 * t, 0.72 + 0.22 * t, 0.45 - 0.35 * t)
                            target_ca.data[i].color = (rgb[0], rgb[1], rgb[2], 1.0)
                        m.color_attributes.active_color = target_ca
                    else:
                        ca_new = m.color_attributes.new(name=f"WindVis_{ch_idx}", type="FLOAT_COLOR", domain="CORNER")
                        for i in range(len(ca_new.data)):
                            ca_new.data[i].color = (0.2, 0.2, 0.2, 1.0)
                        m.color_attributes.active_color = ca_new
                    bpy.context.scene.collection.objects.link(cobj)
                    ch_objs.append(cobj)

                tiles_manifest.append(
                    _render_tile(tmp_dir, f"tile{5 + ch_idx}_wind_{ch_idx}.png", ch_label, hero_f_dir)
                )
                _cleanup_temp(ch_objs)
                for obj in meshes:
                    obj.hide_render = False
        else:
            # Static socketed prop / env: 4 close-up / alternate-angle gizmo & mating views
            sock_obj = _build_socket_gizmos_obj()
            if sock_obj is not None:
                created_temp_objs.append(sock_obj)
            shading.light = "STUDIO"
            shading.color_type = "TEXTURE"

            alt_views: list[tuple[str, Vector, Vector, float]] = [
                ("5. Top-Down 3/4 Alignment", Vector((0.35, -0.35, 1.0)).normalized(), center, dist),
            ]
            if sockets_info:
                for si in range(min(2, len(sockets_info))):
                    s_pos = sockets_info[si]["matrix_bl"].translation
                    s_name = sockets_info[si]["name"][:14]
                    out_vec = s_pos - center
                    if out_vec.length > 1e-3:
                        view_d = (out_vec.normalized() + Vector((0.0, -0.55, 0.35))).normalized()
                    else:
                        view_d = Vector((0.65, -0.75, 0.45)).normalized() if si == 0 else Vector((-0.65, -0.75, 0.45)).normalized()
                    alt_views.append((f"{6 + si}. Close-up {s_name}", view_d, s_pos, max(radius * 1.35, 0.35)))
            while len(alt_views) < 4:
                idx_v = len(alt_views)
                dvec = Vector((-1.0, -0.2, 0.25)).normalized() if idx_v == 1 else (
                    Vector((0.2, 1.0, 0.25)).normalized() if idx_v == 2 else Vector((0.85, 0.25, 0.35)).normalized()
                )
                alt_views.append((f"{5 + idx_v}. Mating Angle {idx_v}", dvec, center, dist))

            for idx_v, (vlabel, vdir, vcenter, vdist) in enumerate(alt_views, start=5):
                tiles_manifest.append(
                    _render_tile(tmp_dir, f"tile{idx_v}_static.png", vlabel, vdir, cam_center=vcenter, cam_dist=vdist)
                )
            _cleanup_temp(created_temp_objs)

        tiles_json = tmp_dir / "tiles.json"
        tiles_json.write_text(json.dumps(tiles_manifest), encoding="utf-8")

        bone_count = len(arm_obj.data.bones) if arm_obj is not None else 0
        telemetry_payload = {
            "name": asset_name,
            "archetype": archetype,
            "profile": profile_name,
            "category": category,
            "bone_count": bone_count,
            "bone_budget": bone_budget,
            "max_influences": max_influences,
            "max_influences_limit": max_influences_limit,
            "has_vertex_color": has_vertex_color,
            "sockets": [
                {
                    "name": s["name"],
                    "type": s["type"],
                    "mate_mode": s["mate_mode"],
                    "parent_bone": s["parent_bone"],
                }
                for s in sockets_info
            ],
        }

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
            "--telemetry-json",
            json.dumps(telemetry_payload),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print(
                f"fail: Pillow compositing failed (rc={proc.returncode}): {proc.stderr}",
                file=sys.stderr,
            )
            return 1

    print(f"pass: rendered rig eval sheet -> {args.out}")
    return 0


if __name__ == "__main__":
    if "--_composite" in sys.argv:
        sys.exit(_run_composite_mode(sys.argv[1:]))
    sys.exit(_blender_main())
