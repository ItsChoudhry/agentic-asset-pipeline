"""Black-box acceptance tests for rig/socket normalization, vertex wind, bake_socket_bones, manifest_only export, and static backward compatibility."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import jsonschema
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "_tools"
MANIFEST_SCHEMA = json.loads((ROOT / "_shared" / "schemas" / "asset-manifest.schema.json").read_text(encoding="utf-8"))
METRICS_SCHEMA = json.loads((ROOT / "_shared" / "schemas" / "eval-metrics.schema.json").read_text(encoding="utf-8"))

sys.path.insert(0, str(TOOLS_DIR))
import export_asset  # noqa: E402
import new_asset  # noqa: E402
import validate_gltf  # noqa: E402


def _run_blender_expr(expr: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(ROOT / "_tools" / "run_blender.sh"), "--python-expr", expr],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _run_blender_script(script: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(ROOT / "_tools" / "run_blender.sh"), "--python", str(ROOT / "_tools" / "blender" / script), "--", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def _read_glb(glb_path: Path) -> tuple[dict[str, Any], bytes]:
    data = glb_path.read_bytes()
    assert len(data) >= 20
    c0_len, c0_type = struct.unpack("<II", data[12:20])
    assert c0_type == 0x4E4F534A
    gltf_json = json.loads(data[20 : 20 + c0_len].decode("utf-8"))
    bin_blob = b""
    off = 20 + c0_len
    if off + 8 <= len(data):
        c1_len, c1_type = struct.unpack("<II", data[off : off + 8])
        if c1_type == 0x004E4942:
            bin_blob = data[off + 8 : off + 8 + c1_len]
    return gltf_json, bin_blob


def _write_asset_context(
    asset_dir: Path,
    asset_id: str,
    *,
    category: str = "character",
    profile: str = "default-lowpoly",
    pivot: str = "bottom-center",
    rig_archetype: str = "none",
    rest_pose: str = "a_pose",
    secondary_chains: list[str] | None = None,
    sockets: list[str] | None = None,
    target_height_m: float | None = None,
    bake_socket_bones: bool | None = None,
) -> None:
    asset_dir.mkdir(parents=True, exist_ok=True)
    chains_str = ", ".join(secondary_chains or [])
    socks_str = ", ".join(sockets or [])
    lines = [
        "---",
        f"id: {asset_id}",
        "kind: 3d",
        f"category: {category}",
        f"profile: {profile}",
        "status: eval",
        f"pivot: {pivot}",
        f"rig_archetype: {rig_archetype}",
        f"rest_pose: {rest_pose}",
        f"secondary_chains: [{chains_str}]",
        f"sockets: [{socks_str}]",
    ]
    if target_height_m is not None:
        lines.append(f"target_height_m: {target_height_m}")
    if bake_socket_bones is not None:
        lines.append(f"bake_socket_bones: {'true' if bake_socket_bones else 'false'}")
    lines.extend(["---", "", f"# {asset_id}", ""])
    (asset_dir / "CONTEXT.md").write_text("\n".join(lines), encoding="utf-8")


def test_rigged_socketed_round_trip(tmp_path: Path) -> None:
    """Displaced, rotated, 2.4m humanoid+cape+sockets -> normalize_3d(1.8m, bottom-center) -> validate_3d + render_rig_eval."""
    asset_dir = tmp_path / "knight-roundtrip"
    _write_asset_context(
        asset_dir,
        "knight-roundtrip",
        category="character",
        rig_archetype="humanoid_core",
        rest_pose="a_pose",
        secondary_chains=["cape_01", "cape_02", "cape_03"],
        sockets=["hand_r", "hand_l", "head_top", "mount_base"],
        target_height_m=1.8,
    )
    raw_glb = asset_dir / "02_generate" / "raw.glb"
    norm_glb = asset_dir / "03_normalize" / "normalized.glb"
    metrics_json = asset_dir / "04_eval" / "metrics.json"
    rig_sheet = asset_dir / "04_eval" / "rig_eval_sheet.png"
    expected_json = tmp_path / "expected_norm.json"
    raw_glb.parent.mkdir(parents=True, exist_ok=True)
    norm_glb.parent.mkdir(parents=True, exist_ok=True)
    metrics_json.parent.mkdir(parents=True, exist_ok=True)

    # Build 2.4m humanoid + cape_01..03 + hand_r/hand_l/head_top + mount_base, displaced & rotated
    build_expr = f"""
import json, math, sys
from pathlib import Path
sys.path.insert(0, '_tools/blender')
import bpy
from mathutils import Euler, Matrix, Vector
import kit, rig_templates, topo_primitives, skin_helpers, socket_helpers

kit.clear_scene()
arm = rig_templates.build_humanoid_rig(height_m=2.4, rest_pose='a_pose', fingers='none')
cape_bones = rig_templates.add_fk_chain(
    arm, 'chest', 'cape', 3, (0.0, 0.14, 1.88), (0.0, 0.15, -1.0), 1.15
)

mat_armor = kit.create_pbr_material('KnightArmor', base_color=(0.45, 0.48, 0.55, 1.0), metallic=0.6, roughness=0.4)
mat_cape = kit.create_pbr_material('KnightCape', base_color=(0.65, 0.12, 0.14, 1.0), metallic=0.0, roughness=0.8)

torso = topo_primitives.build_torso_with_shoulder_loops(
    'Torso', waist_z=1.22, chest_z=1.84, shoulder_z=1.95,
    waist_rx=0.19, waist_ry=0.13, chest_rx=0.25, chest_ry=0.16, shoulder_width=0.50, mat=mat_armor
)
limb_l = topo_primitives.build_jointed_limb(
    'LegL', (0.13, 0.0, 1.20), (0.13, -0.02, 0.62), (0.13, 0.0, 0.04),
    radius_top=0.10, radius_mid=0.075, radius_bot=0.06, mat=mat_armor
)
limb_r = topo_primitives.build_jointed_limb(
    'LegR', (-0.13, 0.0, 1.20), (-0.13, -0.02, 0.62), (-0.13, 0.0, 0.04),
    radius_top=0.10, radius_mid=0.075, radius_bot=0.06, mat=mat_armor
)
arm_l = topo_primitives.build_jointed_limb(
    'ArmL', (0.24, 0.0, 1.88), (0.50, 0.0, 1.65), (0.76, 0.0, 1.40),
    radius_top=0.07, radius_mid=0.055, radius_bot=0.045, mat=mat_armor
)
arm_r = topo_primitives.build_jointed_limb(
    'ArmR', (-0.24, 0.0, 1.88), (-0.50, 0.0, 1.65), (-0.76, 0.0, 1.40),
    radius_top=0.07, radius_mid=0.055, radius_bot=0.045, mat=mat_armor
)
cape = topo_primitives.build_cloth_strip(
    'Cape', top_center=(0.0, 0.14, 1.88), width_top=0.42, width_bot=0.58, length=1.15, mat=mat_cape
)

for obj in (torso, limb_l, limb_r, arm_l, arm_r):
    skin_helpers.bind_organic_analytic(obj, arm)
skin_helpers.bind_fk_chain_gradient(cape, arm, cape_bones)

# Add required sockets: hand_r, hand_l, head_top (bone-parented) + mount_base (unparented)
for bname, hnd in (('hand_r', 'right'), ('hand_l', 'left')):
    b = arm.data.bones[bname]
    socket_helpers.add_socket(
        bname, socket_type='equip', parent_obj=arm, parent_bone=bname,
        world_pos_bl=(b.head_local + b.tail_local) * 0.5,
        world_rot_bl=Euler((0.15, -0.25, 0.35), 'XYZ'),
        handedness=hnd,
    )
socket_helpers.add_socket(
    'head_top', socket_type='equip', parent_obj=arm, parent_bone='head',
    world_pos_bl=arm.data.bones['head'].tail_local, handedness='none',
)
socket_helpers.add_socket(
    'mount_base', socket_type='mount', parent_obj=None, parent_bone=None,
    world_pos_bl=(0.0, 0.0, 0.0), handedness='none',
)

# Displace and rotate the entire assembly away from origin
xf = Matrix.Translation((1.4, -0.8, 0.6)) @ Euler((0.0, 0.0, math.radians(32.0)), 'XYZ').to_matrix().to_4x4()
arm.matrix_world = xf
bpy.data.objects['socket_mount_base'].matrix_world = xf @ bpy.data.objects['socket_mount_base'].matrix_world
bpy.context.view_layer.update()

# Compute exact expected normalized Y-up socket positions from current world bounds
meshes = kit.get_mesh_objects()
_, _, sz_yup = kit.get_world_bounds_yup(meshes)
scale_f = 1.8 / sz_yup[1]
mn_bl, mx_bl, _ = kit.get_world_bounds_blender(meshes)
shift_bl = Vector(((mn_bl.x + mx_bl.x) * 0.5 * scale_f, (mn_bl.y + mx_bl.y) * 0.5 * scale_f, mn_bl.z * scale_f))
norm_mat = Matrix.Translation(-shift_bl) @ Matrix.Scale(scale_f, 4)

expected_sockets = {{}}
for emp in kit.get_socket_objects():
    sname = emp.name[len('socket_'):]
    pos_bl_norm = norm_mat @ emp.matrix_world.translation
    pos_yup_norm = kit.blender_to_yup_pos(pos_bl_norm)
    expected_sockets[sname] = [round(pos_yup_norm.x, 5), round(pos_yup_norm.y, 5), round(pos_yup_norm.z, 5)]

Path('{expected_json.as_posix()}').write_text(json.dumps({{
    'scale_factor': scale_f,
    'sockets': expected_sockets,
    'bone_count': len(arm.data.bones),
}}), encoding='utf-8')

kit.export_glb('{raw_glb.as_posix()}', [*meshes, arm, *kit.get_socket_objects()], rigged=True)
"""
    res_build = _run_blender_expr(build_expr)
    assert res_build.returncode == 0, f"Build failed:\n{res_build.stdout}\n{res_build.stderr}"
    expected_info = json.loads(expected_json.read_text(encoding="utf-8"))
    assert expected_info["bone_count"] == 25

    res_norm = _run_blender_script(
        "normalize_3d.py",
        [
            "--input",
            str(raw_glb),
            "--output",
            str(norm_glb),
            "--asset-dir",
            str(asset_dir),
            "--target-height",
            "1.8",
            "--pivot",
            "bottom-center",
        ],
    )
    assert res_norm.returncode == 0, f"normalize_3d.py failed:\n{res_norm.stdout}\n{res_norm.stderr}"
    assert norm_glb.is_file()

    res_val = _run_blender_script(
        "validate_3d.py",
        [
            "--input",
            str(norm_glb),
            "--asset-dir",
            str(asset_dir),
            "--category",
            "character",
            "--out",
            str(metrics_json),
        ],
    )
    assert res_val.returncode == 0, f"validate_3d.py failed:\n{res_val.stdout}\n{res_val.stderr}"
    metrics = json.loads(metrics_json.read_text(encoding="utf-8"))
    jsonschema.validate(instance=metrics, schema=METRICS_SCHEMA)
    assert metrics["passed"] is True
    for rule_id in (
        "GLTF_VALID_BINARY",
        "MESH_TRANSFORMS_APPLIED",
        "MESH_SCALE_MATCH",
        "MESH_PIVOT_ANCHOR",
        "RIG_SINGLE_SKIN",
        "RIG_BONE_BUDGET",
        "RIG_BONE_NAMES_RAYLIB",
        "RIG_ALL_PRIMITIVES_SKINNED",
        "RIG_WEIGHT_LIMIT_4",
        "RIG_WEIGHT_NORMALIZED",
        "RIG_IBM_FINITE_AND_MATCH",
        "RIG_HIERARCHY_VALID",
        "RIG_BONE_SCALE_CLEAN",
        "SOCKET_SPEC_COMPLETE",
        "SOCKET_PARENT_EXISTS",
        "SOCKET_TRANSFORM_VALID",
        "SOCKET_BOUNDS_SANITY",
    ):
        chk = next((c for c in metrics["checks"] if c["rule_id"] == rule_id), None)
        assert chk is not None and chk["passed"], f"Rule {rule_id} failed: {chk}"

    bounds = metrics["stats"]["bounds"]
    cx = (bounds["min"][0] + bounds["max"][0]) * 0.5
    cz = (bounds["min"][2] + bounds["max"][2]) * 0.5
    assert abs(bounds["size"][1] - 1.8) < 1e-3
    assert abs(bounds["min"][1]) < 1e-3
    assert abs(cx) < 1e-2
    assert abs(cz) < 1e-2

    rig_ext = metrics["extensions_preview"]["rig"]
    assert rig_ext["bone_count"] == 25
    bones_by_name = {b["name"]: b for b in rig_ext["bones"]}
    assert "neutral_bone" not in bones_by_name
    assert bones_by_name["root"]["parent"] is None
    assert bones_by_name["hips"]["parent"] == "root"
    assert bones_by_name["cape_01"]["parent"] == "chest"
    assert bones_by_name["cape_02"]["parent"] == "cape_01"
    assert bones_by_name["cape_03"]["parent"] == "cape_02"

    # Verify normalized WEIGHTS_0 directly in GLB binary and exact scaled+shifted socket positions
    gltf_json, bin_blob = _read_glb(norm_glb)
    for mesh_j in gltf_json["meshes"]:
        for prim in mesh_j["primitives"]:
            w_rows = validate_gltf._decode_accessor(gltf_json, bin_blob, prim["attributes"]["WEIGHTS_0"])
            for w in w_rows:
                assert abs(sum(float(v) for v in w) - 1.0) <= 1e-3

    sockets_by_name = {s["name"]: s for s in metrics["extensions_preview"]["sockets"]}
    assert set(sockets_by_name.keys()) == {"hand_r", "hand_l", "head_top", "mount_base"}
    assert sockets_by_name["hand_r"]["parent_bone"] == "hand_r"
    assert sockets_by_name["mount_base"]["parent_bone"] is None
    for sname, exp_pos in expected_info["sockets"].items():
        mb = sockets_by_name[sname]["model_bind"]
        assert all(abs(mb["scale"][i] - 1.0) <= 1e-3 for i in range(3))
        diff = math.sqrt(sum((mb["position"][i] - exp_pos[i]) ** 2 for i in range(3)))
        assert diff <= 2e-3, f"Socket {sname} drifted: actual={mb['position']} vs expected={exp_pos}"

    res_eval = _run_blender_script(
        "render_rig_eval.py",
        [
            "--input",
            str(norm_glb),
            "--out",
            str(rig_sheet),
            "--asset-dir",
            str(asset_dir),
            "--metrics",
            str(metrics_json),
            "--tile-size",
            "128",
        ],
    )
    assert res_eval.returncode == 0, f"render_rig_eval.py failed:\n{res_eval.stdout}\n{res_eval.stderr}"
    assert rig_sheet.is_file() and rig_sheet.stat().st_size > 1000
    with Image.open(rig_sheet) as im:
        assert im.format == "PNG"
        assert im.width >= 384 and im.height >= 384


def test_foliage_vertex_wind_round_trip(tmp_path: Path) -> None:
    """Static foliage mesh with COLOR_0 wind weights survives normalize_3d -> validate_3d -> export_asset."""
    asset_id = "meadow-wind-tuft"
    asset_dir = tmp_path / asset_id
    out_root = tmp_path / "exports"
    _write_asset_context(
        asset_dir,
        asset_id,
        category="environment",
        rig_archetype="foliage_vertex_wind",
        rest_pose="rest",
        sockets=["mount_base"],
        target_height_m=0.8,
    )
    raw_glb = asset_dir / "02_generate" / "raw.glb"
    norm_glb = asset_dir / "03_normalize" / "normalized.glb"
    eval_dir = asset_dir / "04_eval"
    metrics_json = eval_dir / "metrics.json"
    raw_glb.parent.mkdir(parents=True, exist_ok=True)
    norm_glb.parent.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    (asset_dir / "05_export").mkdir(parents=True, exist_ok=True)

    build_expr = f"""
import sys
sys.path.insert(0, '_tools/blender')
import bpy, bmesh
import kit, topo_primitives, socket_helpers

kit.clear_scene()
bm = bmesh.new()
for i, ox in enumerate((-0.15, 0.0, 0.15)):
    v0 = bm.verts.new((ox - 0.04, 0.0, 0.0))
    v1 = bm.verts.new((ox + 0.04, 0.0, 0.0))
    v2 = bm.verts.new((ox + 0.03, 0.03, 0.6))
    v3 = bm.verts.new((ox - 0.03, 0.03, 0.6))
    v4 = bm.verts.new((ox, 0.06, 1.2))
    bm.faces.new((v0, v1, v2, v3))
    bm.faces.new((v3, v2, v4))
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
mesh = bpy.data.meshes.new('GrassTuft')
bm.to_mesh(mesh)
bm.free()
obj = bpy.data.objects.new('GrassTuft', mesh)
bpy.context.scene.collection.objects.link(obj)
mat = kit.create_pbr_material('GrassMat', base_color=(0.25, 0.55, 0.22, 1.0), roughness=0.85)
obj.data.materials.append(mat)
topo_primitives.paint_foliage_wind_colors(obj, primary_axis='Z', flutter_freq=1.2)
obj.location = (0.8, -0.5, 0.3)

sock = socket_helpers.add_socket('mount_base', socket_type='mount', world_pos_bl=(0.8, -0.5, 0.3))
kit.export_glb('{raw_glb.as_posix()}', [obj, sock], rigged=False)
"""
    res_build = _run_blender_expr(build_expr)
    assert res_build.returncode == 0, f"Foliage build failed:\n{res_build.stdout}\n{res_build.stderr}"

    res_norm = _run_blender_script(
        "normalize_3d.py",
        [
            "--input",
            str(raw_glb),
            "--output",
            str(norm_glb),
            "--asset-dir",
            str(asset_dir),
            "--target-height",
            "0.8",
            "--pivot",
            "bottom-center",
        ],
    )
    assert res_norm.returncode == 0, f"Foliage normalize failed:\n{res_norm.stdout}\n{res_norm.stderr}"

    res_val = _run_blender_script(
        "validate_3d.py",
        [
            "--input",
            str(norm_glb),
            "--asset-dir",
            str(asset_dir),
            "--category",
            "environment",
            "--out",
            str(metrics_json),
        ],
    )
    assert res_val.returncode == 0, f"Foliage validate failed:\n{res_val.stdout}\n{res_val.stderr}"
    metrics = json.loads(metrics_json.read_text(encoding="utf-8"))
    jsonschema.validate(instance=metrics, schema=METRICS_SCHEMA)
    assert metrics["passed"] is True
    assert metrics["stats"]["has_vertex_color"] is True
    assert metrics["stats"]["bone_count"] == 0

    rig_prev = metrics["extensions_preview"]["rig"]
    assert rig_prev["archetype"] == "foliage_vertex_wind"
    assert rig_prev["bone_count"] == 0
    assert rig_prev["bones"] == []

    gltf_json, _ = _read_glb(norm_glb)
    assert "COLOR_0" in gltf_json["meshes"][0]["primitives"][0]["attributes"]

    Image.new("RGBA", (64, 64), (50, 120, 40, 255)).save(eval_dir / "preview.png", format="PNG")
    (eval_dir / "check.md").write_text("pass\n", encoding="utf-8")
    (asset_dir / "05_export" / "check.md").write_text("pass\n", encoding="utf-8")

    rc_exp = export_asset.main([str(asset_dir), "--out-root", str(out_root)])
    assert rc_exp == 0
    manifest = json.loads((out_root / "default-lowpoly" / asset_id / "manifest.json").read_text(encoding="utf-8"))
    jsonschema.validate(instance=manifest, schema=MANIFEST_SCHEMA)
    assert manifest["extensions"]["rig"]["archetype"] == "foliage_vertex_wind"
    assert manifest["extensions"]["rig"]["bones"] == []


def test_bake_socket_bones_and_manifest_only_export(tmp_path: Path, monkeypatch: Any) -> None:
    """bake_socket_bones=true bakes deform socket bones into skin; socket_storage=manifest_only strips Empty nodes on export."""
    asset_id = "baked-socket-prop"
    asset_dir = tmp_path / asset_id
    out_root = tmp_path / "exports"
    _write_asset_context(
        asset_dir,
        asset_id,
        category="prop",
        rig_archetype="articulated_rigid",
        rest_pose="rest",
        sockets=["grip_hand", "fx_tip"],
        bake_socket_bones=True,
    )
    raw_glb = asset_dir / "02_generate" / "raw.glb"
    norm_glb = asset_dir / "03_normalize" / "normalized.glb"
    eval_dir = asset_dir / "04_eval"
    metrics_json = eval_dir / "metrics.json"
    raw_glb.parent.mkdir(parents=True, exist_ok=True)
    norm_glb.parent.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    (asset_dir / "05_export").mkdir(parents=True, exist_ok=True)

    build_expr = f"""
import sys
sys.path.insert(0, '_tools/blender')
import bpy
import kit, rig_templates, skin_helpers, socket_helpers

kit.clear_scene()
arm = rig_templates.build_hinged_prop_rig(size_m=1.0)
bpy.ops.mesh.primitive_cube_add(size=0.8, location=(0.0, 0.0, 0.4))
mesh_obj = bpy.context.active_object
mat = kit.create_pbr_material('PropMat', base_color=(0.6, 0.5, 0.4, 1.0))
mesh_obj.data.materials.append(mat)
kit.ensure_uv_box_project(mesh_obj)
skin_helpers.bind_rigid_part(mesh_obj, arm, 'body')

s1 = socket_helpers.add_socket('grip_hand', socket_type='grip', parent_obj=arm, parent_bone='lid', world_pos_bl=(0.0, -0.2, 0.5))
s2 = socket_helpers.add_socket('fx_tip', socket_type='fx', parent_obj=None, parent_bone=None, world_pos_bl=(0.0, 0.0, 0.85))
kit.export_glb('{raw_glb.as_posix()}', [mesh_obj, arm, s1, s2], rigged=True)
"""
    res_build = _run_blender_expr(build_expr)
    assert res_build.returncode == 0, f"Prop build failed:\n{res_build.stdout}\n{res_build.stderr}"

    res_norm = _run_blender_script(
        "normalize_3d.py",
        [
            "--input",
            str(raw_glb),
            "--output",
            str(norm_glb),
            "--asset-dir",
            str(asset_dir),
            "--pivot",
            "bottom-center",
        ],
    )
    assert res_norm.returncode == 0, f"normalize_3d failed:\n{res_norm.stdout}\n{res_norm.stderr}"

    res_val = _run_blender_script(
        "validate_3d.py",
        [
            "--input",
            str(norm_glb),
            "--asset-dir",
            str(asset_dir),
            "--category",
            "prop",
            "--out",
            str(metrics_json),
        ],
    )
    assert res_val.returncode == 0, f"validate_3d failed:\n{res_val.stdout}\n{res_val.stderr}"
    metrics = json.loads(metrics_json.read_text(encoding="utf-8"))
    assert metrics["passed"] is True

    gltf_norm, _ = _read_glb(norm_glb)
    nodes_norm = gltf_norm["nodes"]
    joint_names = [nodes_norm[j]["name"] for j in gltf_norm["skins"][0]["joints"]]
    assert "socket_grip_hand" in joint_names
    assert "socket_fx_tip" in joint_names
    assert all(len(jn.encode("utf-8")) <= 31 for jn in joint_names)

    # Confirm baked socket bones exist in Blender with use_deform=True
    deform_check = _run_blender_expr(f"""
import sys
sys.path.insert(0, '_tools/blender')
import kit
kit.clear_scene()
kit.import_glb('{norm_glb.as_posix()}')
arm = kit.get_armature_objects()[0]
for bname in ('socket_grip_hand', 'socket_fx_tip'):
    assert bname in arm.data.bones, f'missing {{bname}}'
    assert arm.data.bones[bname].use_deform is True
""")
    assert deform_check.returncode == 0, f"Baked deform bone check failed:\n{deform_check.stderr}"

    # Export with a mocked profile setting socket_storage = "manifest_only"
    Image.new("RGBA", (64, 64), (100, 90, 80, 255)).save(eval_dir / "preview.png", format="PNG")
    (eval_dir / "check.md").write_text("pass\n", encoding="utf-8")
    (asset_dir / "05_export" / "check.md").write_text("pass\n", encoding="utf-8")

    orig_load = export_asset._load_profile

    def _manifest_only_profile(pname: str, root: Path) -> dict[str, Any]:
        prof = copy.deepcopy(orig_load(pname, root))
        prof.setdefault("sockets_3d", {})["socket_storage"] = "manifest_only"
        return prof

    monkeypatch.setattr(export_asset, "_load_profile", _manifest_only_profile)
    rc_exp = export_asset.main([str(asset_dir), "--out-root", str(out_root)])
    assert rc_exp == 0

    exported_dir = out_root / "default-lowpoly" / asset_id
    exported_glb = exported_dir / f"{asset_id}.glb"
    exported_manifest = exported_dir / "manifest.json"
    assert exported_glb.is_file()
    assert exported_manifest.is_file()

    # Exported GLB must have zero socket_* Empty nodes (only the baked joints whose names were socket_grip_hand/socket_fx_tip?
    # Note: _strip_socket_nodes_from_glb explicitly preserves skin.joints and strips non-joint socket_* Empties!)
    gltf_exp, _ = _read_glb(exported_glb)
    exp_non_joint_sockets = [
        n["name"]
        for i, n in enumerate(gltf_exp["nodes"])
        if str(n.get("name", "")).startswith("socket_") and i not in set(gltf_exp["skins"][0]["joints"])
    ]
    assert exp_non_joint_sockets == []

    # Also verify manifest_only on a static socketed prop removes ALL socket_* nodes
    static_dir = tmp_path / "static-sock-prop"
    _write_asset_context(static_dir, "static-sock-prop", category="prop", rig_archetype="none", sockets=["grip_main"])
    s_raw = static_dir / "02_generate" / "raw.glb"
    s_norm = static_dir / "03_normalize" / "normalized.glb"
    s_eval = static_dir / "04_eval"
    s_raw.parent.mkdir(parents=True, exist_ok=True)
    s_norm.parent.mkdir(parents=True, exist_ok=True)
    s_eval.mkdir(parents=True, exist_ok=True)
    (static_dir / "05_export").mkdir(parents=True, exist_ok=True)
    res_s_build = _run_blender_expr(f"""
import sys
sys.path.insert(0, '_tools/blender')
import bpy, kit, socket_helpers
kit.clear_scene()
bpy.ops.mesh.primitive_cube_add(size=0.5, location=(0.0, 0.0, 0.25))
obj = bpy.context.active_object
obj.data.materials.append(kit.create_pbr_material('Mat'))
kit.ensure_uv_box_project(obj)
sock = socket_helpers.add_socket('grip_main', socket_type='grip', world_pos_bl=(0.0, 0.0, 0.1))
kit.export_glb('{s_raw.as_posix()}', [obj, sock], rigged=False)
""")
    assert res_s_build.returncode == 0
    assert _run_blender_script("normalize_3d.py", ["--input", str(s_raw), "--output", str(s_norm), "--asset-dir", str(static_dir)]).returncode == 0
    assert _run_blender_script("validate_3d.py", ["--input", str(s_norm), "--asset-dir", str(static_dir), "--category", "prop", "--out", str(s_eval / "metrics.json")]).returncode == 0
    Image.new("RGBA", (64, 64), (100, 100, 100, 255)).save(s_eval / "preview.png", format="PNG")
    (s_eval / "check.md").write_text("pass\n", encoding="utf-8")
    (static_dir / "05_export" / "check.md").write_text("pass\n", encoding="utf-8")
    assert export_asset.main([str(static_dir), "--out-root", str(out_root)]) == 0

    s_exp_glb = out_root / "default-lowpoly" / "static-sock-prop" / "static-sock-prop.glb"
    s_exp_manifest = out_root / "default-lowpoly" / "static-sock-prop" / "manifest.json"
    gltf_s_exp, _ = _read_glb(s_exp_glb)
    assert [n.get("name") for n in gltf_s_exp["nodes"] if str(n.get("name", "")).startswith("socket_")] == []

    # Exported GLB passes validate_gltf.py
    val_exp_checks, _, _ = validate_gltf.run_gltf_checks(
        s_exp_glb, validate_gltf.load_profile("default-lowpoly", repo_root=ROOT), category="prop"
    )
    assert all(c["passed"] for c in val_exp_checks)

    manifest = json.loads(s_exp_manifest.read_text(encoding="utf-8"))
    jsonschema.validate(instance=manifest, schema=MANIFEST_SCHEMA)
    assert len(manifest["extensions"]["sockets"]) == 1
    assert manifest["extensions"]["sockets"][0]["gltf_node"] is None
    assert manifest["sha256"] == hashlib.sha256(s_exp_glb.read_bytes()).hexdigest()

    # Check rigged exported manifest as well
    rig_manifest = json.loads(exported_manifest.read_text(encoding="utf-8"))
    jsonschema.validate(instance=rig_manifest, schema=MANIFEST_SCHEMA)
    assert all(s["gltf_node"] is None for s in rig_manifest["extensions"]["sockets"])
    assert rig_manifest["sha256"] == hashlib.sha256(exported_glb.read_bytes()).hexdigest()


def test_static_backward_compatibility(tmp_path: Path) -> None:
    """Plain static crate exports extensions.rig == None and extensions.sockets == [] cleanly."""
    asset_id = "plain-static-crate"
    asset_dir = tmp_path / asset_id
    out_root = tmp_path / "exports"
    _write_asset_context(asset_dir, asset_id, category="prop", rig_archetype="none", sockets=[])
    raw_glb = asset_dir / "02_generate" / "raw.glb"
    norm_glb = asset_dir / "03_normalize" / "normalized.glb"
    eval_dir = asset_dir / "04_eval"
    raw_glb.parent.mkdir(parents=True, exist_ok=True)
    norm_glb.parent.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    (asset_dir / "05_export").mkdir(parents=True, exist_ok=True)

    res_build = _run_blender_expr(f"""
import sys
sys.path.insert(0, '_tools/blender')
import bpy, kit
kit.clear_scene()
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.4, -0.3, 0.9))
obj = bpy.context.active_object
obj.data.materials.append(kit.create_pbr_material('CrateMat', base_color=(0.6, 0.4, 0.2, 1.0)))
kit.ensure_uv_box_project(obj)
kit.export_glb('{raw_glb.as_posix()}', [obj], rigged=False)
""")
    assert res_build.returncode == 0

    assert _run_blender_script("normalize_3d.py", ["--input", str(raw_glb), "--output", str(norm_glb), "--target-height", "1.0"]).returncode == 0
    assert _run_blender_script("validate_3d.py", ["--input", str(norm_glb), "--asset-dir", str(asset_dir), "--category", "prop", "--out", str(eval_dir / "metrics.json")]).returncode == 0

    Image.new("RGBA", (64, 64), (120, 90, 60, 255)).save(eval_dir / "preview.png", format="PNG")
    (eval_dir / "check.md").write_text("pass\n", encoding="utf-8")
    (asset_dir / "05_export" / "check.md").write_text("pass\n", encoding="utf-8")

    assert export_asset.main([str(asset_dir), "--out-root", str(out_root)]) == 0
    manifest = json.loads((out_root / "default-lowpoly" / asset_id / "manifest.json").read_text(encoding="utf-8"))
    jsonschema.validate(instance=manifest, schema=MANIFEST_SCHEMA)
    assert manifest["extensions"]["rig"] is None
    assert manifest["extensions"]["sockets"] == []


def test_bind_organic_heat_safe_preserves_scale() -> None:
    """Regression: bind_organic_heat_safe 10x Bone Heat must leave 1x mesh scale, identity parent inverse, 1 Armature mod, 0 unweighted verts."""
    expr = """
import sys
sys.path.insert(0, '_tools/blender')
import bpy
from mathutils import Matrix
import kit, rig_templates, topo_primitives, skin_helpers

kit.clear_scene()
arm = rig_templates.build_humanoid_rig(height_m=1.8, rest_pose='a_pose', fingers='none')
limb = topo_primitives.build_jointed_limb(
    'ArmR', (-0.18, 0.0, 1.41), (-0.42, 0.0, 1.24), (-0.66, 0.0, 1.07),
    radius_top=0.065, radius_mid=0.05, radius_bot=0.04,
)
skin_helpers.bind_organic_heat_safe(limb, arm)
bpy.context.view_layer.update()

scl = limb.matrix_world.to_scale()
assert all(abs(c - 1.0) < 1e-4 for c in scl), f'unexpected scale: {scl}'
mpi = limb.matrix_parent_inverse
id_err = max(abs(mpi[r][c] - (1.0 if r == c else 0.0)) for r in range(4) for c in range(4))
assert id_err < 1e-4, f'non-identity matrix_parent_inverse: {mpi}'
arm_mods = [m for m in limb.modifiers if m.type == 'ARMATURE']
assert len(arm_mods) == 1, f'expected 1 ARMATURE modifier, got {len(arm_mods)}'
assert skin_helpers.unweighted_vertex_indices(limb, arm) == []
for v in limb.data.vertices:
    tot = sum(g.weight for g in v.groups)
    assert abs(tot - 1.0) <= 1e-3, f'vertex {v.index} weight sum {tot} != 1.0'
"""
    res = _run_blender_expr(expr)
    assert res.returncode == 0, f"bind_organic_heat_safe regression failed:\n{res.stdout}\n{res.stderr}"


def test_build_jointed_limb_diamond_fan_3_to_1_merge() -> None:
    """Regression: build_jointed_limb(..., joint_style='diamond_fan') cleanly merges 3 inner-bend verts into 1."""
    expr = """
import sys
sys.path.insert(0, '_tools/blender')
import bmesh, bpy
import kit, topo_primitives

kit.clear_scene()
acc = topo_primitives.build_jointed_limb(
    'LimbAcc', (0.0, 0.0, 1.0), (0.0, -0.05, 0.5), (0.0, 0.0, 0.0),
    segments=8, joint_loops=3, joint_style='accordion', cap_ends=True,
)
fan = topo_primitives.build_jointed_limb(
    'LimbFan', (0.5, 0.0, 1.0), (0.5, -0.05, 0.5), (0.5, 0.0, 0.0),
    segments=8, joint_loops=3, joint_style='diamond_fan', cap_ends=True,
)
assert len(fan.data.vertices) == len(acc.data.vertices) - 2, (
    f'expected 3-to-1 merge (-2 verts), got fan={len(fan.data.vertices)} vs acc={len(acc.data.vertices)}'
)
bm = bmesh.new()
bm.from_mesh(fan.data)
loose = sum(1 for v in bm.verts if not v.link_faces)
non_contig = sum(1 for e in bm.edges if e.is_manifold and not e.is_contiguous)
bm.free()
assert loose == 0, f'expected 0 loose verts, got {loose}'
assert non_contig == 0, f'expected 0 non-contiguous edges, got {non_contig}'
"""
    res = _run_blender_expr(expr)
    assert res.returncode == 0, f"diamond_fan regression failed:\n{res.stdout}\n{res.stderr}"


def test_normalize_non_unit_armature_scale_socket_recovery(tmp_path: Path) -> None:
    """Regression: normalize_3d recovers true rotated bone-parented socket transform under non-unit Armature scale."""
    asset_dir = tmp_path / "scaled-hinge-prop"
    _write_asset_context(
        asset_dir,
        "scaled-hinge-prop",
        category="prop",
        pivot="center",
        rig_archetype="articulated_rigid",
        rest_pose="rest",
        sockets=["lid_mount"],
    )
    raw_glb = asset_dir / "02_generate" / "raw.glb"
    norm_glb = asset_dir / "03_normalize" / "normalized.glb"
    metrics_json = asset_dir / "04_eval" / "metrics.json"
    expected_json = tmp_path / "expected_socket.json"
    raw_glb.parent.mkdir(parents=True, exist_ok=True)
    norm_glb.parent.mkdir(parents=True, exist_ok=True)
    metrics_json.parent.mkdir(parents=True, exist_ok=True)

    build_expr = f"""
import json, sys
from pathlib import Path
sys.path.insert(0, '_tools/blender')
import bpy
from mathutils import Euler, Matrix, Vector
import kit, rig_templates, skin_helpers, socket_helpers

kit.clear_scene()
arm = rig_templates.build_hinged_prop_rig(size_m=1.0)
bpy.ops.mesh.primitive_cube_add(size=0.8, location=(0.0, 0.0, 0.4))
mesh_obj = bpy.context.active_object
mesh_obj.data.materials.append(kit.create_pbr_material('PropMat', base_color=(0.6, 0.5, 0.4, 1.0)))
kit.ensure_uv_box_project(mesh_obj)
skin_helpers.bind_rigid_part(mesh_obj, arm, 'lid')

sock = socket_helpers.add_socket(
    'lid_mount', socket_type='mount', parent_obj=arm, parent_bone='lid',
    world_pos_bl=(0.12, -0.18, 0.62),
    world_rot_bl=Euler((0.35, -0.45, 0.80), 'XYZ'),
)

# Apply non-unit Armature scale + translation + rotation
arm.location = (1.2, -0.8, 0.5)
arm.rotation_mode = 'XYZ'
arm.rotation_euler = (0.1, -0.2, 0.7)
arm.scale = (2.2, 2.2, 2.2)
bpy.context.view_layer.update()

# Compute true expected normalized Y-up position and orientation basis for --target-size 1.0,2.0,0.5 --pivot center
meshes = kit.get_mesh_objects()
_, _, sz_yup = kit.get_world_bounds_yup(meshes)
scale_f = 2.0 / max(sz_yup)
mn_bl, mx_bl, _ = kit.get_world_bounds_blender(meshes)
shift_bl = (mn_bl * scale_f + mx_bl * scale_f) * 0.5
norm_mat = Matrix.Translation(-shift_bl) @ Matrix.Scale(scale_f, 4)

raw_sock_mw = sock.matrix_world.copy()
exp_pos_yup = kit.blender_to_yup_pos(norm_mat @ raw_sock_mw.translation)
_, raw_q_bl, _ = raw_sock_mw.decompose()
raw_q_bl.normalize()
exp_q_yup = kit.blender_to_yup_quat(raw_q_bl)

Path('{expected_json.as_posix()}').write_text(json.dumps({{
    'pos_yup': [float(exp_pos_yup.x), float(exp_pos_yup.y), float(exp_pos_yup.z)],
    'quat_xyzw': [float(v) for v in exp_q_yup],
}}), encoding='utf-8')

kit.export_glb('{raw_glb.as_posix()}', [mesh_obj, arm, sock], rigged=True)
"""
    res_build = _run_blender_expr(build_expr)
    assert res_build.returncode == 0, f"Scaled prop build failed:\n{res_build.stdout}\n{res_build.stderr}"
    expected = json.loads(expected_json.read_text(encoding="utf-8"))

    res_norm = _run_blender_script(
        "normalize_3d.py",
        [
            "--input",
            str(raw_glb),
            "--output",
            str(norm_glb),
            "--asset-dir",
            str(asset_dir),
            "--target-size",
            "1.0,2.0,0.5",
            "--pivot",
            "center",
        ],
    )
    assert res_norm.returncode == 0, f"normalize_3d failed:\n{res_norm.stdout}\n{res_norm.stderr}"

    res_val = _run_blender_script(
        "validate_3d.py",
        [
            "--input",
            str(norm_glb),
            "--asset-dir",
            str(asset_dir),
            "--category",
            "prop",
            "--out",
            str(metrics_json),
        ],
    )
    assert res_val.returncode == 0, f"validate_3d failed:\n{res_val.stdout}\n{res_val.stderr}"
    metrics = json.loads(metrics_json.read_text(encoding="utf-8"))
    assert metrics["passed"] is True

    sock_meta = next(s for s in metrics["extensions_preview"]["sockets"] if s["name"] == "lid_mount")
    mb = sock_meta["model_bind"]
    pos_err = math.sqrt(sum((mb["position"][i] - expected["pos_yup"][i]) ** 2 for i in range(3)))
    assert pos_err < 1e-4, f"Socket position drifted under non-unit Armature scale: err={pos_err}, actual={mb['position']}, expected={expected['pos_yup']}"

    def _basis_from_quat(q: list[float]) -> list[tuple[float, float, float]]:
        x, y, z, w = q
        return [
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)),
            (2.0 * (x * y - w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + w * x)),
            (2.0 * (x * z + w * y), 2.0 * (y * z - w * x), 1.0 - 2.0 * (x * x + y * y)),
        ]

    b_act = _basis_from_quat(mb["rotation_quat"])
    b_exp = _basis_from_quat(expected["quat_xyzw"])
    for ax_i in range(3):
        dot_val = sum(b_act[ax_i][k] * b_exp[ax_i][k] for k in range(3))
        assert dot_val > 0.9999, f"Axis {ax_i} orientation dot {dot_val} <= 0.9999"


def test_foliage_mode_registry_and_new_asset_foliage_resolution(monkeypatch: Any) -> None:
    """Regression: FOLIAGE_MODE_REGISTRY exposes both modes and new_asset.py --rig foliage resolves from profile."""
    reg_res = _run_blender_expr("""
import sys
sys.path.insert(0, '_tools/blender')
import rig_templates
reg = rig_templates.FOLIAGE_MODE_REGISTRY
assert 'foliage_vertex_wind' in reg and 'foliage_bones' in reg, f'Unexpected registry keys: {list(reg)}'
assert reg['foliage_vertex_wind']['requires_bones'] is False
assert reg['foliage_bones']['requires_bones'] is True
""")
    assert reg_res.returncode == 0, f"FOLIAGE_MODE_REGISTRY check failed:\n{reg_res.stdout}\n{reg_res.stderr}"

    asset_id = "test-foliage-profile-res"
    asset_dir = ROOT / "assets" / asset_id
    shutil.rmtree(asset_dir, ignore_errors=True)
    try:
        # 1. Real CLI invocation resolves --rig foliage -> default-lowpoly's default_foliage_mode
        cli = subprocess.run(
            [
                sys.executable,
                "-I",
                "_tools/new_asset.py",
                asset_id,
                "--kind",
                "3d",
                "--category",
                "environment",
                "--profile",
                "default-lowpoly",
                "--rig",
                "foliage",
                "--force",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert cli.returncode == 0, f"new_asset.py CLI failed:\n{cli.stdout}\n{cli.stderr}"
        ctx_text = (asset_dir / "CONTEXT.md").read_text(encoding="utf-8")
        assert "rig_archetype: foliage_vertex_wind" in ctx_text

        # 2. Override profile default_foliage_mode -> foliage_bones and confirm new_asset.py respects profile
        orig_load = new_asset.load_profile

        def _bones_default_profile(root: Path, profile: str) -> dict[str, Any]:
            prof = copy.deepcopy(orig_load(root, profile))
            prof.setdefault("rigging_3d", {})["default_foliage_mode"] = "foliage_bones"
            return prof

        monkeypatch.setattr(new_asset, "load_profile", _bones_default_profile)
        rc = new_asset.main([
            asset_id,
            "--kind",
            "3d",
            "--category",
            "environment",
            "--profile",
            "default-lowpoly",
            "--rig",
            "foliage",
            "--force",
        ])
        assert rc == 0
        ctx_text2 = (asset_dir / "CONTEXT.md").read_text(encoding="utf-8")
        assert "rig_archetype: foliage_bones" in ctx_text2
    finally:
        shutil.rmtree(asset_dir, ignore_errors=True)
        subprocess.run([sys.executable, "-I", "_tools/index.py", "assets"], cwd=ROOT, check=True)
