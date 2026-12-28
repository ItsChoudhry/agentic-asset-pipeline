"""Pure-Python & Blender Pose-Mode verification of Raylib socket attachment and mating math (SPEC.md §2.2)."""
from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "_tools"
sys.path.insert(0, str(TOOLS_DIR))
import export_asset  # noqa: E402
import validate_gltf  # noqa: E402

Mat4 = list[list[float]]
Vec3 = tuple[float, float, float]


def _mat_identity() -> Mat4:
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _mat_mul(a: Mat4, b: Mat4) -> Mat4:
    return [
        [sum(a[r][k] * b[k][c] for k in range(4)) for c in range(4)]
        for r in range(4)
    ]


def _mat_translation(x: float, y: float, z: float) -> Mat4:
    return [
        [1.0, 0.0, 0.0, float(x)],
        [0.0, 1.0, 0.0, float(y)],
        [0.0, 0.0, 1.0, float(z)],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _mat_rot_y(rad: float) -> Mat4:
    c, s = math.cos(rad), math.sin(rad)
    return [
        [c, 0.0, s, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [-s, 0.0, c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _mat_rot_z(rad: float) -> Mat4:
    c, s = math.cos(rad), math.sin(rad)
    return [
        [c, -s, 0.0, 0.0],
        [s, c, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _mat_from_quat_xyzw(q: list[float] | tuple[float, float, float, float]) -> Mat4:
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n > 0.0:
        x, y, z, w = x / n, y / n, z / n, w / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return [
        [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy), 0.0],
        [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx), 0.0],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy), 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _quat_mul_xyzw(a: list[float], b: list[float]) -> list[float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]


def _mat_from_trs(
    t: list[float] | tuple[float, float, float],
    r_xyzw: list[float] | tuple[float, float, float, float],
    s: list[float] | tuple[float, float, float],
) -> Mat4:
    rot = _mat_from_quat_xyzw(r_xyzw)
    return [
        [rot[0][0] * s[0], rot[0][1] * s[1], rot[0][2] * s[2], float(t[0])],
        [rot[1][0] * s[0], rot[1][1] * s[1], rot[1][2] * s[2], float(t[1])],
        [rot[2][0] * s[0], rot[2][1] * s[1], rot[2][2] * s[2], float(t[2])],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _mat_from_socket_transform(st: dict[str, Any]) -> Mat4:
    return _mat_from_trs(st["position"], st["rotation_quat"], st["scale"])


def _mat_inv(m: Mat4) -> Mat4:
    aug = [list(m[r]) + [1.0 if r == c else 0.0 for c in range(4)] for r in range(4)]
    for col in range(4):
        piv = max(range(col, 4), key=lambda r: abs(aug[r][col]))
        assert abs(aug[piv][col]) > 1e-12, "Singular matrix"
        aug[col], aug[piv] = aug[piv], aug[col]
        div = aug[col][col]
        aug[col] = [v / div for v in aug[col]]
        for r in range(4):
            if r != col and aug[r][col] != 0.0:
                fac = aug[r][col]
                aug[r] = [aug[r][c] - fac * aug[col][c] for c in range(8)]
    return [row[4:] for row in aug]


def _transform_point(m: Mat4, p: Vec3) -> Vec3:
    return (
        m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
        m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
        m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
    )


def _basis_vectors(m: Mat4) -> tuple[Vec3, Vec3, Vec3]:
    return (
        (m[0][0], m[1][0], m[2][0]),
        (m[0][1], m[1][1], m[2][1]),
        (m[0][2], m[1][2], m[2][2]),
    )


def _dot(u: Vec3, v: Vec3) -> float:
    return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]


def _dist(a: Vec3, b: Vec3) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _mat_max_diff(a: Mat4, b: Mat4) -> float:
    return max(abs(a[r][c] - b[r][c]) for r in range(4) for c in range(4))


def _read_glb(glb_path: Path) -> tuple[dict[str, Any], bytes]:
    data = glb_path.read_bytes()
    c0_len, _ = struct.unpack("<II", data[12:20])
    gltf_json = json.loads(data[20 : 20 + c0_len].decode("utf-8"))
    bin_blob = b""
    off = 20 + c0_len
    if off + 8 <= len(data):
        c1_len, c1_type = struct.unpack("<II", data[off : off + 8])
        if c1_type == 0x004E4942:
            bin_blob = data[off + 8 : off + 8 + c1_len]
    return gltf_json, bin_blob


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


def _finalize_and_export(
    tmp_path: Path,
    asset_id: str,
    category: str,
    rig_archetype: str,
    sockets: list[str],
    raw_build_expr: str,
    out_root: Path,
) -> tuple[Path, dict[str, Any]]:
    asset_dir = tmp_path / asset_id
    raw_glb = asset_dir / "02_generate" / "raw.glb"
    norm_glb = asset_dir / "03_normalize" / "normalized.glb"
    eval_dir = asset_dir / "04_eval"
    raw_glb.parent.mkdir(parents=True, exist_ok=True)
    norm_glb.parent.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)
    (asset_dir / "05_export").mkdir(parents=True, exist_ok=True)

    (asset_dir / "CONTEXT.md").write_text(
        "\n".join([
            "---",
            f"id: {asset_id}",
            "kind: 3d",
            f"category: {category}",
            "profile: default-lowpoly",
            "status: eval",
            "pivot: bottom-center",
            f"rig_archetype: {rig_archetype}",
            "rest_pose: a_pose" if rig_archetype != "none" else "rest_pose: rest",
            "secondary_chains: []",
            f"sockets: [{', '.join(sockets)}]",
            "---",
            "",
        ]),
        encoding="utf-8",
    )

    res_b = _run_blender_expr(raw_build_expr.format(raw_glb=raw_glb.as_posix()))
    assert res_b.returncode == 0, f"{asset_id} build failed:\n{res_b.stdout}\n{res_b.stderr}"

    res_n = _run_blender_script(
        "normalize_3d.py",
        ["--input", str(raw_glb), "--output", str(norm_glb), "--asset-dir", str(asset_dir)],
    )
    assert res_n.returncode == 0, f"{asset_id} normalize failed:\n{res_n.stdout}\n{res_n.stderr}"

    res_v = _run_blender_script(
        "validate_3d.py",
        ["--input", str(norm_glb), "--asset-dir", str(asset_dir), "--category", category, "--out", str(eval_dir / "metrics.json")],
    )
    assert res_v.returncode == 0, f"{asset_id} validate failed:\n{res_v.stdout}\n{res_v.stderr}"

    Image.new("RGBA", (64, 64), (100, 100, 100, 255)).save(eval_dir / "preview.png", format="PNG")
    (eval_dir / "check.md").write_text("pass\n", encoding="utf-8")
    (asset_dir / "05_export" / "check.md").write_text("pass\n", encoding="utf-8")
    assert export_asset.main([str(asset_dir), "--out-root", str(out_root)]) == 0

    exp_dir = out_root / "default-lowpoly" / asset_id
    manifest = json.loads((exp_dir / "manifest.json").read_text(encoding="utf-8"))
    return exp_dir / f"{asset_id}.glb", manifest


def test_knight_hand_r_broadsword_grip_aligned_rest_and_posed(tmp_path: Path) -> None:
    """Verify aligned hand_r <-> grip_primary mating at rest and in an arbitrary posed arm frame vs Blender depsgraph."""
    out_root = tmp_path / "exports"

    knight_glb, knight_manifest = _finalize_and_export(
        tmp_path,
        "mate-knight",
        "character",
        "humanoid_core",
        ["hand_r"],
        """
import sys
sys.path.insert(0, '_tools/blender')
import bpy
from mathutils import Euler
import kit, rig_templates, topo_primitives, skin_helpers, socket_helpers

kit.clear_scene()
arm = rig_templates.build_humanoid_rig(1.8, rest_pose='a_pose', fingers='none')
arm_r = topo_primitives.build_jointed_limb('ArmR', (-0.18, 0.0, 1.41), (-0.39, 0.0, 1.24), (-0.64, 0.0, 1.02))
arm_r.data.materials.append(kit.create_pbr_material('ArmorMat'))
skin_helpers.bind_organic_analytic(arm_r, arm)
b = arm.data.bones['hand_r']
sock = socket_helpers.add_socket(
    'hand_r', socket_type='equip', parent_obj=arm, parent_bone='hand_r',
    world_pos_bl=(b.head_local + b.tail_local) * 0.5,
    world_rot_bl=Euler((0.25, -0.40, 0.55), 'XYZ'),
    handedness='right',
)
kit.export_glb('{raw_glb}', [arm_r, arm, sock], rigged=True)
""",
        out_root,
    )

    sword_glb, sword_manifest = _finalize_and_export(
        tmp_path,
        "mate-broadsword",
        "prop",
        "none",
        ["grip_primary"],
        """
import sys
sys.path.insert(0, '_tools/blender')
import bpy
from mathutils import Euler
import kit, socket_helpers

kit.clear_scene()
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.5))
blade = bpy.context.active_object
blade.scale = (0.06, 0.02, 1.0)
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
blade.data.materials.append(kit.create_pbr_material('SteelMat', metallic=0.8))
kit.ensure_uv_box_project(blade)
sock = socket_helpers.add_socket(
    'grip_primary', socket_type='grip',
    world_pos_bl=(0.0, 0.0, 0.18),
    world_rot_bl=Euler((-0.18, 0.30, -0.42), 'XYZ'),
)
kit.export_glb('{raw_glb}', [blade, sock], rigged=False)
""",
        out_root,
    )
    assert sword_glb.is_file()

    hand_r_sock = next(s for s in knight_manifest["extensions"]["sockets"] if s["name"] == "hand_r")
    grip_sock = next(s for s in sword_manifest["extensions"]["sockets"] if s["name"] == "grip_primary")
    assert hand_r_sock["mate_mode"] == "aligned"
    assert grip_sock["mate_mode"] == "aligned"

    m_hand_r_bind = _mat_from_socket_transform(hand_r_sock["model_bind"])
    m_grip_bind = _mat_from_socket_transform(grip_sock["model_bind"])
    m_grip_bind_inv = _mat_inv(m_grip_bind)

    # 1. Rest pose (M_skin = I) with arbitrary knight world placement
    m_knight_world = _mat_mul(_mat_translation(2.5, 0.3, -1.7), _mat_rot_y(0.85))
    m_hand_r_world_rest = _mat_mul(m_knight_world, m_hand_r_bind)
    m_sword_world_rest = _mat_mul(m_hand_r_world_rest, m_grip_bind_inv)
    m_sword_grip_world_rest = _mat_mul(m_sword_world_rest, m_grip_bind)

    assert _dist(_transform_point(m_sword_grip_world_rest, (0.0, 0.0, 0.0)), _transform_point(m_hand_r_world_rest, (0.0, 0.0, 0.0))) < 1e-5
    _, y_hand_rest, z_hand_rest = _basis_vectors(m_hand_r_world_rest)
    _, y_sword_rest, z_sword_rest = _basis_vectors(m_sword_grip_world_rest)
    assert abs(_dot(y_hand_rest, y_sword_rest) - 1.0) < 1e-5
    assert abs(_dot(z_hand_rest, z_sword_rest) - 1.0) < 1e-5
    assert _mat_max_diff(m_sword_grip_world_rest, m_hand_r_world_rest) < 1e-5

    # 2. Posed frame: rotate upper_arm_r, lower_arm_r, hand_r in Blender Pose Mode AND in pure-Python glTF hierarchy
    # Use glTF joint local quaternion deltas [x, y, z, w]
    def _euler_to_quat_xyzw(rx: float, ry: float, rz: float) -> list[float]:
        cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
        cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
        cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)
        return [
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
            cx * cy * cz + sx * sy * sz,
        ]

    pose_deltas_xyzw: dict[str, list[float]] = {
        "upper_arm_r": _euler_to_quat_xyzw(0.45, -0.35, 0.50),
        "lower_arm_r": _euler_to_quat_xyzw(0.85, 0.15, -0.20),
        "hand_r": _euler_to_quat_xyzw(-0.25, 0.55, 0.30),
    }

    blender_eval_json = tmp_path / "blender_pose_eval.json"
    pose_args = json.dumps(pose_deltas_xyzw)
    pose_expr = f"""
import json, sys
from pathlib import Path
sys.path.insert(0, '_tools/blender')
import bpy
from mathutils import Quaternion
import kit

kit.clear_scene()
kit.import_glb('{knight_glb.as_posix()}')
arm = kit.get_armature_objects()[0]
arm.data.pose_position = 'POSE'
deltas = json.loads({pose_args!r})
for bname, qxyzw in deltas.items():
    pb = arm.pose.bones[bname]
    pb.rotation_mode = 'QUATERNION'
    # Convert [x,y,z,w] to Blender Quaternion((w,x,y,z))
    pb.rotation_quaternion = Quaternion((qxyzw[3], qxyzw[0], qxyzw[1], qxyzw[2]))

bpy.context.view_layer.update()
deps = bpy.context.evaluated_depsgraph_get()
sock_eval = bpy.data.objects['socket_hand_r'].evaluated_get(deps)
m_sock_yup = kit.blender_to_yup_mat(sock_eval.matrix_world)
mat_rows = [[float(m_sock_yup[r][c]) for c in range(4)] for r in range(4)]
Path('{blender_eval_json.as_posix()}').write_text(json.dumps({{'sock_eval_yup': mat_rows}}), encoding='utf-8')
"""
    res_pose = _run_blender_expr(pose_expr)
    assert res_pose.returncode == 0, f"Pose eval failed:\n{res_pose.stdout}\n{res_pose.stderr}"
    m_blender_sock_eval: Mat4 = json.loads(blender_eval_json.read_text(encoding="utf-8"))["sock_eval_yup"]

    # Pure-Python forward kinematics on the Knight glTF JSON + inverseBindMatrices from CHUNK_BIN
    knight_gltf, knight_bin = _read_glb(knight_glb)
    skin0 = knight_gltf["skins"][0]
    nodes = knight_gltf["nodes"]
    joints = [int(j) for j in skin0["joints"]]
    ibm_rows = validate_gltf._decode_accessor(knight_gltf, knight_bin, skin0["inverseBindMatrices"])

    # Build parent map & world transforms of glTF nodes with pose_deltas applied
    parent_of: dict[int, int] = {}
    for pi, n in enumerate(nodes):
        for ci in n.get("children") or []:
            parent_of[int(ci)] = pi

    def _node_local_mat(ni: int, posed: bool) -> Mat4:
        node = nodes[ni]
        if "matrix" in node:
            m = node["matrix"]
            return [[float(m[c * 4 + r]) for c in range(4)] for r in range(4)]
        t = node.get("translation", [0.0, 0.0, 0.0])
        r = list(node.get("rotation", [0.0, 0.0, 0.0, 1.0]))
        s = node.get("scale", [1.0, 1.0, 1.0])
        nname = node.get("name", "")
        if posed and nname in pose_deltas_xyzw:
            r = _quat_mul_xyzw(r, pose_deltas_xyzw[nname])
        return _mat_from_trs(t, r, s)

    def _node_world_mat(ni: int, posed: bool) -> Mat4:
        chain: list[int] = []
        cur: int | None = ni
        while cur is not None:
            chain.append(cur)
            cur = parent_of.get(cur)
        m = _mat_identity()
        for idx in reversed(chain):
            m = _mat_mul(m, _node_local_mat(idx, posed=posed))
        return m

    hand_r_joint_pos = next(i for i, j in enumerate(joints) if nodes[j]["name"] == "hand_r")
    hand_r_node_idx = joints[hand_r_joint_pos]
    raw_ibm = ibm_rows[hand_r_joint_pos]
    m_ibm: Mat4 = [[float(raw_ibm[c * 4 + r]) for c in range(4)] for r in range(4)]

    # Verify GLB inverseBindMatrices == inv(M_bindPose)
    m_bind_pose = _node_world_mat(hand_r_node_idx, posed=False)
    assert _mat_max_diff(_mat_mul(m_bind_pose, m_ibm), _mat_identity()) < 1e-5

    # M_skin = M_framePose[hand_r] * inv(M_bindPose[hand_r]) = M_framePose[hand_r] * IBM[hand_r]
    m_frame_pose = _node_world_mat(hand_r_node_idx, posed=True)
    m_skin = _mat_mul(m_frame_pose, m_ibm)

    # First verify pure-Python M_skin * M_hand_r_bind matches Blender's evaluated_depsgraph socket_hand_r (< 1e-4)
    m_hand_r_model_posed = _mat_mul(m_skin, m_hand_r_bind)
    assert _mat_max_diff(m_hand_r_model_posed, m_blender_sock_eval) < 1e-4

    # Now verify full world-space mating formula with arbitrary M_knight_world:
    # M_sword_world = M_parent_world * M_skin * M_hand_r_bind * inv(M_sword_grip_bind)
    m_hand_r_world_posed = _mat_mul(m_knight_world, m_hand_r_model_posed)
    m_sword_world_posed = _mat_mul(m_hand_r_world_posed, m_grip_bind_inv)
    m_sword_grip_world_posed = _mat_mul(m_sword_world_posed, m_grip_bind)
    m_expected_world = _mat_mul(m_knight_world, m_blender_sock_eval)

    assert _dist(_transform_point(m_sword_grip_world_posed, (0.0, 0.0, 0.0)), _transform_point(m_expected_world, (0.0, 0.0, 0.0))) < 1e-4
    x_sw, y_sw, z_sw = _basis_vectors(m_sword_grip_world_posed)
    x_ex, y_ex, z_ex = _basis_vectors(m_expected_world)
    assert abs(_dot(x_sw, x_ex) - 1.0) < 1e-4
    assert abs(_dot(y_sw, y_ex) - 1.0) < 1e-4
    assert abs(_dot(z_sw, z_ex) - 1.0) < 1e-4


def test_modular_snap_east_west_opposing_mating(tmp_path: Path) -> None:
    """Verify opposing snap_east <-> snap_west mating with R_Y(pi) * R_Z(theta) yields opposite +Z, shared +Y, zero gap."""
    out_root = tmp_path / "exports"

    _, wall_a_manifest = _finalize_and_export(
        tmp_path,
        "wall-a",
        "environment",
        "none",
        ["snap_east"],
        """
import math, sys
sys.path.insert(0, '_tools/blender')
import bpy
from mathutils import Euler
import kit, socket_helpers

kit.clear_scene()
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.5))
wall = bpy.context.active_object
wall.scale = (2.0, 0.4, 1.0)
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
wall.data.materials.append(kit.create_pbr_material('StoneMat'))
kit.ensure_uv_box_project(wall)

# snap_east at +X edge (+1.0, 0.5, 0.0 in Y-up), outward +Z pointing along +X_yup:
# In Y-up, R_Y(+pi/2) maps +Z -> +X and keeps +Y unchanged.
q_yup = (0.0, math.sin(math.pi / 4.0), 0.0, math.cos(math.pi / 4.0))
sock = socket_helpers.add_socket(
    'snap_east', socket_type='snap',
    world_pos_bl=kit.yup_to_blender_pos((1.0, 0.5, 0.0)),
    world_rot_bl=kit.yup_to_blender_quat(q_yup),
    snap_group='wall_2m', snap_roll_step_deg=180.0,
)
kit.export_glb('{raw_glb}', [wall, sock], rigged=False)
""",
        out_root,
    )

    _, wall_b_manifest = _finalize_and_export(
        tmp_path,
        "wall-b",
        "environment",
        "none",
        ["snap_west"],
        """
import math, sys
sys.path.insert(0, '_tools/blender')
import bpy
import kit, socket_helpers

kit.clear_scene()
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.5))
wall = bpy.context.active_object
wall.scale = (2.0, 0.4, 1.0)
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
wall.data.materials.append(kit.create_pbr_material('StoneMat'))
kit.ensure_uv_box_project(wall)

# snap_west at -X edge (-1.0, 0.5, 0.0 in Y-up), outward +Z pointing along -X_yup:
# In Y-up, R_Y(-pi/2) maps +Z -> -X and keeps +Y unchanged.
q_yup = (0.0, -math.sin(math.pi / 4.0), 0.0, math.cos(math.pi / 4.0))
sock = socket_helpers.add_socket(
    'snap_west', socket_type='snap',
    world_pos_bl=kit.yup_to_blender_pos((-1.0, 0.5, 0.0)),
    world_rot_bl=kit.yup_to_blender_quat(q_yup),
    snap_group='wall_2m', snap_roll_step_deg=180.0,
)
kit.export_glb('{raw_glb}', [wall, sock], rigged=False)
""",
        out_root,
    )

    s_east = next(s for s in wall_a_manifest["extensions"]["sockets"] if s["name"] == "snap_east")
    s_west = next(s for s in wall_b_manifest["extensions"]["sockets"] if s["name"] == "snap_west")
    assert s_east["mate_mode"] == "opposing"
    assert s_west["mate_mode"] == "opposing"

    m_east_bind = _mat_from_socket_transform(s_east["model_bind"])
    m_west_bind = _mat_from_socket_transform(s_west["model_bind"])
    m_west_bind_inv = _mat_inv(m_west_bind)

    a_max_x = wall_a_manifest["bounds"]["max"][0]
    b_min_x = wall_b_manifest["bounds"]["min"][0]

    for m_a_world in (_mat_identity(), _mat_mul(_mat_translation(3.2, 0.0, -1.5), _mat_rot_y(0.7))):
        for theta in (0.0, math.pi):
            m_a_sock_world = _mat_mul(m_a_world, m_east_bind)
            # M_B_world = M_A_socket_world * R_Y(pi) * R_Z(theta) * inv(M_B_socket_bind)
            m_b_world = _mat_mul(
                _mat_mul(_mat_mul(m_a_sock_world, _mat_rot_y(math.pi)), _mat_rot_z(theta)),
                m_west_bind_inv,
            )
            m_b_sock_world = _mat_mul(m_b_world, m_west_bind)

            pos_a = _transform_point(m_a_sock_world, (0.0, 0.0, 0.0))
            pos_b = _transform_point(m_b_sock_world, (0.0, 0.0, 0.0))
            assert _dist(pos_a, pos_b) < 1e-5

            _, y_a, z_a = _basis_vectors(m_a_sock_world)
            _, y_b, z_b = _basis_vectors(m_b_sock_world)
            # Opposing +Z outward normals
            assert abs(_dot(z_a, z_b) + 1.0) < 1e-5
            # Shared +Y up when theta == 0 (and inverted when theta == pi)
            assert abs(_dot(y_a, y_b) - math.cos(theta)) < 1e-5

            # Adjacent wall edges meet flush with zero gap
            edge_a_world = _transform_point(m_a_world, (a_max_x, 0.5, 0.0))
            edge_b_world = _transform_point(m_b_world, (b_min_x, 0.5, 0.0))
            assert _dist(edge_a_world, edge_b_world) < 1e-5
