"""Comprehensive tests for RIG_* / SOCKET_* validators, MESH_TRANSFORMS_APPLIED, metrics schema, and eval_gate routing."""
from __future__ import annotations

import copy
import json
import math
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import jsonschema
import pytest

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "_tools"
FIXTURES_DIR = ROOT / "evals" / "fixtures" / "generated"
METRICS_SCHEMA = json.loads((ROOT / "_shared" / "schemas" / "eval-metrics.schema.json").read_text(encoding="utf-8"))
MANIFEST_SCHEMA = json.loads((ROOT / "_shared" / "schemas" / "asset-manifest.schema.json").read_text(encoding="utf-8"))

sys.path.insert(0, str(TOOLS_DIR))
sys.path.insert(0, str(ROOT / "evals" / "fixtures"))

import build_fixtures  # noqa: E402
import validate_gltf  # noqa: E402


def _make_rigged_glb_bytes(
    *,
    bones: list[tuple[str, int | None, tuple[float, float, float]]] | None = None,
    joint_scales: dict[int, tuple[float, float, float]] | None = None,
    weights: list[tuple[float, float, float, float]] | None = None,
    joints: list[tuple[int, int, int, int]] | None = None,
    joints_u16: bool = False,
    weights_u8_norm: bool = False,
    use_stride_offset: bool = False,
    extra_attr_name: str | None = None,
    omit_skin_on_node: bool = False,
    omit_normal: bool = False,
    singular_ibm: bool = False,
    nan_ibm: bool = False,
    bad_ibm_count: bool = False,
    mesh_translation: tuple[float, float, float] | None = None,
    armature_root_translation: tuple[float, float, float] | None = None,
    sockets: list[dict[str, Any]] | None = None,
    color_0: bool = False,
) -> bytes:
    """Build custom GLB bytes for edge-case unit tests (pure Python)."""
    pos, norm, uv, idx = build_fixtures.box_geometry(0.5, 0.0, 1.0, 0.5)
    if bones is None:
        bones = [("root", None, (0.0, 0.0, 0.0)), ("body", 0, (0.0, 0.5, 0.0))]
    if joints is None:
        joints = [(1, 0, 0, 0) for _ in pos]
    if weights is None:
        weights = [(1.0, 0.0, 0.0, 0.0) for _ in pos]

    buf = bytearray()
    bvs: list[dict[str, Any]] = []
    accs: list[dict[str, Any]] = []

    def add_bv(raw: bytes, target: int | None = None, stride: int | None = None) -> int:
        while len(buf) % 4 != 0:
            buf.append(0)
        off = len(buf)
        buf.extend(raw)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        if stride is not None:
            bv["byteStride"] = stride
        bvs.append(bv)
        return len(bvs) - 1

    def add_vec3(rows: list[tuple[float, float, float]], with_minmax: bool = False) -> int:
        bv = add_bv(b"".join(struct.pack("<3f", *r) for r in rows), 34962)
        a: dict[str, Any] = {"bufferView": bv, "componentType": 5126, "count": len(rows), "type": "VEC3"}
        if with_minmax:
            a["min"] = [min(r[i] for r in rows) for i in range(3)]
            a["max"] = [max(r[i] for r in rows) for i in range(3)]
        accs.append(a)
        return len(accs) - 1

    pos_acc = add_vec3(pos, with_minmax=True)
    attrs: dict[str, int] = {"POSITION": pos_acc}
    if not omit_normal:
        attrs["NORMAL"] = add_vec3(norm)

    uv_bv = add_bv(b"".join(struct.pack("<2f", *u) for u in uv), 34962)
    accs.append({"bufferView": uv_bv, "componentType": 5126, "count": len(uv), "type": "VEC2"})
    attrs["TEXCOORD_0"] = len(accs) - 1

    if color_0:
        cols = [(0.1, 0.2, y, y) for (_, y, _) in pos]
        c_bv = add_bv(b"".join(struct.pack("<4f", *c) for c in cols), 34962)
        accs.append({"bufferView": c_bv, "componentType": 5126, "count": len(cols), "type": "VEC4"})
        attrs["COLOR_0"] = len(accs) - 1

    if bones:
        if use_stride_offset:
            # Interleaved stride=16 with accessor.byteOffset=4 (padding[4] + JOINTS_0[4B] + WEIGHTS_0[4B] + pad[4])
            stride = 16
            raw_inter = bytearray()
            for j, w in zip(joints, weights):
                raw_inter.extend(b"\xAA\xAA\xAA\xAA")
                raw_inter.extend(struct.pack("<4B", *j))
                wb = tuple(max(0, min(255, round(float(v) * 255.0))) for v in w)
                raw_inter.extend(struct.pack("<4B", *wb))
                raw_inter.extend(b"\xBB\xBB\xBB\xBB")
            inter_bv = add_bv(bytes(raw_inter), 34962, stride=stride)
            accs.append({
                "bufferView": inter_bv,
                "byteOffset": 4,
                "componentType": 5121,
                "count": len(joints),
                "type": "VEC4",
            })
            attrs["JOINTS_0"] = len(accs) - 1
            accs.append({
                "bufferView": inter_bv,
                "byteOffset": 8,
                "componentType": 5121,
                "normalized": True,
                "count": len(weights),
                "type": "VEC4",
            })
            attrs["WEIGHTS_0"] = len(accs) - 1
        else:
            if joints_u16:
                j_bv = add_bv(b"".join(struct.pack("<4H", *j) for j in joints), 34962)
                j_ct = 5123
            else:
                j_bv = add_bv(b"".join(struct.pack("<4B", *j) for j in joints), 34962)
                j_ct = 5121
            accs.append({"bufferView": j_bv, "componentType": j_ct, "count": len(joints), "type": "VEC4"})
            attrs["JOINTS_0"] = len(accs) - 1

            if weights_u8_norm:
                w_bv = add_bv(
                    b"".join(struct.pack("<4B", *(max(0, min(255, round(v * 255))) for v in w)) for w in weights),
                    34962,
                )
                accs.append({
                    "bufferView": w_bv,
                    "componentType": 5121,
                    "normalized": True,
                    "count": len(weights),
                    "type": "VEC4",
                })
            else:
                w_bv = add_bv(b"".join(struct.pack("<4f", *w) for w in weights), 34962)
                accs.append({"bufferView": w_bv, "componentType": 5126, "count": len(weights), "type": "VEC4"})
            attrs["WEIGHTS_0"] = len(accs) - 1

        if extra_attr_name:
            attrs[extra_attr_name] = attrs["JOINTS_0"]

    idx_bv = add_bv(b"".join(struct.pack("<H", i) for i in idx), 34963)
    accs.append({"bufferView": idx_bv, "componentType": 5123, "count": len(idx), "type": "SCALAR"})
    idx_acc = len(accs) - 1

    png_bytes = build_fixtures.make_png_bytes(64, 64, seed=303)
    img_bv = add_bv(png_bytes)

    nodes: list[dict[str, Any]] = []
    scene_nodes: list[int] = [0]
    mesh_node: dict[str, Any] = {"name": "Mesh", "mesh": 0}
    if bones and not omit_skin_on_node:
        mesh_node["skin"] = 0
    if mesh_translation is not None:
        mesh_node["translation"] = list(mesh_translation)
    nodes.append(mesh_node)

    skins: list[dict[str, Any]] = []
    joint_indices: list[int] = []
    if bones:
        arm_container_idx: int | None = None
        if armature_root_translation is not None:
            arm_container_idx = len(nodes)
            nodes.append({
                "name": "Armature",
                "translation": list(armature_root_translation),
                "children": [],
            })
            scene_nodes.append(arm_container_idx)

        base = len(nodes)
        children_map: dict[int, list[int]] = {i: [] for i in range(len(bones))}
        roots: list[int] = []
        for i, (_, p_i, _) in enumerate(bones):
            if p_i is not None:
                children_map[p_i].append(base + i)
            else:
                roots.append(i)

        ibm_raw = bytearray()
        for i, (bname, p_i, wpos) in enumerate(bones):
            pw = bones[p_i][2] if p_i is not None else (0.0, 0.0, 0.0)
            lt = [wpos[0] - pw[0], wpos[1] - pw[1], wpos[2] - pw[2]]
            bnode: dict[str, Any] = {"name": bname}
            if any(abs(v) > 1e-7 for v in lt):
                bnode["translation"] = lt
            if joint_scales and i in joint_scales:
                bnode["scale"] = list(joint_scales[i])
            if children_map[i]:
                bnode["children"] = children_map[i]
            nodes.append(bnode)
            joint_indices.append(base + i)

            if singular_ibm and i == 0:
                ibm_raw.extend(struct.pack("<16f", *([0.0] * 16)))
            elif nan_ibm and i == 0:
                ibm_raw.extend(struct.pack("<16f", float("nan"), *([0.0] * 15)))
            else:
                ibm_raw.extend(
                    struct.pack(
                        "<16f",
                        1.0, 0.0, 0.0, 0.0,
                        0.0, 1.0, 0.0, 0.0,
                        0.0, 0.0, 1.0, 0.0,
                        -float(wpos[0]), -float(wpos[1]), -float(wpos[2]), 1.0,
                    )
                )

        if bad_ibm_count:
            ibm_count = max(1, len(bones) - 1)
            ibm_raw = ibm_raw[: ibm_count * 64]
        else:
            ibm_count = len(bones)

        ibm_bv = add_bv(bytes(ibm_raw))
        accs.append({"bufferView": ibm_bv, "componentType": 5126, "count": ibm_count, "type": "MAT4"})
        ibm_acc = len(accs) - 1
        skins.append({"name": "Armature", "joints": joint_indices, "inverseBindMatrices": ibm_acc})

        for r in roots:
            if arm_container_idx is not None:
                nodes[arm_container_idx]["children"].append(base + r)
            else:
                scene_nodes.append(base + r)

    for sock in sockets or []:
        snode: dict[str, Any] = {
            "name": f"socket_{sock['name']}",
            "translation": list(sock.get("pos", (0.0, 0.5, 0.0))),
        }
        if sock.get("rot") is not None:
            snode["rotation"] = list(sock["rot"])
        if sock.get("scale") is not None:
            snode["scale"] = list(sock["scale"])
        if sock.get("extras") is not None:
            snode["extras"] = sock["extras"]
        s_idx = len(nodes)
        nodes.append(snode)
        scene_nodes.append(s_idx)

    while len(buf) % 4 != 0:
        buf.append(0)

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "test_rig_socket_validators"},
        "scene": 0,
        "scenes": [{"nodes": scene_nodes}],
        "nodes": nodes,
        "meshes": [{"primitives": [{"attributes": attrs, "indices": idx_acc, "material": 0}]}],
        "materials": [{"name": "Mat_0", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "images": [{"bufferView": img_bv, "mimeType": "image/png"}],
        "textures": [{"sampler": 0, "source": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
        "accessors": accs,
        "bufferViews": bvs,
        "buffers": [{"byteLength": len(buf)}],
    }
    if skins:
        gltf["skins"] = skins
    return build_fixtures.pack_glb(gltf, bytes(buf))


def _failed_rules(checks: list[dict[str, Any]]) -> set[str]:
    return {c["rule_id"] for c in checks if not c["passed"]}


def test_static_and_foliage_vertex_wind_omit_rig_checks(tmp_path: Path) -> None:
    profile = validate_gltf.load_profile("default-lowpoly", repo_root=ROOT)
    crate_checks, _, _ = validate_gltf.run_gltf_checks(FIXTURES_DIR / "good_crate.glb", profile, category="prop")
    assert [c["rule_id"] for c in crate_checks] == [
        "GLTF_VALID_BINARY",
        "GLTF_RAYLIB_EXTENSIONS",
        "GLTF_U16_VERTEX_LIMIT",
        "GLTF_NO_MORPH_TARGETS",
        "GLTF_EMBEDDED_RESOURCES",
    ]

    wind_glb = tmp_path / "wind.glb"
    wind_glb.write_bytes(_make_rigged_glb_bytes(bones=[], color_0=True))
    wind_checks, _, _ = validate_gltf.run_gltf_checks(
        wind_glb, profile, category="environment", rig_archetype="foliage_vertex_wind"
    )
    assert all(c["passed"] for c in wind_checks)
    assert not any(c["rule_id"].startswith("RIG_") for c in wind_checks)


def test_bone_bearing_archetype_missing_skin_fails_all_rig_rules(tmp_path: Path) -> None:
    profile = validate_gltf.load_profile("default-lowpoly", repo_root=ROOT)
    static_glb = tmp_path / "no_skin.glb"
    static_glb.write_bytes(_make_rigged_glb_bytes(bones=[]))
    checks, _, _ = validate_gltf.run_gltf_checks(
        static_glb, profile, category="character", rig_archetype="humanoid_core"
    )
    rig_checks = [c for c in checks if c["rule_id"].startswith("RIG_")]
    assert len(rig_checks) == 9
    assert all(not c["passed"] for c in rig_checks)
    assert rig_checks[0]["rule_id"] == "RIG_SINGLE_SKIN"


def test_profile_driven_bone_budget_overrides(tmp_path: Path) -> None:
    # 22-bone humanoid passes both default-lowpoly (64) and raylib-retro (32),
    # and fails if custom profile lowers max_bones to 16.
    char_glb = FIXTURES_DIR / "good_rigged_char.glb"
    prof_default = validate_gltf.load_profile("default-lowpoly", repo_root=ROOT)
    prof_retro = validate_gltf.load_profile("raylib-retro", repo_root=ROOT)

    c_def, _, _ = validate_gltf.run_gltf_checks(char_glb, prof_default, category="character")
    assert not _failed_rules(c_def)

    c_ret, _, _ = validate_gltf.run_gltf_checks(char_glb, prof_retro, category="character")
    assert not _failed_rules(c_ret)

    prof_custom = copy.deepcopy(prof_retro)
    prof_custom["budgets_3d"]["character"]["max_bones"] = 16
    c_cust, _, _ = validate_gltf.run_gltf_checks(char_glb, prof_custom, category="character")
    assert "RIG_BONE_BUDGET" in _failed_rules(c_cust)

    # Also test prop budget: 22 bones passes default-lowpoly prop (32) but fails raylib-retro prop (16)
    c_prop_retro, _, _ = validate_gltf.run_gltf_checks(char_glb, prof_retro, category="prop")
    assert "RIG_BONE_BUDGET" in _failed_rules(c_prop_retro)


def test_gltf_rig_rules_binary_edge_cases(tmp_path: Path) -> None:
    profile = validate_gltf.load_profile("default-lowpoly", repo_root=ROOT)

    # 1. byteStride + accessor.byteOffset + UNSIGNED_BYTE normalized weights
    inter_glb = tmp_path / "interleaved.glb"
    inter_glb.write_bytes(_make_rigged_glb_bytes(use_stride_offset=True))
    checks, _, _ = validate_gltf.run_gltf_checks(inter_glb, profile, category="prop")
    assert not _failed_rules(checks), f"Unexpected failures on interleaved GLB: {checks}"

    # 2. UNSIGNED_SHORT JOINTS_0 + out-of-range joint index (>= len(joints)) -> RIG_WEIGHT_LIMIT_4
    bad_j_glb = tmp_path / "bad_joint_idx.glb"
    bad_j_glb.write_bytes(
        _make_rigged_glb_bytes(
            joints=[(5, 0, 0, 0)] * 8,
            weights=[(1.0, 0.0, 0.0, 0.0)] * 8,
            joints_u16=True,
        )
    )
    checks, _, _ = validate_gltf.run_gltf_checks(bad_j_glb, profile)
    assert "RIG_WEIGHT_LIMIT_4" in _failed_rules(checks)

    # 3. Extra JOINTS_1 attribute -> RIG_WEIGHT_LIMIT_4
    extra_j_glb = tmp_path / "extra_joints1.glb"
    extra_j_glb.write_bytes(_make_rigged_glb_bytes(extra_attr_name="JOINTS_1"))
    checks, _, _ = validate_gltf.run_gltf_checks(extra_j_glb, profile)
    assert "RIG_WEIGHT_LIMIT_4" in _failed_rules(checks)

    # 4. Forbidden bone prefixes (mch_, org_, ctrl_) -> RIG_BONE_NAMES_RAYLIB
    prefix_glb = tmp_path / "bad_prefix.glb"
    prefix_glb.write_bytes(
        _make_rigged_glb_bytes(bones=[("root", None, (0.0, 0.0, 0.0)), ("mch_helper", 0, (0.0, 0.5, 0.0))])
    )
    checks, _, _ = validate_gltf.run_gltf_checks(prefix_glb, profile)
    assert "RIG_BONE_NAMES_RAYLIB" in _failed_rules(checks)

    # 5. Missing skin: 0 on mesh node -> RIG_ALL_PRIMITIVES_SKINNED
    noskin_node_glb = tmp_path / "no_skin_node.glb"
    noskin_node_glb.write_bytes(_make_rigged_glb_bytes(omit_skin_on_node=True))
    checks, _, _ = validate_gltf.run_gltf_checks(noskin_node_glb, profile)
    assert "RIG_ALL_PRIMITIVES_SKINNED" in _failed_rules(checks)

    # 6. Missing NORMAL -> RIG_ALL_PRIMITIVES_SKINNED
    nonorm_glb = tmp_path / "no_normal.glb"
    nonorm_glb.write_bytes(_make_rigged_glb_bytes(omit_normal=True))
    checks, _, _ = validate_gltf.run_gltf_checks(nonorm_glb, profile)
    assert "RIG_ALL_PRIMITIVES_SKINNED" in _failed_rules(checks)

    # 7. IBM singular / NaN / count mismatch -> RIG_IBM_FINITE_AND_MATCH
    for flag_kwargs in ({"singular_ibm": True}, {"nan_ibm": True}, {"bad_ibm_count": True}):
        p = tmp_path / f"bad_ibm_{next(iter(flag_kwargs))}.glb"
        p.write_bytes(_make_rigged_glb_bytes(**flag_kwargs))
        checks, _, _ = validate_gltf.run_gltf_checks(p, profile)
        assert "RIG_IBM_FINITE_AND_MATCH" in _failed_rules(checks)

    # 8. Multi-root joint hierarchy -> RIG_HIERARCHY_VALID
    multi_root_glb = tmp_path / "multi_root.glb"
    multi_root_glb.write_bytes(
        _make_rigged_glb_bytes(bones=[("root_a", None, (0.0, 0.0, 0.0)), ("root_b", None, (0.0, 0.5, 0.0))])
    )
    checks, _, _ = validate_gltf.run_gltf_checks(multi_root_glb, profile)
    assert "RIG_HIERARCHY_VALID" in _failed_rules(checks)

    # 9. Non-unit / negative bone scale -> RIG_BONE_SCALE_CLEAN
    for bad_scl in ((1.2, 1.0, 1.0), (-1.0, 1.0, 1.0)):
        p = tmp_path / f"bad_bscale_{bad_scl[0]}.glb"
        p.write_bytes(_make_rigged_glb_bytes(joint_scales={1: bad_scl}))
        checks, _, _ = validate_gltf.run_gltf_checks(p, profile)
        assert "RIG_BONE_SCALE_CLEAN" in _failed_rules(checks)


def _run_validate_3d(
    glb_path: Path,
    asset_dir: Path,
    out_json: Path,
    *,
    profile: str = "default-lowpoly",
    category: str = "prop",
    rig_archetype: str | None = None,
) -> tuple[int, dict[str, Any]]:
    cmd = [
        str(ROOT / "_tools" / "run_blender.sh"),
        "--python",
        str(ROOT / "_tools" / "blender" / "validate_3d.py"),
        "--",
        "--input",
        str(glb_path),
        "--asset-dir",
        str(asset_dir),
        "--profile",
        profile,
        "--category",
        category,
        "--out",
        str(out_json),
    ]
    if rig_archetype:
        cmd.extend(["--rig-archetype", rig_archetype])
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    assert out_json.is_file(), f"validate_3d.py failed without output:\n{res.stdout}\n{res.stderr}"
    metrics = json.loads(out_json.read_text(encoding="utf-8"))
    jsonschema.validate(instance=metrics, schema=METRICS_SCHEMA)
    return res.returncode, metrics


def test_validate_3d_extensions_preview_and_vertex_color(tmp_path: Path) -> None:
    # 1. Good rigged character -> extensions_preview.rig + sockets validate against schemas
    char_dir = tmp_path / "knight"
    char_dir.mkdir()
    (char_dir / "CONTEXT.md").write_text(
        "---\nid: knight\nkind: 3d\ncategory: character\nprofile: default-lowpoly\n"
        "rig_archetype: humanoid_core\nrest_pose: a_pose\nsecondary_chains: []\n"
        "sockets: [hand_r, head_top]\n---\n",
        encoding="utf-8",
    )
    rc, metrics = _run_validate_3d(
        FIXTURES_DIR / "good_rigged_char.glb",
        char_dir,
        tmp_path / "knight_metrics.json",
        category="character",
    )
    assert rc == 0, f"Knight validation failed: {metrics['checks']}"
    assert metrics["stats"]["bone_count"] == 22
    assert metrics["stats"]["socket_count"] == 2
    assert metrics["stats"]["has_vertex_color"] is False

    ext = metrics["extensions_preview"]
    assert ext["rig"]["archetype"] == "humanoid_core"
    assert ext["rig"]["bone_count"] == 22
    assert len(ext["rig"]["bones"]) == 22
    assert [b["index"] for b in ext["rig"]["bones"]] == list(range(22))
    assert {s["name"] for s in ext["sockets"]} == {"hand_r", "head_top"}
    manifest_stub = {
        "schema_version": "1.0.0",
        "id": "knight",
        "kind": "3d",
        "category": "character",
        "profile": "default-lowpoly",
        "version": "0.1.0",
        "file": "knight.glb",
        "sha256": "0" * 64,
        "preview": "preview.png",
        "coordinate_system": {"up": "+Y", "forward": "+Z", "units": "meters", "pivot": "bottom-center"},
        "bounds": metrics["stats"]["bounds"],
        "stats": {
            "triangles": metrics["stats"]["triangles"],
            "vertices": metrics["stats"]["vertices"],
            "meshes": metrics["stats"]["meshes"],
            "materials": metrics["stats"]["materials"],
            "max_texture_px": metrics["stats"]["max_texture_px"],
            "file_bytes": metrics["stats"]["file_bytes"],
        },
        "eval": {
            "deterministic_pass": True,
            "visual_checks_passed": 1,
            "visual_checks_total": 1,
            "attempts": 1,
            "human_approved": True,
        },
        "tags": [],
        "extensions": {
            "rig": ext["rig"],
            "animations": [],
            "lods": [],
            "sockets": ext["sockets"],
        },
    }
    jsonschema.validate(instance=manifest_stub, schema=MANIFEST_SCHEMA)

    # 2. Foliage vertex wind with COLOR_0 -> has_vertex_color=True, bone_count=0, rig.archetype=foliage_vertex_wind
    fol_glb = tmp_path / "foliage.glb"
    fol_glb.write_bytes(_make_rigged_glb_bytes(bones=[], color_0=True))
    fol_dir = tmp_path / "meadow-tuft"
    fol_dir.mkdir()
    (fol_dir / "CONTEXT.md").write_text(
        "---\nid: meadow-tuft\nkind: 3d\ncategory: environment\nprofile: default-lowpoly\n"
        "rig_archetype: foliage_vertex_wind\nsockets: []\n---\n",
        encoding="utf-8",
    )
    rc, fol_metrics = _run_validate_3d(
        fol_glb,
        fol_dir,
        tmp_path / "fol_metrics.json",
        category="environment",
    )
    assert rc == 0, f"Foliage validation failed: {fol_metrics['checks']}"
    assert fol_metrics["stats"]["has_vertex_color"] is True
    assert fol_metrics["stats"]["bone_count"] == 0
    assert fol_metrics["extensions_preview"]["rig"]["archetype"] == "foliage_vertex_wind"
    assert fol_metrics["extensions_preview"]["rig"]["bones"] == []


def test_validate_3d_socket_rules_and_mesh_transforms(tmp_path: Path) -> None:
    # 1. SOCKET_SPEC_COMPLETE: missing brief-declared socket
    sword_dir = tmp_path / "sword"
    sword_dir.mkdir()
    (sword_dir / "CONTEXT.md").write_text(
        "---\nid: sword\nkind: 3d\ncategory: prop\nprofile: default-lowpoly\n"
        "sockets: [grip_primary, missing_pommel]\n---\n",
        encoding="utf-8",
    )
    rc, metrics = _run_validate_3d(
        FIXTURES_DIR / "good_socketed_sword.glb",
        sword_dir,
        tmp_path / "sword_missing_sock.json",
    )
    assert rc != 0
    assert "SOCKET_SPEC_COMPLETE" in _failed_rules(metrics["checks"])

    # 2. SOCKET_TRANSFORM_VALID: non-unit socket scale
    bad_tf_glb = tmp_path / "bad_sock_scale.glb"
    bad_tf_glb.write_bytes(
        _make_rigged_glb_bytes(
            bones=[],
            sockets=[{"name": "mount_top", "pos": (0.0, 1.0, 0.0), "scale": (2.0, 2.0, 2.0)}],
        )
    )
    tf_dir = tmp_path / "bad_tf"
    tf_dir.mkdir()
    rc, metrics = _run_validate_3d(bad_tf_glb, tf_dir, tmp_path / "bad_tf.json")
    assert rc != 0
    assert "SOCKET_TRANSFORM_VALID" in _failed_rules(metrics["checks"])

    # 3. MESH_TRANSFORMS_APPLIED: unapplied armature root translation fails while joints/sockets are exempt
    bad_arm_glb = tmp_path / "bad_arm_tf.glb"
    bad_arm_glb.write_bytes(_make_rigged_glb_bytes(armature_root_translation=(0.5, 0.0, 0.0)))
    arm_dir = tmp_path / "bad_arm"
    arm_dir.mkdir()
    rc, metrics = _run_validate_3d(bad_arm_glb, arm_dir, tmp_path / "bad_arm.json")
    assert rc != 0
    assert "MESH_TRANSFORMS_APPLIED" in _failed_rules(metrics["checks"])

    # 4. SOCKET_PARENT_EXISTS on rigged mesh (len(skins)==1, nonexistent parent_bone)
    bad_rpb_glb = tmp_path / "bad_rig_sock_pb.glb"
    bad_rpb_glb.write_bytes(
        _make_rigged_glb_bytes(
            sockets=[
                {
                    "name": "hand_r",
                    "pos": (0.0, 0.5, 0.0),
                    "extras": {"socket_type": "equip", "mate_mode": "aligned", "parent_bone": "missing_bone"},
                }
            ]
        )
    )
    rpb_dir = tmp_path / "bad_rpb"
    rpb_dir.mkdir()
    rc, metrics = _run_validate_3d(bad_rpb_glb, rpb_dir, tmp_path / "bad_rpb.json")
    assert rc != 0
    assert "SOCKET_PARENT_EXISTS" in _failed_rules(metrics["checks"])


def test_validate_gltf_cli_rig_archetype_and_socket_bounds_margin(tmp_path: Path) -> None:
    # CLI --rig-archetype catches missing skin on static GLB
    cli_out = tmp_path / "cli_rig.json"
    res = subprocess.run(
        [
            sys.executable,
            "_tools/validate_gltf.py",
            str(FIXTURES_DIR / "good_crate.glb"),
            "--profile",
            "default-lowpoly",
            "--category",
            "character",
            "--rig-archetype",
            "humanoid_core",
            "--out",
            str(cli_out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode != 0
    cli_metrics = json.loads(cli_out.read_text(encoding="utf-8"))
    jsonschema.validate(instance=cli_metrics, schema=METRICS_SCHEMA)
    assert "RIG_SINGLE_SKIN" in _failed_rules(cli_metrics["checks"])

    # Socket at x=0.65 on [-0.5..0.5] box passes with default-lowpoly (margin_ratio=0.30 -> margin=0.30)
    # and fails when profile tightens socket_bounds_margin_ratio=0.05 (margin=0.05 -> max=0.55)
    edge_sock_glb = tmp_path / "edge_sock.glb"
    edge_sock_glb.write_bytes(
        _make_rigged_glb_bytes(
            bones=[],
            sockets=[{"name": "edge_mount", "pos": (0.65, 0.5, 0.0)}],
        )
    )
    edge_dir = tmp_path / "edge_dir"
    edge_dir.mkdir()
    rc_ok, m_ok = _run_validate_3d(edge_sock_glb, edge_dir, tmp_path / "edge_ok.json")
    assert rc_ok == 0, f"Expected pass with margin_ratio=0.30, got {m_ok['checks']}"

    # Verify tightened socket_bounds_margin_ratio via inline Blender call with custom profile
    expr = "\n".join([
        "import sys, copy",
        "sys.path.insert(0, '_tools')",
        "sys.path.insert(0, '_tools/blender')",
        "import kit, validate_3d",
        "orig_load = kit.load_profile",
        "def custom_load(name, repo_root=None):",
        "    p = copy.deepcopy(orig_load(name, repo_root=repo_root))",
        "    p['sockets_3d']['socket_bounds_margin_ratio'] = 0.05",
        "    return p",
        "kit.load_profile = custom_load",
        f"rc = validate_3d.main(['--input', '{edge_sock_glb.as_posix()}', '--out', '{(tmp_path / 'edge_tight.json').as_posix()}'])",
        "sys.exit(rc)",
    ])
    tight_res = subprocess.run(
        [str(ROOT / "_tools" / "run_blender.sh"), "--python-expr", expr],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert tight_res.returncode != 0
    tight_metrics = json.loads((tmp_path / "edge_tight.json").read_text(encoding="utf-8"))
    assert "SOCKET_BOUNDS_SANITY" in _failed_rules(tight_metrics["checks"])


def test_eval_gate_routing_and_strict_precedence(tmp_path: Path) -> None:
    def run_gate(failed_rules: list[str], name: str) -> str:
        adir = tmp_path / name
        (adir / "04_eval").mkdir(parents=True, exist_ok=True)
        (adir / "CONTEXT.md").write_text(
            f"---\nid: {name}\nkind: 3d\ncategory: prop\nprofile: default-lowpoly\n---\n",
            encoding="utf-8",
        )
        (adir / "04_eval" / "metrics.json").write_text(
            json.dumps({
                "passed": False,
                "checks": [{"rule_id": r, "passed": False} for r in failed_rules],
            }),
            encoding="utf-8",
        )
        (adir / "04_eval" / "visual_eval.md").write_text(
            "---\nverdict: pass\nroute_on_fail: none\nchecks_passed: 1\nchecks_total: 1\ncriteria:\n  SILHOUETTE_MATCH: pass\n---\n",
            encoding="utf-8",
        )
        res = subprocess.run(
            ["python3", "-I", "_tools/eval_gate.py", str(adir)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode != 0
        return (adir / "04_eval" / "check.md").read_text(encoding="utf-8").splitlines()[0]

    gen_rules = [
        "MESH_NON_EMPTY",
        "RIG_SINGLE_SKIN",
        "RIG_BONE_BUDGET",
        "RIG_BONE_NAMES_RAYLIB",
        "RIG_ALL_PRIMITIVES_SKINNED",
        "RIG_HIERARCHY_VALID",
        "SOCKET_SPEC_COMPLETE",
        "SOCKET_PARENT_EXISTS",
        "SOCKET_BOUNDS_SANITY",
    ]
    norm_rules = [
        "RIG_WEIGHT_LIMIT_4",
        "RIG_WEIGHT_NORMALIZED",
        "RIG_IBM_FINITE_AND_MATCH",
        "RIG_BONE_SCALE_CLEAN",
        "SOCKET_TRANSFORM_VALID",
        "MESH_POLY_BUDGET",
    ]

    for rule in gen_rules:
        line = run_gate([rule], f"gen_{rule.lower()}")
        assert line.startswith("fail: 02_generate -"), f"{rule} routed unexpectedly: {line}"

    for rule in norm_rules:
        line = run_gate([rule], f"norm_{rule.lower()}")
        assert line.startswith("fail: 03_normalize -"), f"{rule} routed unexpectedly: {line}"

    # Strict precedence: 03_normalize failure listed first, 02_generate failure listed second -> 02_generate wins
    mixed_line = run_gate(["RIG_WEIGHT_NORMALIZED", "SOCKET_TRANSFORM_VALID", "RIG_BONE_BUDGET"], "mixed_prec")
    assert mixed_line.startswith("fail: 02_generate -"), f"Expected 02_generate precedence, got: {mixed_line}"


def test_socket_gltf_name_length_and_allowed_foliage_modes(tmp_path: Path) -> None:
    # 1. Socket name > 63 bytes (would be truncated by Blender Object.name on import) MUST fail SOCKET_SPEC_COMPLETE
    long_sname = "s_" + ("a" * 64)  # 66 bytes > max_socket_name_len=63
    long_sock_glb = tmp_path / "long_sock.glb"
    long_sock_glb.write_bytes(
        _make_rigged_glb_bytes(bones=[], sockets=[{"name": long_sname, "pos": (0.0, 0.5, 0.0)}])
    )
    long_dir = tmp_path / "long_dir"
    long_dir.mkdir()
    rc_long, m_long = _run_validate_3d(long_sock_glb, long_dir, tmp_path / "long_sock.json")
    assert rc_long != 0
    assert "SOCKET_SPEC_COMPLETE" in _failed_rules(m_long["checks"])

    # 2. Non-snake_case glTF socket name also fails SOCKET_SPEC_COMPLETE directly from glTF JSON
    bad_case_glb = tmp_path / "bad_case_sock.glb"
    bad_case_glb.write_bytes(
        _make_rigged_glb_bytes(bones=[], sockets=[{"name": "Bad-Socket", "pos": (0.0, 0.5, 0.0)}])
    )
    bad_case_dir = tmp_path / "bad_case_dir"
    bad_case_dir.mkdir()
    rc_case, m_case = _run_validate_3d(bad_case_glb, bad_case_dir, tmp_path / "bad_case.json")
    assert rc_case != 0
    assert "SOCKET_SPEC_COMPLETE" in _failed_rules(m_case["checks"])

    # 3. Profile rigging_3d.allowed_foliage_modes enforcement in validate_3d.py
    fol_glb = tmp_path / "fol_wind.glb"
    fol_glb.write_bytes(_make_rigged_glb_bytes(bones=[], color_0=True))
    disallowed_out = tmp_path / "fol_disallowed.json"
    expr = "\n".join([
        "import sys, copy",
        "sys.path.insert(0, '_tools')",
        "sys.path.insert(0, '_tools/blender')",
        "import kit, validate_3d",
        "orig_load = kit.load_profile",
        "def custom_load(name, repo_root=None):",
        "    p = copy.deepcopy(orig_load(name, repo_root=repo_root))",
        "    p['rigging_3d']['allowed_foliage_modes'] = ['foliage_bones']",
        "    return p",
        "kit.load_profile = custom_load",
        f"rc = validate_3d.main(['--input', '{fol_glb.as_posix()}', '--category', 'environment', '--rig-archetype', 'foliage_vertex_wind', '--out', '{disallowed_out.as_posix()}'])",
        "sys.exit(rc)",
    ])
    dis_res = subprocess.run(
        [str(ROOT / "_tools" / "run_blender.sh"), "--python-expr", expr],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dis_res.returncode != 0
    dis_metrics = json.loads(disallowed_out.read_text(encoding="utf-8"))
    jsonschema.validate(instance=dis_metrics, schema=METRICS_SCHEMA)
    assert "RIG_SINGLE_SKIN" in _failed_rules(dis_metrics["checks"])

    # Unknown foliage_* mode fails against default profile allowed_foliage_modes
    unk_dir = tmp_path / "unk_fol"
    unk_dir.mkdir()
    rc_unk, m_unk = _run_validate_3d(
        fol_glb,
        unk_dir,
        tmp_path / "unk_fol.json",
        category="environment",
        rig_archetype="foliage_invalid_mode",
    )
    assert rc_unk != 0
    assert "RIG_SINGLE_SKIN" in _failed_rules(m_unk["checks"])
