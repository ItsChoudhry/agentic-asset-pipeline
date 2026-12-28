#!/usr/bin/env python3
"""Pure-Python glTF 2.0 / GLB validator for Raylib compatibility (container + rig checks)."""

from __future__ import annotations

import argparse
import base64
import json
import math
import re
import struct
import sys
import tomllib
from pathlib import Path
from typing import Any

GLB_MAGIC = 0x46546C67  # "glTF"
CHUNK_JSON = 0x4E4F534A  # "JSON"
CHUNK_BIN = 0x004E4942  # "BIN\0"
ALLOWED_IMAGE_MIMES = {"image/png", "image/jpeg"}

_BONE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")
_FORBIDDEN_BONE_PREFIXES = ("mch_", "org_", "ctrl_")

_COMP_INFO: dict[int, tuple[str, int]] = {
    5120: ("b", 1),  # BYTE
    5121: ("B", 1),  # UNSIGNED_BYTE
    5122: ("h", 2),  # SHORT
    5123: ("H", 2),  # UNSIGNED_SHORT
    5125: ("I", 4),  # UNSIGNED_INT
    5126: ("f", 4),  # FLOAT
}

_TYPE_COUNTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

RIG_RULE_IDS: tuple[str, ...] = (
    "RIG_SINGLE_SKIN",
    "RIG_BONE_BUDGET",
    "RIG_BONE_NAMES_RAYLIB",
    "RIG_ALL_PRIMITIVES_SKINNED",
    "RIG_WEIGHT_LIMIT_4",
    "RIG_WEIGHT_NORMALIZED",
    "RIG_IBM_FINITE_AND_MATCH",
    "RIG_HIERARCHY_VALID",
    "RIG_BONE_SCALE_CLEAN",
)


def find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "_shared" / "profiles").is_dir():
            return parent
    return here.parent.parent


def load_profile(profile_name: str, repo_root: Path | None = None) -> dict[str, Any]:
    root = repo_root or find_repo_root()
    profile_path = root / "_shared" / "profiles" / f"{profile_name}.toml"
    if not profile_path.is_file():
        raise FileNotFoundError(f"Profile not found: {profile_path}")
    with profile_path.open("rb") as f:
        return tomllib.load(f)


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


def _decode_data_uri(uri: str) -> bytes:
    if "," not in uri:
        raise ValueError("Invalid data URI")
    header, b64_part = uri.split(",", 1)
    if ";base64" in header.lower():
        return base64.b64decode(b64_part)
    return b64_part.encode("utf-8")


def _get_buffer_bytes(
    gltf_json: dict[str, Any],
    bin_blob: bytes | None,
    buffer_idx: int,
) -> bytes:
    buffers = gltf_json.get("buffers") or []
    if not (0 <= buffer_idx < len(buffers)):
        raise ValueError(f"Invalid buffer index {buffer_idx}")
    buf_obj = buffers[buffer_idx]
    uri = buf_obj.get("uri")
    if uri is not None:
        uri_str = str(uri)
        if uri_str.startswith("data:"):
            return _decode_data_uri(uri_str)
        raise ValueError(f"External buffer URI unsupported: {uri_str}")
    if buffer_idx == 0 and bin_blob is not None:
        return bin_blob
    raise ValueError(f"Missing BIN chunk for buffer[{buffer_idx}]")


def _decode_accessor(
    gltf_json: dict[str, Any],
    bin_blob: bytes | None,
    acc_idx: int,
) -> list[tuple[float | int, ...]]:
    accessors = gltf_json.get("accessors") or []
    buffer_views = gltf_json.get("bufferViews") or []
    if not isinstance(acc_idx, int) or not (0 <= acc_idx < len(accessors)):
        raise ValueError(f"Invalid accessor index {acc_idx}")
    acc = accessors[acc_idx]

    comp_type = int(acc.get("componentType", 0))
    acc_type = str(acc.get("type", ""))
    count = int(acc.get("count", 0))
    if comp_type not in _COMP_INFO:
        raise ValueError(f"Unsupported accessor componentType {comp_type}")
    if acc_type not in _TYPE_COUNTS:
        raise ValueError(f"Unsupported accessor type '{acc_type}'")

    fmt, comp_size = _COMP_INFO[comp_type]
    num_comps = _TYPE_COUNTS[acc_type]
    elem_size = comp_size * num_comps

    bv_idx = acc.get("bufferView")
    if not isinstance(bv_idx, int) or not (0 <= bv_idx < len(buffer_views)):
        raise ValueError(f"Accessor {acc_idx} missing valid bufferView")
    bv = buffer_views[bv_idx]

    buf_data = _get_buffer_bytes(gltf_json, bin_blob, int(bv.get("buffer", 0)))
    bv_offset = int(bv.get("byteOffset", 0))
    acc_offset = int(acc.get("byteOffset", 0))
    base_offset = bv_offset + acc_offset
    stride = int(bv.get("byteStride") or elem_size)
    if stride < elem_size:
        raise ValueError(f"Accessor {acc_idx} byteStride {stride} < elem_size {elem_size}")

    if count > 0 and base_offset + (count - 1) * stride + elem_size > len(buf_data):
        raise ValueError(
            f"Accessor {acc_idx} out of bounds (need {base_offset + (count - 1) * stride + elem_size}, have {len(buf_data)})"
        )

    normalized = bool(acc.get("normalized", False))
    unpack_fmt = f"<{num_comps}{fmt}"
    rows: list[tuple[float | int, ...]] = []
    for i in range(count):
        vals = struct.unpack_from(unpack_fmt, buf_data, base_offset + i * stride)
        if normalized:
            if comp_type == 5121:  # UNSIGNED_BYTE
                vals = tuple(v / 255.0 for v in vals)
            elif comp_type == 5123:  # UNSIGNED_SHORT
                vals = tuple(v / 65535.0 for v in vals)
            elif comp_type == 5120:  # BYTE
                vals = tuple(max(v / 127.0, -1.0) for v in vals)
            elif comp_type == 5122:  # SHORT
                vals = tuple(max(v / 32767.0, -1.0) for v in vals)
        rows.append(vals)
    return rows


def _det3(
    a00: float, a01: float, a02: float,
    a10: float, a11: float, a12: float,
    a20: float, a21: float, a22: float,
) -> float:
    return (
        a00 * (a11 * a22 - a12 * a21)
        - a01 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * a21 - a11 * a20)
    )


def _det4(m: tuple[float | int, ...] | list[float]) -> float:
    # Column-major 4x4 determinant (identical to row-major determinant)
    m00, m10, m20, m30 = float(m[0]), float(m[1]), float(m[2]), float(m[3])
    m01, m11, m21, m31 = float(m[4]), float(m[5]), float(m[6]), float(m[7])
    m02, m12, m22, m32 = float(m[8]), float(m[9]), float(m[10]), float(m[11])
    m03, m13, m23, m33 = float(m[12]), float(m[13]), float(m[14]), float(m[15])
    return (
        m00 * _det3(m11, m12, m13, m21, m22, m23, m31, m32, m33)
        - m01 * _det3(m10, m12, m13, m20, m22, m23, m30, m32, m33)
        + m02 * _det3(m10, m11, m13, m20, m21, m23, m30, m31, m33)
        - m03 * _det3(m10, m11, m12, m20, m21, m22, m30, m31, m32)
    )


def _run_rig_checks(
    gltf_json: dict[str, Any],
    bin_blob: bytes | None,
    profile: dict[str, Any],
    category: str,
    rig_archetype: str | None,
) -> list[dict[str, Any]]:
    skins = gltf_json.get("skins") or []
    arch_norm = str(rig_archetype or "").strip().lower()
    bone_bearing_declared = arch_norm not in ("", "none", "foliage_vertex_wind")

    if len(skins) == 0 and not bone_bearing_declared:
        return []

    rig_cfg = profile.get("rigging_3d", {})
    budgets_3d = profile.get("budgets_3d", {})
    cat_budget = budgets_3d.get(category, budgets_3d.get("prop", {}))

    max_skins = int(rig_cfg.get("max_skins", 1))
    cat_max_bones = int(cat_budget.get("max_bones", 32))
    hard_max_bones = int(rig_cfg.get("hard_max_bones", 255))
    max_bones_limit = min(cat_max_bones, hard_max_bones)
    max_bone_name_len = int(rig_cfg.get("max_bone_name_len", 31))
    max_influences = int(rig_cfg.get("max_influences_per_vertex", 4))
    max_bone_scale_err = float(rig_cfg.get("max_bone_scale_error", 0.001))
    weight_tol = float(rig_cfg.get("weight_sum_tolerance", 0.001))

    checks: list[dict[str, Any]] = []

    # 1. RIG_SINGLE_SKIN
    single_skin_ok = len(skins) == 1 and len(skins) <= max_skins
    if len(skins) == 0:
        skin_msg = f"Expected 1 skin for bone-bearing rig_archetype '{rig_archetype}', found 0"
    elif len(skins) > max_skins:
        skin_msg = f"Found {len(skins)} skins > max {max_skins}"
    else:
        skin_msg = "Single glTF skin present"
    checks.append(
        _make_check(
            "RIG_SINGLE_SKIN",
            single_skin_ok,
            skin_msg,
            actual=len(skins),
            limit=max_skins,
        )
    )

    if len(skins) == 0:
        for rule_id in RIG_RULE_IDS[1:]:
            checks.append(
                _make_check(
                    rule_id,
                    False,
                    "Skipped due to missing skin (bone-bearing rig_archetype declared)",
                    actual=None,
                    limit=None,
                )
            )
        return checks

    skin0 = skins[0]
    joints: list[int] = [int(j) for j in (skin0.get("joints") or [])]
    nodes = gltf_json.get("nodes") or []
    meshes = gltf_json.get("meshes") or []
    accessors = gltf_json.get("accessors") or []

    # 2. RIG_BONE_BUDGET
    joint_count = len(joints)
    budget_ok = 1 <= joint_count <= max_bones_limit
    checks.append(
        _make_check(
            "RIG_BONE_BUDGET",
            budget_ok,
            f"Joint count {joint_count} within [1, {max_bones_limit}] (category={category})",
            actual=joint_count,
            limit=max_bones_limit,
        )
    )

    # 3. RIG_BONE_NAMES_RAYLIB
    name_errors: list[str] = []
    seen_names: set[str] = set()
    for j_pos, n_idx in enumerate(joints):
        if not (0 <= n_idx < len(nodes)):
            name_errors.append(f"joint[{j_pos}] invalid node index {n_idx}")
            continue
        raw_name = nodes[n_idx].get("name")
        if not isinstance(raw_name, str) or not raw_name:
            name_errors.append(f"joint[{j_pos}] (node {n_idx}) missing bone name")
            continue
        if raw_name in seen_names:
            name_errors.append(f"duplicate bone name '{raw_name}'")
        seen_names.add(raw_name)
        utf8_len = len(raw_name.encode("utf-8"))
        if utf8_len > max_bone_name_len:
            name_errors.append(f"'{raw_name}' exceeds {max_bone_name_len} bytes ({utf8_len})")
        if not _BONE_NAME_RE.match(raw_name):
            name_errors.append(f"'{raw_name}' is not ASCII snake_case")
        if raw_name == "neutral_bone":
            name_errors.append("forbidden bone name 'neutral_bone'")
        if raw_name.lower().startswith(_FORBIDDEN_BONE_PREFIXES):
            name_errors.append(f"'{raw_name}' uses forbidden prefix {_FORBIDDEN_BONE_PREFIXES}")

    checks.append(
        _make_check(
            "RIG_BONE_NAMES_RAYLIB",
            len(name_errors) == 0,
            "All joint names valid for Raylib"
            if not name_errors
            else "; ".join(name_errors),
            actual=name_errors,
            limit={"max_bytes": max_bone_name_len, "pattern": _BONE_NAME_RE.pattern},
        )
    )

    # 4. RIG_ALL_PRIMITIVES_SKINNED
    skin_errors: list[str] = []
    mesh_node_count = 0
    for n_idx, node in enumerate(nodes):
        if "mesh" in node and node["mesh"] is not None:
            mesh_node_count += 1
            if node.get("skin") != 0:
                skin_errors.append(
                    f"node[{n_idx}] ('{node.get('name', '')}') mesh={node['mesh']} has skin={node.get('skin')} (expected 0)"
                )
    if mesh_node_count == 0 and len(meshes) > 0:
        skin_errors.append("No mesh nodes in scene referencing skin 0")

    for m_idx, mesh in enumerate(meshes):
        for p_idx, prim in enumerate(mesh.get("primitives") or []):
            attrs = prim.get("attributes") or {}
            missing = [req for req in ("JOINTS_0", "WEIGHTS_0", "NORMAL") if req not in attrs]
            if missing:
                skin_errors.append(
                    f"mesh[{m_idx}].primitives[{p_idx}] missing {', '.join(missing)}"
                )

    checks.append(
        _make_check(
            "RIG_ALL_PRIMITIVES_SKINNED",
            len(skin_errors) == 0,
            "All mesh nodes reference skin 0 and all primitives carry JOINTS_0, WEIGHTS_0, NORMAL"
            if not skin_errors
            else "; ".join(skin_errors),
            actual=skin_errors,
            limit=[],
        )
    )

    # 5. RIG_WEIGHT_LIMIT_4 & 6. RIG_WEIGHT_NORMALIZED
    limit4_errors: list[str] = []
    norm_errors: list[str] = []
    skinned_prims_checked = 0

    for m_idx, mesh in enumerate(meshes):
        for p_idx, prim in enumerate(mesh.get("primitives") or []):
            attrs = prim.get("attributes") or {}
            extra_sets = sorted(
                k
                for k in attrs
                if (k.startswith("JOINTS_") or k.startswith("WEIGHTS_"))
                and k not in ("JOINTS_0", "WEIGHTS_0")
            )
            if extra_sets:
                limit4_errors.append(
                    f"mesh[{m_idx}].primitives[{p_idx}] extra influence sets: {', '.join(extra_sets)}"
                )

            if "JOINTS_0" not in attrs or "WEIGHTS_0" not in attrs:
                continue
            skinned_prims_checked += 1

            pos_idx = attrs.get("POSITION")
            j_idx = attrs["JOINTS_0"]
            w_idx = attrs["WEIGHTS_0"]

            pos_count = None
            if isinstance(pos_idx, int) and 0 <= pos_idx < len(accessors):
                pos_count = int(accessors[pos_idx].get("count", 0))

            # Validate JOINTS_0
            if not isinstance(j_idx, int) or not (0 <= j_idx < len(accessors)):
                limit4_errors.append(f"mesh[{m_idx}].primitives[{p_idx}] invalid JOINTS_0 accessor {j_idx}")
                j_rows = None
            else:
                j_acc = accessors[j_idx]
                if j_acc.get("type") != "VEC4":
                    limit4_errors.append(
                        f"mesh[{m_idx}].primitives[{p_idx}] JOINTS_0 type '{j_acc.get('type')}' != VEC4"
                    )
                    j_rows = None
                elif int(j_acc.get("componentType", 0)) not in (5121, 5123):
                    limit4_errors.append(
                        f"mesh[{m_idx}].primitives[{p_idx}] JOINTS_0 componentType {j_acc.get('componentType')} not UNSIGNED_BYTE/UNSIGNED_SHORT"
                    )
                    j_rows = None
                elif pos_count is not None and int(j_acc.get("count", 0)) != pos_count:
                    limit4_errors.append(
                        f"mesh[{m_idx}].primitives[{p_idx}] JOINTS_0 count {j_acc.get('count')} != POSITION count {pos_count}"
                    )
                    j_rows = None
                else:
                    try:
                        j_rows = _decode_accessor(gltf_json, bin_blob, j_idx)
                    except ValueError as exc:
                        limit4_errors.append(f"mesh[{m_idx}].primitives[{p_idx}] JOINTS_0 decode error: {exc}")
                        j_rows = None

            # Validate WEIGHTS_0
            if not isinstance(w_idx, int) or not (0 <= w_idx < len(accessors)):
                norm_errors.append(f"mesh[{m_idx}].primitives[{p_idx}] invalid WEIGHTS_0 accessor {w_idx}")
                w_rows = None
            else:
                w_acc = accessors[w_idx]
                w_ct = int(w_acc.get("componentType", 0))
                if w_acc.get("type") != "VEC4":
                    limit4_errors.append(
                        f"mesh[{m_idx}].primitives[{p_idx}] WEIGHTS_0 type '{w_acc.get('type')}' != VEC4"
                    )
                    w_rows = None
                elif w_ct not in (5126, 5121, 5123):
                    norm_errors.append(
                        f"mesh[{m_idx}].primitives[{p_idx}] WEIGHTS_0 componentType {w_ct} unsupported"
                    )
                    w_rows = None
                elif w_ct in (5121, 5123) and not bool(w_acc.get("normalized", False)):
                    norm_errors.append(
                        f"mesh[{m_idx}].primitives[{p_idx}] integer WEIGHTS_0 must set normalized=true"
                    )
                    w_rows = None
                elif pos_count is not None and int(w_acc.get("count", 0)) != pos_count:
                    limit4_errors.append(
                        f"mesh[{m_idx}].primitives[{p_idx}] WEIGHTS_0 count {w_acc.get('count')} != POSITION count {pos_count}"
                    )
                    w_rows = None
                else:
                    try:
                        w_rows = _decode_accessor(gltf_json, bin_blob, w_idx)
                    except ValueError as exc:
                        norm_errors.append(f"mesh[{m_idx}].primitives[{p_idx}] WEIGHTS_0 decode error: {exc}")
                        w_rows = None

            if j_rows is not None:
                bad_j_count = 0
                first_bad_j: str | None = None
                for v_idx, j_tup in enumerate(j_rows):
                    for slot, j_val in enumerate(j_tup):
                        jv = int(j_val)
                        w_val = float(w_rows[v_idx][slot]) if (w_rows is not None and v_idx < len(w_rows)) else 1.0
                        # Joint index must be in [0, len(joints)) and < 256 (Raylib u8 boneIds)
                        if jv < 0 or jv >= joint_count or jv >= 256:
                            if w_val > 0.0 or jv >= joint_count or jv >= 256:
                                bad_j_count += 1
                                if first_bad_j is None:
                                    first_bad_j = f"v{v_idx}[{slot}]={jv} (joints={joint_count})"
                if bad_j_count > 0:
                    limit4_errors.append(
                        f"mesh[{m_idx}].primitives[{p_idx}] {bad_j_count} out-of-range joint index(es), e.g. {first_bad_j}"
                    )

            if w_rows is not None:
                unweighted_cnt = 0
                unnorm_cnt = 0
                neg_or_nan_cnt = 0
                sample_err: str | None = None
                for v_idx, w_tup in enumerate(w_rows):
                    if any((not math.isfinite(float(w))) or float(w) < 0.0 for w in w_tup):
                        neg_or_nan_cnt += 1
                        if sample_err is None:
                            sample_err = f"v{v_idx}={w_tup}"
                        continue
                    w_sum = sum(float(w) for w in w_tup)
                    if w_sum <= 1e-6:
                        unweighted_cnt += 1
                        if sample_err is None:
                            sample_err = f"v{v_idx} unweighted sum={w_sum:.6f}"
                    elif abs(w_sum - 1.0) > weight_tol:
                        unnorm_cnt += 1
                        if sample_err is None:
                            sample_err = f"v{v_idx} sum={w_sum:.6f}"
                if neg_or_nan_cnt or unweighted_cnt or unnorm_cnt:
                    norm_errors.append(
                        f"mesh[{m_idx}].primitives[{p_idx}] invalid weights (unweighted={unweighted_cnt}, "
                        f"unnormalized={unnorm_cnt}, negative/nan={neg_or_nan_cnt}; {sample_err})"
                    )

    if skinned_prims_checked == 0 and len(meshes) > 0:
        norm_errors.append("No skinned primitives with WEIGHTS_0 found")

    checks.append(
        _make_check(
            "RIG_WEIGHT_LIMIT_4",
            len(limit4_errors) == 0,
            f"All primitives strictly <= {max_influences} influences with valid joint indices"
            if not limit4_errors
            else "; ".join(limit4_errors),
            actual=limit4_errors,
            limit={"max_influences": max_influences, "joint_count": joint_count},
        )
    )

    checks.append(
        _make_check(
            "RIG_WEIGHT_NORMALIZED",
            len(norm_errors) == 0,
            f"All vertex weights finite >= 0 and sum to 1.0 ± {weight_tol}"
            if not norm_errors
            else "; ".join(norm_errors),
            actual=norm_errors,
            limit={"weight_sum_tolerance": weight_tol},
        )
    )

    # 7. RIG_IBM_FINITE_AND_MATCH
    ibm_errors: list[str] = []
    ibm_idx = skin0.get("inverseBindMatrices")
    if not isinstance(ibm_idx, int) or not (0 <= ibm_idx < len(accessors)):
        ibm_errors.append(f"skin[0] missing valid inverseBindMatrices accessor ({ibm_idx})")
    else:
        ibm_acc = accessors[ibm_idx]
        if ibm_acc.get("type") != "MAT4":
            ibm_errors.append(f"inverseBindMatrices type '{ibm_acc.get('type')}' != MAT4")
        if int(ibm_acc.get("componentType", 0)) != 5126:
            ibm_errors.append(
                f"inverseBindMatrices componentType {ibm_acc.get('componentType')} != FLOAT (5126)"
            )
        if int(ibm_acc.get("count", 0)) != joint_count:
            ibm_errors.append(
                f"inverseBindMatrices count {ibm_acc.get('count')} != joint count {joint_count}"
            )
        if not ibm_errors:
            try:
                ibm_rows = _decode_accessor(gltf_json, bin_blob, ibm_idx)
                for m_i, mat in enumerate(ibm_rows):
                    if not all(math.isfinite(float(x)) for x in mat):
                        ibm_errors.append(f"IBM[{m_i}] contains non-finite values")
                        break
                    det = _det4(mat)
                    if not math.isfinite(det) or abs(det) <= 1e-6:
                        ibm_errors.append(f"IBM[{m_i}] singular (det={det:.6g})")
                        break
            except ValueError as exc:
                ibm_errors.append(f"inverseBindMatrices decode error: {exc}")

    checks.append(
        _make_check(
            "RIG_IBM_FINITE_AND_MATCH",
            len(ibm_errors) == 0,
            f"inverseBindMatrices MAT4 FLOAT matches {joint_count} joints and all matrices invertible"
            if not ibm_errors
            else "; ".join(ibm_errors),
            actual=ibm_errors,
            limit={"joint_count": joint_count},
        )
    )

    # 8. RIG_HIERARCHY_VALID
    hier_errors: list[str] = []
    joint_set = set(joints)
    if len(joint_set) != len(joints):
        hier_errors.append("skin[0].joints contains duplicate node indices")

    parent_of: dict[int, int] = {}
    for p_idx, node in enumerate(nodes):
        for c_idx in node.get("children") or []:
            ci = int(c_idx)
            if ci in parent_of:
                hier_errors.append(f"node[{ci}] has multiple parents ({parent_of[ci]}, {p_idx})")
            parent_of[ci] = p_idx

    # Cycle detection across joints
    for j in joint_set:
        seen_path: set[int] = set()
        cur: int | None = j
        while cur is not None:
            if cur in seen_path:
                hier_errors.append(f"cycle detected involving node[{cur}]")
                break
            seen_path.add(cur)
            cur = parent_of.get(cur)

    roots = [j for j in joints if parent_of.get(j) not in joint_set]
    if len(roots) != 1:
        root_names = [nodes[r].get("name", str(r)) if 0 <= r < len(nodes) else str(r) for r in roots]
        hier_errors.append(f"Expected 1 root joint inside skin.joints, found {len(roots)}: {root_names}")

    checks.append(
        _make_check(
            "RIG_HIERARCHY_VALID",
            len(hier_errors) == 0,
            "Valid acyclic single-root joint hierarchy"
            if not hier_errors
            else "; ".join(hier_errors),
            actual={"roots": len(roots), "errors": hier_errors},
            limit={"roots": 1, "acyclic": True},
        )
    )

    # 9. RIG_BONE_SCALE_CLEAN
    scale_errors: list[str] = []
    for n_idx in joints:
        if not (0 <= n_idx < len(nodes)):
            continue
        node = nodes[n_idx]
        jname = node.get("name", f"node[{n_idx}]")
        if "scale" in node:
            s = node["scale"]
            if len(s) != 3 or not all(math.isfinite(float(v)) for v in s):
                scale_errors.append(f"{jname}: non-finite scale {s}")
            else:
                sx, sy, sz = float(s[0]), float(s[1]), float(s[2])
                if sx * sy * sz <= 0.0:
                    scale_errors.append(f"{jname}: non-positive scale determinant ({sx}, {sy}, {sz})")
                elif (
                    abs(sx - 1.0) > max_bone_scale_err
                    or abs(sy - 1.0) > max_bone_scale_err
                    or abs(sz - 1.0) > max_bone_scale_err
                ):
                    scale_errors.append(
                        f"{jname}: scale {[round(sx, 5), round(sy, 5), round(sz, 5)]} != (1,1,1)"
                    )
        if "matrix" in node:
            m = node["matrix"]
            if len(m) != 16 or not all(math.isfinite(float(v)) for v in m):
                scale_errors.append(f"{jname}: non-finite matrix")
            else:
                mf = [float(v) for v in m]
                sx = math.sqrt(mf[0] * mf[0] + mf[1] * mf[1] + mf[2] * mf[2])
                sy = math.sqrt(mf[4] * mf[4] + mf[5] * mf[5] + mf[6] * mf[6])
                sz = math.sqrt(mf[8] * mf[8] + mf[9] * mf[9] + mf[10] * mf[10])
                det3 = _det3(mf[0], mf[4], mf[8], mf[1], mf[5], mf[9], mf[2], mf[6], mf[10])
                if det3 <= 0.0:
                    scale_errors.append(f"{jname}: matrix upper-3x3 det={det3:.6g} <= 0")
                elif (
                    abs(sx - 1.0) > max_bone_scale_err
                    or abs(sy - 1.0) > max_bone_scale_err
                    or abs(sz - 1.0) > max_bone_scale_err
                ):
                    scale_errors.append(
                        f"{jname}: matrix scale {[round(sx, 5), round(sy, 5), round(sz, 5)]} != (1,1,1)"
                    )

    checks.append(
        _make_check(
            "RIG_BONE_SCALE_CLEAN",
            len(scale_errors) == 0,
            f"All joint rest scales within (1,1,1) ± {max_bone_scale_err} with positive determinant"
            if not scale_errors
            else "; ".join(scale_errors),
            actual=scale_errors,
            limit={"max_bone_scale_error": max_bone_scale_err},
        )
    )

    return checks


def run_gltf_checks(
    glb_path: Path,
    profile: dict[str, Any],
    category: str = "prop",
    rig_archetype: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any] | None]:
    """Run all 5 GLTF_* checks (plus 9 RIG_* checks when rigged) on a GLB file.

    Returns (checks, gltf_stats, parsed_json_or_none).
    """
    checks: list[dict[str, Any]] = []
    raylib_cfg = profile.get("raylib_gltf", {})
    disallow_ext = set(raylib_cfg.get("disallow_extensions", []))
    max_verts_limit = int(raylib_cfg.get("max_vertices_per_primitive", 65535))
    disallow_morphs = bool(raylib_cfg.get("disallow_morph_targets", True))
    require_embedded = bool(raylib_cfg.get("require_embedded_textures", True))

    if not glb_path.is_file():
        checks.append(
            _make_check("GLTF_VALID_BINARY", False, f"File does not exist: {glb_path}")
        )
        for rule_id in (
            "GLTF_RAYLIB_EXTENSIONS",
            "GLTF_U16_VERTEX_LIMIT",
            "GLTF_NO_MORPH_TARGETS",
            "GLTF_EMBEDDED_RESOURCES",
        ):
            checks.append(
                _make_check(rule_id, False, "Skipped due to missing GLB file")
            )
        stats = {
            "meshes": 0,
            "primitives": 0,
            "materials": 0,
            "images": 0,
            "max_vertices_per_primitive": 0,
            "file_bytes": 0,
        }
        return checks, stats, None

    data = glb_path.read_bytes()
    file_bytes = len(data)
    gltf_json: dict[str, Any] | None = None
    bin_blob: bytes | None = None
    binary_err: str | None = None

    if file_bytes < 20:
        binary_err = f"GLB too small ({file_bytes} bytes < 20)"
    else:
        magic, version, declared_len = struct.unpack("<III", data[:12])
        if magic != GLB_MAGIC:
            binary_err = f"Invalid GLB magic 0x{magic:08X} (expected 0x{GLB_MAGIC:08X})"
        elif version != 2:
            binary_err = f"Unsupported glTF version {version} (expected 2)"
        elif declared_len != file_bytes:
            binary_err = (
                f"GLB header length {declared_len} != actual file size {file_bytes}"
            )
        else:
            chunk0_len, chunk0_type = struct.unpack("<II", data[12:20])
            if chunk0_type != CHUNK_JSON:
                binary_err = f"First chunk type 0x{chunk0_type:08X} != JSON (0x{CHUNK_JSON:08X})"
            elif 20 + chunk0_len > file_bytes:
                binary_err = f"JSON chunk truncated (needs {20 + chunk0_len}, file is {file_bytes})"
            else:
                try:
                    parsed = json.loads(data[20 : 20 + chunk0_len].decode("utf-8"))
                    if not isinstance(parsed, dict):
                        binary_err = "JSON chunk top-level value is not an object"
                    else:
                        gltf_json = parsed
                        offset = 20 + chunk0_len
                        while offset + 8 <= file_bytes:
                            c_len, c_type = struct.unpack("<II", data[offset : offset + 8])
                            c_end = offset + 8 + c_len
                            if c_end > file_bytes:
                                break
                            if c_type == CHUNK_BIN and bin_blob is None:
                                bin_blob = data[offset + 8 : c_end]
                            offset = c_end
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    binary_err = f"Invalid UTF-8 JSON chunk: {exc}"

    if binary_err is not None or gltf_json is None:
        checks.append(
            _make_check(
                "GLTF_VALID_BINARY",
                False,
                binary_err or "Invalid GLB",
                actual=file_bytes,
                limit=None,
            )
        )
        for rule_id in (
            "GLTF_RAYLIB_EXTENSIONS",
            "GLTF_U16_VERTEX_LIMIT",
            "GLTF_NO_MORPH_TARGETS",
            "GLTF_EMBEDDED_RESOURCES",
        ):
            checks.append(
                _make_check(rule_id, False, "Skipped due to invalid GLB binary")
            )
        stats = {
            "meshes": 0,
            "primitives": 0,
            "materials": 0,
            "images": 0,
            "max_vertices_per_primitive": 0,
            "file_bytes": file_bytes,
        }
        return checks, stats, None

    checks.append(
        _make_check(
            "GLTF_VALID_BINARY",
            True,
            "Valid glTF 2.0 GLB header and JSON chunk",
            actual=file_bytes,
            limit=None,
        )
    )

    # GLTF_RAYLIB_EXTENSIONS
    used_ext = set(gltf_json.get("extensionsUsed") or [])
    req_ext = set(gltf_json.get("extensionsRequired") or [])
    bad_ext = sorted((used_ext | req_ext) & disallow_ext)
    checks.append(
        _make_check(
            "GLTF_RAYLIB_EXTENSIONS",
            len(bad_ext) == 0,
            "No disallowed glTF extensions used"
            if not bad_ext
            else f"Disallowed extensions present: {', '.join(bad_ext)}",
            actual=bad_ext,
            limit=sorted(disallow_ext),
        )
    )

    # GLTF_U16_VERTEX_LIMIT & GLTF_NO_MORPH_TARGETS
    meshes = gltf_json.get("meshes") or []
    accessors = gltf_json.get("accessors") or []
    prim_count = 0
    max_verts_found = 0
    u16_ok = True
    u16_msg = ""
    morph_found: list[str] = []

    for m_idx, mesh in enumerate(meshes):
        if mesh.get("weights"):
            morph_found.append(f"mesh[{m_idx}].weights")
        for p_idx, prim in enumerate(mesh.get("primitives") or []):
            prim_count += 1
            if prim.get("targets"):
                morph_found.append(f"mesh[{m_idx}].primitives[{p_idx}].targets")
            pos_acc_idx = (prim.get("attributes") or {}).get("POSITION")
            if pos_acc_idx is not None:
                if isinstance(pos_acc_idx, int) and 0 <= pos_acc_idx < len(accessors):
                    cnt = int(accessors[pos_acc_idx].get("count", 0))
                    if cnt > max_verts_found:
                        max_verts_found = cnt
                    if cnt > max_verts_limit:
                        u16_ok = False
                        u16_msg = f"mesh[{m_idx}].primitives[{p_idx}] POSITION count {cnt} > {max_verts_limit}"
                else:
                    u16_ok = False
                    u16_msg = f"mesh[{m_idx}].primitives[{p_idx}] invalid POSITION accessor {pos_acc_idx}"

    checks.append(
        _make_check(
            "GLTF_U16_VERTEX_LIMIT",
            u16_ok,
            f"Max primitive vertex count {max_verts_found} <= {max_verts_limit}"
            if u16_ok
            else u16_msg,
            actual=max_verts_found,
            limit=max_verts_limit,
        )
    )

    morph_ok = (not disallow_morphs) or (len(morph_found) == 0)
    checks.append(
        _make_check(
            "GLTF_NO_MORPH_TARGETS",
            morph_ok,
            "No morph targets or weights present"
            if morph_ok
            else f"Morph targets/weights present: {', '.join(morph_found)}",
            actual=morph_found,
            limit=[] if disallow_morphs else None,
        )
    )

    # GLTF_EMBEDDED_RESOURCES
    res_errors: list[str] = []
    buffers = gltf_json.get("buffers") or []
    images = gltf_json.get("images") or []
    materials = gltf_json.get("materials") or []

    if require_embedded:
        for b_idx, buf in enumerate(buffers):
            uri = buf.get("uri")
            if uri is not None and not str(uri).startswith("data:"):
                res_errors.append(f"buffer[{b_idx}] has external uri '{uri}'")
        for i_idx, img in enumerate(images):
            uri = img.get("uri")
            bv = img.get("bufferView")
            mime = img.get("mimeType")
            if uri is not None:
                uri_str = str(uri)
                if not uri_str.startswith("data:"):
                    res_errors.append(f"image[{i_idx}] has external uri '{uri_str}'")
                else:
                    header_mime = uri_str[5:].split(";", 1)[0].split(",", 1)[0].lower()
                    if header_mime not in ALLOWED_IMAGE_MIMES:
                        res_errors.append(
                            f"image[{i_idx}] unsupported data URI mime '{header_mime}'"
                        )
            elif bv is None:
                res_errors.append(f"image[{i_idx}] missing both bufferView and data URI")
            else:
                if mime not in ALLOWED_IMAGE_MIMES:
                    res_errors.append(
                        f"image[{i_idx}] mimeType '{mime}' not in {sorted(ALLOWED_IMAGE_MIMES)}"
                    )

    checks.append(
        _make_check(
            "GLTF_EMBEDDED_RESOURCES",
            len(res_errors) == 0,
            "All buffers and PNG/JPEG images are embedded"
            if not res_errors
            else "; ".join(res_errors),
            actual=res_errors,
            limit=[],
        )
    )

    # RIG_* checks (only when skins exist or bone-bearing rig_archetype is declared)
    rig_checks = _run_rig_checks(gltf_json, bin_blob, profile, category, rig_archetype)
    checks.extend(rig_checks)

    skins = gltf_json.get("skins") or []
    bone_count = len(skins[0].get("joints") or []) if skins else 0
    stats = {
        "meshes": len(meshes),
        "primitives": prim_count,
        "materials": len(materials),
        "images": len(images),
        "max_vertices_per_primitive": max_verts_found,
        "file_bytes": file_bytes,
        "bone_count": bone_count,
    }
    return checks, stats, gltf_json


def validate_glb(
    glb_path: Path,
    profile_name: str = "default-lowpoly",
    asset_id: str = "",
    category: str = "prop",
    target_file: str | None = None,
    repo_root: Path | None = None,
    rig_archetype: str | None = None,
) -> dict[str, Any]:
    profile = load_profile(profile_name, repo_root=repo_root)
    checks, stats, _ = run_gltf_checks(
        glb_path,
        profile,
        category=category,
        rig_archetype=rig_archetype,
    )
    passed = all(c["passed"] for c in checks)
    return {
        "schema_version": "1.0.0",
        "asset_id": asset_id or glb_path.stem,
        "kind": "gltf",
        "category": category,
        "profile": profile_name,
        "target_file": target_file or str(glb_path),
        "passed": passed,
        "checks": checks,
        "stats": stats,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a glTF 2.0 (.glb) file against Raylib container and rig rules."
    )
    parser.add_argument("glb", type=Path, help="Path to .glb file")
    parser.add_argument(
        "--profile",
        default="default-lowpoly",
        help="Profile name under _shared/profiles/ (default: default-lowpoly)",
    )
    parser.add_argument("--asset-id", default="", help="Asset ID for metrics output")
    parser.add_argument("--category", default="prop", help="Asset category")
    parser.add_argument(
        "--rig-archetype",
        default=None,
        help="Optional declared rig archetype (e.g. humanoid_core, none, foliage_vertex_wind)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write eval-metrics JSON to this path (default: print to stdout)",
    )
    args = parser.parse_args(argv)

    result = validate_glb(
        args.glb,
        profile_name=args.profile,
        asset_id=args.asset_id,
        category=args.category,
        rig_archetype=args.rig_archetype,
    )
    payload = json.dumps(result, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
