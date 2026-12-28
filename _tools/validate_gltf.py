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
_CLIP_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")
_FORBIDDEN_BONE_PREFIXES = ("mch_", "org_", "ctrl_")
_VALID_ANIM_PATHS = {"translation", "rotation", "scale"}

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

ANIM_RULE_IDS: tuple[str, ...] = (
    "ANIM_CLIPS_VALID",
    "ANIM_TARGETS_VALID",
    "ANIM_SAMPLERS_CLEAN",
    "ANIM_BONE_SCALE_CLEAN",
    "ANIM_LOOP_CONTINUITY",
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

    # Topological joint ordering: Raylib BuildPoseFromParentJoints() requires parent_pos < child_pos
    joint_pos: dict[int, int] = {}
    for pos, n_idx in enumerate(joints):
        joint_pos.setdefault(n_idx, pos)
    for c_idx in joints:
        p_idx = parent_of.get(c_idx)
        if p_idx is not None and p_idx in joint_pos and c_idx in joint_pos:
            if joint_pos[p_idx] >= joint_pos[c_idx]:
                p_name = nodes[p_idx].get("name", str(p_idx)) if 0 <= p_idx < len(nodes) else str(p_idx)
                c_name = nodes[c_idx].get("name", str(c_idx)) if 0 <= c_idx < len(nodes) else str(c_idx)
                hier_errors.append(
                    f"topological order violation: parent '{p_name}' (joints[{joint_pos[p_idx]}]) "
                    f">= child '{c_name}' (joints[{joint_pos[c_idx]}])"
                )

    checks.append(
        _make_check(
            "RIG_HIERARCHY_VALID",
            len(hier_errors) == 0,
            "Valid acyclic topologically-sorted single-root joint hierarchy"
            if not hier_errors
            else "; ".join(hier_errors),
            actual={"roots": len(roots), "errors": hier_errors},
            limit={"roots": 1, "acyclic": True, "topological_order": True},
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


def _parse_glb_file(
    glb_path: Path,
) -> tuple[dict[str, Any] | None, bytes | None, int, str | None]:
    if not glb_path.is_file():
        return None, None, 0, f"File does not exist: {glb_path}"
    data = glb_path.read_bytes()
    file_bytes = len(data)
    if file_bytes < 20:
        return None, None, file_bytes, f"GLB too small ({file_bytes} bytes < 20)"

    magic, version, declared_len = struct.unpack("<III", data[:12])
    if magic != GLB_MAGIC:
        return None, None, file_bytes, f"Invalid GLB magic 0x{magic:08X} (expected 0x{GLB_MAGIC:08X})"
    if version != 2:
        return None, None, file_bytes, f"Unsupported glTF version {version} (expected 2)"
    if declared_len != file_bytes:
        return None, None, file_bytes, f"GLB header length {declared_len} != actual file size {file_bytes}"

    chunk0_len, chunk0_type = struct.unpack("<II", data[12:20])
    if chunk0_type != CHUNK_JSON:
        return None, None, file_bytes, f"First chunk type 0x{chunk0_type:08X} != JSON (0x{CHUNK_JSON:08X})"
    if 20 + chunk0_len > file_bytes:
        return None, None, file_bytes, f"JSON chunk truncated (needs {20 + chunk0_len}, file is {file_bytes})"

    try:
        parsed = json.loads(data[20 : 20 + chunk0_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, None, file_bytes, f"Invalid UTF-8 JSON chunk: {exc}"

    if not isinstance(parsed, dict):
        return None, None, file_bytes, "JSON chunk top-level value is not an object"

    bin_blob: bytes | None = None
    offset = 20 + chunk0_len
    while offset + 8 <= file_bytes:
        c_len, c_type = struct.unpack("<II", data[offset : offset + 8])
        c_end = offset + 8 + c_len
        if c_end > file_bytes:
            break
        if c_type == CHUNK_BIN and bin_blob is None:
            bin_blob = data[offset + 8 : c_end]
        offset = c_end

    return parsed, bin_blob, file_bytes, None


def _find_clip_entry(
    source: Any,
    anim_idx: int,
    anim_name: str,
) -> dict[str, Any]:
    if isinstance(source, dict):
        if isinstance(source.get("clips"), list):
            clips_list = source["clips"]
        else:
            if anim_idx == 0 or (anim_name and source.get("name") == anim_name):
                return source
            return {}
    elif isinstance(source, list):
        clips_list = source
    else:
        return {}

    for entry in clips_list:
        if isinstance(entry, dict) and entry.get("index") == anim_idx:
            return entry
    if anim_name:
        for entry in clips_list:
            if isinstance(entry, dict) and entry.get("name") == anim_name:
                return entry
    if 0 <= anim_idx < len(clips_list) and isinstance(clips_list[anim_idx], dict):
        cand = clips_list[anim_idx]
        if not anim_name or cand.get("name") in (None, "", anim_name):
            return cand
    return {}


def resolve_clip_metadata(
    anim_idx: int,
    anim: dict[str, Any],
    clip_meta: Any = None,
    manifest_data: dict[str, Any] | None = None,
    default_fps: float = 30.0,
) -> dict[str, Any]:
    """Resolve clip metadata with precedence: --clip-meta/--manifest -> animations[i].extras -> fallback."""
    anim_name = str(anim.get("name") or "")
    extras = anim.get("extras") if isinstance(anim.get("extras"), dict) else {}
    cm_entry = _find_clip_entry(clip_meta, anim_idx, anim_name)
    manifest_anims = ((manifest_data or {}).get("extensions") or {}).get("animations")
    mf_entry = _find_clip_entry(manifest_anims, anim_idx, anim_name) if manifest_anims is not None else {}

    def _pick(key: str, default: Any = None) -> Any:
        for src in (cm_entry, mf_entry, extras):
            if isinstance(src, dict) and key in src and src[key] is not None:
                return src[key]
        return default

    fps_raw = _pick("fps", default_fps)
    try:
        fps_val: int | float = int(fps_raw) if float(fps_raw).is_integer() else float(fps_raw)
    except (TypeError, ValueError):
        fps_val = default_fps

    return {
        "name": str(_pick("name", anim_name) or anim_name),
        "loop": bool(_pick("loop", False)),
        "root_motion": bool(_pick("root_motion", False)),
        "root_motion_bone": _pick("root_motion_bone", None),
        "root_motion_delta": _pick("root_motion_delta", None),
        "fps": fps_val,
        "frame_count": _pick("frame_count", None),
        "duration_sec": _pick("duration_sec", None),
        "events": _pick("events", []),
    }


def _run_anim_checks(
    gltf_json: dict[str, Any],
    bin_blob: bytes | None,
    profile: dict[str, Any],
    rig_archetype: str | None = None,
    expect_animations: bool = False,
    clip_meta: Any = None,
    manifest_data: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    animations = gltf_json.get("animations") or []
    if len(animations) == 0 and not expect_animations:
        return []

    anim_cfg = profile.get("animations_3d", {})
    max_clips = int(anim_cfg.get("max_clips", 32))
    max_clip_name_len = int(anim_cfg.get("max_clip_name_len", 31))
    min_dur = float(anim_cfg.get("min_duration_sec", 0.05))
    max_dur = float(anim_cfg.get("max_duration_sec", 30.0))
    default_fps = float(anim_cfg.get("default_fps", 30))
    allowed_interps = {str(x).upper() for x in anim_cfg.get("allowed_interpolations", ["LINEAR", "STEP"])}
    max_quat_norm_err = float(anim_cfg.get("max_quat_norm_error", 0.001))
    max_bone_scale_err = float(anim_cfg.get("max_bone_scale_error", 0.001))
    loop_pos_eps = float(anim_cfg.get("loop_pos_epsilon_m", 0.005))
    loop_rot_eps_deg = float(anim_cfg.get("loop_rot_epsilon_deg", 1.5))
    loop_scale_eps = float(anim_cfg.get("loop_scale_epsilon", 0.001))
    allow_non_skinned = bool(anim_cfg.get("allow_non_skinned_node_anims", False))

    checks: list[dict[str, Any]] = []

    if len(animations) == 0:
        checks.append(
            _make_check(
                "ANIM_CLIPS_VALID",
                False,
                "Expected >= 1 animation clip (expect_animations=True), found 0",
                actual=0,
                limit={"min_clips": 1, "max_clips": max_clips},
            )
        )
        for rule_id in ANIM_RULE_IDS[1:]:
            checks.append(
                _make_check(
                    rule_id,
                    False,
                    "Skipped due to 0 animation clips (expect_animations=True)",
                    actual=None,
                    limit=None,
                )
            )
        return checks

    nodes = gltf_json.get("nodes") or []
    skins = gltf_json.get("skins") or []
    accessors = gltf_json.get("accessors") or []

    # 1. ANIM_CLIPS_VALID
    clip_errors: list[str] = []
    if len(animations) > max_clips:
        clip_errors.append(f"Clip count {len(animations)} exceeds max_clips={max_clips}")
    seen_clip_names: set[str] = set()
    for a_idx, anim in enumerate(animations):
        if not isinstance(anim, dict):
            clip_errors.append(f"animations[{a_idx}] is not an object")
            continue
        raw_name = anim.get("name")
        if not isinstance(raw_name, str) or not raw_name:
            clip_errors.append(f"animations[{a_idx}] missing clip name")
            cname = f"anim[{a_idx}]"
        else:
            cname = raw_name
            if not raw_name.isascii():
                clip_errors.append(f"clip '{raw_name}' is not ASCII")
            utf8_len = len(raw_name.encode("utf-8"))
            if not (1 <= utf8_len <= max_clip_name_len):
                clip_errors.append(
                    f"clip '{raw_name}' byte length {utf8_len} outside 1..{max_clip_name_len}"
                )
            if not _CLIP_NAME_RE.match(raw_name):
                clip_errors.append(f"clip '{raw_name}' is not snake_case")
            if raw_name in seen_clip_names:
                clip_errors.append(f"duplicate clip name '{raw_name}'")
            seen_clip_names.add(raw_name)

        channels = anim.get("channels") or []
        if len(channels) < 1:
            clip_errors.append(f"clip '{cname}' has 0 channels")
        seen_targets: set[tuple[Any, Any]] = set()
        for c_idx, ch in enumerate(channels):
            target = (ch.get("target") or {}) if isinstance(ch, dict) else {}
            tkey = (target.get("node"), target.get("path"))
            if tkey in seen_targets:
                clip_errors.append(
                    f"clip '{cname}' duplicate channel target (node={tkey[0]}, path={tkey[1]})"
                )
            seen_targets.add(tkey)

    checks.append(
        _make_check(
            "ANIM_CLIPS_VALID",
            len(clip_errors) == 0,
            f"{len(animations)} valid unique animation clip(s)"
            if not clip_errors
            else "; ".join(clip_errors),
            actual={"clip_count": len(animations), "errors": clip_errors},
            limit={"max_clips": max_clips, "max_clip_name_len": max_clip_name_len},
        )
    )

    # 2. ANIM_TARGETS_VALID
    target_errors: list[str] = []
    skin_joints: list[int] = []
    skin_joint_set: set[int] = set()
    if not allow_non_skinned:
        if len(skins) != 1:
            target_errors.append(
                f"Animated asset requires exactly 1 skin (found {len(skins)}) unless allow_non_skinned_node_anims=true"
            )
        else:
            skin_joints = [int(j) for j in (skins[0].get("joints") or [])]
            skin_joint_set = set(skin_joints)
            parent_of: dict[int, int] = {}
            for p_idx, node in enumerate(nodes):
                for c_idx in node.get("children") or []:
                    parent_of[int(c_idx)] = p_idx
            joint_pos: dict[int, int] = {}
            for pos, j in enumerate(skin_joints):
                joint_pos.setdefault(j, pos)
            for c_idx in skin_joints:
                p_idx = parent_of.get(c_idx)
                if p_idx is not None and p_idx in joint_pos and c_idx in joint_pos:
                    if joint_pos[p_idx] >= joint_pos[c_idx]:
                        p_name = nodes[p_idx].get("name", str(p_idx)) if 0 <= p_idx < len(nodes) else str(p_idx)
                        c_name = nodes[c_idx].get("name", str(c_idx)) if 0 <= c_idx < len(nodes) else str(c_idx)
                        target_errors.append(
                            f"topological joint order violation: parent '{p_name}' (joints[{joint_pos[p_idx]}]) "
                            f">= child '{c_name}' (joints[{joint_pos[c_idx]}])"
                        )

    for a_idx, anim in enumerate(animations):
        if not isinstance(anim, dict):
            continue
        cname = str(anim.get("name") or f"anim[{a_idx}]")
        for c_idx, ch in enumerate(anim.get("channels") or []):
            target = (ch.get("target") or {}) if isinstance(ch, dict) else {}
            t_path = target.get("path")
            t_node = target.get("node")
            if t_path not in _VALID_ANIM_PATHS:
                target_errors.append(
                    f"clip '{cname}' channel[{c_idx}] invalid target.path '{t_path}'"
                )
            if not isinstance(t_node, int) or isinstance(t_node, bool) or not (0 <= t_node < len(nodes)):
                target_errors.append(
                    f"clip '{cname}' channel[{c_idx}] invalid target.node {t_node}"
                )
            elif not allow_non_skinned and len(skins) == 1 and t_node not in skin_joint_set:
                nname = nodes[t_node].get("name", str(t_node))
                target_errors.append(
                    f"clip '{cname}' channel[{c_idx}] target node[{t_node}] ('{nname}') not in skins[0].joints"
                )

    checks.append(
        _make_check(
            "ANIM_TARGETS_VALID",
            len(target_errors) == 0,
            "All animation channels target valid skin joints and allowed paths"
            if not target_errors
            else "; ".join(target_errors),
            actual=target_errors,
            limit={"allow_non_skinned_node_anims": allow_non_skinned, "paths": sorted(_VALID_ANIM_PATHS)},
        )
    )

    # Decode cache across accessors so shared input/output buffers aren't decoded repeatedly
    decoded_cache: dict[int, list[tuple[float | int, ...]]] = {}

    def _cached_decode(acc_idx: int) -> list[tuple[float | int, ...]]:
        if acc_idx not in decoded_cache:
            decoded_cache[acc_idx] = _decode_accessor(gltf_json, bin_blob, acc_idx)
        return decoded_cache[acc_idx]

    # 3. ANIM_SAMPLERS_CLEAN & 4. ANIM_BONE_SCALE_CLEAN & 5. ANIM_LOOP_CONTINUITY
    sampler_errors: list[str] = []
    scale_errors: list[str] = []
    loop_errors: list[str] = []
    is_squash_rig = str(rig_archetype or "").strip().lower() == "squash_stretch"

    for a_idx, anim in enumerate(animations):
        if not isinstance(anim, dict):
            continue
        cname = str(anim.get("name") or f"anim[{a_idx}]")
        samplers = anim.get("samplers") or []
        channels = anim.get("channels") or []

        sampler_paths: dict[int, set[str]] = {}
        for c_idx, ch in enumerate(channels):
            if not isinstance(ch, dict):
                continue
            s_idx = ch.get("sampler")
            t_path = str((ch.get("target") or {}).get("path") or "")
            if not isinstance(s_idx, int) or isinstance(s_idx, bool) or not (0 <= s_idx < len(samplers)):
                sampler_errors.append(f"clip '{cname}' channel[{c_idx}] invalid sampler index {s_idx}")
                continue
            sampler_paths.setdefault(s_idx, set()).add(t_path)

        for s_idx, samp in enumerate(samplers):
            if not isinstance(samp, dict):
                sampler_errors.append(f"clip '{cname}' sampler[{s_idx}] is not an object")
                continue
            interp = str(samp.get("interpolation", "LINEAR")).upper()
            if interp not in allowed_interps:
                sampler_errors.append(
                    f"clip '{cname}' sampler[{s_idx}] interpolation '{interp}' not in {sorted(allowed_interps)}"
                )

            in_idx = samp.get("input")
            ts: list[float] | None = None
            if not isinstance(in_idx, int) or isinstance(in_idx, bool) or not (0 <= in_idx < len(accessors)):
                sampler_errors.append(f"clip '{cname}' sampler[{s_idx}] invalid input accessor {in_idx}")
            else:
                in_acc = accessors[in_idx]
                if in_acc.get("type") != "SCALAR":
                    sampler_errors.append(
                        f"clip '{cname}' sampler[{s_idx}] input type '{in_acc.get('type')}' != SCALAR"
                    )
                elif int(in_acc.get("componentType", 0)) != 5126:
                    sampler_errors.append(
                        f"clip '{cname}' sampler[{s_idx}] input componentType {in_acc.get('componentType')} != FLOAT (5126)"
                    )
                elif int(in_acc.get("count", 0)) < 2:
                    sampler_errors.append(
                        f"clip '{cname}' sampler[{s_idx}] input count {in_acc.get('count', 0)} < 2"
                    )
                else:
                    try:
                        ts = [float(r[0]) for r in _cached_decode(in_idx)]
                    except ValueError as exc:
                        sampler_errors.append(f"clip '{cname}' sampler[{s_idx}] input decode error: {exc}")

            if ts is not None:
                if not all(math.isfinite(t) for t in ts):
                    sampler_errors.append(f"clip '{cname}' sampler[{s_idx}] non-finite input timestamps")
                else:
                    if abs(ts[0]) > 1e-4:
                        sampler_errors.append(
                            f"clip '{cname}' sampler[{s_idx}] start timestamp {ts[0]:.6f}s != 0.0s"
                        )
                    if any(ts[k] >= ts[k + 1] for k in range(len(ts) - 1)):
                        sampler_errors.append(
                            f"clip '{cname}' sampler[{s_idx}] input timestamps not strictly monotonic"
                        )
                    dur = ts[-1]
                    if dur < min_dur - 1e-5 or dur > max_dur + 1e-5:
                        sampler_errors.append(
                            f"clip '{cname}' sampler[{s_idx}] duration {dur:.4f}s outside [{min_dur}, {max_dur}]"
                        )

            out_idx = samp.get("output")
            out_rows: list[tuple[float | int, ...]] | None = None
            if not isinstance(out_idx, int) or isinstance(out_idx, bool) or not (0 <= out_idx < len(accessors)):
                sampler_errors.append(f"clip '{cname}' sampler[{s_idx}] invalid output accessor {out_idx}")
            else:
                out_acc = accessors[out_idx]
                paths_for_s = sampler_paths.get(s_idx, set())
                if "rotation" in paths_for_s and out_acc.get("type") != "VEC4":
                    sampler_errors.append(
                        f"clip '{cname}' sampler[{s_idx}] rotation output type '{out_acc.get('type')}' != VEC4"
                    )
                if ("translation" in paths_for_s or "scale" in paths_for_s) and out_acc.get("type") != "VEC3":
                    sampler_errors.append(
                        f"clip '{cname}' sampler[{s_idx}] translation/scale output type '{out_acc.get('type')}' != VEC3"
                    )
                try:
                    out_rows = _cached_decode(out_idx)
                except ValueError as exc:
                    sampler_errors.append(f"clip '{cname}' sampler[{s_idx}] output decode error: {exc}")

            if out_rows is not None:
                if ts is not None and interp != "CUBICSPLINE" and len(out_rows) != len(ts):
                    sampler_errors.append(
                        f"clip '{cname}' sampler[{s_idx}] output count {len(out_rows)} != input count {len(ts)}"
                    )
                non_finite_out = any(
                    not math.isfinite(float(v)) for row in out_rows for v in row
                )
                if non_finite_out:
                    sampler_errors.append(f"clip '{cname}' sampler[{s_idx}] non-finite output values")
                elif "rotation" in sampler_paths.get(s_idx, set()) and out_rows and len(out_rows[0]) == 4:
                    for k_i, q in enumerate(out_rows):
                        qx, qy, qz, qw = float(q[0]), float(q[1]), float(q[2]), float(q[3])
                        qnorm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
                        if abs(qnorm - 1.0) > max_quat_norm_err:
                            sampler_errors.append(
                                f"clip '{cname}' sampler[{s_idx}] key[{k_i}] non-unit quaternion norm={qnorm:.6f}"
                            )
                            break
                    if interp == "LINEAR" and len(out_rows) >= 2:
                        for k_i in range(len(out_rows) - 1):
                            q0 = out_rows[k_i]
                            q1 = out_rows[k_i + 1]
                            dot = (
                                float(q0[0]) * float(q1[0])
                                + float(q0[1]) * float(q1[1])
                                + float(q0[2]) * float(q1[2])
                                + float(q0[3]) * float(q1[3])
                            )
                            if dot < -1e-4:
                                sampler_errors.append(
                                    f"clip '{cname}' sampler[{s_idx}] rotation hemisphere flip at key[{k_i}]->{k_i + 1} (dot={dot:.6f})"
                                )
                                break

        # Check ANIM_BONE_SCALE_CLEAN and ANIM_LOOP_CONTINUITY per channel
        meta = resolve_clip_metadata(a_idx, anim, clip_meta, manifest_data, default_fps=default_fps)
        is_loop = bool(meta["loop"])
        rm = bool(meta["root_motion"])
        rm_bone = meta.get("root_motion_bone")

        for c_idx, ch in enumerate(channels):
            if not isinstance(ch, dict):
                continue
            s_idx = ch.get("sampler")
            if not isinstance(s_idx, int) or isinstance(s_idx, bool) or not (0 <= s_idx < len(samplers)):
                continue
            out_idx = samplers[s_idx].get("output")
            if not isinstance(out_idx, int) or out_idx not in decoded_cache:
                continue
            out_rows = decoded_cache[out_idx]
            if not out_rows:
                continue

            target = ch.get("target") or {}
            t_path = target.get("path")
            t_node = target.get("node")
            nname = (
                nodes[t_node].get("name", f"node[{t_node}]")
                if isinstance(t_node, int) and 0 <= t_node < len(nodes)
                else str(t_node)
            )

            if t_path == "scale" and len(out_rows[0]) == 3:
                for k_i, sc in enumerate(out_rows):
                    sx, sy, sz = float(sc[0]), float(sc[1]), float(sc[2])
                    if not (math.isfinite(sx) and math.isfinite(sy) and math.isfinite(sz)):
                        scale_errors.append(f"clip '{cname}' node '{nname}' key[{k_i}] non-finite scale")
                        break
                    if sx * sy * sz <= 0.0:
                        scale_errors.append(
                            f"clip '{cname}' node '{nname}' key[{k_i}] non-positive scale det ({sx}, {sy}, {sz})"
                        )
                        break
                    if not is_squash_rig and (
                        abs(sx - 1.0) > max_bone_scale_err
                        or abs(sy - 1.0) > max_bone_scale_err
                        or abs(sz - 1.0) > max_bone_scale_err
                    ):
                        scale_errors.append(
                            f"clip '{cname}' node '{nname}' key[{k_i}] scale {[round(sx, 5), round(sy, 5), round(sz, 5)]} != (1,1,1)"
                        )
                        break

            if is_loop and len(out_rows) >= 2:
                v0 = out_rows[0]
                vN = out_rows[-1]
                if t_path == "translation" and len(v0) == 3 and len(vN) == 3:
                    is_rm_node = rm and (
                        (rm_bone is not None and str(nname) == str(rm_bone))
                        or (rm_bone is None and str(nname) in ("root", "hips"))
                    )
                    if is_rm_node:
                        dy = abs(float(vN[1]) - float(v0[1]))
                        if dy > loop_pos_eps:
                            loop_errors.append(
                                f"clip '{cname}' root-motion node '{nname}' Y delta {dy:.5f}m > {loop_pos_eps}m"
                            )
                    else:
                        dx = float(vN[0]) - float(v0[0])
                        dy = float(vN[1]) - float(v0[1])
                        dz = float(vN[2]) - float(v0[2])
                        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                        if dist > loop_pos_eps:
                            loop_errors.append(
                                f"clip '{cname}' node '{nname}' translation loop delta {dist:.5f}m > {loop_pos_eps}m"
                            )
                elif t_path == "rotation" and len(v0) == 4 and len(vN) == 4:
                    n0 = math.sqrt(sum(float(x) * float(x) for x in v0)) or 1.0
                    nN = math.sqrt(sum(float(x) * float(x) for x in vN)) or 1.0
                    dot_abs = abs(sum((float(a) / n0) * (float(b) / nN) for a, b in zip(v0, vN)))
                    dot_abs = min(1.0, max(0.0, dot_abs))
                    ang_deg = math.degrees(2.0 * math.acos(dot_abs))
                    if ang_deg > loop_rot_eps_deg:
                        loop_errors.append(
                            f"clip '{cname}' node '{nname}' rotation loop delta {ang_deg:.3f}deg > {loop_rot_eps_deg}deg"
                        )
                elif t_path == "scale" and len(v0) == 3 and len(vN) == 3:
                    s_err = max(abs(float(vN[k]) - float(v0[k])) for k in range(3))
                    if s_err > loop_scale_eps:
                        loop_errors.append(
                            f"clip '{cname}' node '{nname}' scale loop delta {s_err:.5f} > {loop_scale_eps}"
                        )

    checks.append(
        _make_check(
            "ANIM_SAMPLERS_CLEAN",
            len(sampler_errors) == 0,
            "All animation samplers monotonic, bounded, unit-quaternion, and hemisphere-continuous"
            if not sampler_errors
            else "; ".join(sampler_errors),
            actual=sampler_errors,
            limit={
                "allowed_interpolations": sorted(allowed_interps),
                "min_duration_sec": min_dur,
                "max_duration_sec": max_dur,
                "max_quat_norm_error": max_quat_norm_err,
            },
        )
    )
    checks.append(
        _make_check(
            "ANIM_BONE_SCALE_CLEAN",
            len(scale_errors) == 0,
            f"All animated bone scales within (1,1,1) ± {max_bone_scale_err}"
            if not scale_errors
            else "; ".join(scale_errors),
            actual=scale_errors,
            limit={"max_bone_scale_error": max_bone_scale_err, "rig_archetype": rig_archetype},
        )
    )
    checks.append(
        _make_check(
            "ANIM_LOOP_CONTINUITY",
            len(loop_errors) == 0,
            "All looping clips satisfy periodic start/end pose continuity"
            if not loop_errors
            else "; ".join(loop_errors),
            actual=loop_errors,
            limit={
                "loop_pos_epsilon_m": loop_pos_eps,
                "loop_rot_epsilon_deg": loop_rot_eps_deg,
                "loop_scale_epsilon": loop_scale_eps,
            },
        )
    )

    return checks


def check_anim_manifest_sync(
    glb_path: str | Path,
    manifest_data: dict[str, Any],
    profile: dict[str, Any],
    export_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Verify 1:1 sync between GLB animations[] and manifest.json extensions.animations[] (ANIM_MANIFEST_SYNC)."""
    glb_p = Path(glb_path)
    gltf_json, bin_blob, _, parse_err = _parse_glb_file(glb_p)
    if parse_err is not None or gltf_json is None:
        return _make_check(
            "ANIM_MANIFEST_SYNC",
            False,
            f"Cannot check manifest sync: {parse_err}",
            actual=None,
            limit=None,
        )

    anim_cfg = profile.get("animations_3d", {})
    max_clip_name_len = int(anim_cfg.get("max_clip_name_len", 31))
    glb_anims = gltf_json.get("animations") or []
    accessors = gltf_json.get("accessors") or []

    ext = manifest_data.get("extensions") if isinstance(manifest_data, dict) else None
    manifest_anims = ext.get("animations") if isinstance(ext, dict) else None

    errors: list[str] = []
    if not isinstance(manifest_anims, list):
        return _make_check(
            "ANIM_MANIFEST_SYNC",
            False,
            "manifest.extensions.animations is missing or not a list",
            actual=type(manifest_anims).__name__,
            limit=len(glb_anims),
        )

    if len(manifest_anims) != len(glb_anims):
        errors.append(
            f"manifest animations count {len(manifest_anims)} != GLB animations count {len(glb_anims)}"
        )

    exp_dir_resolved = Path(export_dir).resolve() if export_dir is not None else None

    for i in range(min(len(manifest_anims), len(glb_anims))):
        m_entry = manifest_anims[i]
        g_anim = glb_anims[i] if isinstance(glb_anims[i], dict) else {}
        if not isinstance(m_entry, dict):
            errors.append(f"manifest.extensions.animations[{i}] is not an object")
            continue

        g_name = str(g_anim.get("name") or "")
        m_name = str(m_entry.get("name") or "")
        m_idx = m_entry.get("index")
        if m_idx != i:
            errors.append(f"animations[{i}] index={m_idx} != {i}")
        if m_name != g_name:
            errors.append(f"animations[{i}] name '{m_name}' != GLB name '{g_name}'")
        elif not _CLIP_NAME_RE.match(m_name) or len(m_name.encode("utf-8")) > max_clip_name_len:
            errors.append(f"animations[{i}] invalid clip name '{m_name}'")

        # Compute GLB duration from sampler input accessors
        glb_dur = 0.0
        for samp in g_anim.get("samplers") or []:
            in_idx = samp.get("input") if isinstance(samp, dict) else None
            if isinstance(in_idx, int) and 0 <= in_idx < len(accessors):
                in_acc = accessors[in_idx]
                mx = in_acc.get("max")
                if isinstance(mx, list) and mx:
                    glb_dur = max(glb_dur, float(mx[0]))
                else:
                    try:
                        rows = _decode_accessor(gltf_json, bin_blob, in_idx)
                        if rows:
                            glb_dur = max(glb_dur, float(rows[-1][0]))
                    except ValueError:
                        pass

        try:
            m_dur = float(m_entry["duration_sec"])
            if abs(m_dur - glb_dur) > 1e-3:
                errors.append(
                    f"clip '{m_name}' duration_sec {m_dur:.6f}s != GLB duration {glb_dur:.6f}s"
                )
        except (KeyError, TypeError, ValueError):
            errors.append(f"clip '{m_name}' missing/invalid duration_sec")
            m_dur = glb_dur

        extras = g_anim.get("extras") if isinstance(g_anim.get("extras"), dict) else {}

        try:
            m_fps = float(m_entry["fps"])
            if m_fps <= 0:
                errors.append(f"clip '{m_name}' fps {m_fps} <= 0")
            elif "fps" in extras and extras["fps"] is not None:
                if abs(m_fps - float(extras["fps"])) > 1e-3:
                    errors.append(
                        f"clip '{m_name}' fps {m_fps} != GLB extras.fps {extras['fps']}"
                    )
        except (KeyError, TypeError, ValueError):
            errors.append(f"clip '{m_name}' missing/invalid fps")
            m_fps = 30.0

        try:
            m_fc = int(m_entry["frame_count"])
            if m_fc < 2:
                errors.append(f"clip '{m_name}' frame_count {m_fc} < 2")
            elif "frame_count" in extras and extras["frame_count"] is not None:
                if m_fc != int(extras["frame_count"]):
                    errors.append(
                        f"clip '{m_name}' frame_count {m_fc} != GLB extras.frame_count {extras['frame_count']}"
                    )
            else:
                expected_fc = max(2, int(round(m_dur * m_fps)) + 1)
                if abs(m_fc - expected_fc) > 1:
                    errors.append(
                        f"clip '{m_name}' frame_count {m_fc} != expected ~{expected_fc}"
                    )
        except (KeyError, TypeError, ValueError):
            errors.append(f"clip '{m_name}' missing/invalid frame_count")

        if not isinstance(m_entry.get("loop"), bool):
            errors.append(f"clip '{m_name}' missing boolean loop")
        elif "loop" in extras and extras["loop"] is not None and bool(m_entry["loop"]) != bool(extras["loop"]):
            errors.append(f"clip '{m_name}' loop={m_entry['loop']} != GLB extras.loop={extras['loop']}")

        if not isinstance(m_entry.get("root_motion"), bool):
            errors.append(f"clip '{m_name}' missing boolean root_motion")
        elif (
            "root_motion" in extras
            and extras["root_motion"] is not None
            and bool(m_entry["root_motion"]) != bool(extras["root_motion"])
        ):
            errors.append(
                f"clip '{m_name}' root_motion={m_entry['root_motion']} != GLB extras.root_motion={extras['root_motion']}"
            )

        events = m_entry.get("events")
        if not isinstance(events, list):
            errors.append(f"clip '{m_name}' events must be a list")
        else:
            for e_i, ev in enumerate(events):
                if not isinstance(ev, dict):
                    errors.append(f"clip '{m_name}' events[{e_i}] is not an object")
                    continue
                ev_name = str(ev.get("name") or "")
                if not _CLIP_NAME_RE.match(ev_name):
                    errors.append(f"clip '{m_name}' events[{e_i}] invalid name '{ev_name}'")
                try:
                    tn = float(ev["t_norm"])
                    if not (0.0 <= tn <= 1.0):
                        errors.append(f"clip '{m_name}' events[{e_i}] t_norm {tn} outside [0, 1]")
                except (KeyError, TypeError, ValueError):
                    errors.append(f"clip '{m_name}' events[{e_i}] missing/invalid t_norm")
            if isinstance(extras.get("events"), list):
                ex_events = extras["events"]
                if len(events) != len(ex_events):
                    errors.append(
                        f"clip '{m_name}' events count {len(events)} != GLB extras.events count {len(ex_events)}"
                    )

        prev_rel = m_entry.get("preview")
        if exp_dir_resolved is not None and prev_rel is not None and str(prev_rel).strip():
            prev_path = (exp_dir_resolved / str(prev_rel)).resolve()
            try:
                prev_path.relative_to(exp_dir_resolved)
                inside_dir = True
            except ValueError:
                inside_dir = False
            if not inside_dir or not prev_path.is_file():
                errors.append(f"clip '{m_name}' preview file missing: '{prev_rel}'")

    return _make_check(
        "ANIM_MANIFEST_SYNC",
        len(errors) == 0,
        f"All {len(glb_anims)} animation clip(s) synced with manifest"
        if not errors
        else "; ".join(errors),
        actual=errors,
        limit={"clip_count": len(glb_anims)},
    )


def run_gltf_checks(
    glb_path: Path,
    profile: dict[str, Any],
    category: str = "prop",
    rig_archetype: str | None = None,
    expect_animations: bool = False,
    clip_meta: Any = None,
    manifest_data: dict[str, Any] | None = None,
    export_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any] | None]:
    """Run all 5 GLTF_* checks (plus RIG_* when rigged and ANIM_* when animated) on a GLB file.

    Returns (checks, gltf_stats, parsed_json_or_none).
    """
    checks: list[dict[str, Any]] = []
    raylib_cfg = profile.get("raylib_gltf", {})
    disallow_ext = set(raylib_cfg.get("disallow_extensions", []))
    max_verts_limit = int(raylib_cfg.get("max_vertices_per_primitive", 65535))
    disallow_morphs = bool(raylib_cfg.get("disallow_morph_targets", True))
    require_embedded = bool(raylib_cfg.get("require_embedded_textures", True))

    gltf_json, bin_blob, file_bytes, binary_err = _parse_glb_file(glb_path)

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

    # ANIM_* checks (only when animations exist or expect_animations=True)
    anim_checks = _run_anim_checks(
        gltf_json,
        bin_blob,
        profile,
        rig_archetype=rig_archetype,
        expect_animations=expect_animations,
        clip_meta=clip_meta,
        manifest_data=manifest_data,
    )
    checks.extend(anim_checks)

    animations = gltf_json.get("animations") or []
    manifest_anims = ((manifest_data or {}).get("extensions") or {}).get("animations") or []
    if manifest_data is not None and (len(animations) > 0 or expect_animations or len(manifest_anims) > 0):
        checks.append(check_anim_manifest_sync(glb_path, manifest_data, profile, export_dir=export_dir))

    skins = gltf_json.get("skins") or []
    bone_count = len(skins[0].get("joints") or []) if skins else 0
    stats: dict[str, Any] = {
        "meshes": len(meshes),
        "primitives": prim_count,
        "materials": len(materials),
        "images": len(images),
        "max_vertices_per_primitive": max_verts_found,
        "file_bytes": file_bytes,
        "bone_count": bone_count,
    }
    if len(animations) > 0 or expect_animations:
        stats["clip_count"] = len(animations)
    return checks, stats, gltf_json


def validate_glb(
    glb_path: Path,
    profile_name: str = "default-lowpoly",
    asset_id: str = "",
    category: str = "prop",
    target_file: str | None = None,
    repo_root: Path | None = None,
    rig_archetype: str | None = None,
    expect_animations: bool = False,
    clip_meta: Any = None,
    manifest_data: dict[str, Any] | None = None,
    export_dir: Path | None = None,
) -> dict[str, Any]:
    profile = load_profile(profile_name, repo_root=repo_root)
    checks, stats, _ = run_gltf_checks(
        glb_path,
        profile,
        category=category,
        rig_archetype=rig_archetype,
        expect_animations=expect_animations,
        clip_meta=clip_meta,
        manifest_data=manifest_data,
        export_dir=export_dir,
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
        description="Validate a glTF 2.0 (.glb) file against Raylib container, rig, and animation rules."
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
        "--expect-animations",
        action="store_true",
        help="Require >= 1 animation clip and run ANIM_* checks even if animations[] is empty",
    )
    parser.add_argument(
        "--clip-meta",
        type=Path,
        default=None,
        help="Optional clip_meta.json or clips_meta.json for clip metadata precedence",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional manifest.json to run ANIM_MANIFEST_SYNC and read clip metadata",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write eval-metrics JSON to this path (default: print to stdout)",
    )
    args = parser.parse_args(argv)

    clip_meta_data = None
    if args.clip_meta is not None:
        if not args.clip_meta.is_file():
            print(f"error: --clip-meta file not found: {args.clip_meta}", file=sys.stderr)
            return 1
        clip_meta_data = json.loads(args.clip_meta.read_text(encoding="utf-8"))

    manifest_data = None
    export_dir = None
    if args.manifest is not None:
        if not args.manifest.is_file():
            print(f"error: --manifest file not found: {args.manifest}", file=sys.stderr)
            return 1
        manifest_data = json.loads(args.manifest.read_text(encoding="utf-8"))
        export_dir = args.manifest.resolve().parent

    result = validate_glb(
        args.glb,
        profile_name=args.profile,
        asset_id=args.asset_id,
        category=args.category,
        rig_archetype=args.rig_archetype,
        expect_animations=bool(args.expect_animations),
        clip_meta=clip_meta_data,
        manifest_data=manifest_data,
        export_dir=export_dir,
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
