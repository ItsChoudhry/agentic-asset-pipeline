#!/usr/bin/env python3
"""Verifiable 3D Geometric Precision, Rigging & Skinning Reward Oracle (3D RLVR).

Implements continuous scalar rewards (0.0-1.0) and deterministic pass/fail checks
for static 3D mesh generation, sculpting, rigging, and skinning:
  - Geometric Precision Evals (usable directly in training/generation loops):
    1. MESH_CLIPPING_INTERPENETRATION: triangle-triangle self/cross-part clipping
       (e.g., hair intersecting face geometry, limb-into-torso clipping).
    2. MESH_GEOMETRIC_DISTORTION_MANIFOLD: non-manifold edges, open boundary seams,
       degenerate faces, and extreme aspect-ratio triangle distortion.
    3. MESH_ORIENTATION_ALIGNMENT: canonical +Y up, +Z forward facing consistency,
       and bilateral X symmetry.
    4. MESH_FEATURE_PROMINENCE: dihedral curvature/relief prominence globally and
       in the character head/face zone (penalizing melted featureless surfaces).
  - SkinTokens / TokenRig (arXiv:2602.04805): 4-term GRPO rigging & skinning rewards
    (R_vj volumetric joint coverage, R_vk bone-mesh containment, R_sc skinning
    coverage/sparsity/bilateral bleed, R_mo stress-pose deformation smoothness).
  - TRELLIS.2 / O-Voxel (arXiv:2512.14692): humanoid limb/thigh separation,
    face-to-body UV texel density ratio, albedo delighting, and PBR roughness
    material spread.
  - AR3D-R1 / Hi-GRPO (arXiv:2512.10949): hierarchical coarse-to-fine stage
    reward ensembles, anti-reward-hacking gating, and group-relative advantages.

Note: `evaluate_motion_rewards` is retained solely as a legacy compatibility helper;
the animation pipeline has been deprecated into `abandoned-animation-pipeline/`.

All coordinates follow Asset Factory canonical Raylib space:
  +Y up, +Z forward, +X character-left, meters.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def _clamp01(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return float(max(0.0, min(1.0, value)))


def _make_check(
    rule_id: str,
    passed: bool,
    score: float,
    message: str,
    actual: Any = None,
    limit: Any = None,
    paper: str = "",
) -> dict[str, Any]:
    return {
        "rule_id": rule_id,
        "passed": bool(passed),
        "score": round(_clamp01(score), 4),
        "message": message,
        "actual": actual,
        "limit": limit,
        "paper": paper,
    }


def _axis_angle_rot_mat(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12 or abs(angle_rad) < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z = axis / norm
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    t = 1.0 - c
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ],
        dtype=np.float64,
    )


def _is_left_bone(name: str) -> bool:
    n = name.lower()
    return (
        n.endswith("_l")
        or n.endswith(".l")
        or n.startswith("left")
        or "_left" in n
        or "left_" in n
    )


def _is_right_bone(name: str) -> bool:
    n = name.lower()
    return (
        n.endswith("_r")
        or n.endswith(".r")
        or n.startswith("right")
        or "_right" in n
        or "right_" in n
    )


def _is_leg_bone(name: str) -> bool:
    n = name.lower()
    return any(tok in n for tok in ("thigh", "upleg", "calf", "shin", "knee", "foot", "toe", "leg"))


def _is_arm_bone(name: str) -> bool:
    n = name.lower()
    return any(
        tok in n
        for tok in ("upper_arm", "forearm", "lower_arm", "shoulder", "arm", "hand", "wrist", "finger")
    )


# ---------------------------------------------------------------------------
# 1. SkinTokens (arXiv:2602.04805) 4-Term Geometric Rigging & Skinning Oracle
# ---------------------------------------------------------------------------

def _count_posed_clipping_pairs(
    verts: np.ndarray,
    tris: np.ndarray,
    part_ids: np.ndarray | None = None,
    *,
    max_eval_tris: int = 3500,
    max_pair_tests: int = 16000,
) -> tuple[int, int, int]:
    """Count (total_clipping_pairs, cross_part_pairs, evaluated_tris) on a deformed mesh."""
    if tris.ndim != 2 or tris.shape[0] < 2 or verts.shape[0] < 3:
        return 0, 0, 0
    v = np.asarray(verts, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int32)
    mn = v.min(axis=0)
    mx = v.max(axis=0)
    ext = np.maximum(mx - mn, 1e-4)
    diag = float(np.linalg.norm(ext))
    p_ids = (
        np.asarray(part_ids, dtype=np.int32)
        if part_ids is not None and len(part_ids) == t.shape[0]
        else np.zeros(t.shape[0], dtype=np.int32)
    )
    # Spatial weld so shared seam vertices don't false-positive as clipping
    weld_eps = max(diag * 1e-4, 1e-5)
    q = np.round((v - mn) / weld_eps).astype(np.int64)
    _, inv = np.unique(q, axis=0, return_inverse=True)
    t_w = inv[t]

    v0 = v[t[:, 0]]
    v1 = v[t[:, 1]]
    v2 = v[t[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)

    if t.shape[0] > max_eval_tris:
        step = max(1, t.shape[0] // max_eval_tris)
        eval_idx = np.arange(0, t.shape[0], step, dtype=np.int32)[:max_eval_tris]
    else:
        eval_idx = np.arange(t.shape[0], dtype=np.int32)

    t_min_all = np.minimum(np.minimum(v0[eval_idx], v1[eval_idx]), v2[eval_idx])
    t_max_all = np.maximum(np.maximum(v0[eval_idx], v1[eval_idx]), v2[eval_idx])
    cell = max(diag / 26.0, 1e-3)
    b_min = np.floor((t_min_all - mn) / cell).astype(np.int32)
    b_max = np.floor((t_max_all - mn) / cell).astype(np.int32)
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for local_i in range(eval_idx.size):
        x0, y0, z0 = int(b_min[local_i, 0]), int(b_min[local_i, 1]), int(b_min[local_i, 2])
        x1, y1, z1 = min(x0 + 3, int(b_max[local_i, 0])), min(y0 + 3, int(b_max[local_i, 1])), min(z0 + 3, int(b_max[local_i, 2]))
        for bx in range(x0, x1 + 1):
            for by in range(y0, y1 + 1):
                for bz in range(z0, z1 + 1):
                    buckets.setdefault((bx, by, bz), []).append(local_i)

    tested: set[tuple[int, int]] = set()
    clipping_pairs = 0
    cross_part_pairs = 0
    pair_tests = 0
    for cell_tris in buckets.values():
        if len(cell_tris) < 2 or len(cell_tris) > 64:
            continue
        for ia in range(len(cell_tris)):
            la = cell_tris[ia]
            ga = int(eval_idx[la])
            if areas[ga] <= 1e-8:
                continue
            wa0, wa1, wa2 = int(t_w[ga, 0]), int(t_w[ga, 1]), int(t_w[ga, 2])
            for ib in range(ia + 1, len(cell_tris)):
                lb = cell_tris[ib]
                key = (la, lb) if la < lb else (lb, la)
                if key in tested:
                    continue
                tested.add(key)
                gb = int(eval_idx[lb])
                if areas[gb] <= 1e-8:
                    continue
                wb0, wb1, wb2 = int(t_w[gb, 0]), int(t_w[gb, 1]), int(t_w[gb, 2])
                if (
                    wa0 == wb0 or wa0 == wb1 or wa0 == wb2
                    or wa1 == wb0 or wa1 == wb1 or wa1 == wb2
                    or wa2 == wb0 or wa2 == wb1 or wa2 == wb2
                ):
                    continue
                if (
                    t_max_all[la, 0] < t_min_all[lb, 0] or t_max_all[lb, 0] < t_min_all[la, 0]
                    or t_max_all[la, 1] < t_min_all[lb, 1] or t_max_all[lb, 1] < t_min_all[la, 1]
                    or t_max_all[la, 2] < t_min_all[lb, 2] or t_max_all[lb, 2] < t_min_all[la, 2]
                ):
                    continue
                pair_tests += 1
                if pair_tests > max_pair_tests:
                    break
                ta_v = np.stack([v0[ga], v1[ga], v2[ga]], axis=0)
                tb_v = np.stack([v0[gb], v1[gb], v2[gb]], axis=0)
                if _triangles_clip_each_other(ta_v, tb_v):
                    clipping_pairs += 1
                    if p_ids[ga] != p_ids[gb]:
                        cross_part_pairs += 1
            if pair_tests > max_pair_tests:
                break
        if pair_tests > max_pair_tests:
            break
    return clipping_pairs, cross_part_pairs, int(eval_idx.size)


def evaluate_rig_rewards(
    verts_yup: np.ndarray,
    edges: np.ndarray,
    bone_names: Sequence[str],
    bone_heads_yup: np.ndarray,
    bone_tails_yup: np.ndarray,
    bone_parents: Sequence[int],
    joint_indices: np.ndarray,
    joint_weights: np.ndarray,
    *,
    skin_method: str | None = None,
    tris: np.ndarray | None = None,
    part_ids: np.ndarray | None = None,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute SkinTokens 4-term geometric rigging rewards and binary checks.

    Parameters
    ----------
    verts_yup : (V, 3) float array in canonical +Y up meters
    edges : (E, 2) int array of vertex index pairs
    bone_names : length-B sequence of bone names
    bone_heads_yup, bone_tails_yup : (B, 3) float arrays in canonical +Y up meters
    bone_parents : length-B sequence of parent bone indices (-1 for root)
    joint_indices : (V, K) int array of influencing bone indices (K <= 4)
    joint_weights : (V, K) float array of normalized bone weights
    skin_method : optional metadata tag (e.g. "neural_mia", "bone_heat", "analytic_fallback")
    """
    cfg = thresholds or {}
    min_containment = float(cfg.get("min_bone_containment", 0.72))
    min_coverage = float(cfg.get("min_volumetric_coverage", 0.55))
    max_bleed_ratio = float(cfg.get("max_bilateral_bleed_ratio", 0.04))
    max_stress_stretch = float(cfg.get("max_stress_stretch_p99", 2.35))
    min_head_span_ratio = float(cfg.get("min_head_bone_span_ratio", 0.35))
    max_posed_clipping_ratio = float(cfg.get("max_posed_clipping_ratio", 0.008))
    disallow_analytic_fallback = bool(cfg.get("disallow_analytic_fallback", False))

    verts = np.asarray(verts_yup, dtype=np.float64)
    heads = np.asarray(bone_heads_yup, dtype=np.float64)
    tails = np.asarray(bone_tails_yup, dtype=np.float64)
    j_idx = np.asarray(joint_indices, dtype=np.int32)
    j_wgt = np.asarray(joint_weights, dtype=np.float64)
    edge_arr = np.asarray(edges, dtype=np.int32)

    if verts.ndim != 2 or verts.shape[0] == 0 or heads.ndim != 2 or heads.shape[0] == 0:
        empty_chk = _make_check(
            "RIG_BONE_CONTAINMENT",
            False,
            0.0,
            "No vertices or bones available for RLVR rig evaluation",
            paper="SkinTokens (arXiv:2602.04805)",
        )
        return {
            "checks": [empty_chk],
            "rewards": {
                "R_vk_containment": 0.0,
                "R_vj_coverage": 0.0,
                "R_sc_sparsity_bleed": 0.0,
                "R_mo_stress_deformation": 0.0,
                "rigging_reward": 0.0,
            },
        }

    mn = verts.min(axis=0)
    mx = verts.max(axis=0)
    extent = np.maximum(mx - mn, 1e-4)
    diag = float(np.linalg.norm(extent))

    # --- R_vk: Bone-Mesh Containment ---
    # Sample 5 points along each bone segment and check both global AABB and
    # local Y-slice bounds (interpolated across empty Y-bins for coarse meshes).
    grid_res = 24
    v_norm = (verts - mn) / extent
    v_vox = np.clip((v_norm * (grid_res - 1)).astype(np.int32), 0, grid_res - 1)
    y_bins = 28
    y_idx = np.clip((v_norm[:, 1] * (y_bins - 1)).astype(np.int32), 0, y_bins - 1)
    slice_x_min = np.full(y_bins, np.nan)
    slice_x_max = np.full(y_bins, np.nan)
    slice_z_min = np.full(y_bins, np.nan)
    slice_z_max = np.full(y_bins, np.nan)
    for b in range(y_bins):
        mask = y_idx == b
        if np.any(mask):
            slice_x_min[b] = float(verts[mask, 0].min())
            slice_x_max[b] = float(verts[mask, 0].max())
            slice_z_min[b] = float(verts[mask, 2].min())
            slice_z_max[b] = float(verts[mask, 2].max())

    # Interpolate empty Y-bins so coarse low-poly limbs have valid slice envelopes
    valid_bins = np.where(np.isfinite(slice_x_min))[0]
    if valid_bins.size > 0:
        all_bins = np.arange(y_bins)
        slice_x_min = np.interp(all_bins, valid_bins, slice_x_min[valid_bins])
        slice_x_max = np.interp(all_bins, valid_bins, slice_x_max[valid_bins])
        slice_z_min = np.interp(all_bins, valid_bins, slice_z_min[valid_bins])
        slice_z_max = np.interp(all_bins, valid_bins, slice_z_max[valid_bins])

    # Include edge midpoints in surface sample cloud for coarse meshes
    pts_cloud = [verts]
    if edge_arr.ndim == 2 and edge_arr.shape[0] > 0:
        e_sample = edge_arr[:: max(1, edge_arr.shape[0] // 2048)]
        pts_cloud.append(0.5 * (verts[e_sample[:, 0]] + verts[e_sample[:, 1]]))
        pts_cloud.append(0.25 * verts[e_sample[:, 0]] + 0.75 * verts[e_sample[:, 1]])
        pts_cloud.append(0.75 * verts[e_sample[:, 0]] + 0.25 * verts[e_sample[:, 1]])
    surf_all = np.concatenate(pts_cloud, axis=0)
    max_surface_pts = 4096
    if surf_all.shape[0] > max_surface_pts:
        step = max(1, surf_all.shape[0] // max_surface_pts)
        surf_pts = surf_all[::step]
    else:
        surf_pts = surf_all

    pad_aabb = max(0.025 * diag, 0.02)
    near_tol = max(0.10 * diag, 0.08)
    t_samples = np.linspace(0.15, 0.85, 5)
    inside_count = 0
    total_samples = 0
    protruding_bones: list[str] = []

    for bi in range(heads.shape[0]):
        bname = str(bone_names[bi]) if bi < len(bone_names) else f"bone_{bi}"
        if bname.lower() in ("root", "hips_root", "armature"):
            # Ground-level root anchor is legitimately at y=0
            continue
        pts = heads[bi][None, :] * (1.0 - t_samples[:, None]) + tails[bi][None, :] * t_samples[:, None]
        bone_inside = 0
        for p in pts:
            total_samples += 1
            in_aabb = bool(np.all(p >= mn - pad_aabb) and np.all(p <= mx + pad_aabb))
            if not in_aabb:
                continue
            yb = int(np.clip(((p[1] - mn[1]) / extent[1]) * (y_bins - 1), 0, y_bins - 1))
            in_slice = (
                math.isfinite(slice_x_min[yb])
                and (slice_x_min[yb] - pad_aabb <= p[0] <= slice_x_max[yb] + pad_aabb)
                and (slice_z_min[yb] - pad_aabb <= p[2] <= slice_z_max[yb] + pad_aabb)
            )
            if in_slice:
                # Also verify sample isn't floating in empty air between legs or under arms
                dists = np.linalg.norm(surf_pts - p[None, :], axis=1)
                if float(dists.min()) <= near_tol * 2.2:
                    inside_count += 1
                    bone_inside += 1
        if bone_inside == 0:
            protruding_bones.append(bname)

    r_vk = (inside_count / float(total_samples)) if total_samples > 0 else 1.0
    chk_vk = _make_check(
        "RIG_BONE_CONTAINMENT",
        r_vk >= min_containment,
        r_vk,
        f"Bone-mesh containment R_vk={r_vk:.3f} (min {min_containment:.2f}; protruding={protruding_bones[:5]})",
        actual={"R_vk": round(r_vk, 4), "protruding_bones": protruding_bones[:10]},
        limit=min_containment,
        paper="SkinTokens (arXiv:2602.04805)",
    )

    # --- R_vj: Volumetric Joint Coverage ---
    # Measure fraction of unique occupied mesh voxels within reach radius of any bone sample
    unique_vox = np.unique(v_vox, axis=0)
    vox_centers = mn + (unique_vox.astype(np.float64) + 0.5) / float(grid_res) * extent
    bone_pts_list = []
    for bi in range(heads.shape[0]):
        for t in (0.0, 0.33, 0.67, 1.0):
            bone_pts_list.append(heads[bi] * (1.0 - t) + tails[bi] * t)
    bone_pts = np.asarray(bone_pts_list, dtype=np.float64)
    reach_radius = max(0.20 * diag, 0.14)
    # Chunked distance matrix to keep memory tiny
    covered = 0
    chunk = 512
    for s in range(0, vox_centers.shape[0], chunk):
        vc = vox_centers[s : s + chunk]
        dmat = np.linalg.norm(vc[:, None, :] - bone_pts[None, :, :], axis=2)
        covered += int(np.sum(dmat.min(axis=1) <= reach_radius))
    r_vj = covered / float(max(1, vox_centers.shape[0]))
    chk_vj = _make_check(
        "RIG_VOLUMETRIC_COVERAGE",
        r_vj >= min_coverage,
        r_vj,
        f"Volumetric joint coverage R_vj={r_vj:.3f} (min {min_coverage:.2f}, {covered}/{len(vox_centers)} voxels)",
        actual={"R_vj": round(r_vj, 4), "covered_voxels": covered, "total_voxels": int(len(vox_centers))},
        limit=min_coverage,
        paper="SkinTokens (arXiv:2602.04805)",
    )

    # --- R_sc: Skinning Coverage, Sparsity & Bilateral Bleed ---
    num_verts = verts.shape[0]
    w_sum = j_wgt.sum(axis=1)
    covered_verts_ratio = float(np.mean(w_sum > 0.95)) if num_verts > 0 else 0.0
    active_counts = np.sum(j_wgt > 1e-3, axis=1)
    # Natural sparsity prefers 1-3 dominant influences per vertex (not uniform smear across 4)
    mean_active = float(np.mean(active_counts)) if num_verts > 0 else 4.0
    sparsity_score = _clamp01(1.0 - max(0.0, mean_active - 2.6) / 2.0)

    # Bilateral leg bleed check: left leg bones pulling right-side (-X) vertices beyond midline
    mid_x = 0.5 * float(mn[0] + mx[0])
    x_margin = max(0.04 * float(extent[0]), 0.025)
    left_leg_ids = {i for i, n in enumerate(bone_names) if _is_left_bone(n) and _is_leg_bone(n)}
    right_leg_ids = {i for i, n in enumerate(bone_names) if _is_right_bone(n) and _is_leg_bone(n)}
    bleed_verts = 0
    leg_verts = 0
    if left_leg_ids and right_leg_ids:
        is_left_leg_slot = np.isin(j_idx, list(left_leg_ids))
        is_right_leg_slot = np.isin(j_idx, list(right_leg_ids))
        w_left_leg = np.sum(np.where(is_left_leg_slot, j_wgt, 0.0), axis=1)
        w_right_leg = np.sum(np.where(is_right_leg_slot, j_wgt, 0.0), axis=1)
        # Vertices belonging meaningfully to legs
        leg_mask = (w_left_leg + w_right_leg) > 0.25
        leg_verts = int(np.sum(leg_mask))
        # Determine actual +X side of left_leg bones (handles both +X=left and -X=left conventions!)
        left_mean_x = float(np.mean([heads[i, 0] for i in left_leg_ids]))
        right_mean_x = float(np.mean([heads[i, 0] for i in right_leg_ids]))
        if left_mean_x >= right_mean_x:
            # Left bones on +X side; right bones on -X side
            bad_l = (verts[:, 0] < mid_x - x_margin) & (w_left_leg > 0.15)
            bad_r = (verts[:, 0] > mid_x + x_margin) & (w_right_leg > 0.15)
        else:
            bad_l = (verts[:, 0] > mid_x + x_margin) & (w_left_leg > 0.15)
            bad_r = (verts[:, 0] < mid_x - x_margin) & (w_right_leg > 0.15)
        bleed_verts = int(np.sum(bad_l | bad_r))

    bleed_ratio = (bleed_verts / float(max(1, leg_verts))) if leg_verts > 0 else 0.0
    bleed_score = _clamp01(1.0 - bleed_ratio / max(max_bleed_ratio * 2.5, 1e-4))

    fallback_used = str(skin_method or "").strip().lower() == "analytic_fallback"
    fallback_ok = not (disallow_analytic_fallback and fallback_used)
    r_sc = _clamp01(0.40 * covered_verts_ratio + 0.20 * sparsity_score + 0.40 * bleed_score)
    if not fallback_ok:
        r_sc = min(r_sc, 0.25)

    sc_passed = (bleed_ratio <= max_bleed_ratio) and (covered_verts_ratio >= 0.99) and fallback_ok
    chk_sc = _make_check(
        "RIG_BILATERAL_BLEED",
        sc_passed,
        r_sc,
        f"Skinning R_sc={r_sc:.3f} (bleed={bleed_ratio:.4f} <= {max_bleed_ratio:.3f}, fallback={fallback_used})",
        actual={
            "R_sc": round(r_sc, 4),
            "bleed_ratio": round(bleed_ratio, 5),
            "bleed_verts": bleed_verts,
            "leg_verts": leg_verts,
            "mean_active_influences": round(mean_active, 3),
            "skin_method": skin_method,
        },
        limit={"max_bilateral_bleed_ratio": max_bleed_ratio, "disallow_analytic_fallback": disallow_analytic_fallback},
        paper="SkinTokens (arXiv:2602.04805)",
    )

    # --- R_mo: Stress-Pose LBS Deformation Smoothness ---
    # Pose arms (+75 deg Z raise) and knees (+50 deg X bend) via hierarchical LBS
    # and measure 99th-percentile edge stretch/collapse ratio.
    worst_p99 = 1.0
    pose_details: dict[str, float] = {}
    if edge_arr.ndim == 2 and edge_arr.shape[0] > 0:
        # Subsample edges for speed on high-poly meshes
        if edge_arr.shape[0] > 12000:
            estep = max(1, edge_arr.shape[0] // 12000)
            eval_edges = edge_arr[::estep]
        else:
            eval_edges = edge_arr
        rest_len = np.linalg.norm(verts[eval_edges[:, 0]] - verts[eval_edges[:, 1]], axis=1)
        valid_e = rest_len > 1e-5
        eval_edges = eval_edges[valid_e]
        rest_len = rest_len[valid_e]

        if eval_edges.shape[0] > 0:
            # Build topological order for forward kinematics
            n_bones = len(bone_names)
            parents = [int(p) if (0 <= int(p) < n_bones and int(p) != i) else -1 for i, p in enumerate(bone_parents)]
            topo: list[int] = []
            visited: set[int] = set()

            def _visit(idx: int) -> None:
                if idx in visited:
                    return
                p = parents[idx]
                if p != -1:
                    _visit(p)
                visited.add(idx)
                topo.append(idx)

            for i in range(n_bones):
                _visit(i)

            stress_specs: list[tuple[str, dict[int, tuple[np.ndarray, float]]]] = []

            # Pose 1: Arm raise + elbow bend
            rot_map_arm: dict[int, tuple[np.ndarray, float]] = {}
            for i, bname in enumerate(bone_names):
                nl = bname.lower()
                if any(k in nl for k in ("upper_arm", "upperarm", "leftarm", "rightarm")):
                    sign = 1.0 if _is_left_bone(nl) else -1.0
                    rot_map_arm[i] = (np.array([0.0, 0.0, 1.0]), math.radians(65.0 * sign))
                elif any(k in nl for k in ("forearm", "lower_arm", "lowerarm")):
                    rot_map_arm[i] = (np.array([1.0, 0.0, 0.0]), math.radians(-45.0))
            if rot_map_arm:
                stress_specs.append(("arm_raise", rot_map_arm))

            # Pose 2: Stride leg bend
            rot_map_leg: dict[int, tuple[np.ndarray, float]] = {}
            for i, bname in enumerate(bone_names):
                nl = bname.lower()
                if any(k in nl for k in ("thigh", "upleg")):
                    sign = 1.0 if _is_left_bone(nl) else -0.5
                    rot_map_leg[i] = (np.array([1.0, 0.0, 0.0]), math.radians(-45.0 * sign))
                elif any(k in nl for k in ("calf", "shin", "leg")) and not any(
                    k in nl for k in ("thigh", "upleg")
                ):
                    rot_map_leg[i] = (np.array([1.0, 0.0, 0.0]), math.radians(50.0))
            if rot_map_leg:
                stress_specs.append(("stride_bend", rot_map_leg))

            # Pose 3: Deep squat (catches closed skirt / thigh poke-through)
            rot_map_squat: dict[int, tuple[np.ndarray, float]] = {}
            for i, bname in enumerate(bone_names):
                nl = bname.lower()
                if any(k in nl for k in ("thigh", "upleg")):
                    rot_map_squat[i] = (np.array([1.0, 0.0, 0.0]), math.radians(-70.0))
                elif any(k in nl for k in ("calf", "shin", "leg")) and not any(
                    k in nl for k in ("thigh", "upleg")
                ):
                    rot_map_squat[i] = (np.array([1.0, 0.0, 0.0]), math.radians(75.0))
            if rot_map_squat:
                stress_specs.append(("deep_squat", rot_map_squat))

            # Pose 4: Torso twist (catches inner-tunic / layered breastplate poke-through)
            rot_map_twist: dict[int, tuple[np.ndarray, float]] = {}
            for i, bname in enumerate(bone_names):
                nl = bname.lower()
                if nl in ("spine", "spine1", "spine_01"):
                    rot_map_twist[i] = (np.array([0.0, 1.0, 0.0]), math.radians(22.0))
                elif nl in ("chest", "spine2", "upper_chest", "spine_02"):
                    rot_map_twist[i] = (np.array([0.0, 1.0, 0.0]), math.radians(23.0))
            if rot_map_twist:
                stress_specs.append(("torso_twist", rot_map_twist))

            # Fallback single-chain pose for generic non-humanoid rigs (hinges, tails, chests)
            if not stress_specs and n_bones >= 2:
                non_roots = [i for i in range(n_bones) if parents[i] != -1]
                if non_roots:
                    stress_specs.append(
                        ("generic_bend", {non_roots[0]: (np.array([1.0, 0.0, 0.0]), math.radians(40.0))})
                    )

            posed_clip_worst_ratio = 0.0
            posed_clip_worst_pose = "none"
            posed_clip_details: dict[str, dict[str, Any]] = {}
            tris_arr = np.asarray(tris, dtype=np.int32) if tris is not None else None
            has_tris = tris_arr is not None and tris_arr.ndim == 2 and tris_arr.shape[0] >= 2

            for pose_name, local_rots in stress_specs:
                world_mats = [np.eye(4, dtype=np.float64) for _ in range(n_bones)]
                for bi in topo:
                    p = parents[bi]
                    parent_m = world_mats[p] if p != -1 else np.eye(4, dtype=np.float64)
                    if bi in local_rots:
                        ax, ang = local_rots[bi]
                        R = _axis_angle_rot_mat(ax, ang)
                        pivot = heads[bi]
                        # Delta transform rotating around rest joint pivot
                        M_loc = np.eye(4, dtype=np.float64)
                        M_loc[:3, :3] = R
                        M_loc[:3, 3] = pivot - R @ pivot
                        world_mats[bi] = parent_m @ M_loc
                    else:
                        world_mats[bi] = parent_m

                w_mats = np.stack(world_mats, axis=0)  # (B, 4, 4)

                # Apply Linear Blend Skinning to all vertices when posed clipping is evaluated,
                # otherwise only to eval_edges vertices
                if has_tris:
                    j_all = np.clip(j_idx, 0, n_bones - 1)
                    v_h_all = np.concatenate([verts, np.ones((verts.shape[0], 1), dtype=np.float64)], axis=1)
                    deformed_all = np.zeros_like(verts)
                    for k in range(j_all.shape[1]):
                        wk = j_wgt[:, k : k + 1]
                        if np.max(wk) <= 1e-6:
                            continue
                        mk = w_mats[j_all[:, k]]
                        deformed_all += wk * np.einsum("nij,nj->ni", mk, v_h_all)[:, :3]
                    def_len = np.linalg.norm(
                        deformed_all[eval_edges[:, 0]] - deformed_all[eval_edges[:, 1]], axis=1
                    )
                    c_pairs, c_cross, c_eval = _count_posed_clipping_pairs(
                        deformed_all, tris_arr, part_ids=part_ids
                    )
                    c_ratio = c_cross / float(max(1, c_eval))
                    posed_clip_details[pose_name] = {
                        "cross_part_pairs": c_cross,
                        "total_pairs": c_pairs,
                        "ratio": round(c_ratio, 6),
                    }
                    if c_ratio > posed_clip_worst_ratio:
                        posed_clip_worst_ratio = c_ratio
                        posed_clip_worst_pose = pose_name
                else:
                    used_v = np.unique(eval_edges)
                    v_sub = verts[used_v]
                    j_sub = np.clip(j_idx[used_v], 0, n_bones - 1)
                    w_sub = j_wgt[used_v]
                    v_h = np.concatenate([v_sub, np.ones((v_sub.shape[0], 1), dtype=np.float64)], axis=1)
                    deformed = np.zeros_like(v_sub)
                    for k in range(j_sub.shape[1]):
                        wk = w_sub[:, k : k + 1]
                        if np.max(wk) <= 1e-6:
                            continue
                        mk = w_mats[j_sub[:, k]]  # (U, 4, 4)
                        transformed = np.einsum("nij,nj->ni", mk, v_h)[:, :3]
                        deformed += wk * transformed

                    inv_map = np.empty(verts.shape[0], dtype=np.int32)
                    inv_map[used_v] = np.arange(used_v.shape[0], dtype=np.int32)
                    e0 = inv_map[eval_edges[:, 0]]
                    e1 = inv_map[eval_edges[:, 1]]
                    def_len = np.linalg.norm(deformed[e0] - deformed[e1], axis=1)
                ratios = np.maximum(def_len / rest_len, rest_len / np.maximum(def_len, 1e-5))
                p99 = float(np.percentile(ratios, 99.0))
                pose_details[pose_name] = round(p99, 4)
                worst_p99 = max(worst_p99, p99)

    # Map p99 edge stretch ratio to [0, 1]: 1.0 -> 1.0, max_stress_stretch -> 0.5, 4.0+ -> 0.0
    r_mo = _clamp01(1.0 - max(0.0, worst_p99 - 1.15) / max(max_stress_stretch * 1.1, 1.0))
    chk_mo = _make_check(
        "RIG_STRESS_DEFORMATION",
        worst_p99 <= max_stress_stretch,
        r_mo,
        f"Stress-pose LBS p99 stretch={worst_p99:.3f}x <= {max_stress_stretch:.2f}x (R_mo={r_mo:.3f})",
        actual={"R_mo": round(r_mo, 4), "worst_p99_stretch": round(worst_p99, 4), "poses": pose_details},
        limit=max_stress_stretch,
        paper="SkinTokens (arXiv:2602.04805)",
    )

    rig_checks = [chk_vk, chk_vj, chk_sc, chk_mo]
    rig_rewards_out: dict[str, Any] = {
        "R_vk_containment": round(r_vk, 4),
        "R_vj_coverage": round(r_vj, 4),
        "R_sc_sparsity_bleed": round(r_sc, 4),
        "R_mo_stress_deformation": round(r_mo, 4),
    }

    # --- RIG_HEAD_BONE_SPAN: Head bone must meaningfully span the cranium/helmet ---
    head_indices = [i for i, n in enumerate(bone_names) if str(n).lower() == "head"]
    if head_indices:
        hi = head_indices[0]
        h_len = float(np.linalg.norm(tails[hi] - heads[hi]))
        head_y0 = float(heads[hi, 1])
        crown_span = max(float(mx[1]) - head_y0, 0.05)
        span_ratio = h_len / crown_span
        head_ok = span_ratio >= min_head_span_ratio
        r_head = _clamp01(span_ratio / max(min_head_span_ratio, 1e-4))
        rig_checks.append(
            _make_check(
                "RIG_HEAD_BONE_SPAN",
                head_ok,
                r_head,
                f"Head bone span={h_len:.3f}m / crown={crown_span:.3f}m ({span_ratio:.2f} >= {min_head_span_ratio:.2f})",
                actual={
                    "head_bone_length_m": round(h_len, 4),
                    "crown_height_m": round(crown_span, 4),
                    "span_ratio": round(span_ratio, 4),
                },
                limit=min_head_span_ratio,
                paper="SkinTokens (arXiv:2602.04805) / Chibi Rig QA",
            )
        )
        rig_rewards_out["R_head_bone_span"] = round(r_head, 4)

    # --- RIG_STRESS_CLIPPING: Posed cross-part poke-through / skirt & armor clipping ---
    if tris is not None and np.asarray(tris).ndim == 2 and np.asarray(tris).shape[0] >= 2 and edge_arr.ndim == 2 and edge_arr.shape[0] > 0:
        clip_ok = posed_clip_worst_ratio <= max_posed_clipping_ratio
        r_pclip = _clamp01(1.0 - posed_clip_worst_ratio / max(max_posed_clipping_ratio * 2.5, 0.005))
        rig_checks.append(
            _make_check(
                "RIG_STRESS_CLIPPING",
                clip_ok,
                r_pclip,
                f"Posed stress cross-part clipping={posed_clip_worst_ratio:.5f} <= {max_posed_clipping_ratio:.4f} (worst={posed_clip_worst_pose})",
                actual={
                    "worst_ratio": round(posed_clip_worst_ratio, 6),
                    "worst_pose": posed_clip_worst_pose,
                    "poses": posed_clip_details,
                },
                limit=max_posed_clipping_ratio,
                paper="Static 3D Rigging / Stress-Pose Poke-Through Oracle",
            )
        )
        rig_rewards_out["R_posed_clipping"] = round(r_pclip, 4)
        rigging_reward = _clamp01(0.20 * r_vk + 0.15 * r_vj + 0.25 * r_sc + 0.20 * r_mo + 0.20 * r_pclip)
    else:
        rigging_reward = _clamp01(0.25 * r_vk + 0.20 * r_vj + 0.30 * r_sc + 0.25 * r_mo)

    rig_rewards_out["rigging_reward"] = round(rigging_reward, 4)
    return {
        "checks": rig_checks,
        "rewards": rig_rewards_out,
    }


# ---------------------------------------------------------------------------
# 2. HY-Motion 1.0 (arXiv:2512.23464) & GVHMR (arXiv:2409.06662) Motion Oracle
# ---------------------------------------------------------------------------

def evaluate_motion_rewards(
    joint_tracks_yup: dict[str, np.ndarray],
    fps: float,
    *,
    foot_names: Sequence[str] | None = None,
    grip_pairs: Sequence[tuple[str, str]] | None = None,
    joint_angles_deg: dict[str, np.ndarray] | None = None,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute HY-Motion 1.0 / GVHMR physical plausibility rewards & checks.

    Parameters
    ----------
    joint_tracks_yup : dict[joint_name, (T, 3) float array in canonical +Y up meters]
    fps : frames per second
    foot_names : optional explicit foot joint names (auto-detected if None)
    grip_pairs : optional list of (hand_joint_name, target_socket_track_name) for 2H weapon lock
    joint_angles_deg : optional dict[joint_name, (T,) float array of hinge angle in deg]
    """
    cfg = thresholds or {}
    contact_y_m = float(cfg.get("foot_contact_height_m", 0.06))
    contact_vy_mps = float(cfg.get("foot_contact_vy_mps", 0.35))
    max_foot_skate_mps = float(cfg.get("max_foot_skate_mps", 0.35))
    max_gpen_m = float(cfg.get("max_ground_penetration_m", 0.03))
    max_jerk_mps3 = float(cfg.get("max_jerk_mps3", 180.0))
    max_grip_err_m = float(cfg.get("max_grip_lock_error_m", 0.08))

    dt = 1.0 / max(float(fps), 1.0)
    checks: list[dict[str, Any]] = []

    if foot_names is None:
        detected_feet = [
            name
            for name in joint_tracks_yup
            if any(tok in name.lower() for tok in ("foot", "ankle", "toe"))
        ]
    else:
        detected_feet = [n for n in foot_names if n in joint_tracks_yup]

    # --- A. Foot Skating (v_slip) & Ground Penetration (v_gpen) ---
    slip_speeds: list[float] = []
    pen_depths: list[float] = []
    per_foot_stats: dict[str, dict[str, float]] = {}

    for fname in detected_feet:
        pos = np.asarray(joint_tracks_yup[fname], dtype=np.float64)
        if pos.ndim != 2 or pos.shape[0] < 2:
            continue
        ys = pos[:, 1]
        pens = np.maximum(0.0, -ys)
        pen_depths.extend(pens.tolist())

        # Contact mask: low height and small vertical velocity
        vel = (pos[1:] - pos[:-1]) / dt
        vy = np.abs(vel[:, 1])
        y_mid = 0.5 * (ys[1:] + ys[:-1])
        contact = (y_mid <= contact_y_m) & (vy <= contact_vy_mps)
        xz_speed = np.linalg.norm(vel[:, [0, 2]], axis=1)
        if np.any(contact):
            c_slips = xz_speed[contact]
            slip_speeds.extend(c_slips.tolist())
            per_foot_stats[fname] = {
                "mean_slip_mps": round(float(np.mean(c_slips)), 4),
                "max_slip_mps": round(float(np.max(c_slips)), 4),
                "contact_frames": int(np.sum(contact)),
                "max_pen_m": round(float(np.max(pens)), 4),
            }
        else:
            per_foot_stats[fname] = {
                "mean_slip_mps": 0.0,
                "max_slip_mps": 0.0,
                "contact_frames": 0,
                "max_pen_m": round(float(np.max(pens)), 4),
            }

    # If no explicit foot tracks, still measure global min-y penetration across all joints
    if not pen_depths:
        for pos in joint_tracks_yup.values():
            arr = np.asarray(pos, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[0] > 0:
                pen_depths.extend(np.maximum(0.0, -arr[:, 1]).tolist())

    mean_slip = float(np.mean(slip_speeds)) if slip_speeds else 0.0
    max_pen = float(np.max(pen_depths)) if pen_depths else 0.0
    r_slip = float(math.exp(-2.2 * mean_slip))
    r_gpen = _clamp01(1.0 - max_pen / max(max_gpen_m * 2.0, 1e-4))

    checks.append(
        _make_check(
            "ANIM_FOOT_SKATING",
            mean_slip <= max_foot_skate_mps,
            r_slip,
            f"Foot skating v_slip={mean_slip:.4f} m/s <= {max_foot_skate_mps:.3f} m/s (score={r_slip:.3f})",
            actual={"mean_slip_mps": round(mean_slip, 4), "feet": per_foot_stats},
            limit=max_foot_skate_mps,
            paper="HY-Motion 1.0 (arXiv:2512.23464) / GVHMR (arXiv:2409.06662)",
        )
    )
    checks.append(
        _make_check(
            "ANIM_GROUND_PENETRATION",
            max_pen <= max_gpen_m,
            r_gpen,
            f"Ground penetration max v_gpen={max_pen:.4f} m <= {max_gpen_m:.3f} m (score={r_gpen:.3f})",
            actual={"max_penetration_m": round(max_pen, 4)},
            limit=max_gpen_m,
            paper="HY-Motion 1.0 (arXiv:2512.23464)",
        )
    )

    # --- B. 3rd-Derivative Jerk Smoothness ---
    # Track worst-joint 98th percentile jerk so a single snapping/popping limb is never hidden
    jerk_vals: list[float] = []
    worst_jerk_joint = ""
    worst_jerk_val = 0.0
    for name, pos_raw in joint_tracks_yup.items():
        pos = np.asarray(pos_raw, dtype=np.float64)
        if pos.ndim != 2 or pos.shape[0] < 4:
            continue
        jerk = np.diff(pos, n=3, axis=0) / (dt ** 3)
        j_mag = np.linalg.norm(jerk, axis=1)
        j_p98 = float(np.percentile(j_mag, 98.0))
        jerk_vals.append(j_p98)
        if j_p98 > worst_jerk_val:
            worst_jerk_val = j_p98
            worst_jerk_joint = name

    p98_jerk = worst_jerk_val if jerk_vals else 0.0
    r_jerk = float(math.exp(-max(0.0, p98_jerk - 20.0) / max(max_jerk_mps3, 1.0)))
    checks.append(
        _make_check(
            "ANIM_JERK_SMOOTHNESS",
            p98_jerk <= max_jerk_mps3,
            r_jerk,
            f"Worst-joint p98 jerk={p98_jerk:.2f} m/s^3 ({worst_jerk_joint}) <= {max_jerk_mps3:.1f} (score={r_jerk:.3f})",
            actual={"worst_p98_jerk_mps3": round(p98_jerk, 3), "worst_joint": worst_jerk_joint},
            limit=max_jerk_mps3,
            paper="GVHMR (arXiv:2409.06662)",
        )
    )

    # --- C. Biomechanical Joint Limits (v_lim) ---
    lim_violations = 0
    lim_total = 0
    lim_details: dict[str, float] = {}
    if joint_angles_deg:
        for jname, angs_raw in joint_angles_deg.items():
            angs = np.asarray(angs_raw, dtype=np.float64)
            if angs.size == 0:
                continue
            nl = jname.lower()
            if any(k in nl for k in ("knee", "calf", "shin")):
                lo, hi = -10.0, 155.0
            elif any(k in nl for k in ("elbow", "forearm")):
                lo, hi = -10.0, 160.0
            elif "neck" in nl or "head" in nl:
                lo, hi = -85.0, 85.0
            else:
                lo, hi = -175.0, 175.0
            bad = int(np.sum((angs < lo) | (angs > hi)))
            lim_violations += bad
            lim_total += int(angs.size)
            if bad > 0:
                lim_details[jname] = round(bad / float(angs.size), 4)
    v_lim = (lim_violations / float(max(1, lim_total))) if lim_total > 0 else 0.0
    r_lim = _clamp01(1.0 - v_lim * 4.0)
    checks.append(
        _make_check(
            "ANIM_JOINT_LIMITS",
            v_lim <= 0.02,
            r_lim,
            f"Joint limit violation ratio v_lim={v_lim:.4f} <= 0.02 (score={r_lim:.3f})",
            actual={"violation_ratio": round(v_lim, 4), "violating_joints": lim_details},
            limit=0.02,
            paper="HY-Motion 1.0 (arXiv:2512.23464)",
        )
    )

    # --- D. Optional Two-Handed Weapon Grip Lock ---
    r_grip = 1.0
    if grip_pairs:
        grip_errs: list[float] = []
        for hand_name, target_name in grip_pairs:
            if hand_name in joint_tracks_yup and target_name in joint_tracks_yup:
                h_pos = np.asarray(joint_tracks_yup[hand_name], dtype=np.float64)
                t_pos = np.asarray(joint_tracks_yup[target_name], dtype=np.float64)
                n = min(h_pos.shape[0], t_pos.shape[0])
                if n > 0:
                    d = np.linalg.norm(h_pos[:n] - t_pos[:n], axis=1)
                    grip_errs.extend(d.tolist())
        max_grip = float(np.max(grip_errs)) if grip_errs else 0.0
        r_grip = _clamp01(1.0 - max_grip / max(max_grip_err_m * 2.5, 1e-4))
        checks.append(
            _make_check(
                "ANIM_GRIP_LOCK",
                max_grip <= max_grip_err_m,
                r_grip,
                f"Two-handed grip lock max error={max_grip:.4f} m <= {max_grip_err_m:.3f} m",
                actual={"max_grip_error_m": round(max_grip, 4)},
                limit=max_grip_err_m,
                paper="Asset Factory Weapon Combat QA",
            )
        )

    motion_reward = _clamp01(
        0.35 * r_slip + 0.25 * r_gpen + 0.20 * r_jerk + 0.10 * r_lim + 0.10 * r_grip
    )
    return {
        "checks": checks,
        "rewards": {
            "R_foot_skating": round(r_slip, 4),
            "R_ground_penetration": round(r_gpen, 4),
            "R_jerk_smoothness": round(r_jerk, 4),
            "R_joint_limits": round(r_lim, 4),
            "R_grip_lock": round(r_grip, 4),
            "motion_reward": round(motion_reward, 4),
        },
    }


# ---------------------------------------------------------------------------
# 2B. Static 3D Geometric Precision Evals (Training & Validation Loop Oracle)
#     - Mesh Clipping (hair-into-face / cross-part / self-intersection)
#     - Geometric Distortion & Non-Manifold Topology
#     - Model Orientation Alignment (+Y up, +Z forward, bilateral symmetry)
#     - Feature Definition Prominence (dihedral relief + hero face detail)
# ---------------------------------------------------------------------------

def _segment_intersects_tri_interior(
    p0: np.ndarray,
    p1: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    eps: float = 1e-7,
    margin: float = 0.02,
) -> bool:
    """Exact Moller-Trumbore check for segment (p0->p1) piercing triangle interior."""
    d = p1 - p0
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(d, e2)
    a = float(np.dot(e1, h))
    if abs(a) < eps:
        return False
    f = 1.0 / a
    s = p0 - v0
    u = f * float(np.dot(s, h))
    if u <= margin or u >= 1.0 - margin:
        return False
    q = np.cross(s, e1)
    v = f * float(np.dot(d, q))
    if v <= margin or (u + v) >= 1.0 - margin:
        return False
    t = f * float(np.dot(e2, q))
    return margin < t < (1.0 - margin)


def _triangles_clip_each_other(
    ta_verts: np.ndarray,
    tb_verts: np.ndarray,
) -> bool:
    """Return True if any edge of ta pierces tb's interior or vice versa."""
    a0, a1, a2 = ta_verts[0], ta_verts[1], ta_verts[2]
    b0, b1, b2 = tb_verts[0], tb_verts[1], tb_verts[2]
    for p0, p1 in ((a0, a1), (a1, a2), (a2, a0)):
        if _segment_intersects_tri_interior(p0, p1, b0, b1, b2):
            return True
    for p0, p1 in ((b0, b1), (b1, b2), (b2, b0)):
        if _segment_intersects_tri_interior(p0, p1, a0, a1, a2):
            return True
    return False


def evaluate_geometric_precision_rewards(
    verts_yup: np.ndarray,
    tris: np.ndarray,
    *,
    category: str = "object",
    rig_archetype: str | None = None,
    part_ids: np.ndarray | None = None,
    symmetry_mode: str | None = None,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate static 3D geometric precision for training loops & deterministic QA.

    Penalizes:
      1. Mesh clipping (MESH_CLIPPING_INTERPENETRATION): hair/accessories piercing
         face geometry or self-intersecting sub-meshes.
      2. Geometric distortion & non-manifold meshes (MESH_GEOMETRIC_DISTORTION_MANIFOLD):
         non-manifold edges (>2 faces), open holes, degenerate & extreme sliver faces.
      3. Model orientation alignment (MESH_ORIENTATION_ALIGNMENT): upright +Y up,
         front-facing +Z forward, centered bilateral X symmetry.
      4. Feature definition prominence (MESH_FEATURE_PROMINENCE): dihedral relief
         globally and in the head/face hero band so melted/blobby sculpts fail.
    """
    cfg = thresholds or {}
    max_clipping_ratio = float(cfg.get("max_clipping_ratio", 0.005))
    max_face_clipping_pairs = int(cfg.get("max_face_clipping_pairs", 0))
    max_non_manifold_ratio = float(cfg.get("max_non_manifold_edge_ratio", 0.005))
    max_open_boundary_ratio = float(cfg.get("max_open_boundary_edge_ratio", 0.015))
    max_distortion_ratio = float(cfg.get("max_distortion_ratio", 0.02))
    max_aspect_ratio = float(cfg.get("max_triangle_aspect_ratio", 12.0))
    min_orientation = float(cfg.get("min_orientation_alignment", 0.72))
    min_feature_prominence = float(cfg.get("min_feature_prominence", 0.40))

    verts = np.asarray(verts_yup, dtype=np.float64)
    tri_arr = np.asarray(tris, dtype=np.int32)
    cat_l = str(category).strip().lower()
    if cat_l == "prop":
        cat_l = "object"
    is_char = cat_l == "character" and str(rig_archetype or "humanoid").lower() in (
        "", "none", "humanoid", "humanoid_biped", "biped"
    )
    eff_sym = str(symmetry_mode or ("bilateral_x" if is_char else "none")).lower()

    if verts.ndim != 2 or verts.shape[0] < 3 or tri_arr.ndim != 2 or tri_arr.shape[0] == 0:
        empty_checks = [
            _make_check(rid, False, 0.0, "Empty or invalid mesh for geometric precision eval")
            for rid in (
                "MESH_CLIPPING_INTERPENETRATION",
                "MESH_GEOMETRIC_DISTORTION_MANIFOLD",
                "MESH_ORIENTATION_ALIGNMENT",
                "MESH_FEATURE_PROMINENCE",
            )
        ]
        return {
            "checks": empty_checks,
            "rewards": {
                "R_clipping": 0.0,
                "R_manifold_distortion": 0.0,
                "R_orientation": 0.0,
                "R_feature_prominence": 0.0,
                "geometric_precision_reward": 0.0,
            },
        }

    mn = verts.min(axis=0)
    mx = verts.max(axis=0)
    extent = np.maximum(mx - mn, 1e-6)
    h_y = float(extent[1])
    w_x = float(extent[0])
    d_z = float(extent[2])
    mid_x = 0.5 * float(mn[0] + mx[0])

    v0 = verts[tri_arr[:, 0]]
    v1 = verts[tri_arr[:, 1]]
    v2 = verts[tri_arr[:, 2]]
    e01 = v1 - v0
    e12 = v2 - v1
    e20 = v0 - v2
    cross = np.cross(e01, v2 - v0)
    cross_norm = np.linalg.norm(cross, axis=1)
    areas = 0.5 * cross_norm
    tri_normals = cross / np.maximum(cross_norm[:, None], 1e-12)
    tri_centers = (v0 + v1 + v2) / 3.0

    # Weld vertices (0.1mm grid) so UV splits never look like open edges or disjoint triangles
    q_verts = np.round(verts * 10000.0).astype(np.int64)
    _, inv_v = np.unique(q_verts, axis=0, return_inverse=True)
    t_w = inv_v[tri_arr]

    # --- 1. MESH_CLIPPING_INTERPENETRATION ---
    # Spatial hash AABB binning + exact Moller-Trumbore triangle interior intersection
    n_tris = tri_arr.shape[0]
    p_ids = (
        np.asarray(part_ids, dtype=np.int32).reshape(-1)
        if (part_ids is not None and len(part_ids) == n_tris)
        else np.zeros(n_tris, dtype=np.int32)
    )
    # Chibi characters (wide aspect ratio) have faces/ears starting around 60% height; tall humanoids at 76%
    face_y_frac = 0.60 if (is_char and (w_x / max(h_y, 1e-4)) > 0.65) else 0.76
    face_y_cut = float(mn[1] + face_y_frac * h_y)
    in_face_band = tri_centers[:, 1] >= face_y_cut

    max_eval_tris = 5000
    if n_tris > max_eval_tris:
        if is_char and np.any(in_face_band):
            face_idx = np.where(in_face_band)[0]
            other_idx = np.where(~in_face_band)[0]
            keep_face = face_idx[:: max(1, face_idx.size // 3000)]
            rem = max(500, max_eval_tris - keep_face.size)
            keep_other = other_idx[:: max(1, other_idx.size // rem)] if other_idx.size > 0 else np.array([], dtype=np.int32)
            eval_idx = np.concatenate([keep_face, keep_other])
        else:
            eval_idx = np.arange(0, n_tris, max(1, n_tris // max_eval_tris))
    else:
        eval_idx = np.arange(n_tris)

    l01 = np.linalg.norm(e01, axis=1)
    l12 = np.linalg.norm(e12, axis=1)
    l20 = np.linalg.norm(e20, axis=1)
    med_edge = float(np.median(l01[l01 > 1e-6])) if np.any(l01 > 1e-6) else float(np.linalg.norm(extent) * 0.05)
    cell_size = max(med_edge * 2.5, float(np.linalg.norm(extent)) / 40.0, 1e-3)

    t_min_all = np.minimum(np.minimum(v0[eval_idx], v1[eval_idx]), v2[eval_idx])
    t_max_all = np.maximum(np.maximum(v0[eval_idx], v1[eval_idx]), v2[eval_idx])
    c_min = np.floor((t_min_all - mn) / cell_size).astype(np.int32)
    c_max = np.floor((t_max_all - mn) / cell_size).astype(np.int32)

    buckets: dict[tuple[int, int, int], list[int]] = {}
    for local_i in range(eval_idx.size):
        x0, y0, z0 = int(c_min[local_i, 0]), int(c_min[local_i, 1]), int(c_min[local_i, 2])
        x1, y1, z1 = int(c_max[local_i, 0]), int(c_max[local_i, 1]), int(c_max[local_i, 2])
        # Cap giant spanning triangles to at most 4x4x4 cells to keep runtime O(N)
        if (x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1) > 64:
            cx_b = (x0 + x1) // 2
            cy_b = (y0 + y1) // 2
            cz_b = (z0 + z1) // 2
            x0, x1 = cx_b - 1, cx_b + 1
            y0, y1 = cy_b - 1, cy_b + 1
            z0, z1 = cz_b - 1, cz_b + 1
        for bx in range(x0, x1 + 1):
            for by in range(y0, y1 + 1):
                for bz in range(z0, z1 + 1):
                    buckets.setdefault((bx, by, bz), []).append(local_i)

    tested_pairs: set[tuple[int, int]] = set()
    clipping_pairs = 0
    cross_part_pairs = 0
    face_clipping_pairs = 0
    max_pair_tests = 25000
    pair_tests = 0

    for cell_tris in buckets.values():
        if len(cell_tris) < 2 or len(cell_tris) > 64:
            continue
        for ia in range(len(cell_tris)):
            la = cell_tris[ia]
            ga = int(eval_idx[la])
            if areas[ga] <= 1e-8:
                continue
            wa0, wa1, wa2 = int(t_w[ga, 0]), int(t_w[ga, 1]), int(t_w[ga, 2])
            for ib in range(ia + 1, len(cell_tris)):
                lb = cell_tris[ib]
                pair_key = (la, lb) if la < lb else (lb, la)
                if pair_key in tested_pairs:
                    continue
                tested_pairs.add(pair_key)
                gb = int(eval_idx[lb])
                if areas[gb] <= 1e-8:
                    continue
                # Skip adjacent triangles sharing any welded vertex
                wb0, wb1, wb2 = int(t_w[gb, 0]), int(t_w[gb, 1]), int(t_w[gb, 2])
                if (
                    wa0 == wb0 or wa0 == wb1 or wa0 == wb2
                    or wa1 == wb0 or wa1 == wb1 or wa1 == wb2
                    or wa2 == wb0 or wa2 == wb1 or wa2 == wb2
                ):
                    continue
                # Fast AABB overlap reject
                if (
                    t_max_all[la, 0] < t_min_all[lb, 0] or t_max_all[lb, 0] < t_min_all[la, 0]
                    or t_max_all[la, 1] < t_min_all[lb, 1] or t_max_all[lb, 1] < t_min_all[la, 1]
                    or t_max_all[la, 2] < t_min_all[lb, 2] or t_max_all[lb, 2] < t_min_all[la, 2]
                ):
                    continue
                pair_tests += 1
                if pair_tests > max_pair_tests:
                    break
                ta_v = np.stack([v0[ga], v1[ga], v2[ga]], axis=0)
                tb_v = np.stack([v0[gb], v1[gb], v2[gb]], axis=0)
                if _triangles_clip_each_other(ta_v, tb_v):
                    clipping_pairs += 1
                    if p_ids[ga] != p_ids[gb]:
                        cross_part_pairs += 1
                    if is_char and (in_face_band[ga] or in_face_band[gb]):
                        face_clipping_pairs += 1
            if pair_tests > max_pair_tests:
                break
        if pair_tests > max_pair_tests:
            break

    clipping_ratio = clipping_pairs / float(max(1, eval_idx.size))
    face_clip_ok = (not is_char) or (face_clipping_pairs <= max_face_clipping_pairs)
    clip_ok = (clipping_ratio <= max_clipping_ratio) and face_clip_ok
    r_clip = _clamp01(1.0 - clipping_ratio / max(max_clipping_ratio * 2.5, 0.005))
    if not face_clip_ok:
        r_clip = min(r_clip, _clamp01(0.4 - 0.1 * face_clipping_pairs))
    chk_clip = _make_check(
        "MESH_CLIPPING_INTERPENETRATION",
        clip_ok,
        r_clip,
        f"Mesh clipping ratio={clipping_ratio:.5f} ({clipping_pairs} pairs, cross_part={cross_part_pairs}, face_zone={face_clipping_pairs})",
        actual={
            "clipping_ratio": round(clipping_ratio, 6),
            "intersecting_pairs": clipping_pairs,
            "cross_part_pairs": cross_part_pairs,
            "face_region_clipping_pairs": face_clipping_pairs,
            "evaluated_tris": int(eval_idx.size),
        },
        limit={
            "max_clipping_ratio": max_clipping_ratio,
            "max_face_clipping_pairs": max_face_clipping_pairs if is_char else None,
        },
        paper="Static 3D Geometric Precision Oracle",
    )

    # --- 2. MESH_GEOMETRIC_DISTORTION_MANIFOLD ---
    edge_pairs = np.vstack(
        [
            np.sort(t_w[:, [0, 1]], axis=1),
            np.sort(t_w[:, [1, 2]], axis=1),
            np.sort(t_w[:, [2, 0]], axis=1),
        ]
    )
    edge_pairs = edge_pairs[edge_pairs[:, 0] != edge_pairs[:, 1]]
    if edge_pairs.shape[0] > 0:
        uniq_e, edge_counts = np.unique(edge_pairs, axis=0, return_counts=True)
        total_unique_edges = int(uniq_e.shape[0])
        non_manifold_edges = int(np.sum(edge_counts > 2))
        open_boundary_edges = int(np.sum(edge_counts == 1))
    else:
        total_unique_edges = 0
        non_manifold_edges = 0
        open_boundary_edges = 0

    nm_ratio = non_manifold_edges / float(max(1, total_unique_edges))
    ob_ratio = open_boundary_edges / float(max(1, total_unique_edges))

    perim = l01 + l12 + l20
    longest = np.maximum(np.maximum(l01, l12), l20)
    degen_mask = areas <= 1e-8
    aspect = (longest * perim) / np.maximum(4.0 * math.sqrt(3.0) * areas, 1e-12)
    sliver_mask = (~degen_mask) & (aspect > max_aspect_ratio)
    degen_count = int(np.sum(degen_mask))
    sliver_count = int(np.sum(sliver_mask))
    distortion_ratio = (degen_count + sliver_count) / float(max(1, n_tris))
    p99_aspect = float(np.percentile(aspect[~degen_mask], 99.0)) if np.any(~degen_mask) else 999.0

    manifold_dist_ok = (
        (nm_ratio <= max_non_manifold_ratio)
        and (ob_ratio <= max_open_boundary_ratio)
        and (distortion_ratio <= max_distortion_ratio)
    )
    r_nm = _clamp01(1.0 - nm_ratio / max(max_non_manifold_ratio * 2.5, 0.005))
    r_ob = _clamp01(1.0 - ob_ratio / max(max_open_boundary_ratio * 2.5, 0.01))
    r_dist = _clamp01(1.0 - distortion_ratio / max(max_distortion_ratio * 2.5, 0.02))
    r_manifold_dist = _clamp01(0.40 * r_nm + 0.30 * r_ob + 0.30 * r_dist)
    chk_manifold = _make_check(
        "MESH_GEOMETRIC_DISTORTION_MANIFOLD",
        manifold_dist_ok,
        r_manifold_dist,
        f"Manifold/distortion: non_manifold={non_manifold_edges} ({nm_ratio:.4f}), open={open_boundary_edges} ({ob_ratio:.4f}), distorted={degen_count + sliver_count} ({distortion_ratio:.4f}, p99_ar={p99_aspect:.2f})",
        actual={
            "non_manifold_edges": non_manifold_edges,
            "non_manifold_ratio": round(nm_ratio, 5),
            "open_boundary_edges": open_boundary_edges,
            "open_boundary_ratio": round(ob_ratio, 5),
            "degenerate_tris": degen_count,
            "sliver_tris": sliver_count,
            "distortion_ratio": round(distortion_ratio, 5),
            "p99_aspect_ratio": round(p99_aspect, 3),
        },
        limit={
            "max_non_manifold_edge_ratio": max_non_manifold_ratio,
            "max_open_boundary_edge_ratio": max_open_boundary_ratio,
            "max_distortion_ratio": max_distortion_ratio,
            "max_triangle_aspect_ratio": max_aspect_ratio,
        },
        paper="Static 3D Geometric Precision Oracle",
    )

    # --- 3. MESH_ORIENTATION_ALIGNMENT ---
    # Upright (+Y up), canonical +Z forward, and bilateral +X symmetry
    if is_char:
        # Standing character must have height (+Y) dominate depth (+Z) and not be rotated sideways (+X facing)
        upright_ratio = h_y / max(d_z, 1e-4)
        upright_score = _clamp01((upright_ratio - 1.0) / 0.8) if upright_ratio < 1.8 else 1.0
        # Sideways rotation check: in canonical A-pose +Z forward, shoulder/arm width (X) > torso depth (Z)
        aspect_xz_score = _clamp01(w_x / max(d_z * 1.05, 1e-4))
        # Forward +Z check: front-facing upper-body/head/foot protrusion along +Z vs -Z
        mid_z = 0.5 * float(mn[2] + mx[2])
        head_verts = verts[verts[:, 1] >= mn[1] + 0.78 * h_y]
        foot_verts = verts[verts[:, 1] <= mn[1] + 0.14 * h_y]
        z_protrude_bias = 0.0
        z_samples = 0
        for band_v in (head_verts, foot_verts):
            if band_v.shape[0] >= 4:
                pos_z_ext = float(np.percentile(band_v[:, 2], 95.0)) - mid_z
                neg_z_ext = mid_z - float(np.percentile(band_v[:, 2], 5.0))
                z_protrude_bias += (pos_z_ext - neg_z_ext) / max(d_z, 1e-4)
                z_samples += 1
        # Allow symmetric/neutral meshes (>= -0.04) to pass; penalize clear -Z backwards-facing meshes
        if z_samples > 0:
            mean_bias = z_protrude_bias / float(z_samples)
            fwd_z_score = 1.0 if mean_bias >= -0.04 else _clamp01(1.0 + (mean_bias + 0.04) * 3.0)
        else:
            fwd_z_score = 1.0
        forward_score = _clamp01(0.55 * aspect_xz_score + 0.45 * fwd_z_score)
    else:
        # Objects & environments: check upright Y extent sanity & X centering
        upright_score = 1.0 if h_y >= 0.02 else _clamp01(h_y / 0.02)
        forward_score = 1.0

    # Bilateral X symmetry + centering
    center_offset_x = abs(mid_x) / max(w_x, 0.1)
    center_score = _clamp01(1.0 - max(0.0, center_offset_x - 0.05) * 2.5)
    sym_score = 1.0
    if eff_sym == "bilateral_x" and verts.shape[0] >= 8:
        v_step = max(1, verts.shape[0] // 512)
        v_sub = verts[::v_step]
        v_mir = v_sub.copy()
        v_mir[:, 0] = 2.0 * mid_x - v_mir[:, 0]
        # Nearest distance from mirrored vertices back to original sampled surface
        d_mat = np.linalg.norm(v_mir[:, None, :] - v_sub[None, :, :], axis=2)
        med_sym_err = float(np.median(d_mat.min(axis=1)))
        sym_err_norm = med_sym_err / max(w_x, 1e-4)
        sym_score = _clamp01(1.0 - max(0.0, sym_err_norm - 0.03) / 0.25)

    r_orient = _clamp01(0.40 * upright_score + 0.30 * forward_score + 0.15 * center_score + 0.15 * sym_score)
    orient_ok = r_orient >= min_orientation
    chk_orient = _make_check(
        "MESH_ORIENTATION_ALIGNMENT",
        orient_ok,
        r_orient,
        f"Orientation alignment R_orient={r_orient:.3f} >= {min_orientation:.2f} (upright={upright_score:.2f}, fwd_z={forward_score:.2f}, sym={sym_score:.2f})",
        actual={
            "R_orientation": round(r_orient, 4),
            "upright_score": round(upright_score, 4),
            "forward_z_score": round(forward_score, 4),
            "center_x_score": round(center_score, 4),
            "bilateral_symmetry_score": round(sym_score, 4),
            "extent_yup": [round(w_x, 4), round(h_y, 4), round(d_z, 4)],
        },
        limit=min_orientation,
        paper="Static 3D Geometric Precision Oracle",
    )

    # --- 4. MESH_FEATURE_PROMINENCE ---
    # Measure interior dihedral angle prominence globally and in the character head/face band
    tri_edge_tri: dict[tuple[int, int], list[int]] = {}
    for ti in range(n_tris):
        if areas[ti] <= 1e-8:
            continue
        a, b, c = int(t_w[ti, 0]), int(t_w[ti, 1]), int(t_w[ti, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            if u == v:
                continue
            ek = (u, v) if u < v else (v, u)
            lst = tri_edge_tri.get(ek)
            if lst is None:
                tri_edge_tri[ek] = [ti]
            elif len(lst) < 3:
                lst.append(ti)

    global_dihedrals: list[float] = []
    hero_dihedrals: list[float] = []
    for ek, t_list in tri_edge_tri.items():
        if len(t_list) != 2:
            continue
        t0, t1 = t_list[0], t_list[1]
        dot_val = float(np.clip(np.dot(tri_normals[t0], tri_normals[t1]), -1.0, 1.0))
        ang_deg = math.degrees(math.acos(dot_val))
        global_dihedrals.append(ang_deg)
        if is_char and (in_face_band[t0] or in_face_band[t1]):
            hero_dihedrals.append(ang_deg)

    if global_dihedrals:
        g_arr = np.asarray(global_dihedrals, dtype=np.float64)
        p90_dih = float(np.percentile(g_arr, 90.0))
        std_dih = float(np.std(g_arr))
        # Crisp features produce meaningful dihedral relief (>= 22 deg p90 & non-uniform curvature std >= 6 deg)
        # while pure smooth balls have uniform low dihedrals (std ~ 0-3 deg) and bare cubes have 0/90 only.
        p90_score = _clamp01(p90_dih / 35.0)
        var_score = _clamp01(std_dih / 12.0)
        global_feat_score = _clamp01(0.60 * p90_score + 0.40 * var_score)
    else:
        p90_dih = 0.0
        std_dih = 0.0
        global_feat_score = 0.0

    hero_p90_dih = p90_dih
    hero_feat_score = global_feat_score
    if is_char:
        if len(hero_dihedrals) >= 6:
            h_arr = np.asarray(hero_dihedrals, dtype=np.float64)
            hero_p90_dih = float(np.percentile(h_arr, 90.0))
            hero_std_dih = float(np.std(h_arr))
            hero_feat_score = _clamp01(0.55 * _clamp01(hero_p90_dih / 30.0) + 0.45 * _clamp01(hero_std_dih / 10.0))
        else:
            hero_p90_dih = 0.0
            hero_feat_score = 0.0

    # Silhouette richness: penalize completely featureless primitive boxes/spheres on hero meshes
    # Measure radial distance variation from centroid (normalized by diag)
    centroid = verts.mean(axis=0)
    radii = np.linalg.norm(verts - centroid[None, :], axis=1)
    r_cv = float(np.std(radii) / max(float(np.mean(radii)), 1e-6))
    # Smooth sphere has r_cv ~ 0.0; well-sculpted objects/characters have r_cv >= 0.14
    sil_score = _clamp01(r_cv / 0.18)

    if is_char:
        r_feat = _clamp01(0.35 * global_feat_score + 0.45 * hero_feat_score + 0.20 * sil_score)
    else:
        r_feat = _clamp01(0.70 * global_feat_score + 0.30 * sil_score)

    feat_ok = r_feat >= min_feature_prominence
    chk_feat = _make_check(
        "MESH_FEATURE_PROMINENCE",
        feat_ok,
        r_feat,
        f"Feature prominence R_feat={r_feat:.3f} >= {min_feature_prominence:.2f} (p90_dih={p90_dih:.1f}deg, hero_p90={hero_p90_dih:.1f}deg, radial_cv={r_cv:.3f})",
        actual={
            "R_feature_prominence": round(r_feat, 4),
            "global_feature_score": round(global_feat_score, 4),
            "hero_region_feature_score": round(hero_feat_score, 4),
            "p90_dihedral_deg": round(p90_dih, 2),
            "std_dihedral_deg": round(std_dih, 2),
            "hero_p90_dihedral_deg": round(hero_p90_dih, 2),
            "silhouette_radial_cv": round(r_cv, 4),
        },
        limit=min_feature_prominence,
        paper="Static 3D Geometric Precision Oracle",
    )

    geom_prec_reward = _clamp01(
        0.30 * r_clip + 0.30 * r_manifold_dist + 0.20 * r_orient + 0.20 * r_feat
    )
    return {
        "checks": [chk_clip, chk_manifold, chk_orient, chk_feat],
        "rewards": {
            "R_clipping": round(r_clip, 4),
            "R_manifold_distortion": round(r_manifold_dist, 4),
            "R_orientation": round(r_orient, 4),
            "R_feature_prominence": round(r_feat, 4),
            "geometric_precision_reward": round(geom_prec_reward, 4),
        },
    }


# ---------------------------------------------------------------------------
# 3. TRELLIS.2 / PartUV / StableDelight Mesh, Face UV & Texture Oracle
# ---------------------------------------------------------------------------

def evaluate_mesh_and_texture_rewards(
    verts_yup: np.ndarray,
    tris: np.ndarray,
    uvs: np.ndarray | None = None,
    *,
    category: str = "prop",
    rig_archetype: str | None = None,
    part_ids: np.ndarray | None = None,
    symmetry_mode: str | None = None,
    material_roughnesses: Sequence[float] | None = None,
    albedo_rgb_samples: np.ndarray | None = None,
    face_skin_rgb: np.ndarray | None = None,
    body_skin_rgb: np.ndarray | None = None,
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute coarse geometry separation/seam & fine UV/texture/skin-cohesion rewards."""
    cfg = thresholds or {}
    min_face_texel_ratio = float(cfg.get("min_face_texel_ratio", 1.5))
    min_thigh_gap_ratio = float(cfg.get("min_thigh_gap_ratio", 0.015))
    max_shadow_clip_ratio = float(cfg.get("max_albedo_shadow_clip_ratio", 0.35))
    max_boundary_edge_ratio = float(cfg.get("max_open_boundary_edge_ratio", 0.015))
    max_skin_delta_rgb = float(cfg.get("max_skin_tone_delta_rgb", 0.14))

    verts = np.asarray(verts_yup, dtype=np.float64)
    tri_arr = np.asarray(tris, dtype=np.int32)
    checks: list[dict[str, Any]] = []

    is_humanoid_char = (
        str(category).lower() == "character"
        and str(rig_archetype or "humanoid").lower() in ("", "none", "humanoid", "humanoid_biped", "biped")
    )

    r_sep = 1.0
    r_seam = 1.0
    r_face_uv = 1.0
    r_delight = 1.0
    r_skin_cohesion = 1.0

    if verts.ndim == 2 and verts.shape[0] > 0:
        mn = verts.min(axis=0)
        mx = verts.max(axis=0)
        h = float(mx[1] - mn[1])
        w = float(mx[0] - mn[0])
        mid_x = 0.5 * float(mn[0] + mx[0])

        # --- A. Humanoid Inner-Thigh Separation (catches SDF thigh webbing) ---
        # Intersect mesh triangles against horizontal planes across the upper-thigh band
        # so the test works equally well on coarse low-poly AND dense neural meshes.
        if is_humanoid_char and h > 0.3 and w > 0.1:
            band_xs_list: list[float] = []
            band_mask = (verts[:, 1] >= mn[1] + 0.25 * h) & (verts[:, 1] <= mn[1] + 0.42 * h)
            if np.any(band_mask):
                band_xs_list.extend(verts[band_mask, 0].tolist())
            if tri_arr.ndim == 2 and tri_arr.shape[0] > 0:
                y_cuts = (mn[1] + 0.28 * h, mn[1] + 0.34 * h, mn[1] + 0.40 * h)
                v0_all = verts[tri_arr[:, 0]]
                v1_all = verts[tri_arr[:, 1]]
                v2_all = verts[tri_arr[:, 2]]
                for yc in y_cuts:
                    for pa, pb in ((v0_all, v1_all), (v1_all, v2_all), (v2_all, v0_all)):
                        ya, yb = pa[:, 1], pb[:, 1]
                        cross = ((ya <= yc) & (yb > yc)) | ((yb <= yc) & (ya > yc))
                        if np.any(cross):
                            t = (yc - ya[cross]) / np.where(np.abs(yb[cross] - ya[cross]) > 1e-9, yb[cross] - ya[cross], 1.0)
                            x_hit = pa[cross, 0] + t * (pb[cross, 0] - pa[cross, 0])
                            band_xs_list.extend(x_hit.tolist())
            if len(band_xs_list) >= 8:
                xs = np.asarray(band_xs_list, dtype=np.float64)
                left_xs = xs[xs > mid_x]
                right_xs = xs[xs < mid_x]
                gap_half = max(0.018 * h, 0.012)
                center_strip = np.abs(xs - mid_x) <= gap_half
                center_frac = float(np.mean(center_strip))
                if left_xs.size >= 4 and right_xs.size >= 4:
                    inner_gap = float(np.percentile(left_xs, 10.0) - np.percentile(right_xs, 90.0))
                else:
                    inner_gap = 0.0
                gap_ratio = max(0.0, inner_gap) / max(h, 1e-4)
                sep_ok = (gap_ratio >= min_thigh_gap_ratio) and (center_frac <= 0.10)
                r_sep = _clamp01(
                    0.5 * min(1.0, gap_ratio / max(min_thigh_gap_ratio * 1.5, 1e-4))
                    + 0.5 * _clamp01(1.0 - center_frac / 0.25)
                )
                checks.append(
                    _make_check(
                        "MESH_LIMB_SEPARATION",
                        sep_ok,
                        r_sep,
                        f"Humanoid thigh-band separation gap={gap_ratio:.4f}H, center_density={center_frac:.3f}",
                        actual={
                            "gap_ratio_H": round(gap_ratio, 4),
                            "center_density": round(center_frac, 4),
                            "band_samples": int(xs.size),
                        },
                        limit={"min_thigh_gap_ratio": min_thigh_gap_ratio, "max_center_density": 0.10},
                        paper="TRELLIS.2 (arXiv:2512.14692)",
                    )
                )

        # --- A2. Open-Boundary Seam Check (catches un-stitched modular neck/collar cuts & holes) ---
        if is_humanoid_char and tri_arr.ndim == 2 and tri_arr.shape[0] > 0:
            # Count edge incidence on welded vertex coordinates (1mm tolerance) so UV splits don't false-positive
            q_verts = np.round(verts * 1000.0).astype(np.int64)
            _, inv_v = np.unique(q_verts, axis=0, return_inverse=True)
            t_w = inv_v[tri_arr]
            e01 = np.sort(t_w[:, [0, 1]], axis=1)
            e12 = np.sort(t_w[:, [1, 2]], axis=1)
            e20 = np.sort(t_w[:, [2, 0]], axis=1)
            all_e = np.vstack([e01, e12, e20])
            # Ignore degenerate zero-length welded edges
            all_e = all_e[all_e[:, 0] != all_e[:, 1]]
            if all_e.shape[0] > 0:
                _, counts = np.unique(all_e, axis=0, return_counts=True)
                open_edges = int(np.sum(counts == 1))
                total_unique_e = int(counts.size)
                open_ratio = open_edges / float(max(1, total_unique_e))
                r_seam = _clamp01(1.0 - open_ratio / max(max_boundary_edge_ratio * 2.5, 1e-4))
                checks.append(
                    _make_check(
                        "MESH_OPEN_BOUNDARY_SEAMS",
                        open_ratio <= max_boundary_edge_ratio,
                        r_seam,
                        f"Open boundary edge ratio={open_ratio:.4f} ({open_edges}/{total_unique_e} edges) <= {max_boundary_edge_ratio:.3f}",
                        actual={"open_edges": open_edges, "total_edges": total_unique_e, "open_ratio": round(open_ratio, 5)},
                        limit=max_boundary_edge_ratio,
                        paper="AR3D-R1 / Mesh Integrity QA",
                    )
                )

        # --- B. Face-to-Body UV Texel Density Ratio ---
        if is_humanoid_char and uvs is not None and tri_arr.ndim == 2 and tri_arr.shape[0] > 0:
            uv_arr = np.asarray(uvs, dtype=np.float64)
            if uv_arr.shape[0] == verts.shape[0] and h > 0.3:
                v0 = verts[tri_arr[:, 0]]
                v1 = verts[tri_arr[:, 1]]
                v2 = verts[tri_arr[:, 2]]
                area3d = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
                tri_y = (v0[:, 1] + v1[:, 1] + v2[:, 1]) / 3.0

                u0 = uv_arr[tri_arr[:, 0]]
                u1 = uv_arr[tri_arr[:, 1]]
                u2 = uv_arr[tri_arr[:, 2]]
                e1 = u1 - u0
                e2 = u2 - u0
                area2d = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])

                head_mask = (tri_y >= mn[1] + 0.80 * h) & (area3d > 1e-8)
                body_mask = (tri_y >= mn[1] + 0.15 * h) & (tri_y < mn[1] + 0.78 * h) & (area3d > 1e-8)

                if np.any(head_mask) and np.any(body_mask):
                    head_density = float(np.sum(area2d[head_mask]) / np.sum(area3d[head_mask]))
                    body_density = float(np.sum(area2d[body_mask]) / np.sum(area3d[body_mask]))
                    texel_ratio = head_density / max(body_density, 1e-9)
                    r_face_uv = _clamp01(texel_ratio / max(min_face_texel_ratio * 1.4, 1.0))
                    checks.append(
                        _make_check(
                            "TEX_FACE_TEXEL_RATIO",
                            texel_ratio >= min_face_texel_ratio,
                            r_face_uv,
                            f"Head/body UV texel ratio={texel_ratio:.2f}x (min {min_face_texel_ratio:.2f}x)",
                            actual={
                                "face_to_body_texel_ratio": round(texel_ratio, 3),
                                "head_uv_per_m2": round(head_density, 4),
                                "body_uv_per_m2": round(body_density, 4),
                            },
                            limit=min_face_texel_ratio,
                            paper="TRELLIS.2 / PartUV Face Texel QA",
                        )
                    )

    # --- C. Albedo Delighting & Roughness Spread ---
    if albedo_rgb_samples is not None:
        rgb = np.asarray(albedo_rgb_samples, dtype=np.float64)
        if rgb.size > 0:
            rgb = rgb.reshape(-1, 3)
            if float(rgb.max()) > 1.5:
                rgb = rgb / 255.0
            luma = 0.2126 * rgb[:, 0] + 0.7152 * rgb[:, 1] + 0.0722 * rgb[:, 2]
            dark_clip = float(np.mean(luma < 0.04))
            spec_clip = float(np.mean(luma > 0.96))
            clip_total = dark_clip + spec_clip
            r_delight = _clamp01(1.0 - max(0.0, clip_total - 0.08) / max(max_shadow_clip_ratio, 0.1))
            checks.append(
                _make_check(
                    "TEX_ALBEDO_DELIGHT",
                    clip_total <= max_shadow_clip_ratio,
                    r_delight,
                    f"Albedo shadow/spec clip ratio={clip_total:.3f} <= {max_shadow_clip_ratio:.2f}",
                    actual={"dark_clip": round(dark_clip, 4), "spec_clip": round(spec_clip, 4)},
                    limit=max_shadow_clip_ratio,
                    paper="StableDelight / TRELLIS.2 Albedo QA",
                )
            )

    r_rough = 1.0
    if material_roughnesses is not None and len(material_roughnesses) >= 2:
        r_vals = [float(x) for x in material_roughnesses]
        spread = max(r_vals) - min(r_vals)
        r_rough = _clamp01(spread / 0.35)
        checks.append(
            _make_check(
                "MAT_ROUGHNESS_SPREAD",
                spread >= 0.08,
                r_rough,
                f"Material roughness spread={spread:.3f} across {len(r_vals)} materials",
                actual={"roughnesses": [round(v, 3) for v in r_vals], "spread": round(spread, 4)},
                limit=0.08,
                paper="TRELLIS.2 PBR QA",
            )
        )

    # --- D. Cross-Part Skin-Tone Cohesion (catches Head vs Body skin color mismatch) ---
    if face_skin_rgb is not None and body_skin_rgb is not None:
        f_rgb = np.asarray(face_skin_rgb, dtype=np.float64).reshape(-1, 3)
        b_rgb = np.asarray(body_skin_rgb, dtype=np.float64).reshape(-1, 3)
        if f_rgb.shape[0] >= 16 and b_rgb.shape[0] >= 16:
            if float(f_rgb.max()) > 1.5:
                f_rgb = f_rgb / 255.0
            if float(b_rgb.max()) > 1.5:
                b_rgb = b_rgb / 255.0
            # Filter strictly to bright skin-tone pixels (exclude dark brown leather/wood clothes: lum >= 0.48)
            def _skin_pixels(arr_rgb: np.ndarray) -> np.ndarray:
                lum = 0.2126 * arr_rgb[:, 0] + 0.7152 * arr_rgb[:, 1] + 0.0722 * arr_rgb[:, 2]
                mask = (arr_rgb[:, 0] > arr_rgb[:, 1] + 0.03) & (arr_rgb[:, 1] > arr_rgb[:, 2] + 0.02) & (lum >= 0.48) & (lum < 0.92)
                return arr_rgb[mask]
            fs = _skin_pixels(f_rgb)
            bs = _skin_pixels(b_rgb)
            if fs.shape[0] >= 8 and bs.shape[0] >= 8:
                f_med = np.median(fs, axis=0)
                b_med = np.median(bs, axis=0)
                delta = float(np.linalg.norm(f_med - b_med))
                r_skin_cohesion = _clamp01(1.0 - max(0.0, delta - 0.03) / max(max_skin_delta_rgb * 2.0, 1e-4))
                checks.append(
                    _make_check(
                        "TEX_SKIN_TONE_COHESION",
                        delta <= max_skin_delta_rgb,
                        r_skin_cohesion,
                        f"Head-vs-body skin-tone delta RGB={delta:.4f} <= {max_skin_delta_rgb:.3f}",
                        actual={
                            "delta_rgb": round(delta, 4),
                            "face_median_rgb": [round(float(x), 3) for x in f_med],
                            "body_median_rgb": [round(float(x), 3) for x in b_med],
                        },
                        limit=max_skin_delta_rgb,
                        paper="Modular Character Lookdev QA",
                    )
                )

    # --- E. Static 3D Geometric Precision Evals (clipping, manifold/distortion, orientation, features) ---
    geom_prec_res = evaluate_geometric_precision_rewards(
        verts,
        tri_arr,
        category=category,
        rig_archetype=rig_archetype,
        part_ids=part_ids,
        symmetry_mode=symmetry_mode,
        thresholds=thresholds,
    )
    checks.extend(geom_prec_res["checks"])
    gp_r = geom_prec_res["rewards"]

    coarse_geom_reward = _clamp01(
        0.30 * r_sep + 0.20 * r_seam + 0.50 * float(gp_r["geometric_precision_reward"])
    )
    fine_tex_reward = _clamp01(0.40 * r_face_uv + 0.20 * r_delight + 0.15 * r_rough + 0.25 * r_skin_cohesion)
    return {
        "checks": checks,
        "rewards": {
            "R_limb_separation": round(r_sep, 4),
            "R_open_boundary_seams": round(r_seam, 4),
            "R_clipping": gp_r["R_clipping"],
            "R_manifold_distortion": gp_r["R_manifold_distortion"],
            "R_orientation": gp_r["R_orientation"],
            "R_feature_prominence": gp_r["R_feature_prominence"],
            "geometric_precision_reward": gp_r["geometric_precision_reward"],
            "R_face_texel_ratio": round(r_face_uv, 4),
            "R_albedo_delight": round(r_delight, 4),
            "R_roughness_spread": round(r_rough, 4),
            "R_skin_tone_cohesion": round(r_skin_cohesion, 4),
            "coarse_geometry_reward": round(coarse_geom_reward, 4),
            "fine_texture_reward": round(fine_tex_reward, 4),
        },
    }


# ---------------------------------------------------------------------------
# 4. AR3D-R1 / Hi-GRPO Hierarchical Composite Reward & Group Advantage Helpers
# ---------------------------------------------------------------------------

def aggregate_hierarchical_reward(
    *,
    hard_checks_passed: bool,
    deterministic_pass_ratio: float,
    coarse_geometry_reward: float = 1.0,
    fine_texture_reward: float = 1.0,
    rigging_reward: float | None = None,
    motion_reward: float | None = None,
) -> dict[str, Any]:
    """Combine stage rewards using AR3D-R1 / Hi-GRPO anti-reward-hacking gating."""
    weights: list[tuple[float, float]] = [
        (0.25, _clamp01(deterministic_pass_ratio)),
        (0.25, _clamp01(coarse_geometry_reward)),
        (0.20, _clamp01(fine_texture_reward)),
    ]
    if rigging_reward is not None:
        weights.append((0.20, _clamp01(rigging_reward)))
    if motion_reward is not None:
        weights.append((0.25, _clamp01(motion_reward)))

    total_w = sum(w for w, _ in weights) or 1.0
    raw_composite = sum(w * v for w, v in weights) / total_w
    # Anti-reward-hacking gate: hard contract failure zeroes training reward
    gated_reward = raw_composite if hard_checks_passed else 0.0

    return {
        "schema_version": "1.0.0",
        "coarse_geometry_reward": round(_clamp01(coarse_geometry_reward), 4),
        "fine_texture_reward": round(_clamp01(fine_texture_reward), 4),
        "rigging_reward": round(_clamp01(rigging_reward), 4) if rigging_reward is not None else None,
        "motion_reward": round(_clamp01(motion_reward), 4) if motion_reward is not None else None,
        "raw_composite_reward": round(_clamp01(raw_composite), 4),
        "gated_reward": round(_clamp01(gated_reward), 4),
        "hard_checks_passed": bool(hard_checks_passed),
    }


def compute_grpo_advantages(rewards: Sequence[float], eps: float = 1e-6) -> list[float]:
    """Compute group-relative advantages A_i = (R_i - mean(R)) / (std(R) + eps)."""
    arr = np.asarray(rewards, dtype=np.float64)
    if arr.size == 0:
        return []
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std < eps:
        return [0.0 for _ in rewards]
    return [round(float((r - mean) / (std + eps)), 6) for r in arr]


def rank_candidates_best_of_n(
    candidates: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Rank N rollout candidates (each carrying `id` and `rlvr_rewards`) for Best-of-N selection."""
    def _sort_key(item: dict[str, Any]) -> tuple[int, float, float]:
        rr = item.get("rlvr_rewards") or {}
        hard = 1 if rr.get("hard_checks_passed") else 0
        gated = float(rr.get("gated_reward", 0.0))
        raw = float(rr.get("raw_composite_reward", 0.0))
        return (hard, gated, raw)

    ranked = sorted(candidates, key=_sort_key, reverse=True)
    rewards = [float((c.get("rlvr_rewards") or {}).get("gated_reward", 0.0)) for c in ranked]
    advantages = compute_grpo_advantages(rewards)
    out: list[dict[str, Any]] = []
    for idx, (cand, adv) in enumerate(zip(ranked, advantages), start=1):
        entry = dict(cand)
        entry["rank"] = idx
        entry["grpo_advantage"] = adv
        out.append(entry)
    return out
