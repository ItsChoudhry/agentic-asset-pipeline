"""Tests for the SOTA 3D RLVR Verifiable Reward Oracle (_tools/rlvr_rewards.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "_tools"))

import eval_gate  # noqa: E402
import rlvr_rewards  # noqa: E402


def _make_synthetic_humanoid(
    *,
    fused_thighs: bool = False,
    head_uv_scale: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a clean synthetic humanoid mesh (verts_yup, tris, edges, uvs)."""
    verts: list[list[float]] = []
    tris: list[list[int]] = []
    uvs: list[list[float]] = []

    def add_box(cx: float, cy0: float, cy1: float, cz: float, hx: float, hz: float, uv_s: float = 1.0) -> None:
        base = len(verts)
        pts = [
            [cx - hx, cy0, cz - hz],
            [cx + hx, cy0, cz - hz],
            [cx + hx, cy1, cz - hz],
            [cx - hx, cy1, cz - hz],
            [cx - hx, cy0, cz + hz],
            [cx + hx, cy0, cz + hz],
            [cx + hx, cy1, cz + hz],
            [cx - hx, cy1, cz + hz],
        ]
        verts.extend(pts)
        # Scale UV footprint proportional to physical size * uv_s
        su = (2.0 * hx) * uv_s
        sv = (cy1 - cy0) * uv_s
        uv_box = [
            [0.0, 0.0],
            [su, 0.0],
            [su, sv],
            [0.0, sv],
            [0.0, 0.0],
            [su, 0.0],
            [su, sv],
            [0.0, sv],
        ]
        uvs.extend(uv_box)
        faces = [
            (4, 5, 6), (4, 6, 7),
            (1, 0, 3), (1, 3, 2),
            (0, 4, 7), (0, 7, 3),
            (5, 1, 2), (5, 2, 6),
            (7, 6, 2), (7, 2, 3),
            (0, 1, 5), (0, 5, 4),
        ]
        for a, b, c in faces:
            tris.append([base + a, base + b, base + c])

    # Torso (0.85..1.45)
    add_box(0.0, 0.85, 1.45, 0.0, 0.18, 0.11, uv_s=1.0)
    # Head (1.46..1.76) -> y >= 0.80 * 1.76 = 1.408
    add_box(0.0, 1.46, 1.76, 0.0, 0.11, 0.11, uv_s=head_uv_scale)
    # Left & Right arms
    add_box(0.38, 1.25, 1.40, 0.0, 0.20, 0.06, uv_s=1.0)
    add_box(-0.38, 1.25, 1.40, 0.0, 0.20, 0.06, uv_s=1.0)
    # Legs (0.0..0.84) with clean gap or fused slab
    if fused_thighs:
        # Dense vertices right across x=0 in thigh band (y in [0.44, 0.74])
        for gx in np.linspace(-0.16, 0.16, 7):
            add_box(float(gx), 0.0, 0.84, 0.0, 0.03, 0.08, uv_s=1.0)
    else:
        add_box(0.11, 0.0, 0.84, 0.0, 0.065, 0.075, uv_s=1.0)
        add_box(-0.11, 0.0, 0.84, 0.0, 0.065, 0.075, uv_s=1.0)

    v_arr = np.asarray(verts, dtype=np.float64)
    t_arr = np.asarray(tris, dtype=np.int32)
    uv_arr = np.asarray(uvs, dtype=np.float64)
    edges_set: set[tuple[int, int]] = set()
    for a, b, c in t_arr:
        for u, v in ((a, b), (b, c), (c, a)):
            edges_set.add((min(int(u), int(v)), max(int(u), int(v))))
    e_arr = np.asarray(sorted(edges_set), dtype=np.int32)
    return v_arr, t_arr, e_arr, uv_arr


def _make_clean_rig_for_mesh(verts: np.ndarray):
    bone_names = [
        "hips", "spine", "head",
        "upper_arm_l", "upper_arm_r",
        "thigh_l", "calf_l",
        "thigh_r", "calf_r",
    ]
    heads = np.array([
        [0.0, 0.90, 0.0],
        [0.0, 1.12, 0.0],
        [0.0, 1.48, 0.0],
        [0.20, 1.33, 0.0],
        [-0.20, 1.33, 0.0],
        [0.11, 0.82, 0.0],
        [0.11, 0.42, 0.0],
        [-0.11, 0.82, 0.0],
        [-0.11, 0.42, 0.0],
    ], dtype=np.float64)
    tails = np.array([
        [0.0, 1.12, 0.0],
        [0.0, 1.44, 0.0],
        [0.0, 1.72, 0.0],
        [0.54, 1.33, 0.0],
        [-0.54, 1.33, 0.0],
        [0.11, 0.42, 0.0],
        [0.11, 0.04, 0.0],
        [-0.11, 0.42, 0.0],
        [-0.11, 0.04, 0.0],
    ], dtype=np.float64)
    parents = [-1, 0, 1, 1, 1, 0, 5, 0, 7]

    # Assign each vertex cleanly to its nearest bone segment
    j_idx = np.zeros((verts.shape[0], 4), dtype=np.int32)
    j_wgt = np.zeros((verts.shape[0], 4), dtype=np.float64)
    mids = 0.5 * (heads + tails)
    for vi, p in enumerate(verts):
        if p[1] < 0.85:
            # Strict bilateral leg assignment
            if p[0] >= 0.0:
                b = 5 if p[1] >= 0.42 else 6
            else:
                b = 7 if p[1] >= 0.42 else 8
        elif p[1] >= 1.45:
            b = 2
        elif p[0] > 0.19:
            b = 3
        elif p[0] < -0.19:
            b = 4
        else:
            b = 0 if p[1] < 1.10 else 1
        j_idx[vi, 0] = b
        j_wgt[vi, 0] = 1.0
    return bone_names, heads, tails, parents, j_idx, j_wgt


def test_skintokens_rig_rewards_pass_on_clean_humanoid() -> None:
    verts, _, edges, _ = _make_synthetic_humanoid()
    b_names, heads, tails, parents, j_idx, j_wgt = _make_clean_rig_for_mesh(verts)
    res = rlvr_rewards.evaluate_rig_rewards(
        verts, edges, b_names, heads, tails, parents, j_idx, j_wgt,
        skin_method="neural_mia",
        thresholds={"disallow_analytic_fallback": True},
    )
    by_id = {c["rule_id"]: c for c in res["checks"]}
    assert by_id["RIG_BONE_CONTAINMENT"]["passed"] is True
    assert by_id["RIG_VOLUMETRIC_COVERAGE"]["passed"] is True
    assert by_id["RIG_BILATERAL_BLEED"]["passed"] is True
    assert by_id["RIG_STRESS_DEFORMATION"]["passed"] is True
    assert res["rewards"]["rigging_reward"] >= 0.85


def test_skintokens_rig_rewards_catch_protruding_bleed_fallback_and_stretch() -> None:
    verts, _, edges, _ = _make_synthetic_humanoid()
    b_names, heads, tails, parents, j_idx, j_wgt = _make_clean_rig_for_mesh(verts)

    # 1. Push bones way outside mesh envelope -> fails containment
    bad_heads = heads.copy()
    bad_tails = tails.copy()
    bad_heads[3:] += np.array([2.5, 0.0, 2.5])
    bad_tails[3:] += np.array([2.5, 0.0, 2.5])
    res_vk = rlvr_rewards.evaluate_rig_rewards(
        verts, edges, b_names, bad_heads, bad_tails, parents, j_idx, j_wgt
    )
    chk_vk = {c["rule_id"]: c for c in res_vk["checks"]}
    assert chk_vk["RIG_BONE_CONTAINMENT"]["passed"] is False

    # 2. Bleed left-leg weight onto right-leg vertices -> fails bilateral bleed & stretch
    bad_j = j_idx.copy()
    bad_w = j_wgt.copy()
    right_leg_verts = np.where((verts[:, 1] < 0.84) & (verts[:, 0] < -0.05))[0]
    bad_j[right_leg_verts, 0] = 5  # thigh_l
    bad_j[right_leg_verts, 1] = 7  # thigh_r
    bad_w[right_leg_verts, 0] = 0.65
    bad_w[right_leg_verts, 1] = 0.35
    res_bleed = rlvr_rewards.evaluate_rig_rewards(
        verts, edges, b_names, heads, tails, parents, bad_j, bad_w,
        skin_method="analytic_fallback",
        thresholds={"disallow_analytic_fallback": True},
    )
    chk_b = {c["rule_id"]: c for c in res_bleed["checks"]}
    assert chk_b["RIG_BILATERAL_BLEED"]["passed"] is False

    # 3. Single leg vertex pinned to raised upper_arm_l -> massive edge stretch in stress pose
    torn_j = j_idx.copy()
    torn_w = j_wgt.copy()
    torn_j[right_leg_verts[:2], 0] = 3  # upper_arm_l
    torn_w[right_leg_verts[:2], 0] = 1.0
    res_stretch = rlvr_rewards.evaluate_rig_rewards(
        verts, edges, b_names, heads, tails, parents, torn_j, torn_w,
        thresholds={"max_stress_stretch_p99": 1.6},
    )
    chk_s = {c["rule_id"]: c for c in res_stretch["checks"]}
    assert chk_s["RIG_STRESS_DEFORMATION"]["passed"] is False


def test_hymotion_gvhmr_motion_rewards_pass_and_fail_cases() -> None:
    T = 60
    t = np.linspace(0.0, 2.0, T)
    # Clean planted stance + gentle upper-body sway + locked 2H grip
    foot_l = np.column_stack([np.full(T, 0.14), np.full(T, 0.02), np.zeros(T)])
    foot_r = np.column_stack([np.full(T, -0.14), np.full(T, 0.02), np.zeros(T)])
    hand_l = np.column_stack([0.1 * np.sin(t * 2.0), 1.1 + 0.15 * np.cos(t * 2.0), np.full(T, 0.35)])
    grip_2 = hand_l + np.array([0.005, 0.005, 0.0])

    good = rlvr_rewards.evaluate_motion_rewards(
        {"foot_l": foot_l, "foot_r": foot_r, "hand_l": hand_l, "socket_grip_2": grip_2},
        fps=30.0,
        grip_pairs=[("hand_l", "socket_grip_2")],
        joint_angles_deg={"knee_l": np.linspace(5.0, 65.0, T)},
    )
    by_id = {c["rule_id"]: c for c in good["checks"]}
    assert all(c["passed"] for c in good["checks"]), by_id
    assert good["rewards"]["motion_reward"] >= 0.90

    # Bad: skating foot, sunk floor penetration, 1-frame snap pop, hyperextended knee, drifting grip
    skating_foot = np.column_stack([np.linspace(0.0, 1.8, T), np.full(T, -0.07), np.zeros(T)])
    popping_hand = hand_l.copy()
    popping_hand[20] += np.array([0.6, 0.6, 0.6])
    drifting_grip = hand_l + np.array([0.25, 0.0, 0.0])
    bad = rlvr_rewards.evaluate_motion_rewards(
        {"foot_l": skating_foot, "hand_l": popping_hand, "socket_grip_2": drifting_grip},
        fps=30.0,
        grip_pairs=[("hand_l", "socket_grip_2")],
        joint_angles_deg={"knee_l": np.full(T, -45.0)},
    )
    bad_id = {c["rule_id"]: c for c in bad["checks"]}
    assert bad_id["ANIM_FOOT_SKATING"]["passed"] is False
    assert bad_id["ANIM_GROUND_PENETRATION"]["passed"] is False
    assert bad_id["ANIM_JERK_SMOOTHNESS"]["passed"] is False
    assert bad_id["ANIM_JOINT_LIMITS"]["passed"] is False
    assert bad_id["ANIM_GRIP_LOCK"]["passed"] is False


def test_mesh_limb_separation_face_uv_and_delight_rewards() -> None:
    verts_ok, tris_ok, _, uvs_ok = _make_synthetic_humanoid(fused_thighs=False, head_uv_scale=2.2)
    clean_albedo = np.full((64, 3), [0.55, 0.45, 0.40], dtype=np.float64)
    res_ok = rlvr_rewards.evaluate_mesh_and_texture_rewards(
        verts_ok, tris_ok, uvs_ok,
        category="character",
        rig_archetype="humanoid",
        material_roughnesses=[0.25, 0.85],
        albedo_rgb_samples=clean_albedo,
    )
    by_id = {c["rule_id"]: c for c in res_ok["checks"]}
    assert by_id["MESH_LIMB_SEPARATION"]["passed"] is True
    assert by_id["TEX_FACE_TEXEL_RATIO"]["passed"] is True
    assert by_id["TEX_ALBEDO_DELIGHT"]["passed"] is True
    assert by_id["MAT_ROUGHNESS_SPREAD"]["passed"] is True

    # Bad: fused thigh web, starved head UV (0.5x), harsh clipped shadow albedo, uniform plastic roughness
    verts_bad, tris_bad, _, uvs_bad = _make_synthetic_humanoid(fused_thighs=True, head_uv_scale=0.5)
    clipped_albedo = np.vstack([
        np.full((40, 3), [0.01, 0.01, 0.01]),
        np.full((24, 3), [0.99, 0.99, 0.99]),
    ])
    res_bad = rlvr_rewards.evaluate_mesh_and_texture_rewards(
        verts_bad, tris_bad, uvs_bad,
        category="character",
        rig_archetype="humanoid",
        material_roughnesses=[0.50, 0.51],
        albedo_rgb_samples=clipped_albedo,
    )
    bad_id = {c["rule_id"]: c for c in res_bad["checks"]}
    assert bad_id["MESH_LIMB_SEPARATION"]["passed"] is False
    assert bad_id["TEX_FACE_TEXEL_RATIO"]["passed"] is False
    assert bad_id["TEX_ALBEDO_DELIGHT"]["passed"] is False
    assert bad_id["MAT_ROUGHNESS_SPREAD"]["passed"] is False


def test_hi_grpo_anti_reward_hacking_and_best_of_n_ranking() -> None:
    # Anti-reward-hacking: failing hard check zeroes gated_reward
    hacked = rlvr_rewards.aggregate_hierarchical_reward(
        hard_checks_passed=False,
        deterministic_pass_ratio=0.95,
        coarse_geometry_reward=0.99,
        fine_texture_reward=0.99,
        rigging_reward=0.99,
    )
    assert hacked["raw_composite_reward"] > 0.9
    assert hacked["gated_reward"] == 0.0

    cands = [
        {"id": "cand_fail", "rlvr_rewards": hacked},
        {
            "id": "cand_ok_mid",
            "rlvr_rewards": rlvr_rewards.aggregate_hierarchical_reward(
                hard_checks_passed=True,
                deterministic_pass_ratio=1.0,
                coarse_geometry_reward=0.70,
                fine_texture_reward=0.65,
                rigging_reward=0.75,
            ),
        },
        {
            "id": "cand_ok_best",
            "rlvr_rewards": rlvr_rewards.aggregate_hierarchical_reward(
                hard_checks_passed=True,
                deterministic_pass_ratio=1.0,
                coarse_geometry_reward=0.96,
                fine_texture_reward=0.92,
                rigging_reward=0.95,
            ),
        },
    ]
    ranked = rlvr_rewards.rank_candidates_best_of_n(cands)
    assert [c["id"] for c in ranked] == ["cand_ok_best", "cand_ok_mid", "cand_fail"]
    assert ranked[0]["grpo_advantage"] > ranked[1]["grpo_advantage"] > ranked[2]["grpo_advantage"]
    assert abs(sum(c["grpo_advantage"] for c in ranked)) < 1e-4


def test_eval_gate_routes_rlvr_rules_correctly() -> None:
    for r in ("RIG_BONE_CONTAINMENT", "RIG_VOLUMETRIC_COVERAGE", "RIG_BILATERAL_BLEED", "RIG_STRESS_DEFORMATION", "MESH_LIMB_SEPARATION"):
        assert r in eval_gate.GEN_OWNED_RULES
    for r in ("ANIM_FOOT_SKATING", "ANIM_GROUND_PENETRATION", "ANIM_JERK_SMOOTHNESS", "ANIM_JOINT_LIMITS", "ANIM_GRIP_LOCK"):
        assert r in eval_gate.ANIM_AUTHOR_RULES
