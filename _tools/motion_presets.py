#!/usr/bin/env python3
"""Parametric motion preset library emitting schema-valid motion_plan.json."""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

_CLIP_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")


def _sanitize_clip_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_]+", "_", raw.lower()).strip("_") or "clip"
    if not cleaned[0].isalnum():
        cleaned = "c_" + cleaned
    cleaned = cleaned[:31].rstrip("_") or "clip"
    if not _CLIP_NAME_RE.match(cleaned):
        return "clip"
    return cleaned


def _p(params: dict[str, Any], key: str, default: float) -> float:
    val = params.get(key, default)
    try:
        return float(val)
    except (TypeError, ValueError):
        return float(default)


def _preset_idle_breathe(duration: float, params: dict[str, Any]) -> dict[str, Any]:
    energy = max(0.2, _p(params, "energy", 1.0))
    weight = max(0.3, _p(params, "weight", 1.0))
    swagger = _p(params, "swagger", 0.0)
    include_cape = bool(params.get("include_cape", True))

    breath = 3.5 * energy / (0.6 + 0.4 * weight)
    hip_dip = -0.012 * energy * weight
    arm_sw = 4.0 * energy

    plan: dict[str, Any] = {
        "archetype": "humanoid_core",
        "duration_sec": duration,
        "loop": True,
        "mirror_second_half": False,
        "keyframes": [
            {
                "t": 0.0,
                "curve_out": "ease_in_out",
                "pelvis": {"height_ratio": 0.985, "shift_x": 0.008 * swagger, "lean_fwd": 2.0, "twist": -2.0 * swagger},
                "spine": {"lean_fwd": 2.0},
                "chest": {"lean_fwd": -1.0, "twist": 2.0 * swagger},
                "head": {"look_pitch": -1.0, "look_yaw": 0.0},
                "arm_l": {"mode": "fk", "raise": -4.0, "swing": 6.0, "elbow_bend": 22.0},
                "arm_r": {"mode": "fk", "raise": -4.0, "swing": 10.0, "elbow_bend": 26.0},
                "leg_l": {"mode": "ik", "planted": True},
                "leg_r": {"mode": "ik", "planted": True},
            },
            {
                "t": 0.5,
                "curve_out": "ease_in_out",
                "pelvis": {"height_ratio": 0.985 + hip_dip, "shift_x": -0.008 * swagger, "lean_fwd": 3.0, "twist": 2.0 * swagger},
                "spine": {"lean_fwd": 2.0 + 0.5 * breath},
                "chest": {"lean_fwd": -1.0 - breath, "twist": -2.0 * swagger},
                "head": {"look_pitch": 1.5 * energy, "look_yaw": 2.5 * swagger},
                "arm_l": {"mode": "fk", "raise": -2.0 + 1.5 * energy, "swing": 6.0 + arm_sw, "elbow_bend": 25.0},
                "arm_r": {"mode": "fk", "raise": -2.0 + 1.5 * energy, "swing": 10.0 + arm_sw, "elbow_bend": 29.0},
                "leg_l": {"mode": "ik", "planted": True},
                "leg_r": {"mode": "ik", "planted": True},
            },
            {
                "t": 1.0,
                "curve_out": "ease_in_out",
                "pelvis": {"height_ratio": 0.985, "shift_x": 0.008 * swagger, "lean_fwd": 2.0, "twist": -2.0 * swagger},
                "spine": {"lean_fwd": 2.0},
                "chest": {"lean_fwd": -1.0, "twist": 2.0 * swagger},
                "head": {"look_pitch": -1.0, "look_yaw": 0.0},
                "arm_l": {"mode": "fk", "raise": -4.0, "swing": 6.0, "elbow_bend": 22.0},
                "arm_r": {"mode": "fk", "raise": -4.0, "swing": 10.0, "elbow_bend": 26.0},
                "leg_l": {"mode": "ik", "planted": True},
                "leg_r": {"mode": "ik", "planted": True},
            },
        ],
        "events": [],
    }
    if include_cape:
        plan["secondary_dynamics"] = {
            "cape": {"f": 1.8, "zeta": 0.45, "r": 0.4, "gravity": 9.81, "wind": [0.15, 0.0, -0.4], "drag": 0.25, "max_angle_deg": 28.0, "min_back_z": -0.06}
        }
    return plan


def _preset_walk_cycle(duration: float, params: dict[str, Any]) -> dict[str, Any]:
    stride = max(0.15, _p(params, "stride_len", 0.34))
    energy = max(0.3, _p(params, "energy", 1.0))
    weight = max(0.4, _p(params, "weight", 1.0))
    swagger = _p(params, "swagger", 0.25)
    include_cape = bool(params.get("include_cape", True))

    lift = 0.11 * min(1.5, energy)
    bob_down = 0.945 - 0.015 * min(1.5, weight - 1.0)
    bob_up = 0.995
    arm_swing = 26.0 * min(1.4, 0.65 + 0.35 * stride / 0.34) * energy
    hip_twist = 7.0 + 4.0 * swagger
    shift_x = 0.028 * (1.0 + 0.5 * swagger)

    plan: dict[str, Any] = {
        "archetype": "humanoid_core",
        "duration_sec": duration,
        "loop": True,
        "mirror_second_half": True,
        "keyframes": [
            {
                "t": 0.0,
                "curve_out": "ease_in_out",
                "pelvis": {"height_ratio": bob_down, "shift_x": -shift_x, "lean_fwd": 5.0, "tilt_side": -2.5, "twist": hip_twist},
                "spine": {"lean_fwd": 3.0, "twist": -0.5 * hip_twist},
                "chest": {"lean_fwd": 2.0, "tilt_side": 2.0, "twist": -0.7 * hip_twist},
                "head": {"look_pitch": -4.0, "look_yaw": 0.2 * hip_twist},
                "arm_l": {"mode": "fk", "raise": -6.0, "swing": -arm_swing, "elbow_bend": 24.0},
                "arm_r": {"mode": "fk", "raise": -6.0, "swing": arm_swing, "elbow_bend": 34.0},
                "leg_l": {"mode": "ik", "planted": True, "pos_rel_hips": [0.095, -0.82, stride], "heel_lift": 0.0},
                "leg_r": {"mode": "ik", "planted": True, "pos_rel_hips": [-0.095, -0.82, -stride * 0.88], "heel_lift": 18.0},
            },
            {
                "t": 0.14,
                "curve_out": "ease_in_out",
                "pelvis": {"height_ratio": bob_down - 0.015, "shift_x": 0.02 * (1.0 + swagger), "lean_fwd": 6.0, "tilt_side": 3.0, "twist": 0.4 * hip_twist},
                "spine": {"lean_fwd": 3.0, "twist": -0.2 * hip_twist},
                "chest": {"lean_fwd": 2.0, "tilt_side": -2.5, "twist": -0.3 * hip_twist},
                "head": {"look_pitch": -4.5},
                "arm_l": {"mode": "fk", "raise": -5.0, "swing": -0.4 * arm_swing, "elbow_bend": 26.0},
                "arm_r": {"mode": "fk", "raise": -5.0, "swing": 0.4 * arm_swing, "elbow_bend": 30.0},
                "leg_l": {"mode": "ik", "planted": True, "pos_rel_hips": [0.095, -0.82, 0.35 * stride], "heel_lift": 0.0},
                "leg_r": {"mode": "ik", "planted": False, "pos_rel_hips": [-0.095, -0.78 + lift * 0.55, -0.28 * stride], "ankle_pitch": -10.0},
            },
            {
                "t": 0.28,
                "curve_out": "ease_in_out",
                "pelvis": {"height_ratio": bob_up, "shift_x": shift_x, "lean_fwd": 4.5, "tilt_side": 2.5, "twist": 0.0},
                "spine": {"lean_fwd": 2.5, "twist": 0.0},
                "chest": {"lean_fwd": 1.5, "tilt_side": -2.0, "twist": 0.0},
                "head": {"look_pitch": -3.5},
                "arm_l": {"mode": "fk", "raise": -5.0, "swing": 0.2 * arm_swing, "elbow_bend": 28.0},
                "arm_r": {"mode": "fk", "raise": -5.0, "swing": -0.2 * arm_swing, "elbow_bend": 26.0},
                "leg_l": {"mode": "ik", "planted": True, "pos_rel_hips": [0.095, -0.83, -0.05 * stride], "heel_lift": 0.0},
                "leg_r": {"mode": "ik", "planted": False, "pos_rel_hips": [-0.095, -0.74 + lift, 0.12 * stride], "ankle_pitch": 6.0},
            },
            {
                "t": 0.42,
                "curve_out": "ease_in_out",
                "pelvis": {"height_ratio": bob_up - 0.015, "shift_x": shift_x * 0.85, "lean_fwd": 5.0, "tilt_side": 2.0, "twist": -0.6 * hip_twist},
                "spine": {"lean_fwd": 3.0, "twist": 0.3 * hip_twist},
                "chest": {"lean_fwd": 2.0, "tilt_side": -1.5, "twist": 0.5 * hip_twist},
                "head": {"look_pitch": -4.0},
                "arm_l": {"mode": "fk", "raise": -6.0, "swing": 0.85 * arm_swing, "elbow_bend": 32.0},
                "arm_r": {"mode": "fk", "raise": -6.0, "swing": -0.85 * arm_swing, "elbow_bend": 24.0},
                "leg_l": {"mode": "ik", "planted": True, "pos_rel_hips": [0.095, -0.82, -0.65 * stride], "heel_lift": 12.0},
                "leg_r": {"mode": "ik", "planted": False, "pos_rel_hips": [-0.095, -0.76 + lift * 0.45, 0.85 * stride], "ankle_pitch": 12.0},
            },
            {
                "t": 0.5,
                "curve_out": "ease_in_out",
                "pelvis": {"height_ratio": bob_down, "shift_x": shift_x, "lean_fwd": 5.0, "tilt_side": 2.5, "twist": -hip_twist},
                "spine": {"lean_fwd": 3.0, "twist": 0.5 * hip_twist},
                "chest": {"lean_fwd": 2.0, "tilt_side": -2.0, "twist": 0.7 * hip_twist},
                "head": {"look_pitch": -4.0, "look_yaw": -0.2 * hip_twist},
                "arm_l": {"mode": "fk", "raise": -6.0, "swing": arm_swing, "elbow_bend": 34.0},
                "arm_r": {"mode": "fk", "raise": -6.0, "swing": -arm_swing, "elbow_bend": 24.0},
                "leg_l": {"mode": "ik", "planted": True, "pos_rel_hips": [0.095, -0.82, -stride * 0.88], "heel_lift": 18.0},
                "leg_r": {"mode": "ik", "planted": True, "pos_rel_hips": [-0.095, -0.82, stride], "heel_lift": 0.0},
            },
        ],
        "events": [
            {"name": "footstep_l", "t_norm": 0.04, "socket": None, "payload": None},
            {"name": "footstep_r", "t_norm": 0.54, "socket": None, "payload": None},
        ],
    }
    if include_cape:
        plan["secondary_dynamics"] = {
            "cape": {"f": 2.4, "zeta": 0.35, "r": 0.5, "gravity": 9.81, "wind": [0.0, 0.0, -1.1 * energy], "drag": 0.2, "max_angle_deg": 42.0, "min_back_z": -0.06}
        }
    return plan


def _preset_run_cycle(duration: float, params: dict[str, Any]) -> dict[str, Any]:
    stride = max(0.25, _p(params, "stride_len", 0.48))
    energy = max(0.5, _p(params, "energy", 1.25))
    include_cape = bool(params.get("include_cape", True))
    arm_sw = 46.0 * min(1.4, energy)
    lean = 14.0 * min(1.4, energy)

    plan: dict[str, Any] = {
        "archetype": "humanoid_core",
        "duration_sec": duration,
        "loop": True,
        "mirror_second_half": True,
        "keyframes": [
            {
                "t": 0.0,
                "curve_out": "ease_in_out",
                "pelvis": {"height_ratio": 0.90, "shift_x": -0.02, "lean_fwd": lean, "twist": 10.0},
                "spine": {"lean_fwd": 6.0, "twist": -5.0},
                "chest": {"lean_fwd": 4.0, "twist": -8.0},
                "head": {"look_pitch": -8.0},
                "arm_l": {"mode": "fk", "raise": -2.0, "swing": -arm_sw, "elbow_bend": 78.0},
                "arm_r": {"mode": "fk", "raise": -2.0, "swing": arm_sw, "elbow_bend": 82.0},
                "leg_l": {"mode": "ik", "planted": True, "pos_rel_hips": [0.095, -0.78, stride * 0.9], "heel_lift": 0.0},
                "leg_r": {"mode": "ik", "planted": False, "pos_rel_hips": [-0.095, -0.64, -stride * 0.95], "ankle_pitch": -18.0},
            },
            {
                "t": 0.25,
                "curve_out": "ease_in_out",
                "pelvis": {"height_ratio": 0.98, "shift_x": 0.02, "lean_fwd": lean + 2.0, "twist": 0.0},
                "spine": {"lean_fwd": 6.0, "twist": 0.0},
                "chest": {"lean_fwd": 4.0, "twist": 0.0},
                "head": {"look_pitch": -9.0},
                "arm_l": {"mode": "fk", "raise": 0.0, "swing": 0.0, "elbow_bend": 80.0},
                "arm_r": {"mode": "fk", "raise": 0.0, "swing": 0.0, "elbow_bend": 80.0},
                "leg_l": {"mode": "ik", "planted": True, "pos_rel_hips": [0.095, -0.80, -0.25 * stride], "heel_lift": 22.0},
                "leg_r": {"mode": "ik", "planted": False, "pos_rel_hips": [-0.095, -0.52, 0.40 * stride], "ankle_pitch": 10.0},
            },
            {
                "t": 0.5,
                "curve_out": "ease_in_out",
                "pelvis": {"height_ratio": 0.90, "shift_x": 0.02, "lean_fwd": lean, "twist": -10.0},
                "spine": {"lean_fwd": 6.0, "twist": 5.0},
                "chest": {"lean_fwd": 4.0, "twist": 8.0},
                "head": {"look_pitch": -8.0},
                "arm_l": {"mode": "fk", "raise": -2.0, "swing": arm_sw, "elbow_bend": 82.0},
                "arm_r": {"mode": "fk", "raise": -2.0, "swing": -arm_sw, "elbow_bend": 78.0},
                "leg_l": {"mode": "ik", "planted": False, "pos_rel_hips": [0.095, -0.64, -stride * 0.95], "ankle_pitch": -18.0},
                "leg_r": {"mode": "ik", "planted": True, "pos_rel_hips": [-0.095, -0.78, stride * 0.9], "heel_lift": 0.0},
            },
        ],
        "events": [
            {"name": "footstep_l", "t_norm": 0.02, "socket": None, "payload": None},
            {"name": "footstep_r", "t_norm": 0.52, "socket": None, "payload": None},
        ],
    }
    if include_cape:
        plan["secondary_dynamics"] = {
            "cape": {"f": 3.0, "zeta": 0.30, "r": 0.6, "gravity": 9.81, "wind": [0.0, 0.0, -2.4 * energy], "drag": 0.15, "max_angle_deg": 55.0, "min_back_z": -0.06}
        }
    return plan


def _preset_melee_slash_1h(duration: float, params: dict[str, Any]) -> dict[str, Any]:
    wep_weight = max(0.4, _p(params, "weapon_weight", _p(params, "weight", 1.0)))
    energy = max(0.4, _p(params, "energy", 1.0))
    include_cape = bool(params.get("include_cape", True))

    plan: dict[str, Any] = {
        "archetype": "humanoid_core",
        "duration_sec": duration,
        "loop": False,
        "mirror_second_half": False,
        "keyframes": [
            {
                "t": 0.0,
                "curve_out": "ease_in_out",
                "pelvis": {"height_ratio": 0.96, "lean_fwd": 4.0, "twist": 8.0},
                "spine": {"lean_fwd": 3.0, "twist": 6.0},
                "chest": {"lean_fwd": 2.0, "twist": 10.0},
                "head": {"look_pitch": 0.0, "look_yaw": -10.0},
                "arm_l": {"mode": "fk", "raise": 12.0, "swing": 28.0, "elbow_bend": 55.0},
                "arm_r": {"mode": "fk", "raise": 18.0, "swing": 26.0, "elbow_bend": 48.0, "wrist_twist": -15.0},
                "leg_l": {"mode": "ik", "planted": True, "pos_rel_hips": [0.14, -0.82, 0.14]},
                "leg_r": {"mode": "ik", "planted": True, "pos_rel_hips": [-0.14, -0.82, -0.14]},
            },
            {
                "t": 0.28,
                "curve_out": "snappy_strike",
                "pelvis": {"height_ratio": 0.91, "shift_x": -0.04, "lean_fwd": -4.0, "twist": -24.0},
                "spine": {"lean_fwd": -3.0, "twist": -14.0},
                "chest": {"lean_fwd": -4.0, "twist": -22.0},
                "head": {"look_pitch": -2.0, "look_yaw": 26.0},
                "arm_l": {"mode": "fk", "raise": 22.0, "swing": 42.0, "elbow_bend": 64.0},
                "arm_r": {"mode": "fk", "raise": 68.0 * min(1.2, energy), "swing": -38.0 * wep_weight, "roll": -25.0, "elbow_bend": 62.0, "wrist_twist": -30.0},
                "leg_l": {"mode": "ik", "planted": True, "pos_rel_hips": [0.15, -0.78, 0.16]},
                "leg_r": {"mode": "ik", "planted": True, "pos_rel_hips": [-0.15, -0.78, -0.18]},
            },
            {
                "t": 0.50,
                "curve_out": "overshoot",
                "pelvis": {"height_ratio": 0.87, "shift_x": 0.05, "lean_fwd": 16.0, "twist": 32.0},
                "spine": {"lean_fwd": 10.0, "twist": 18.0},
                "chest": {"lean_fwd": 8.0, "twist": 24.0},
                "head": {"look_pitch": 4.0, "look_yaw": -28.0},
                "arm_l": {"mode": "fk", "raise": 10.0, "swing": -26.0, "elbow_bend": 48.0},
                "arm_r": {"mode": "fk", "raise": 32.0, "swing": 82.0 * min(1.2, energy), "roll": 35.0, "elbow_bend": 18.0, "wrist_twist": 28.0},
                "leg_l": {"mode": "ik", "planted": True, "pos_rel_hips": [0.14, -0.76, 0.24]},
                "leg_r": {"mode": "ik", "planted": True, "pos_rel_hips": [-0.14, -0.78, -0.22], "heel_lift": 15.0},
            },
            {
                "t": 0.72,
                "curve_out": "ease_in_out",
                "pelvis": {"height_ratio": 0.90, "shift_x": 0.04, "lean_fwd": 12.0, "twist": 28.0},
                "spine": {"lean_fwd": 8.0, "twist": 14.0},
                "chest": {"lean_fwd": 6.0, "twist": 20.0},
                "head": {"look_pitch": 3.0, "look_yaw": -24.0},
                "arm_l": {"mode": "fk", "raise": 8.0, "swing": -18.0, "elbow_bend": 42.0},
                "arm_r": {"mode": "fk", "raise": 14.0, "swing": 76.0, "roll": 42.0, "elbow_bend": 28.0, "wrist_twist": 32.0},
                "leg_l": {"mode": "ik", "planted": True, "pos_rel_hips": [0.14, -0.78, 0.22]},
                "leg_r": {"mode": "ik", "planted": True, "pos_rel_hips": [-0.14, -0.78, -0.20]},
            },
            {
                "t": 1.0,
                "curve_out": "ease_in_out",
                "pelvis": {"height_ratio": 0.96, "lean_fwd": 4.0, "twist": 8.0},
                "spine": {"lean_fwd": 3.0, "twist": 6.0},
                "chest": {"lean_fwd": 2.0, "twist": 10.0},
                "head": {"look_pitch": 0.0, "look_yaw": -10.0},
                "arm_l": {"mode": "fk", "raise": 12.0, "swing": 28.0, "elbow_bend": 55.0},
                "arm_r": {"mode": "fk", "raise": 18.0, "swing": 26.0, "elbow_bend": 48.0, "wrist_twist": -15.0},
                "leg_l": {"mode": "ik", "planted": True, "pos_rel_hips": [0.14, -0.82, 0.14]},
                "leg_r": {"mode": "ik", "planted": True, "pos_rel_hips": [-0.14, -0.82, -0.14]},
            },
        ],
        "events": [
            {"name": "hit_start", "t_norm": 0.34, "socket": "hand_r", "payload": None},
            {"name": "hit_end", "t_norm": 0.56, "socket": "hand_r", "payload": None},
        ],
    }
    if include_cape:
        plan["secondary_dynamics"] = {
            "cape": {"f": 2.6, "zeta": 0.32, "r": 0.65, "gravity": 9.81, "wind": [-0.6, 0.0, -1.2], "drag": 0.18, "max_angle_deg": 48.0, "min_back_z": -0.06}
        }
    return plan


def _preset_melee_slash_2h(duration: float, params: dict[str, Any]) -> dict[str, Any]:
    plan = _preset_melee_slash_1h(duration, params)
    for kf in plan["keyframes"]:
        t = kf["t"]
        if abs(t - 0.28) < 0.05:
            kf["arm_l"] = {"mode": "fk", "raise": 74.0, "swing": -24.0, "elbow_bend": 54.0}
            kf["arm_r"] = {"mode": "fk", "raise": 76.0, "swing": -28.0, "elbow_bend": 54.0}
        elif abs(t - 0.50) < 0.05:
            kf["arm_l"] = {"mode": "fk", "raise": 28.0, "swing": 78.0, "elbow_bend": 22.0}
            kf["arm_r"] = {"mode": "fk", "raise": 28.0, "swing": 82.0, "elbow_bend": 22.0}
    return plan


def _preset_shield_block(duration: float, params: dict[str, Any]) -> dict[str, Any]:
    return {
        "archetype": "humanoid_core",
        "duration_sec": duration,
        "loop": False,
        "mirror_second_half": False,
        "keyframes": [
            {
                "t": 0.0,
                "curve_out": "snappy_strike",
                "pelvis": {"height_ratio": 0.96, "lean_fwd": 4.0},
                "chest": {"lean_fwd": 2.0},
                "arm_l": {"mode": "fk", "raise": 12.0, "swing": 24.0, "elbow_bend": 60.0},
                "arm_r": {"mode": "fk", "raise": 10.0, "swing": 16.0, "elbow_bend": 40.0},
                "leg_l": {"mode": "ik", "planted": True, "pos_rel_hips": [0.13, -0.82, 0.12]},
                "leg_r": {"mode": "ik", "planted": True, "pos_rel_hips": [-0.13, -0.82, -0.12]},
            },
            {
                "t": 0.30,
                "curve_out": "hold",
                "pelvis": {"height_ratio": 0.88, "lean_fwd": 12.0, "twist": -18.0},
                "spine": {"lean_fwd": 6.0, "twist": 8.0},
                "chest": {"lean_fwd": 8.0, "twist": 10.0},
                "head": {"look_pitch": 4.0, "look_yaw": 12.0},
                "arm_l": {"mode": "fk", "raise": 34.0, "swing": 68.0, "elbow_bend": 85.0},
                "arm_r": {"mode": "fk", "raise": 10.0, "swing": -14.0, "elbow_bend": 65.0},
                "leg_l": {"mode": "ik", "planted": True, "pos_rel_hips": [0.14, -0.76, 0.16]},
                "leg_r": {"mode": "ik", "planted": True, "pos_rel_hips": [-0.14, -0.76, -0.16]},
            },
            {
                "t": 0.72,
                "curve_out": "ease_in_out",
                "pelvis": {"height_ratio": 0.88, "lean_fwd": 12.0, "twist": -18.0},
                "spine": {"lean_fwd": 6.0, "twist": 8.0},
                "chest": {"lean_fwd": 8.0, "twist": 10.0},
                "head": {"look_pitch": 4.0, "look_yaw": 12.0},
                "arm_l": {"mode": "fk", "raise": 34.0, "swing": 68.0, "elbow_bend": 85.0},
                "arm_r": {"mode": "fk", "raise": 10.0, "swing": -14.0, "elbow_bend": 65.0},
                "leg_l": {"mode": "ik", "planted": True, "pos_rel_hips": [0.14, -0.76, 0.16]},
                "leg_r": {"mode": "ik", "planted": True, "pos_rel_hips": [-0.14, -0.76, -0.16]},
            },
            {
                "t": 1.0,
                "curve_out": "ease_in_out",
                "pelvis": {"height_ratio": 0.96, "lean_fwd": 4.0},
                "chest": {"lean_fwd": 2.0},
                "arm_l": {"mode": "fk", "raise": 12.0, "swing": 24.0, "elbow_bend": 60.0},
                "arm_r": {"mode": "fk", "raise": 10.0, "swing": 16.0, "elbow_bend": 40.0},
                "leg_l": {"mode": "ik", "planted": True, "pos_rel_hips": [0.13, -0.82, 0.12]},
                "leg_r": {"mode": "ik", "planted": True, "pos_rel_hips": [-0.13, -0.82, -0.12]},
            },
        ],
        "events": [
            {"name": "block_start", "t_norm": 0.25, "socket": "hand_l", "payload": None},
            {"name": "block_end", "t_norm": 0.78, "socket": "hand_l", "payload": None},
        ],
    }


def _preset_hit_react(duration: float, params: dict[str, Any]) -> dict[str, Any]:
    energy = max(0.4, _p(params, "energy", 1.0))
    return {
        "archetype": "humanoid_core",
        "duration_sec": duration,
        "loop": False,
        "mirror_second_half": False,
        "keyframes": [
            {
                "t": 0.0,
                "curve_out": "snappy_strike",
                "pelvis": {"height_ratio": 0.97, "lean_fwd": 2.0},
                "chest": {"lean_fwd": 0.0},
                "head": {"look_pitch": 0.0},
                "arm_l": {"mode": "fk", "raise": 6.0, "swing": 12.0, "elbow_bend": 30.0},
                "arm_r": {"mode": "fk", "raise": 6.0, "swing": 12.0, "elbow_bend": 30.0},
                "leg_l": {"mode": "ik", "planted": True},
                "leg_r": {"mode": "ik", "planted": True},
            },
            {
                "t": 0.24,
                "curve_out": "overshoot",
                "pelvis": {"height_ratio": 0.91, "lean_fwd": -10.0 * energy, "twist": 14.0},
                "spine": {"lean_fwd": -14.0 * energy},
                "chest": {"lean_fwd": -18.0 * energy, "twist": 12.0},
                "head": {"look_pitch": -20.0 * energy, "look_yaw": -10.0},
                "arm_l": {"mode": "fk", "raise": 28.0, "swing": -14.0, "elbow_bend": 42.0},
                "arm_r": {"mode": "fk", "raise": 24.0, "swing": -18.0, "elbow_bend": 38.0},
                "leg_l": {"mode": "ik", "planted": True},
                "leg_r": {"mode": "ik", "planted": True},
            },
            {
                "t": 1.0,
                "curve_out": "ease_in_out",
                "pelvis": {"height_ratio": 0.97, "lean_fwd": 2.0},
                "chest": {"lean_fwd": 0.0},
                "head": {"look_pitch": 0.0},
                "arm_l": {"mode": "fk", "raise": 6.0, "swing": 12.0, "elbow_bend": 30.0},
                "arm_r": {"mode": "fk", "raise": 6.0, "swing": 12.0, "elbow_bend": 30.0},
                "leg_l": {"mode": "ik", "planted": True},
                "leg_r": {"mode": "ik", "planted": True},
            },
        ],
        "events": [{"name": "hit_recoil", "t_norm": 0.24, "socket": None, "payload": None}],
    }


def _preset_death_fall(duration: float, params: dict[str, Any]) -> dict[str, Any]:
    return {
        "archetype": "humanoid_core",
        "duration_sec": duration,
        "loop": False,
        "mirror_second_half": False,
        "keyframes": [
            {
                "t": 0.0,
                "curve_out": "snappy_strike",
                "pelvis": {"height_ratio": 0.97, "lean_fwd": 0.0},
                "chest": {"lean_fwd": 0.0},
                "arm_l": {"mode": "fk", "raise": 6.0, "swing": 10.0, "elbow_bend": 25.0},
                "arm_r": {"mode": "fk", "raise": 6.0, "swing": 10.0, "elbow_bend": 25.0},
                "leg_l": {"mode": "ik", "planted": True},
                "leg_r": {"mode": "ik", "planted": True},
            },
            {
                "t": 0.35,
                "curve_out": "ease_in_out",
                "pelvis": {"height_ratio": 0.65, "lean_fwd": -18.0, "twist": 14.0},
                "spine": {"lean_fwd": -14.0},
                "chest": {"lean_fwd": -12.0},
                "head": {"look_pitch": -15.0},
                "arm_l": {"mode": "fk", "raise": 32.0, "swing": -10.0, "elbow_bend": 35.0},
                "arm_r": {"mode": "fk", "raise": 28.0, "swing": -14.0, "elbow_bend": 35.0},
                "leg_l": {"mode": "ik", "planted": True},
                "leg_r": {"mode": "ik", "planted": True},
            },
            {
                "t": 0.78,
                "curve_out": "overshoot",
                "pelvis": {"height_ratio": 0.16, "lean_fwd": -84.0, "twist": 12.0},
                "spine": {"lean_fwd": -4.0},
                "chest": {"lean_fwd": -2.0},
                "head": {"look_pitch": 10.0},
                "arm_l": {"mode": "fk", "raise": 42.0, "swing": 18.0, "elbow_bend": 22.0},
                "arm_r": {"mode": "fk", "raise": 38.0, "swing": 14.0, "elbow_bend": 20.0},
                "leg_l": {"mode": "fk", "hip_pitch": 4.0, "knee_bend": 12.0},
                "leg_r": {"mode": "fk", "hip_pitch": 8.0, "knee_bend": 18.0},
            },
            {
                "t": 1.0,
                "curve_out": "hold",
                "pelvis": {"height_ratio": 0.15, "lean_fwd": -86.0, "twist": 10.0},
                "spine": {"lean_fwd": -2.0},
                "chest": {"lean_fwd": 0.0},
                "head": {"look_pitch": 12.0},
                "arm_l": {"mode": "fk", "raise": 44.0, "swing": 12.0, "elbow_bend": 18.0},
                "arm_r": {"mode": "fk", "raise": 40.0, "swing": 10.0, "elbow_bend": 16.0},
                "leg_l": {"mode": "fk", "hip_pitch": 2.0, "knee_bend": 10.0},
                "leg_r": {"mode": "fk", "hip_pitch": 6.0, "knee_bend": 15.0},
            },
        ],
        "events": [{"name": "body_impact", "t_norm": 0.78, "socket": None, "payload": None}],
    }


def _preset_hinge_open_close(duration: float, params: dict[str, Any]) -> dict[str, Any]:
    direction = str(params.get("direction", "open")).lower()
    angle_deg = _p(params, "angle_deg", 95.0)
    lid_bone = str(params.get("lid_bone", "lid"))
    latch_bone = str(params.get("latch_bone", "latch"))
    # Chest lid bone extends along +X_yup; rotating -rx opens lid up/backward
    open_rx = -abs(angle_deg)

    if direction == "close":
        kfs = [
            {"t": 0.0, "curve_out": "ease_in_out", "joints": {lid_bone: {"rot_x": open_rx, "space": "character"}, latch_bone: {"rot_x": -22.0, "space": "character"}}},
            {"t": 0.75, "curve_out": "overshoot", "joints": {lid_bone: {"rot_x": 0.0, "space": "character"}, latch_bone: {"rot_x": -14.0, "space": "character"}}},
            {"t": 1.0, "curve_out": "hold", "joints": {lid_bone: {"rot_x": 0.0, "space": "character"}, latch_bone: {"rot_x": 0.0, "space": "character"}}},
        ]
        ev_name, ev_t = "chest_closed", 0.80
    elif direction == "open_close":
        kfs = [
            {"t": 0.0, "curve_out": "snappy_strike", "joints": {lid_bone: {"rot_x": 0.0, "space": "character"}, latch_bone: {"rot_x": 0.0, "space": "character"}}},
            {"t": 0.35, "curve_out": "hold", "joints": {lid_bone: {"rot_x": open_rx, "space": "character"}, latch_bone: {"rot_x": -24.0, "space": "character"}}},
            {"t": 0.60, "curve_out": "ease_in_out", "joints": {lid_bone: {"rot_x": open_rx, "space": "character"}, latch_bone: {"rot_x": -24.0, "space": "character"}}},
            {"t": 1.0, "curve_out": "hold", "joints": {lid_bone: {"rot_x": 0.0, "space": "character"}, latch_bone: {"rot_x": 0.0, "space": "character"}}},
        ]
        ev_name, ev_t = "chest_opened", 0.35
    else:
        kfs = [
            {"t": 0.0, "curve_out": "snappy_strike", "joints": {lid_bone: {"rot_x": 0.0, "space": "character"}, latch_bone: {"rot_x": 0.0, "space": "character"}}},
            {"t": 0.22, "curve_out": "overshoot", "joints": {lid_bone: {"rot_x": open_rx * 0.25, "space": "character"}, latch_bone: {"rot_x": -24.0, "space": "character"}}},
            {"t": 0.72, "curve_out": "ease_in_out", "joints": {lid_bone: {"rot_x": open_rx * 1.06, "space": "character"}, latch_bone: {"rot_x": -18.0, "space": "character"}}},
            {"t": 1.0, "curve_out": "hold", "joints": {lid_bone: {"rot_x": open_rx, "space": "character"}, latch_bone: {"rot_x": -14.0, "space": "character"}}},
        ]
        ev_name, ev_t = "chest_opened", 0.72

    return {
        "archetype": "articulated_rigid",
        "duration_sec": duration,
        "loop": False,
        "mirror_second_half": False,
        "keyframes": kfs,
        "events": [{"name": ev_name, "t_norm": ev_t, "socket": None, "payload": None}],
    }


def _preset_continuous_spin(duration: float, params: dict[str, Any]) -> dict[str, Any]:
    bone = str(params.get("bone", "rotor"))
    axis = str(params.get("axis", "z")).lower()
    turns = _p(params, "turns", 1.0)
    sign = -1.0 if bool(params.get("reverse", False)) else 1.0
    end_deg = sign * 360.0 * turns
    rot_key = f"rot_{axis}" if axis in ("x", "y", "z") else "rot_z"
    return {
        "archetype": "kinetic_structure",
        "duration_sec": duration,
        "loop": True,
        "mirror_second_half": False,
        "keyframes": [
            {"t": 0.0, "curve_out": "linear_loop", "joints": {bone: {rot_key: 0.0, "space": "character"}}},
            {"t": 1.0, "curve_out": "linear_loop", "joints": {bone: {rot_key: end_deg, "space": "character"}}},
        ],
        "events": [],
    }


def _preset_lever_pull(duration: float, params: dict[str, Any]) -> dict[str, Any]:
    bone = str(params.get("bone", "lever"))
    angle = _p(params, "angle_deg", 65.0)
    return {
        "archetype": "articulated_rigid",
        "duration_sec": duration,
        "loop": False,
        "mirror_second_half": False,
        "keyframes": [
            {"t": 0.0, "curve_out": "snappy_strike", "joints": {bone: {"rot_x": 0.0, "space": "character"}}},
            {"t": 0.55, "curve_out": "overshoot", "joints": {bone: {"rot_x": angle, "space": "character"}}},
            {"t": 1.0, "curve_out": "hold", "joints": {bone: {"rot_x": angle * 0.92, "space": "character"}}},
        ],
        "events": [{"name": "lever_engaged", "t_norm": 0.55, "socket": None, "payload": None}],
    }


def _preset_soft_sway(duration: float, params: dict[str, Any]) -> dict[str, Any]:
    energy = max(0.2, _p(params, "energy", 1.0))
    amp = 8.0 * energy
    chain_prefix = str(params.get("chain_prefix", "trunk"))
    return {
        "archetype": str(params.get("archetype", "foliage_bones")),
        "duration_sec": duration,
        "loop": True,
        "mirror_second_half": False,
        "keyframes": [
            {"t": 0.0, "curve_out": "ease_in_out", "joints": {f"{chain_prefix}_01": {"rot_z": 0.0, "space": "character"}}},
            {"t": 0.25, "curve_out": "ease_in_out", "joints": {f"{chain_prefix}_01": {"rot_z": amp, "rot_x": 0.4 * amp, "space": "character"}}},
            {"t": 0.75, "curve_out": "ease_in_out", "joints": {f"{chain_prefix}_01": {"rot_z": -amp, "rot_x": -0.4 * amp, "space": "character"}}},
            {"t": 1.0, "curve_out": "ease_in_out", "joints": {f"{chain_prefix}_01": {"rot_z": 0.0, "space": "character"}}},
        ],
        "secondary_dynamics": {
            chain_prefix: {"f": 1.6, "zeta": 0.4, "r": 0.5, "gravity": 2.0, "wind": [0.8 * energy, 0.0, 0.2], "drag": 0.25, "max_angle_deg": 24.0}
        },
        "events": [],
    }


def _preset_bob_hover(duration: float, params: dict[str, Any]) -> dict[str, Any]:
    energy = max(0.2, _p(params, "energy", 1.0))
    amp_y = 0.08 * energy
    return {
        "archetype": "floating_drone",
        "duration_sec": duration,
        "loop": True,
        "mirror_second_half": False,
        "keyframes": [
            {
                "t": 0.0,
                "curve_out": "ease_in_out",
                "joints": {
                    "core": {"pos": [0.0, 0.0, 0.0], "rot_x": 2.0, "rot_z": 0.0, "space": "character"},
                    "rotor_01": {"rot_y": 0.0, "space": "character"},
                    "rotor_02": {"rot_y": 0.0, "space": "character"},
                    "rotor_03": {"rot_y": 0.0, "space": "character"},
                    "rotor_04": {"rot_y": 0.0, "space": "character"},
                },
            },
            {
                "t": 0.5,
                "curve_out": "ease_in_out",
                "joints": {
                    "core": {"pos": [0.0, amp_y, 0.0], "rot_x": -2.0, "rot_z": 3.0 * energy, "space": "character"},
                    "rotor_01": {"rot_y": 720.0, "space": "character"},
                    "rotor_02": {"rot_y": -720.0, "space": "character"},
                    "rotor_03": {"rot_y": 720.0, "space": "character"},
                    "rotor_04": {"rot_y": -720.0, "space": "character"},
                },
            },
            {
                "t": 1.0,
                "curve_out": "ease_in_out",
                "joints": {
                    "core": {"pos": [0.0, 0.0, 0.0], "rot_x": 2.0, "rot_z": 0.0, "space": "character"},
                    "rotor_01": {"rot_y": 1440.0, "space": "character"},
                    "rotor_02": {"rot_y": -1440.0, "space": "character"},
                    "rotor_03": {"rot_y": 1440.0, "space": "character"},
                    "rotor_04": {"rot_y": -1440.0, "space": "character"},
                },
            },
        ],
        "events": [],
    }


def _preset_quad_walk(duration: float, params: dict[str, Any]) -> dict[str, Any]:
    energy = max(0.3, _p(params, "energy", 1.0))
    sw = 24.0 * energy
    return {
        "archetype": "quadruped",
        "duration_sec": duration,
        "loop": True,
        "mirror_second_half": True,
        "keyframes": [
            {
                "t": 0.0,
                "curve_out": "ease_in_out",
                "joints": {
                    "pelvis": {"pos": [0.0, -0.02, 0.0], "rot_y": 4.0, "space": "character"},
                    "chest": {"rot_y": -4.0, "space": "character"},
                    "head": {"rot_x": 3.0, "space": "character"},
                    "upper_leg_f_l": {"rot_x": -sw, "space": "character"},
                    "upper_leg_f_r": {"rot_x": sw, "space": "character"},
                    "thigh_b_l": {"rot_x": sw * 0.9, "space": "character"},
                    "thigh_b_r": {"rot_x": -sw * 0.9, "space": "character"},
                },
            },
            {
                "t": 0.25,
                "curve_out": "ease_in_out",
                "joints": {
                    "pelvis": {"pos": [0.0, 0.02, 0.0], "rot_y": 0.0, "space": "character"},
                    "chest": {"rot_y": 0.0, "space": "character"},
                    "head": {"rot_x": -2.0, "space": "character"},
                    "upper_leg_f_l": {"rot_x": 0.0, "space": "character"},
                    "lower_leg_f_r": {"rot_x": 28.0, "space": "character"},
                    "thigh_b_l": {"rot_x": 0.0, "space": "character"},
                    "shin_b_r": {"rot_x": -24.0, "space": "character"},
                },
            },
            {
                "t": 0.5,
                "curve_out": "ease_in_out",
                "joints": {
                    "pelvis": {"pos": [0.0, -0.02, 0.0], "rot_y": -4.0, "space": "character"},
                    "chest": {"rot_y": 4.0, "space": "character"},
                    "head": {"rot_x": 3.0, "space": "character"},
                    "upper_leg_f_l": {"rot_x": sw, "space": "character"},
                    "upper_leg_f_r": {"rot_x": -sw, "space": "character"},
                    "thigh_b_l": {"rot_x": -sw * 0.9, "space": "character"},
                    "thigh_b_r": {"rot_x": sw * 0.9, "space": "character"},
                },
            },
        ],
        "secondary_dynamics": {
            "tail": {"f": 2.2, "zeta": 0.35, "r": 0.5, "gravity": 6.0, "wind": [0.0, 0.0, -0.6], "drag": 0.2, "max_angle_deg": 35.0}
        },
        "events": [
            {"name": "paw_step_fl", "t_norm": 0.04, "socket": None, "payload": None},
            {"name": "paw_step_fr", "t_norm": 0.54, "socket": None, "payload": None},
        ],
    }


PRESET_REGISTRY: dict[str, dict[str, Any]] = {
    "idle_breathe": {"builder": _preset_idle_breathe, "default_clip": "idle", "default_duration": 2.0, "default_loop": True},
    "walk_cycle": {"builder": _preset_walk_cycle, "default_clip": "walk", "default_duration": 1.0, "default_loop": True},
    "run_cycle": {"builder": _preset_run_cycle, "default_clip": "run", "default_duration": 0.65, "default_loop": True},
    "melee_slash_1h": {"builder": _preset_melee_slash_1h, "default_clip": "attack_heavy", "default_duration": 1.1, "default_loop": False},
    "melee_slash_2h": {"builder": _preset_melee_slash_2h, "default_clip": "attack_2h", "default_duration": 1.3, "default_loop": False},
    "shield_block": {"builder": _preset_shield_block, "default_clip": "block", "default_duration": 0.7, "default_loop": False},
    "hit_react": {"builder": _preset_hit_react, "default_clip": "hit_react", "default_duration": 0.55, "default_loop": False},
    "death_fall": {"builder": _preset_death_fall, "default_clip": "death", "default_duration": 1.2, "default_loop": False},
    "hinge_open_close": {"builder": _preset_hinge_open_close, "default_clip": "open", "default_duration": 0.8, "default_loop": False},
    "continuous_spin": {"builder": _preset_continuous_spin, "default_clip": "spin_loop", "default_duration": 4.0, "default_loop": True},
    "lever_pull": {"builder": _preset_lever_pull, "default_clip": "pull", "default_duration": 0.7, "default_loop": False},
    "soft_sway": {"builder": _preset_soft_sway, "default_clip": "sway", "default_duration": 3.0, "default_loop": True},
    "bob_hover": {"builder": _preset_bob_hover, "default_clip": "hover", "default_duration": 1.6, "default_loop": True},
    "quad_walk": {"builder": _preset_quad_walk, "default_clip": "walk", "default_duration": 1.0, "default_loop": True},
}


def generate_motion_plan(
    preset_name: str,
    clip_name: str | None = None,
    duration_sec: float | None = None,
    fps: int = 30,
    loop: bool | None = None,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    key = preset_name.strip().lower()
    if key not in PRESET_REGISTRY:
        raise ValueError(f"Unknown motion preset '{preset_name}'. Known: {sorted(PRESET_REGISTRY.keys())}")
    spec = PRESET_REGISTRY[key]
    p_dict = dict(params or {})

    speed = max(0.2, _p(p_dict, "speed", 1.0))
    base_dur = float(duration_sec) if duration_sec is not None else float(spec["default_duration"]) / speed
    base_dur = max(0.05, round(base_dur, 4))

    built = copy.deepcopy(spec["builder"](base_dur, p_dict))
    resolved_clip = _sanitize_clip_name(clip_name or spec["default_clip"])
    resolved_loop = bool(spec["default_loop"]) if loop is None else bool(loop)

    plan: dict[str, Any] = {
        "schema_version": "1.0.0",
        "clip_name": resolved_clip,
        "archetype": str(built.get("archetype", "humanoid_core")),
        "duration_sec": float(built.get("duration_sec", base_dur)),
        "fps": int(fps),
        "loop": resolved_loop,
        "root_motion": bool(built.get("root_motion", False)),
        "root_motion_bone": built.get("root_motion_bone", None),
        "root_motion_delta": built.get("root_motion_delta", None),
        "mirror_second_half": bool(built.get("mirror_second_half", False)),
        "base_archetype": key,
        "preset_params": p_dict,
        "motion_source": {"type": "dsl_keyframes"},
        "keyframes": built.get("keyframes", []),
        "events": built.get("events", []),
    }
    if "secondary_dynamics" in built:
        plan["secondary_dynamics"] = built["secondary_dynamics"]
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a schema-valid motion_plan.json from a parametric preset")
    parser.add_argument("--preset", required=True, choices=sorted(PRESET_REGISTRY.keys()), help="Preset name")
    parser.add_argument("--clip", default=None, help="Override clip_name (snake_case <= 31 chars)")
    parser.add_argument("--duration", type=float, default=None, help="Override duration_sec")
    parser.add_argument("--fps", type=int, default=30, help="Target FPS (default: 30)")
    parser.add_argument("--loop", dest="loop", action="store_true", default=None, help="Force loop=true")
    parser.add_argument("--no-loop", dest="loop", action="store_false", help="Force loop=false")
    parser.add_argument("--params-json", default="{}", help="JSON dict of preset parameter overrides")
    parser.add_argument("--out", required=True, type=Path, help="Output motion_plan.json path")
    args = parser.parse_args(argv)

    params = json.loads(args.params_json) if args.params_json else {}
    if not isinstance(params, dict):
        raise ValueError("--params-json must decode to a JSON object")

    plan = generate_motion_plan(
        preset_name=args.preset,
        clip_name=args.clip,
        duration_sec=args.duration,
        fps=args.fps,
        loop=args.loop,
        params=params,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote preset '{args.preset}' ({plan['clip_name']}, {plan['duration_sec']}s @ {plan['fps']}fps) -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
