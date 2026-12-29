"""Syntax and unit tests for Asset Factory v2 Colab + Blender lanes (TRELLIS.2, MIA/UniRig, GVHMR/HY-Motion/MoMask, Modular Assembler, Retargeter)."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "_tools"))

import motion_client  # noqa: E402


V2_SCRIPTS = [
    ROOT / "_tools" / "rlvr_rewards.py",
    ROOT / "_tools" / "colab" / "run_trellis2_job.py",
    ROOT / "_tools" / "colab" / "run_rig_job.py",
    ROOT / "_tools" / "colab" / "run_motion_job.py",
    ROOT / "_tools" / "rig_client.py",
    ROOT / "_tools" / "motion_client.py",
    ROOT / "_tools" / "blender" / "assemble_modular_char.py",
    ROOT / "_tools" / "blender" / "finalize_neural_rig.py",
    ROOT / "_tools" / "blender" / "retarget_motion.py",
]


def test_all_v2_scripts_parse_cleanly() -> None:
    for script in V2_SCRIPTS:
        assert script.is_file(), f"Missing v2 script: {script}"
        ast.parse(script.read_text(encoding="utf-8"), filename=str(script))


def test_motion_client_scores_and_ranks_best_of_n_rollouts(tmp_path: Path) -> None:
    good_track = {
        "schema_version": "1.0.0",
        "fps": 30.0,
        "frame_count": 30,
        "joint_positions_yup": {
            "pelvis": [[0.0, 0.95, 0.0] for _ in range(30)],
            "left_foot": [[0.14, 0.02, 0.0] for _ in range(30)],
            "right_foot": [[-0.14, 0.02, 0.0] for _ in range(30)],
        },
    }
    bad_track = {
        "schema_version": "1.0.0",
        "fps": 30.0,
        "frame_count": 30,
        "joint_positions_yup": {
            "pelvis": [[0.0, 0.95, 0.0] for _ in range(30)],
            "left_foot": [[i * 0.06, -0.06, 0.0] for i in range(30)],
            "right_foot": [[-0.14, 0.02, 0.0] for _ in range(30)],
        },
    }
    good_p = tmp_path / "good.json"
    bad_p = tmp_path / "bad.json"
    good_p.write_text(json.dumps(good_track), encoding="utf-8")
    bad_p.write_text(json.dumps(bad_track), encoding="utf-8")

    s_good = motion_client.score_motion_track_file(good_p)
    s_bad = motion_client.score_motion_track_file(bad_p)

    assert s_good["rlvr_rewards"]["hard_checks_passed"] is True
    assert s_good["rlvr_rewards"]["gated_reward"] > 0.85
    assert s_bad["rlvr_rewards"]["hard_checks_passed"] is False
    assert s_bad["rlvr_rewards"]["gated_reward"] == 0.0
