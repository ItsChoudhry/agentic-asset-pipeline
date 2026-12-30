"""Syntax and unit tests for Asset Factory v2 static 3D sculpting, rigging, skinning, and JSON feedback lanes."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "_tools"))

V2_STATIC_SCRIPTS = [
    ROOT / "_tools" / "rlvr_rewards.py",
    ROOT / "_tools" / "eval_feedback.py",
    ROOT / "_tools" / "eval_gate.py",
    ROOT / "_tools" / "visual_likeness.py",
    ROOT / "_tools" / "gen3d_client.py",
    ROOT / "_tools" / "rig_client.py",
    ROOT / "_tools" / "colab" / "run_hunyuan3d_job.py",
    ROOT / "_tools" / "colab" / "run_trellis2_job.py",
    ROOT / "_tools" / "colab" / "run_rig_job.py",
    ROOT / "_tools" / "blender" / "assemble_modular_char.py",
    ROOT / "_tools" / "blender" / "finalize_neural_rig.py",
    ROOT / "_tools" / "blender" / "autorig_3d.py",
    ROOT / "_tools" / "blender" / "repair_3d.py",
    ROOT / "_tools" / "blender" / "validate_3d.py",
]


def test_all_v2_static_scripts_parse_cleanly() -> None:
    for script in V2_STATIC_SCRIPTS:
        assert script.is_file(), f"Missing static 3D v2 script: {script}"
        ast.parse(script.read_text(encoding="utf-8"), filename=str(script))


def test_abandoned_animation_pipeline_isolated() -> None:
    archive = ROOT / "abandoned-animation-pipeline"
    assert (archive / "README.md").is_file()
    assert (archive / "pipelines" / "3d-animate" / "CONTEXT.md").is_file()
    assert (archive / "_tools" / "motion_client.py").is_file()
    assert (archive / "_tools" / "blender" / "retarget_motion.py").is_file()
    assert not (ROOT / "pipelines" / "3d-animate").exists()
    assert not (ROOT / "_tools" / "motion_client.py").exists()
    assert not (ROOT / "_tools" / "blender" / "retarget_motion.py").exists()
