"""Deterministic 3D GLTF & Blender validator acceptance tests against generated fixtures."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import jsonschema
import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT / "evals" / "fixtures" / "generated"
EXPECTED_FILE = ROOT / "evals" / "fixtures" / "expected_results.json"
METRICS_SCHEMA_FILE = ROOT / "_shared" / "schemas" / "eval-metrics.schema.json"
GLTF_RULE_IDS = {
    "GLTF_VALID_BINARY",
    "GLTF_RAYLIB_EXTENSIONS",
    "GLTF_U16_VERTEX_LIMIT",
    "GLTF_NO_MORPH_TARGETS",
    "GLTF_EMBEDDED_RESOURCES",
    "RIG_SINGLE_SKIN",
    "RIG_BONE_BUDGET",
    "RIG_BONE_NAMES_RAYLIB",
    "RIG_ALL_PRIMITIVES_SKINNED",
    "RIG_WEIGHT_LIMIT_4",
    "RIG_WEIGHT_NORMALIZED",
    "RIG_IBM_FINITE_AND_MATCH",
    "RIG_HIERARCHY_VALID",
    "RIG_BONE_SCALE_CLEAN",
}


def _ensure_fixtures() -> dict[str, dict]:
    data = json.loads(EXPECTED_FILE.read_text(encoding="utf-8"))
    fixtures_3d = {k: v for k, v in data["fixtures"].items() if v["kind"] == "3d"}
    if not all((FIXTURES_DIR / name).is_file() for name in fixtures_3d):
        res = subprocess.run(
            [sys.executable, "evals/fixtures/build_fixtures.py"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"build_fixtures.py failed:\n{res.stdout}\n{res.stderr}"
    return fixtures_3d


FIXTURES_3D = _ensure_fixtures()
METRICS_SCHEMA = json.loads(METRICS_SCHEMA_FILE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("filename", sorted(FIXTURES_3D.keys()))
def test_validate_gltf_container(filename: str, tmp_path: Path) -> None:
    spec = FIXTURES_3D[filename]
    glb_path = FIXTURES_DIR / filename
    out_json = tmp_path / f"{filename}.gltf.json"

    cmd = [
        sys.executable,
        "_tools/validate_gltf.py",
        str(glb_path),
        "--profile",
        spec["profile"],
        "--category",
        spec["category"],
        "--out",
        str(out_json),
    ]
    if spec.get("rig_archetype"):
        cmd.extend(["--rig-archetype", spec["rig_archetype"]])

    res = subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert out_json.is_file(), f"validate_gltf.py wrote no output for {filename}:\n{res.stdout}\n{res.stderr}"
    metrics = json.loads(out_json.read_text(encoding="utf-8"))
    jsonschema.validate(instance=metrics, schema=METRICS_SCHEMA)
    assert metrics["kind"] == "gltf"

    expected_gltf_failures = {r for r in spec["expected_failed_rules"] if r in GLTF_RULE_IDS}
    actual_failures = {c["rule_id"] for c in metrics["checks"] if not c["passed"]}

    if expected_gltf_failures:
        assert res.returncode != 0, f"Expected validate_gltf.py to fail {expected_gltf_failures} on {filename}"
        assert not metrics["passed"]
        assert expected_gltf_failures.issubset(actual_failures)
    else:
        assert res.returncode == 0, f"Expected validate_gltf.py pass on {filename}, got failures {actual_failures}"
        assert metrics["passed"]


@pytest.mark.parametrize("filename", sorted(FIXTURES_3D.keys()))
def test_validate_3d_blender(filename: str, tmp_path: Path) -> None:
    spec = FIXTURES_3D[filename]
    glb_path = FIXTURES_DIR / filename
    asset_dir = tmp_path / filename.removesuffix(".glb")
    asset_dir.mkdir(parents=True, exist_ok=True)
    out_json = tmp_path / f"{filename}.3d.json"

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
        spec["profile"],
        "--category",
        spec["category"],
        "--out",
        str(out_json),
    ]
    if spec.get("rig_archetype"):
        cmd.extend(["--rig-archetype", spec["rig_archetype"]])

    res = subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert out_json.is_file(), f"validate_3d.py wrote no output for {filename}:\n{res.stdout}\n{res.stderr}"
    metrics = json.loads(out_json.read_text(encoding="utf-8"))
    jsonschema.validate(instance=metrics, schema=METRICS_SCHEMA)
    assert metrics["kind"] == "3d"

    actual_failures = {c["rule_id"] for c in metrics["checks"] if not c["passed"]}
    expected_failures = set(spec["expected_failed_rules"])

    if spec["expected_pass"]:
        assert res.returncode == 0, f"Expected {filename} to pass, failed: {actual_failures}\n{res.stderr}"
        assert metrics["passed"] is True
        assert not actual_failures
    else:
        assert res.returncode != 0, f"Expected {filename} to fail {expected_failures}, but it passed"
        assert metrics["passed"] is False
        assert expected_failures.issubset(actual_failures), (
            f"{filename}: expected {expected_failures} in failed rules, got {actual_failures}"
        )
