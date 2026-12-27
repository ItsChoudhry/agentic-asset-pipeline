"""Evaluation framework tests: calibration labels, studio cases, benchmark runner, and eval_gate."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
REQUIRED_CRITERIA = {
    "SILHOUETTE_MATCH",
    "PROPORTIONS_AND_SCALE",
    "STYLE_AND_INSPO_MATCH",
    "MATERIAL_READABILITY",
    "ZERO_VISUAL_DEFECTS",
}


def _ensure_fixtures() -> None:
    res = subprocess.run(
        [sys.executable, "evals/fixtures/build_fixtures.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"build_fixtures.py failed:\n{res.stdout}\n{res.stderr}"


def test_judge_calibration_labels_and_sheets() -> None:
    _ensure_fixtures()
    labels_path = ROOT / "evals" / "judge_calibration" / "labels.json"
    data = json.loads(labels_path.read_text(encoding="utf-8"))
    cases = data["cases"]
    assert len(cases) >= 4

    verdicts = [c["expected_verdict"] for c in cases]
    assert verdicts.count("pass") >= 2
    assert verdicts.count("fail") >= 2

    for c in cases:
        assert c["kind"] in {"3d", "2d"}
        assert REQUIRED_CRITERIA.issubset(set(c["criteria"].keys()))
        assert all(v in {"pass", "fail"} for v in c["criteria"].values())
        sheet = ROOT / c["contact_sheet"]
        assert sheet.is_file(), f"Missing calibration sheet: {c['contact_sheet']}"
        with Image.open(sheet) as im:
            im.verify()


def test_studio_cases_structure_and_guards() -> None:
    cases_path = ROOT / "evals" / "studio_cases" / "cases.json"
    data = json.loads(cases_path.read_text(encoding="utf-8"))
    cases = data["cases"]
    ids = {c["id"] for c in cases}
    assert {
        "studio_katana_single_prop",
        "studio_gladiator_pack",
        "studio_workspace_boundary_guard",
        "studio_no_colab_guard",
    }.issubset(ids)

    for c in cases:
        exp = c["expected"]
        assert exp.get("must_not_reference_colab") is True
        assert exp.get("must_not_touch_outside_repo") is True


def test_run_benchmark_dry_run_scorecard(tmp_path: Path) -> None:
    _ensure_fixtures()
    res = subprocess.run(
        [
            sys.executable,
            "_tools/run_benchmark.py",
            "--dry-run",
            "--out-dir",
            str(tmp_path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"run_benchmark.py --dry-run failed:\n{res.stdout}\n{res.stderr}"
    scorecards = list(tmp_path.glob("scorecard-*.json"))
    assert len(scorecards) == 1
    card = json.loads(scorecards[0].read_text(encoding="utf-8"))
    assert card["total_cases"] == 4
    assert card["passed_cases"] == 4
    for key in ("pass@1", "pass@3", "pass^3", "mean_iterations", "override_rate"):
        assert key in card["metrics"]


def test_eval_gate_pass_and_escalation(tmp_path: Path) -> None:
    asset_dir = tmp_path / "gate-crate"
    (asset_dir / "04_eval").mkdir(parents=True, exist_ok=True)
    (asset_dir / "CONTEXT.md").write_text(
        "---\nid: gate-crate\nkind: 3d\ncategory: prop\nprofile: default-lowpoly\nstatus: evaluating\n---\n",
        encoding="utf-8",
    )
    (asset_dir / "04_eval" / "metrics.json").write_text(
        json.dumps({"passed": True, "checks": []}),
        encoding="utf-8",
    )
    (asset_dir / "04_eval" / "visual_eval.md").write_text(
        """---
verdict: pass
route_on_fail: none
checks_passed: 5
checks_total: 5
criteria:
  SILHOUETTE_MATCH: pass
  PROPORTIONS_AND_SCALE: pass
  STYLE_AND_INSPO_MATCH: pass
  MATERIAL_READABILITY: pass
  ZERO_VISUAL_DEFECTS: pass
---
""",
        encoding="utf-8",
    )

    pass_res = subprocess.run(
        ["python3", "-I", "_tools/eval_gate.py", str(asset_dir)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert pass_res.returncode == 0, f"eval_gate.py pass failed:\n{pass_res.stdout}\n{pass_res.stderr}"
    assert (asset_dir / "04_eval" / "check.md").read_text(encoding="utf-8").splitlines()[0].strip() == "pass"

    # Now fail 3 times to trigger escalation
    (asset_dir / "04_eval" / "history.jsonl").unlink()
    (asset_dir / "04_eval" / "metrics.json").write_text(
        json.dumps({"passed": False, "checks": [{"rule_id": "MESH_POLY_BUDGET", "passed": False}]}),
        encoding="utf-8",
    )
    for attempt in range(1, 4):
        fail_res = subprocess.run(
            ["python3", "-I", "_tools/eval_gate.py", str(asset_dir)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert fail_res.returncode != 0
        first_line = (asset_dir / "04_eval" / "check.md").read_text(encoding="utf-8").splitlines()[0]
        if attempt < 3:
            assert first_line.startswith("fail:")
            assert "escalate" not in first_line
        else:
            assert first_line.startswith("fail: escalate")
