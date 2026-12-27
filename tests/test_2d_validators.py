"""Deterministic 2D processing and validation tests against generated fixtures."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import jsonschema
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT / "evals" / "fixtures" / "generated"
EXPECTED_FILE = ROOT / "evals" / "fixtures" / "expected_results.json"
METRICS_SCHEMA_FILE = ROOT / "_shared" / "schemas" / "eval-metrics.schema.json"


def _ensure_fixtures() -> dict[str, dict]:
    if not (FIXTURES_DIR / "good_sprite.png").is_file():
        res = subprocess.run(
            [sys.executable, "evals/fixtures/build_fixtures.py"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"build_fixtures.py failed:\n{res.stdout}\n{res.stderr}"
    data = json.loads(EXPECTED_FILE.read_text(encoding="utf-8"))
    return {k: v for k, v in data["fixtures"].items() if v["kind"] == "2d"}


FIXTURES_2D = _ensure_fixtures()
METRICS_SCHEMA = json.loads(METRICS_SCHEMA_FILE.read_text(encoding="utf-8"))


@pytest.mark.parametrize("filename", sorted(FIXTURES_2D.keys()))
def test_validate_2d_fixtures(filename: str, tmp_path: Path) -> None:
    spec = FIXTURES_2D[filename]
    img_path = FIXTURES_DIR / filename
    asset_dir = tmp_path / filename.removesuffix(".png")
    asset_dir.mkdir(parents=True, exist_ok=True)
    out_json = tmp_path / f"{filename}.json"
    sheet_path = tmp_path / f"{filename}_sheet.png"

    res = subprocess.run(
        [
            sys.executable,
            "_tools/validate_2d.py",
            "--input",
            str(img_path),
            "--asset-dir",
            str(asset_dir),
            "--profile",
            spec["profile"],
            "--category",
            spec["category"],
            "--out",
            str(out_json),
            "--contact-sheet",
            str(sheet_path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert out_json.is_file(), f"validate_2d.py wrote no output for {filename}:\n{res.stdout}\n{res.stderr}"
    metrics = json.loads(out_json.read_text(encoding="utf-8"))
    jsonschema.validate(instance=metrics, schema=METRICS_SCHEMA)
    assert metrics["kind"] == "2d"

    actual_failures = {c["rule_id"] for c in metrics["checks"] if not c["passed"]}
    expected_failures = set(spec["expected_failed_rules"])

    if spec["expected_pass"]:
        assert res.returncode == 0, f"Expected {filename} to pass, failed: {actual_failures}"
        assert metrics["passed"] is True
        assert not actual_failures
        assert sheet_path.is_file()
        with Image.open(sheet_path) as sheet:
            assert sheet.width > 0 and sheet.height > 0
    else:
        assert res.returncode != 0, f"Expected {filename} to fail {expected_failures}"
        assert metrics["passed"] is False
        assert expected_failures.issubset(actual_failures), (
            f"{filename}: expected {expected_failures} in failed rules, got {actual_failures}"
        )


def test_process_2d_normalizes_oversize_sprite(tmp_path: Path) -> None:
    src = FIXTURES_DIR / "bad_oversize.png"
    processed = tmp_path / "processed.png"
    check_md = tmp_path / "check.md"
    asset_dir = tmp_path / "asset"
    asset_dir.mkdir(parents=True, exist_ok=True)
    out_json = tmp_path / "metrics.json"
    sheet_path = tmp_path / "contact_sheet.png"

    proc_res = subprocess.run(
        [
            sys.executable,
            "_tools/process_2d.py",
            "--input",
            str(src),
            "--output",
            str(processed),
            "--max-width",
            "256",
            "--max-height",
            "256",
            "--pot",
            "--trim",
            "--pad",
            "4",
            "--out-check",
            str(check_md),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_res.returncode == 0, f"process_2d.py failed:\n{proc_res.stdout}\n{proc_res.stderr}"
    assert check_md.read_text(encoding="utf-8").splitlines()[0].strip() == "pass"

    with Image.open(processed) as im:
        w, h = im.size
        assert 1 <= w <= 256 and 1 <= h <= 256
        assert (w & (w - 1)) == 0 and (h & (h - 1)) == 0

    val_res = subprocess.run(
        [
            sys.executable,
            "_tools/validate_2d.py",
            "--input",
            str(processed),
            "--asset-dir",
            str(asset_dir),
            "--profile",
            "default-lowpoly",
            "--category",
            "sprite",
            "--out",
            str(out_json),
            "--contact-sheet",
            str(sheet_path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert val_res.returncode == 0, f"validate_2d.py failed after process_2d:\n{val_res.stdout}\n{val_res.stderr}"
    assert sheet_path.is_file()
