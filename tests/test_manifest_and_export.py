"""Manifest schema compliance, SHA-256 verification, and idempotent export tests."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import jsonschema
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT / "evals" / "fixtures" / "generated"
MANIFEST_SCHEMA_FILE = ROOT / "_shared" / "schemas" / "asset-manifest.schema.json"


def _ensure_fixtures() -> None:
    if not (FIXTURES_DIR / "good_crate.glb").is_file():
        res = subprocess.run(
            [sys.executable, "evals/fixtures/build_fixtures.py"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"build_fixtures.py failed:\n{res.stdout}\n{res.stderr}"


def _write_temp_3d_asset(asset_dir: Path, asset_id: str, eval_pass: bool = True) -> None:
    (asset_dir / "03_normalize").mkdir(parents=True, exist_ok=True)
    (asset_dir / "04_eval").mkdir(parents=True, exist_ok=True)
    (asset_dir / "05_export").mkdir(parents=True, exist_ok=True)

    (asset_dir / "CONTEXT.md").write_text(
        f"""---
id: {asset_id}
kind: 3d
category: prop
profile: default-lowpoly
target_game: ""
pack: ""
status: passed
pivot: bottom-center
target_dimensions_m: [1.0, 1.0, 1.0]
---

# {asset_id}
""",
        encoding="utf-8",
    )

    glb_src = FIXTURES_DIR / "good_crate.glb"
    glb_dst = asset_dir / "03_normalize" / "normalized.glb"
    shutil.copy2(glb_src, glb_dst)

    Image.new("RGBA", (64, 64), (140, 100, 60, 255)).save(asset_dir / "04_eval" / "preview.png", format="PNG")
    metrics = {
        "schema_version": "1.0.0",
        "asset_id": asset_id,
        "kind": "3d",
        "category": "prop",
        "profile": "default-lowpoly",
        "target_file": "03_normalize/normalized.glb",
        "passed": True,
        "checks": [
            {
                "rule_id": "GLTF_VALID_BINARY",
                "passed": True,
                "message": "ok",
                "actual": None,
                "limit": None,
            }
        ],
        "stats": {
            "triangles": 12,
            "vertices": 8,
            "meshes": 1,
            "materials": 1,
            "max_texture_px": 64,
            "file_bytes": glb_dst.stat().st_size,
            "bounds": {"min": [-0.5, 0.0, -0.5], "max": [0.5, 1.0, 0.5], "size": [1.0, 1.0, 1.0]},
        },
    }
    (asset_dir / "04_eval" / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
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
    (asset_dir / "04_eval" / "history.jsonl").write_text(
        json.dumps({"attempt": 1, "verdict": "pass"}) + "\n",
        encoding="utf-8",
    )
    (asset_dir / "04_eval" / "check.md").write_text("pass\n" if eval_pass else "fail: 03_normalize - test\n", encoding="utf-8")
    (asset_dir / "05_export" / "check.md").write_text("pass\n" if eval_pass else "pending\n", encoding="utf-8")


def test_export_asset_writes_valid_manifest_and_is_idempotent(tmp_path: Path) -> None:
    _ensure_fixtures()
    asset_id = "test-export-crate"
    asset_dir = tmp_path / asset_id
    out_root = tmp_path / "exports"
    _write_temp_3d_asset(asset_dir, asset_id, eval_pass=True)

    for run_idx in range(2):
        res = subprocess.run(
            [
                sys.executable,
                "_tools/export_asset.py",
                str(asset_dir),
                "--force",
                "--out-root",
                str(out_root),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"export_asset.py run {run_idx + 1} failed:\n{res.stdout}\n{res.stderr}"

    export_dir = out_root / "default-lowpoly" / asset_id
    glb_out = export_dir / f"{asset_id}.glb"
    preview_out = export_dir / "preview.png"
    manifest_out = export_dir / "manifest.json"
    assert glb_out.is_file()
    assert preview_out.is_file()
    assert manifest_out.is_file()

    manifest = json.loads(manifest_out.read_text(encoding="utf-8"))
    schema = json.loads(MANIFEST_SCHEMA_FILE.read_text(encoding="utf-8"))
    jsonschema.validate(instance=manifest, schema=schema)

    expected_sha = hashlib.sha256(glb_out.read_bytes()).hexdigest()
    assert manifest["sha256"] == expected_sha
    assert manifest["file"] == f"{asset_id}.glb"
    assert manifest["kind"] == "3d"


def test_export_asset_refuses_unpassed_gate_without_force(tmp_path: Path) -> None:
    _ensure_fixtures()
    asset_id = "test-unpassed-crate"
    asset_dir = tmp_path / asset_id
    out_root = tmp_path / "exports"
    _write_temp_3d_asset(asset_dir, asset_id, eval_pass=False)

    res = subprocess.run(
        [
            sys.executable,
            "_tools/export_asset.py",
            str(asset_dir),
            "--out-root",
            str(out_root),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode != 0
    assert not (out_root / "default-lowpoly" / asset_id / "manifest.json").exists()
