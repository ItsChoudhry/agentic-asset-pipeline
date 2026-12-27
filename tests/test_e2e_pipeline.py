"""End-to-end 3D pipeline smoke test with strict teardown and index cleanup."""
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
MANIFEST_SCHEMA_FILE = ROOT / "_shared" / "schemas" / "asset-manifest.schema.json"
METRICS_SCHEMA_FILE = ROOT / "_shared" / "schemas" / "eval-metrics.schema.json"


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)


def test_e2e_3d_crate_pipeline() -> None:
    asset_id = "e2e-test-crate"
    profile = "default-lowpoly"
    asset_dir = ROOT / "assets" / asset_id
    export_dir = ROOT / "exports" / profile / asset_id

    # Pre-clean if a previous interrupted run left leftovers
    shutil.rmtree(asset_dir, ignore_errors=True)
    shutil.rmtree(export_dir, ignore_errors=True)

    try:
        # 1. Instantiate asset record from _templates/asset-3d
        new_res = _run([
            "python3",
            "-I",
            "_tools/new_asset.py",
            asset_id,
            "--kind",
            "3d",
            "--category",
            "prop",
            "--profile",
            profile,
            "--force",
        ])
        assert new_res.returncode == 0, f"new_asset.py failed:\n{new_res.stdout}\n{new_res.stderr}"
        assert asset_dir.is_dir()

        # 2. Generate a lightweight raw crate (12 tris) using Blender 5.3 + kit.py
        raw_glb = asset_dir / "02_generate" / "raw.glb"
        gen_expr = (
            "import sys; sys.path.insert(0, '_tools/blender'); "
            "import bpy, kit; "
            "kit.clear_scene(); "
            "bpy.ops.mesh.primitive_cube_add(size=1.2, location=(0.2, 0.3, 0.8)); "
            "obj = bpy.context.active_object; "
            "mat = kit.create_pbr_material('CrateMat', base_color=(0.55, 0.35, 0.18, 1.0), roughness=0.75); "
            "obj.data.materials.append(mat); "
            "kit.ensure_uv_box_project(obj); "
            f"kit.export_glb('{raw_glb.as_posix()}', [obj])"
        )
        gen_res = _run([str(ROOT / "_tools" / "run_blender.sh"), "--python-expr", gen_expr])
        assert gen_res.returncode == 0, f"Blender raw generation failed:\n{gen_res.stdout}\n{gen_res.stderr}"
        assert raw_glb.is_file()

        # 3. Inspect raw.glb
        insp_res = _run([
            str(ROOT / "_tools" / "run_blender.sh"),
            "--python",
            str(ROOT / "_tools" / "blender" / "inspect_raw.py"),
            "--",
            "--input",
            str(raw_glb),
            "--out-check",
            str(asset_dir / "02_generate" / "check.md"),
        ])
        assert insp_res.returncode == 0, f"inspect_raw.py failed:\n{insp_res.stdout}\n{insp_res.stderr}"
        assert (asset_dir / "02_generate" / "check.md").read_text(encoding="utf-8").splitlines()[0].strip() == "pass"

        # 4. Normalize 3D asset (pivot bottom-center, target height 1.0m)
        norm_glb = asset_dir / "03_normalize" / "normalized.glb"
        norm_res = _run([
            str(ROOT / "_tools" / "run_blender.sh"),
            "--python",
            str(ROOT / "_tools" / "blender" / "normalize_3d.py"),
            "--",
            "--input",
            str(raw_glb),
            "--output",
            str(norm_glb),
            "--pivot",
            "bottom-center",
            "--target-height",
            "1.0",
            "--max-tex",
            "512",
            "--out-check",
            str(asset_dir / "03_normalize" / "check.md"),
        ])
        assert norm_res.returncode == 0, f"normalize_3d.py failed:\n{norm_res.stdout}\n{norm_res.stderr}"
        assert norm_glb.is_file()
        assert (asset_dir / "03_normalize" / "check.md").read_text(encoding="utf-8").splitlines()[0].strip() == "pass"

        # 5. Deterministic 3D validation
        metrics_path = asset_dir / "04_eval" / "metrics.json"
        val_res = _run([
            str(ROOT / "_tools" / "run_blender.sh"),
            "--python",
            str(ROOT / "_tools" / "blender" / "validate_3d.py"),
            "--",
            "--input",
            str(norm_glb),
            "--asset-dir",
            str(asset_dir),
            "--profile",
            profile,
            "--category",
            "prop",
            "--out",
            str(metrics_path),
        ])
        assert val_res.returncode == 0, f"validate_3d.py failed:\n{val_res.stdout}\n{val_res.stderr}"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics_schema = json.loads(METRICS_SCHEMA_FILE.read_text(encoding="utf-8"))
        jsonschema.validate(instance=metrics, schema=metrics_schema)
        assert metrics["passed"] is True
        assert metrics["stats"]["triangles"] <= 24

        # 6. Turntable render (lightweight 256x256 tiles)
        contact_sheet = asset_dir / "04_eval" / "contact_sheet.png"
        preview_png = asset_dir / "04_eval" / "preview.png"
        ren_res = _run([
            str(ROOT / "_tools" / "run_blender.sh"),
            "--python",
            str(ROOT / "_tools" / "blender" / "render_turntable.py"),
            "--",
            "--input",
            str(norm_glb),
            "--out",
            str(contact_sheet),
            "--preview-out",
            str(preview_png),
            "--tile-size",
            "256",
        ])
        assert ren_res.returncode == 0, f"render_turntable.py failed:\n{ren_res.stdout}\n{ren_res.stderr}"
        assert contact_sheet.is_file()
        assert preview_png.is_file()
        with Image.open(contact_sheet) as im:
            assert im.width >= 256 and im.height >= 256

        # 7. Synthetic visual_eval.md + eval_gate.py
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

E2E smoke check synthetic visual pass.
""",
            encoding="utf-8",
        )
        gate_res = _run(["python3", "-I", "_tools/eval_gate.py", asset_id])
        assert gate_res.returncode == 0, f"eval_gate.py failed:\n{gate_res.stdout}\n{gate_res.stderr}"
        assert (asset_dir / "04_eval" / "check.md").read_text(encoding="utf-8").splitlines()[0].strip() == "pass"

        # 8. Human export sign-off + export_asset.py
        (asset_dir / "05_export" / "check.md").write_text("pass\n", encoding="utf-8")
        exp_res = _run([sys.executable, "_tools/export_asset.py", asset_id])
        assert exp_res.returncode == 0, f"export_asset.py failed:\n{exp_res.stdout}\n{exp_res.stderr}"

        exported_glb = export_dir / f"{asset_id}.glb"
        exported_preview = export_dir / "preview.png"
        exported_manifest = export_dir / "manifest.json"
        assert exported_glb.is_file()
        assert exported_preview.is_file()
        assert exported_manifest.is_file()

        manifest = json.loads(exported_manifest.read_text(encoding="utf-8"))
        manifest_schema = json.loads(MANIFEST_SCHEMA_FILE.read_text(encoding="utf-8"))
        jsonschema.validate(instance=manifest, schema=manifest_schema)
        assert manifest["sha256"] == hashlib.sha256(exported_glb.read_bytes()).hexdigest()
    finally:
        shutil.rmtree(asset_dir, ignore_errors=True)
        shutil.rmtree(export_dir, ignore_errors=True)
        idx_res = _run(["python3", "-I", "_tools/index.py", "assets"])
        assert idx_res.returncode == 0, f"Teardown index.py failed:\n{idx_res.stdout}\n{idx_res.stderr}"
