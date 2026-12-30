"""Deterministic animation validator, profile override, manifest sync, and eval_gate tests."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import jsonschema
import pytest

ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT / "evals" / "fixtures" / "generated"
EXPECTED_FILE = ROOT / "evals" / "fixtures" / "expected_results.json"
METRICS_SCHEMA_FILE = ROOT / "_shared" / "schemas" / "eval-metrics.schema.json"

sys.path.insert(0, str(ROOT / "_tools"))
sys.path.insert(0, str(ROOT / "evals" / "fixtures"))

import build_fixtures  # noqa: E402
import validate_gltf  # noqa: E402


def _ensure_anim_fixtures() -> dict[str, dict]:
    data = json.loads(EXPECTED_FILE.read_text(encoding="utf-8"))
    anim_fixtures = data["anim_fixtures"]
    if not all((FIXTURES_DIR / name).is_file() for name in anim_fixtures):
        res = subprocess.run(
            [sys.executable, "evals/fixtures/build_fixtures.py"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"build_fixtures.py failed:\n{res.stdout}\n{res.stderr}"
    return anim_fixtures


ANIM_FIXTURES = _ensure_anim_fixtures()
METRICS_SCHEMA = json.loads(METRICS_SCHEMA_FILE.read_text(encoding="utf-8"))
GLTF_ANIM_RULE_IDS = {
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
    *validate_gltf.ANIM_RULE_IDS,
}


def _make_base_rig_bytes() -> bytes:
    pos, norm, uv, idx = build_fixtures.box_geometry(0.35, 0.0, 0.8, 0.35)
    bones = [
        ("root", None, (0.0, 0.0, 0.0)),
        ("body", 0, (0.0, 0.4, 0.0)),
    ]
    joints = [(1, 0, 0, 0) for _ in pos]
    weights = [(1.0, 0.0, 0.0, 0.0) for _ in pos]
    return build_fixtures.build_rigged_socketed_glb(
        pos, norm, uv, idx, bones=bones, joints_per_vertex=joints, weights_per_vertex=weights, seed=401
    )


@pytest.mark.parametrize("filename", sorted(ANIM_FIXTURES.keys()))
def test_anim_fixtures_validate_gltf(filename: str, tmp_path: Path) -> None:
    spec = ANIM_FIXTURES[filename]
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

    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    assert out_json.is_file(), f"validate_gltf.py produced no JSON for {filename}:\n{res.stderr}"
    metrics = json.loads(out_json.read_text(encoding="utf-8"))
    jsonschema.validate(instance=metrics, schema=METRICS_SCHEMA)
    assert metrics["stats"]["clip_count"] >= 1

    expected_gltf_failures = {r for r in spec["expected_failed_rules"] if r in GLTF_ANIM_RULE_IDS}
    actual_failures = {c["rule_id"] for c in metrics["checks"] if not c["passed"]}

    if expected_gltf_failures:
        assert res.returncode != 0
        assert not metrics["passed"]
        assert expected_gltf_failures.issubset(actual_failures), (
            f"{filename}: expected {expected_gltf_failures}, got {actual_failures}"
        )
    else:
        assert res.returncode == 0, f"{filename} failed unexpectedly: {actual_failures}"
        assert metrics["passed"] is True


@pytest.mark.parametrize("filename", sorted(ANIM_FIXTURES.keys()))
def test_anim_fixtures_validate_3d_blender(filename: str, tmp_path: Path) -> None:
    spec = ANIM_FIXTURES[filename]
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
        "--check-animations",
        "--expect-animations",
        "--out",
        str(out_json),
    ]
    if spec.get("rig_archetype"):
        cmd.extend(["--rig-archetype", spec["rig_archetype"]])

    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    assert out_json.is_file(), f"validate_3d.py produced no JSON for {filename}:\n{res.stdout}\n{res.stderr}"
    metrics = json.loads(out_json.read_text(encoding="utf-8"))
    jsonschema.validate(instance=metrics, schema=METRICS_SCHEMA)

    assert metrics["stats"]["clip_count"] >= 1
    assert "animations" in metrics.get("extensions_preview", {})
    assert len(metrics["extensions_preview"]["animations"]) >= 1

    actual_failures = {c["rule_id"] for c in metrics["checks"] if not c["passed"]}
    expected_failures = set(spec["expected_failed_rules"])

    if spec["expected_pass"]:
        assert res.returncode == 0, f"{filename} failed in Blender: {actual_failures}\n{res.stderr}"
        assert metrics["passed"] is True
        assert not actual_failures
    else:
        assert res.returncode != 0, f"{filename} expected failure {expected_failures}, passed"
        assert metrics["passed"] is False
        assert expected_failures.issubset(actual_failures), (
            f"{filename}: expected {expected_failures}, got {actual_failures}"
        )


def test_static_and_unanimate_rig_zero_regression_and_expect_animations(tmp_path: Path) -> None:
    # Un-animated rigged GLB omits ANIM_* checks by default
    res_default = validate_gltf.validate_glb(
        FIXTURES_DIR / "good_rigged_char.glb",
        profile_name="default-lowpoly",
        category="character",
        rig_archetype="humanoid_core",
    )
    assert res_default["passed"] is True
    rule_ids_default = {c["rule_id"] for c in res_default["checks"]}
    assert not (rule_ids_default & set(validate_gltf.ANIM_RULE_IDS))

    # --expect-animations fails cleanly when 0 animations are present
    res_exp = validate_gltf.validate_glb(
        FIXTURES_DIR / "good_rigged_char.glb",
        profile_name="default-lowpoly",
        category="character",
        rig_archetype="humanoid_core",
        expect_animations=True,
    )
    assert res_exp["passed"] is False
    failed = {c["rule_id"] for c in res_exp["checks"] if not c["passed"]}
    assert set(validate_gltf.ANIM_RULE_IDS).issubset(failed)

    # Blender validate_3d --expect-animations on static GLB also fails ANIM_FLOOR_CONTACT_SANITY
    out_3d = tmp_path / "static_expect.json"
    proc = subprocess.run(
        [
            str(ROOT / "_tools" / "run_blender.sh"),
            "--python",
            str(ROOT / "_tools" / "blender" / "validate_3d.py"),
            "--",
            "--input",
            str(FIXTURES_DIR / "good_crate.glb"),
            "--expect-animations",
            "--out",
            str(out_3d),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    m3d = json.loads(out_3d.read_text(encoding="utf-8"))
    failed_3d = {c["rule_id"] for c in m3d["checks"] if not c["passed"]}
    assert "ANIM_CLIPS_VALID" in failed_3d
    assert "ANIM_FLOOR_CONTACT_SANITY" in failed_3d


def test_metadata_precedence_and_root_motion_and_double_cover(tmp_path: Path) -> None:
    base_bytes = _make_base_rig_bytes()

    # 1. GLB extras say loop=False, --clip-meta says loop=True on a broken-loop clip -> must fail ANIM_LOOP_CONTINUITY
    broken_glb = tmp_path / "extras_noloop.glb"
    broken_glb.write_bytes(
        build_fixtures.add_animations_to_glb(
            base_bytes,
            [
                {
                    "name": "test_clip",
                    "extras": {"fps": 30, "frame_count": 31, "loop": False, "root_motion": False},
                    "channels": [
                        {
                            "target": "body",
                            "path": "rotation",
                            "times": [0.0, 1.0],
                            "values": [(0.0, 0.0, 0.0, 1.0), (0.5, 0.0, 0.0, 0.8660254)],
                        }
                    ],
                }
            ],
        )
    )
    assert validate_gltf.validate_glb(broken_glb)["passed"] is True
    assert (
        validate_gltf.validate_glb(
            broken_glb,
            clip_meta={"name": "test_clip", "loop": True, "fps": 30},
        )["passed"]
        is False
    )

    # 2. Double-cover 360deg spin (-q0 at end) with hemisphere-continuous midpoints passes ANIM_LOOP_CONTINUITY
    spin_glb = tmp_path / "spin360.glb"
    spin_glb.write_bytes(
        build_fixtures.add_animations_to_glb(
            base_bytes,
            [
                {
                    "name": "spin_360",
                    "extras": {"fps": 30, "frame_count": 5, "loop": True, "root_motion": False},
                    "channels": [
                        {
                            "target": "body",
                            "path": "rotation",
                            "times": [0.0, 0.25, 0.5, 0.75, 1.0],
                            "values": [
                                (0.0, 0.0, 0.0, 1.0),
                                (0.7071068, 0.0, 0.0, 0.7071068),
                                (1.0, 0.0, 0.0, 0.0),
                                (0.7071068, 0.0, 0.0, -0.7071068),
                                (0.0, 0.0, 0.0, -1.0),
                            ],
                        }
                    ],
                }
            ],
        )
    )
    assert validate_gltf.validate_glb(spin_glb)["passed"] is True

    # 3. Root-motion XZ travel exempted on root_motion_bone when loop=True & root_motion=True
    rm_glb = tmp_path / "root_walk.glb"
    rm_glb.write_bytes(
        build_fixtures.add_animations_to_glb(
            base_bytes,
            [
                {
                    "name": "walk_rm",
                    "extras": {
                        "fps": 30,
                        "frame_count": 31,
                        "loop": True,
                        "root_motion": True,
                        "root_motion_bone": "root",
                    },
                    "channels": [
                        {
                            "target": "root",
                            "path": "translation",
                            "times": [0.0, 1.0],
                            "values": [(0.0, 0.0, 0.0), (0.0, 0.0, 1.5)],
                        }
                    ],
                }
            ],
        )
    )
    assert validate_gltf.validate_glb(rm_glb)["passed"] is True
    # Without root_motion=True, XZ travel fails loop continuity
    no_rm_res = validate_gltf.validate_glb(
        rm_glb,
        clip_meta={"name": "walk_rm", "loop": True, "root_motion": False},
    )
    assert no_rm_res["passed"] is False
    assert {c["rule_id"] for c in no_rm_res["checks"] if not c["passed"]} == {"ANIM_LOOP_CONTINUITY"}


def test_squash_stretch_and_profile_overrides(tmp_path: Path) -> None:
    base_bytes = _make_base_rig_bytes()

    # squash_stretch rig allows animated bone scale
    scale_glb = FIXTURES_DIR / "bad_anim_bone_scale.glb"
    assert validate_gltf.validate_glb(scale_glb, rig_archetype="articulated_rigid")["passed"] is False
    assert validate_gltf.validate_glb(scale_glb, rig_archetype="squash_stretch")["passed"] is True

    # raylib-retro max_duration_sec=15.0 vs default-lowpoly max_duration_sec=30.0
    long_dur_glb = tmp_path / "dur_20s.glb"
    long_dur_glb.write_bytes(
        build_fixtures.add_animations_to_glb(
            base_bytes,
            [
                {
                    "name": "long_idle",
                    "extras": {"fps": 24, "frame_count": 481, "loop": False, "root_motion": False},
                    "channels": [
                        {
                            "target": "body",
                            "path": "rotation",
                            "times": [0.0, 20.0],
                            "values": [(0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)],
                        }
                    ],
                }
            ],
        )
    )
    assert validate_gltf.validate_glb(long_dur_glb, profile_name="default-lowpoly")["passed"] is True
    retro_res = validate_gltf.validate_glb(long_dur_glb, profile_name="raylib-retro")
    assert retro_res["passed"] is False
    assert "ANIM_SAMPLERS_CLEAN" in {c["rule_id"] for c in retro_res["checks"] if not c["passed"]}

    # raylib-retro max_clips=16 vs default-lowpoly max_clips=32
    clips_17 = [
        {
            "name": f"clip_{i:02d}",
            "extras": {"fps": 24, "frame_count": 13, "loop": False, "root_motion": False},
            "channels": [
                {
                    "target": "body",
                    "path": "rotation",
                    "times": [0.0, 0.5],
                    "values": [(0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)],
                }
            ],
        }
        for i in range(17)
    ]
    many_glb = tmp_path / "clips_17.glb"
    many_glb.write_bytes(build_fixtures.add_animations_to_glb(base_bytes, clips_17))
    assert validate_gltf.validate_glb(many_glb, profile_name="default-lowpoly")["passed"] is True
    retro_many = validate_gltf.validate_glb(many_glb, profile_name="raylib-retro")
    assert retro_many["passed"] is False
    assert "ANIM_CLIPS_VALID" in {c["rule_id"] for c in retro_many["checks"] if not c["passed"]}


def test_anim_manifest_sync_cli_and_errors(tmp_path: Path) -> None:
    export_dir = tmp_path / "export"
    export_dir.mkdir()
    glb_path = export_dir / "chest.glb"
    shutil.copy2(FIXTURES_DIR / "good_anim_chest.glb", glb_path)
    (export_dir / "anim_open.gif").write_bytes(b"GIF89a")

    manifest = {
        "schema_version": "1.0.0",
        "id": "chest",
        "kind": "3d",
        "category": "prop",
        "profile": "default-lowpoly",
        "version": "0.1.0",
        "file": "chest.glb",
        "sha256": "0" * 64,
        "preview": "preview.png",
        "coordinate_system": {"up": "+Y", "forward": "+Z", "units": "meters", "pivot": "bottom-center"},
        "bounds": {"min": [-0.45, 0.0, -0.35], "max": [0.45, 0.8, 0.35], "size": [0.9, 0.8, 0.7]},
        "stats": {"triangles": 12, "vertices": 8, "meshes": 1, "materials": 1, "max_texture_px": 64, "file_bytes": glb_path.stat().st_size},
        "eval": {"deterministic_pass": True, "visual_checks_passed": 5, "visual_checks_total": 5, "attempts": 1, "human_approved": True},
        "tags": [],
        "extensions": {
            "rig": None,
            "animations": [
                {
                    "name": "open",
                    "index": 0,
                    "duration_sec": 0.8,
                    "fps": 30,
                    "frame_count": 25,
                    "loop": False,
                    "root_motion": False,
                    "root_motion_bone": None,
                    "root_motion_delta": None,
                    "preview": "anim_open.gif",
                    "events": [{"name": "chest_opened", "t_norm": 0.75, "t_sec": 0.6}],
                }
            ],
            "lods": [],
            "sockets": [],
        },
    }
    manifest_path = export_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # Passing CLI check with --manifest
    res_ok = subprocess.run(
        [sys.executable, "_tools/validate_gltf.py", str(glb_path), "--manifest", str(manifest_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_ok.returncode == 0, res_ok.stderr
    m_ok = json.loads(res_ok.stdout)
    assert any(c["rule_id"] == "ANIM_MANIFEST_SYNC" and c["passed"] for c in m_ok["checks"])

    # Break preview file & duration -> ANIM_MANIFEST_SYNC fails
    (export_dir / "anim_open.gif").unlink()
    manifest["extensions"]["animations"][0]["duration_sec"] = 2.5
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    res_bad = subprocess.run(
        [sys.executable, "_tools/validate_gltf.py", str(glb_path), "--manifest", str(manifest_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_bad.returncode != 0
    m_bad = json.loads(res_bad.stdout)
    sync_chk = next(c for c in m_bad["checks"] if c["rule_id"] == "ANIM_MANIFEST_SYNC")
    assert sync_chk["passed"] is False


def test_eval_gate_clip_merged_and_scene_routing(tmp_path: Path) -> None:
    # 1. --clip mode routing
    asset_dir = tmp_path / "gate-knight"
    clip_dir = asset_dir / "06_animate" / "clips" / "walk"
    clip_dir.mkdir(parents=True, exist_ok=True)
    (asset_dir / "CONTEXT.md").write_text(
        "---\nid: gate-knight\nkind: 3d\ncategory: character\nprofile: default-lowpoly\n---\n",
        encoding="utf-8",
    )
    visual_pass_md = (
        "---\nverdict: pass\nroute_on_fail: none\nchecks_passed: 5\nchecks_total: 5\n"
        "criteria:\n  ANIM_INTENT_AND_REF_MATCH: pass\n  ANIM_SILHOUETTE_AND_ARCS: pass\n"
        "  ANIM_WEIGHT_AND_CONTACT: pass\n  ANIM_DEFORMATION_AND_SOCKETS: pass\n"
        "  ANIM_LOOP_AND_TIMING: pass\n---\n"
    )
    (clip_dir / "visual_eval.md").write_text(visual_pass_md, encoding="utf-8")

    # ANIM_MANIFEST_SYNC failure -> 04_anim_export
    (clip_dir / "metrics.json").write_text(
        json.dumps({"passed": False, "checks": [{"rule_id": "ANIM_MANIFEST_SYNC", "passed": False}]}),
        encoding="utf-8",
    )
    r_sync = subprocess.run(
        [sys.executable, "_tools/eval_gate.py", str(asset_dir), "--clip", "walk"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_sync.returncode != 0
    assert (clip_dir / "check.md").read_text(encoding="utf-8").splitlines()[0].startswith("fail: 04_anim_export")

    # ANIM_LOOP_CONTINUITY failure -> 02_author
    (clip_dir / "metrics.json").write_text(
        json.dumps({"passed": False, "checks": [{"rule_id": "ANIM_LOOP_CONTINUITY", "passed": False}]}),
        encoding="utf-8",
    )
    r_auth = subprocess.run(
        [sys.executable, "_tools/eval_gate.py", str(asset_dir), "--clip", "walk"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_auth.returncode != 0
    assert (clip_dir / "check.md").read_text(encoding="utf-8").splitlines()[0].startswith("fail: 02_author")

    # Passing attempt -> pass (on attempt 3, still passes because final_pass=True!)
    (clip_dir / "metrics.json").write_text(
        json.dumps({"passed": True, "checks": [{"rule_id": "ANIM_LOOP_CONTINUITY", "passed": True}]}),
        encoding="utf-8",
    )
    r_pass = subprocess.run(
        [sys.executable, "_tools/eval_gate.py", str(asset_dir), "--clip", "walk"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_pass.returncode == 0
    assert (clip_dir / "check.md").read_text(encoding="utf-8").splitlines()[0] == "pass"

    # Visual fail routing to 01_anim_brief when valid
    (clip_dir / "history.jsonl").unlink()
    (clip_dir / "visual_eval.md").write_text(
        "---\nverdict: fail\nroute_on_fail: 01_anim_brief\nchecks_passed: 4\nchecks_total: 5\n"
        "criteria:\n  ANIM_INTENT_AND_REF_MATCH: fail\n  ANIM_SILHOUETTE_AND_ARCS: pass\n"
        "  ANIM_WEIGHT_AND_CONTACT: pass\n  ANIM_DEFORMATION_AND_SOCKETS: pass\n"
        "  ANIM_LOOP_AND_TIMING: pass\n---\n",
        encoding="utf-8",
    )
    r_vfail = subprocess.run(
        [sys.executable, "_tools/eval_gate.py", str(asset_dir), "--clip", "walk"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_vfail.returncode != 0
    assert (clip_dir / "check.md").read_text(encoding="utf-8").splitlines()[0].startswith("fail: 01_anim_brief")

    # 2. --merged mode
    merged_dir = asset_dir / "06_animate" / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    (merged_dir / "metrics.json").write_text(json.dumps({"passed": True, "checks": []}), encoding="utf-8")
    (merged_dir / "clips_meta.json").write_text(
        json.dumps({"schema_version": "1.0.0", "asset_id": "gate-knight", "clips": [{"name": "walk"}]}),
        encoding="utf-8",
    )
    # Clip check.md is currently fail -> --merged must fail
    r_m_fail = subprocess.run(
        [sys.executable, "_tools/eval_gate.py", str(asset_dir), "--merged"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_m_fail.returncode != 0
    assert (asset_dir / "06_animate" / "check.md").read_text(encoding="utf-8").splitlines()[0].startswith(
        "fail: 04_anim_export"
    )

    # Mark clip check.md pass -> --merged passes and writes 06_animate/check.md
    (clip_dir / "check.md").write_text("pass\n", encoding="utf-8")
    r_m_pass = subprocess.run(
        [sys.executable, "_tools/eval_gate.py", str(asset_dir), "--merged"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_m_pass.returncode == 0
    assert (asset_dir / "06_animate" / "check.md").read_text(encoding="utf-8").splitlines()[0] == "pass"

    # 3. --scene mode (without positional asset)
    scene_dir = tmp_path / "meadow-scene"
    (scene_dir / "03_eval").mkdir(parents=True, exist_ok=True)
    (scene_dir / "CONTEXT.md").write_text(
        "---\nscene_id: meadow-scene\nprofile: default-lowpoly\n---\n",
        encoding="utf-8",
    )
    (scene_dir / "03_eval" / "visual_eval.md").write_text(
        "---\nverdict: fail\nroute_on_fail: 02_choreo\nchecks_passed: 5\nchecks_total: 6\n"
        "criteria:\n  ANIM_INTENT_AND_REF_MATCH: pass\n  ANIM_SILHOUETTE_AND_ARCS: pass\n"
        "  ANIM_WEIGHT_AND_CONTACT: pass\n  ANIM_DEFORMATION_AND_SOCKETS: pass\n"
        "  ANIM_LOOP_AND_TIMING: pass\n  SCENE_CHOREOGRAPHY_COHESION: fail\n---\n",
        encoding="utf-8",
    )
    r_sc_fail = subprocess.run(
        [sys.executable, "_tools/eval_gate.py", "--scene", str(scene_dir)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_sc_fail.returncode != 0
    assert (scene_dir / "03_eval" / "check.md").read_text(encoding="utf-8").splitlines()[0].startswith("fail: 02_choreo")

    (scene_dir / "03_eval" / "visual_eval.md").write_text(
        "---\nverdict: pass\nroute_on_fail: none\nchecks_passed: 6\nchecks_total: 6\n"
        "criteria:\n  ANIM_INTENT_AND_REF_MATCH: pass\n  ANIM_SILHOUETTE_AND_ARCS: pass\n"
        "  ANIM_WEIGHT_AND_CONTACT: pass\n  ANIM_DEFORMATION_AND_SOCKETS: pass\n"
        "  ANIM_LOOP_AND_TIMING: pass\n  SCENE_CHOREOGRAPHY_COHESION: pass\n---\n",
        encoding="utf-8",
    )
    r_sc_pass = subprocess.run(
        [sys.executable, "_tools/eval_gate.py", "--scene", str(scene_dir)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_sc_pass.returncode == 0
    assert (scene_dir / "03_eval" / "check.md").read_text(encoding="utf-8").splitlines()[0] == "pass"
