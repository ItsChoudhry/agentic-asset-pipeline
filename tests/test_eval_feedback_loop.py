"""Tests for static 3D profile tiers, geometric precision evals, and mandatory JSON feedback loop."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tomllib
from pathlib import Path

import jsonschema
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "_tools"))

import eval_feedback  # noqa: E402
import eval_gate  # noqa: E402
import rlvr_rewards  # noqa: E402
import visual_likeness  # noqa: E402
from PIL import Image, ImageDraw


def _make_closed_box(
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float
) -> tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float64,
    )
    tris = np.array(
        [
            [0, 2, 1], [0, 3, 2],  # -Z
            [4, 5, 6], [4, 6, 7],  # +Z
            [0, 1, 5], [0, 5, 4],  # -Y
            [2, 3, 7], [2, 7, 6],  # +Y
            [0, 4, 7], [0, 7, 3],  # -X
            [1, 2, 6], [1, 6, 5],  # +X
        ],
        dtype=np.int32,
    )
    return verts, tris


def _merge_meshes(
    parts: list[tuple[np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    all_v, all_t, all_p = [], [], []
    offset = 0
    for pid, (v, t) in enumerate(parts):
        all_v.append(v)
        all_t.append(t + offset)
        all_p.append(np.full(t.shape[0], pid, dtype=np.int32))
        offset += v.shape[0]
    return np.vstack(all_v), np.vstack(all_t), np.concatenate(all_p)


def _make_clean_character_mesh() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct a clean, non-clipping, watertight, +Y up, +Z forward character blockout."""
    parts = [
        # Left & right legs (separated across X=0)
        _make_closed_box(0.06, 0.22, 0.0, 0.86, -0.10, 0.14),
        _make_closed_box(-0.22, -0.06, 0.0, 0.86, -0.10, 0.14),
        # Torso
        _make_closed_box(-0.24, 0.24, 0.86, 1.48, -0.12, 0.14),
        # Left & right arms (A-pose clearance from torso)
        _make_closed_box(0.26, 0.62, 1.18, 1.44, -0.08, 0.08),
        _make_closed_box(-0.62, -0.26, 1.18, 1.44, -0.08, 0.08),
        # Head (watertight, slightly forward +Z nose ridge for feature prominence)
        _make_closed_box(-0.12, 0.12, 1.48, 1.80, -0.11, 0.13),
        # Distinct nose/brow relief protruding cleanly in +Z (zero overlap with head box)
        _make_closed_box(-0.03, 0.03, 1.58, 1.70, 0.131, 0.175),
        # Separated hair crown cap cleanly above/behind head (zero clipping into face)
        _make_closed_box(-0.13, 0.13, 1.805, 1.88, -0.13, 0.10),
    ]
    return _merge_meshes(parts)


def _make_smooth_uv_sphere(radius: float = 0.5, rings: int = 14, segs: int = 24) -> tuple[np.ndarray, np.ndarray]:
    verts = [[0.0, radius, 0.0]]
    for i in range(1, rings):
        phi = math.pi * i / rings
        y = radius * math.cos(phi)
        r = radius * math.sin(phi)
        for j in range(segs):
            theta = 2.0 * math.pi * j / segs
            verts.append([r * math.cos(theta), y, r * math.sin(theta)])
    verts.append([0.0, -radius, 0.0])
    tris = []
    # Top cap
    for j in range(segs):
        jn = (j + 1) % segs
        tris.append([0, 1 + jn, 1 + j])
    # Middle rings
    for i in range(rings - 2):
        r0 = 1 + i * segs
        r1 = 1 + (i + 1) * segs
        for j in range(segs):
            jn = (j + 1) % segs
            tris.append([r0 + j, r0 + jn, r1 + jn])
            tris.append([r0 + j, r1 + jn, r1 + j])
    # Bottom cap
    bot = len(verts) - 1
    rlast = 1 + (rings - 2) * segs
    for j in range(segs):
        jn = (j + 1) % segs
        tris.append([bot, rlast + j, rlast + jn])
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32)


def test_profiles_configure_character_environment_object_and_distinct_tiers() -> None:
    profiles_dir = ROOT / "_shared" / "profiles"
    expected_profiles = ("mid-poly", "high-poly", "modular-prop", "default-lowpoly", "raylib-retro")
    loaded: dict[str, dict] = {}
    for name in expected_profiles:
        p = profiles_dir / f"{name}.toml"
        assert p.is_file(), f"Missing profile {p}"
        with p.open("rb") as fh:
            data = tomllib.load(fh)
        loaded[name] = data
        assert data["eval_thresholds"]["require_json_feedback_loop"] is True
        for asset_type in ("character", "environment", "object"):
            assert asset_type in data["budgets_3d"], f"{name} missing budgets_3d.{asset_type}"
            assert asset_type in data["generation_profiles"], f"{name} missing generation_profiles.{asset_type}"
            gp = data["generation_profiles"][asset_type]
            assert gp["canonical_facing"] == "+Z"
            assert len(gp["prompt_modifiers"]) >= 1

    # Distinct mid-poly stylized, high-poly hero, and modular-prop generation tiers
    assert loaded["mid-poly"]["profile"]["tier"] == "mid-poly-stylized"
    assert loaded["mid-poly"]["eval_thresholds"]["kitchen_send_back"] is True
    assert loaded["mid-poly"]["rlvr_gates"]["enforce"] is True
    assert loaded["high-poly"]["profile"]["tier"] == "high-poly-hero"
    assert loaded["modular-prop"]["profile"]["tier"] == "modular-prop"
    assert loaded["high-poly"]["generation_profiles"]["character"]["default_lane"] == "colab-gen3d"
    assert loaded["modular-prop"]["generation_profiles"]["object"]["default_lane"] == "local-bpy"
    assert (
        loaded["high-poly"]["budgets_3d"]["object"]["max_triangles"]
        > loaded["mid-poly"]["budgets_3d"]["object"]["max_triangles"]
        > loaded["modular-prop"]["budgets_3d"]["object"]["max_triangles"]
    )
    assert loaded["modular-prop"]["coordinate_system"]["grid_snap_m"] == 0.25


def test_geometric_precision_detects_hair_into_face_clipping() -> None:
    # Clean character passes clipping check
    v_ok, t_ok, p_ok = _make_clean_character_mesh()
    res_ok = rlvr_rewards.evaluate_geometric_precision_rewards(
        v_ok, t_ok, category="character", part_ids=p_ok, symmetry_mode="bilateral_x"
    )
    chk_ok = {c["rule_id"]: c for c in res_ok["checks"]}
    assert chk_ok["MESH_CLIPPING_INTERPENETRATION"]["passed"] is True
    assert chk_ok["MESH_CLIPPING_INTERPENETRATION"]["actual"]["face_region_clipping_pairs"] == 0

    # Add a hair strand slab piercing straight through the head/face box
    hair_spike = _make_closed_box(-0.08, 0.08, 1.56, 1.72, -0.02, 0.20)
    parts_bad = [
        _make_closed_box(-0.12, 0.12, 1.48, 1.80, -0.11, 0.13),  # head/face
        _make_closed_box(-0.24, 0.24, 0.0, 1.48, -0.12, 0.14),   # body
        hair_spike,                                               # clipping hair slab!
    ]
    v_bad, t_bad, p_bad = _merge_meshes(parts_bad)
    res_bad = rlvr_rewards.evaluate_geometric_precision_rewards(
        v_bad, t_bad, category="character", part_ids=p_bad, symmetry_mode="bilateral_x"
    )
    chk_bad = {c["rule_id"]: c for c in res_bad["checks"]}
    assert chk_bad["MESH_CLIPPING_INTERPENETRATION"]["passed"] is False
    assert chk_bad["MESH_CLIPPING_INTERPENETRATION"]["actual"]["face_region_clipping_pairs"] > 0
    assert chk_bad["MESH_CLIPPING_INTERPENETRATION"]["actual"]["cross_part_pairs"] > 0


def test_geometric_precision_detects_non_manifold_and_sliver_distortion() -> None:
    v_box, t_box = _make_closed_box(-0.5, 0.5, 0.0, 1.0, -0.5, 0.5)
    res_ok = rlvr_rewards.evaluate_geometric_precision_rewards(v_box, t_box, category="object")
    chk_ok = {c["rule_id"]: c for c in res_ok["checks"]}
    assert chk_ok["MESH_GEOMETRIC_DISTORTION_MANIFOLD"]["passed"] is True
    assert chk_ok["MESH_GEOMETRIC_DISTORTION_MANIFOLD"]["actual"]["non_manifold_edges"] == 0

    # Add a non-manifold internal fin sharing an existing edge + a needle sliver triangle
    extra_v = np.array([[0.0, 0.5, 0.0], [2.0, 0.001, -0.5]], dtype=np.float64)
    v_bad = np.vstack([v_box, extra_v])
    # Edge (0, 1) now has 3 incident faces (non-manifold) + stretched sliver (0, 1, 9)
    t_bad = np.vstack([t_box, [[0, 1, 8], [0, 1, 9]]])
    res_bad = rlvr_rewards.evaluate_geometric_precision_rewards(
        v_bad,
        t_bad,
        category="object",
        thresholds={"max_non_manifold_edge_ratio": 0.0, "max_distortion_ratio": 0.01},
    )
    chk_bad = {c["rule_id"]: c for c in res_bad["checks"]}
    assert chk_bad["MESH_GEOMETRIC_DISTORTION_MANIFOLD"]["passed"] is False
    assert chk_bad["MESH_GEOMETRIC_DISTORTION_MANIFOLD"]["actual"]["non_manifold_edges"] >= 1
    assert chk_bad["MESH_GEOMETRIC_DISTORTION_MANIFOLD"]["actual"]["sliver_tris"] >= 1


def test_geometric_precision_detects_bad_orientation_and_featureless_blob() -> None:
    # Lying-flat Z-up character fails MESH_ORIENTATION_ALIGNMENT
    v_char, t_char, p_char = _make_clean_character_mesh()
    res_upright = rlvr_rewards.evaluate_geometric_precision_rewards(
        v_char, t_char, category="character", part_ids=p_char, symmetry_mode="bilateral_x"
    )
    chk_up = {c["rule_id"]: c for c in res_upright["checks"]}
    assert chk_up["MESH_ORIENTATION_ALIGNMENT"]["passed"] is True

    # Rotate character 90 deg around X so height lies flat along +Z (classic Z-up bug)
    v_flat = v_char.copy()
    v_flat[:, 1], v_flat[:, 2] = v_char[:, 2], v_char[:, 1]
    res_flat = rlvr_rewards.evaluate_geometric_precision_rewards(
        v_flat, t_char, category="character", part_ids=p_char, symmetry_mode="bilateral_x"
    )
    chk_flat = {c["rule_id"]: c for c in res_flat["checks"]}
    assert chk_flat["MESH_ORIENTATION_ALIGNMENT"]["passed"] is False

    # Smooth featureless sphere fails MESH_FEATURE_PROMINENCE on high-poly threshold
    v_sph, t_sph = _make_smooth_uv_sphere(radius=0.5, rings=16, segs=24)
    res_sph = rlvr_rewards.evaluate_geometric_precision_rewards(
        v_sph, t_sph, category="object", thresholds={"min_feature_prominence": 0.45}
    )
    chk_sph = {c["rule_id"]: c for c in res_sph["checks"]}
    assert chk_sph["MESH_FEATURE_PROMINENCE"]["passed"] is False
    assert chk_sph["MESH_FEATURE_PROMINENCE"]["score"] < 0.45


def test_eval_gate_emits_schema_valid_json_feedback_and_consumes_prompt_modifiers(tmp_path: Path) -> None:
    asset_dir = tmp_path / "hero-test"
    (asset_dir / "01_brief").mkdir(parents=True)
    (asset_dir / "04_eval").mkdir(parents=True)
    (asset_dir / "CONTEXT.md").write_text(
        "---\nid: hero-test\nkind: 3d\ncategory: character\nprofile: high-poly\n---\n",
        encoding="utf-8",
    )
    (asset_dir / "01_brief" / "prompt.md").write_text(
        "---\ntarget_height_m: 1.80\n---\nAnime swordsman hero in A-pose.\n",
        encoding="utf-8",
    )
    metrics = {
        "schema_version": "1.0.0",
        "asset_id": "hero-test",
        "kind": "3d",
        "category": "character",
        "profile": "high-poly",
        "target_file": "03_normalize/normalized.glb",
        "passed": False,
        "checks": [
            {
                "rule_id": "MESH_CLIPPING_INTERPENETRATION",
                "passed": False,
                "message": "Hair clipping into face (4 face_zone pairs)",
                "actual": {"face_region_clipping_pairs": 4},
                "limit": {"max_face_clipping_pairs": 0},
            },
            {
                "rule_id": "MESH_GEOMETRIC_DISTORTION_MANIFOLD",
                "passed": False,
                "message": "Non-manifold neck seam (12 non-manifold edges)",
                "actual": {"non_manifold_edges": 12},
                "limit": {"max_non_manifold_edge_ratio": 0.005},
            },
            {
                "rule_id": "MESH_FEATURE_PROMINENCE",
                "passed": False,
                "message": "Melted featureless face (R_feat=0.21)",
                "actual": {"R_feature_prominence": 0.21},
                "limit": 0.45,
            },
        ],
    }
    (asset_dir / "04_eval" / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (asset_dir / "04_eval" / "visual_eval.md").write_text(
        "---\nverdict: fail\nroute_on_fail: 02_generate\ncriteria:\n  SILHOUETTE_MATCH: pass\n  ZERO_VISUAL_DEFECTS: fail\n---\nHair clips forehead.\n",
        encoding="utf-8",
    )

    rc = eval_gate.main([str(asset_dir), "--attempt", "1"])
    assert rc == 1

    fb_path = asset_dir / "04_eval" / "feedback_loop.json"
    assert fb_path.is_file(), "eval_gate must automatically emit 04_eval/feedback_loop.json"
    check_text = (asset_dir / "04_eval" / "check.md").read_text(encoding="utf-8")
    assert "fail: 02_generate" in check_text
    assert "feedback_json: 04_eval/feedback_loop.json" in check_text

    # Validate feedback_loop.json strictly against JSON Schema Draft 2020-12
    schema = json.loads((ROOT / "_shared" / "schemas" / "eval-feedback.schema.json").read_text(encoding="utf-8"))
    fb_data = json.loads(fb_path.read_text(encoding="utf-8"))
    jsonschema.validate(instance=fb_data, schema=schema)

    assert fb_data["passed"] is False
    assert fb_data["route_on_fail"] == "02_generate"
    failed_ids = {r["rule_id"] for r in fb_data["failed_rules"]}
    assert {
        "MESH_CLIPPING_INTERPENETRATION",
        "MESH_GEOMETRIC_DISTORTION_MANIFOLD",
        "MESH_FEATURE_PROMINENCE",
        "ZERO_VISUAL_DEFECTS",
    }.issubset(failed_ids)
    assert fb_data["generation_overrides"]["carve_clipping_clearance"] is True
    assert fb_data["generation_overrides"]["remesh_watertight"] is True
    assert fb_data["generation_overrides"]["boost_face_detail_pass"] is True
    assert fb_data["generation_overrides"]["octree_resolution"] >= 416

    # Programmatically consume feedback_loop.json via CLI into next generation pass prompt modifiers
    applied_out = asset_dir / "02_generate" / "applied_feedback.json"
    res = subprocess.run(
        [
            sys.executable,
            "-I",
            str(ROOT / "_tools" / "eval_feedback.py"),
            "apply",
            "--feedback",
            str(fb_path),
            "--prompt",
            str(asset_dir / "01_brief" / "prompt.md"),
            "--out",
            str(applied_out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    applied = json.loads(applied_out.read_text(encoding="utf-8"))
    assert "Anime swordsman hero" in applied["compiled_prompt"]
    assert "hair clipping into face" in applied["negative_prompt"].lower()
    assert "carve_clipping_clearance" in applied["geometry_repair_actions"]
    assert "remesh_watertight" in applied["geometry_repair_actions"]
    assert "boost_face_detail_pass" in applied["geometry_repair_actions"]

    # Verify Kitchen Send-Back Ticket was dispatched to 02_generate and clears automatically on pass!
    ticket_path = asset_dir / "02_generate" / "kitchen_ticket.json"
    assert ticket_path.is_file(), "eval_gate must dispatch kitchen_ticket.json to owning stage"
    ticket = json.loads(ticket_path.read_text(encoding="utf-8"))
    assert ticket["stage"] == "02_generate"
    assert ticket["target_asset"] == "02_generate/raw.glb"
    assert "MESH_CLIPPING_INTERPENETRATION" in ticket["failed_rule_ids"]

    # Simulate orientation-only failure (visuals pass) -> must send ticket specifically to 03_normalize!
    (asset_dir / "04_eval" / "visual_eval.md").write_text(
        "---\nverdict: pass\nroute_on_fail: none\ncriteria:\n  SILHOUETTE_MATCH: pass\n  ZERO_VISUAL_DEFECTS: pass\n---\nLooks clean.\n",
        encoding="utf-8",
    )
    metrics_norm = {
        "schema_version": "1.0.0",
        "asset_id": "hero-test",
        "kind": "3d",
        "category": "character",
        "profile": "mid-poly",
        "target_file": "03_normalize/normalized.glb",
        "passed": False,
        "checks": [
            {
                "rule_id": "MESH_ORIENTATION_ALIGNMENT",
                "passed": False,
                "message": "Model rotated 90deg sideways",
            }
        ],
    }
    (asset_dir / "04_eval" / "metrics.json").write_text(json.dumps(metrics_norm), encoding="utf-8")
    rc2 = eval_gate.main([str(asset_dir), "--attempt", "2"])
    assert rc2 == 1
    assert not ticket_path.exists(), "stale 02_generate ticket must be cleared when routed to 03_normalize"
    norm_ticket = asset_dir / "03_normalize" / "kitchen_ticket.json"
    assert norm_ticket.is_file()
    nt_data = json.loads(norm_ticket.read_text(encoding="utf-8"))
    assert nt_data["stage"] == "03_normalize"
    assert nt_data["target_asset"] == "03_normalize/normalized.glb"
    assert nt_data["overrides"]["reorient_plus_z"] is True

    # On pass -> all kitchen tickets cleared!
    metrics_pass = dict(metrics_norm, passed=True, checks=[{"rule_id": "MESH_ORIENTATION_ALIGNMENT", "passed": True, "message": "ok"}])
    (asset_dir / "04_eval" / "metrics.json").write_text(json.dumps(metrics_pass), encoding="utf-8")
    (asset_dir / "04_eval" / "visual_eval.md").write_text(
        "---\nverdict: pass\nroute_on_fail: none\ncriteria:\n  SILHOUETTE_MATCH: pass\n---\nClean.\n",
        encoding="utf-8",
    )
    rc3 = eval_gate.main([str(asset_dir), "--attempt", "3"])
    assert rc3 == 0
    assert not norm_ticket.exists(), "passing eval must clear all stale kitchen tickets"


def test_root_cause_decision_engine_escalates_late_and_repeated_failures_upstream(tmp_path: Path) -> None:
    asset_dir = tmp_path / "upstream-test"
    (asset_dir / "01_brief").mkdir(parents=True)
    (asset_dir / "04_eval").mkdir(parents=True)
    (asset_dir / "CONTEXT.md").write_text(
        "---\nid: upstream-test\nkind: 3d\ncategory: character\nprofile: mid-poly\n---\n",
        encoding="utf-8",
    )
    (asset_dir / "01_brief" / "prompt.md").write_text("Chunky goblin archer.\n", encoding="utf-8")

    # Case 1: Late-discovered upstream failure at 03_normalize -> routes directly to 02_generate
    m_norm_discovery = {
        "passed": False,
        "checks": [{"rule_id": "RIG_SINGLE_SKIN", "passed": False, "message": "2 armatures in raw.glb"}],
    }
    _, t1, p1 = eval_feedback.emit_from_asset_dir(
        asset_dir,
        asset_id="upstream-test",
        category="character",
        profile="mid-poly",
        attempt=1,
        passed=False,
        discovered_at_stage="03_normalize",
        metrics=m_norm_discovery,
        root=ROOT,
    )
    assert p1["routing_decision"]["discovered_at_stage"] == "03_normalize"
    assert p1["routing_decision"]["root_cause_stage"] == "02_generate"
    assert t1 == asset_dir / "02_generate" / "kitchen_ticket.json"

    # Case 2: Repeat 02_generate clipping failure across consecutive attempts -> escalates upstream to 01_brief!
    (asset_dir / "04_eval" / "feedback_history.jsonl").unlink()
    m_clip = {
        "passed": False,
        "checks": [{"rule_id": "MESH_CLIPPING_INTERPENETRATION", "passed": False, "message": "hair clips face"}],
    }
    _, t_a1, p_a1 = eval_feedback.emit_from_asset_dir(
        asset_dir,
        asset_id="upstream-test",
        category="character",
        profile="mid-poly",
        attempt=1,
        passed=False,
        discovered_at_stage="04_eval",
        metrics=m_clip,
        root=ROOT,
    )
    assert p_a1["route_on_fail"] == "02_generate"
    assert p_a1["routing_decision"]["escalated_upstream"] is False
    assert t_a1 == asset_dir / "02_generate" / "kitchen_ticket.json"

    # Attempt 2 repeats exact same clipping failure -> must escalate upstream to 01_brief!
    _, t_a2, p_a2 = eval_feedback.emit_from_asset_dir(
        asset_dir,
        asset_id="upstream-test",
        category="character",
        profile="mid-poly",
        attempt=2,
        passed=False,
        discovered_at_stage="04_eval",
        metrics=m_clip,
        root=ROOT,
    )
    assert p_a2["route_on_fail"] == "01_brief"
    assert p_a2["routing_decision"]["escalated_upstream"] is True
    assert p_a2["routing_decision"]["prior_failed_stage"] == "02_generate"
    assert t_a2 == asset_dir / "01_brief" / "kitchen_ticket.json"
    assert not (asset_dir / "02_generate" / "kitchen_ticket.json").exists()

    # Case 3: Repeat 03_normalize failure -> escalates upstream to 02_generate!
    (asset_dir / "04_eval" / "feedback_history.jsonl").unlink()
    m_orient = {
        "passed": False,
        "checks": [{"rule_id": "MESH_ORIENTATION_ALIGNMENT", "passed": False, "message": "still sideways"}],
    }
    _, _, p_o1 = eval_feedback.emit_from_asset_dir(
        asset_dir, asset_id="upstream-test", category="character", profile="mid-poly", attempt=1, passed=False, metrics=m_orient, root=ROOT
    )
    assert p_o1["route_on_fail"] == "03_normalize"
    _, t_o2, p_o2 = eval_feedback.emit_from_asset_dir(
        asset_dir, asset_id="upstream-test", category="character", profile="mid-poly", attempt=2, passed=False, metrics=m_orient, root=ROOT
    )
    assert p_o2["route_on_fail"] == "02_generate"
    assert p_o2["routing_decision"]["escalated_upstream"] is True
    assert t_o2 == asset_dir / "02_generate" / "kitchen_ticket.json"


def test_visual_likeness_passes_matching_render_and_fails_mismatched_render(tmp_path: Path) -> None:
    def _draw_knight_icon(path: Path, body_rgb: tuple[int, int, int], shape: str = "knight") -> None:
        im = Image.new("RGB", (256, 256), (110, 115, 125))
        dr = ImageDraw.Draw(im)
        if shape == "knight":
            dr.rectangle([88, 120, 168, 220], fill=body_rgb)
            dr.ellipse([96, 52, 160, 120], fill=(165, 178, 98))
            dr.pieslice([92, 34, 164, 96], 180, 360, fill=(130, 140, 155))
        else:
            dr.rectangle([20, 180, 236, 210], fill=body_rgb)
        im.save(path)

    ref = tmp_path / "concept.png"
    good = tmp_path / "render_good.png"
    bad = tmp_path / "render_bad.png"
    _draw_knight_icon(ref, (40, 105, 225), "knight")
    _draw_knight_icon(good, (45, 110, 220), "knight")
    _draw_knight_icon(bad, (220, 50, 40), "bar")

    res_good = visual_likeness.evaluate_visual_likeness(ref, render_path=good, min_score=0.55)
    res_bad = visual_likeness.evaluate_visual_likeness(ref, render_path=bad, min_score=0.55)
    assert res_good["passed"] is True
    assert res_good["score"] > 0.80
    assert res_bad["passed"] is False
    assert res_bad["score"] < 0.55


def test_rig_head_bone_span_and_posed_stress_clipping_oracles() -> None:
    # Build simple character with rigid front skirt apron + thighs that swing into it on squat
    parts = [
        _make_closed_box(-0.22, 0.22, 0.42, 0.78, -0.15, 0.15),  # 0: torso/hips
        _make_closed_box(-0.18, 0.18, 0.79, 1.30, -0.15, 0.15),  # 1: tall chibi head+helm
        _make_closed_box(0.06, 0.19, 0.0, 0.32, -0.06, 0.06),    # 2: thigh_l (clean hip clearance)
        _make_closed_box(-0.19, -0.06, 0.0, 0.32, -0.06, 0.06),  # 3: thigh_r (clean hip clearance)
        _make_closed_box(-0.22, 0.22, 0.10, 0.36, 0.11, 0.15),   # 4: rigid front skirt wall blocking squat!
    ]
    verts, tris, part_ids = _merge_meshes(parts)
    edges = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    # Assign vertices to bones: 0=hips, 1=head, 2=thigh_l, 3=thigh_r
    bone_names = ["hips", "head", "thigh_l", "thigh_r"]
    bone_parents = [-1, 0, 0, 0]
    j_idx = np.zeros((verts.shape[0], 4), dtype=np.int32)
    j_wgt = np.zeros((verts.shape[0], 4), dtype=np.float64)
    # 8 verts per box
    for box_i, b_id in ((0, 0), (1, 1), (2, 2), (3, 3), (4, 0)):
        s, e = box_i * 8, (box_i + 1) * 8
        j_idx[s:e, 0] = b_id
        j_wgt[s:e, 0] = 1.0

    # Stubby 5cm head bone + rigid skirt blocking thigh squat -> BOTH new rules MUST FAIL!
    heads_bad = np.array(
        [[0.0, 0.40, 0.0], [0.0, 0.78, 0.0], [0.12, 0.35, 0.0], [-0.12, 0.35, 0.0]],
        dtype=np.float64,
    )
    tails_bad = np.array(
        [[0.0, 0.70, 0.0], [0.0, 0.83, 0.0], [0.12, 0.05, 0.0], [-0.12, 0.05, 0.0]],
        dtype=np.float64,
    )
    res_bad = rlvr_rewards.evaluate_rig_rewards(
        verts,
        edges,
        bone_names,
        heads_bad,
        tails_bad,
        bone_parents,
        j_idx,
        j_wgt,
        tris=tris,
        part_ids=part_ids,
        thresholds={"min_head_bone_span_ratio": 0.35, "max_posed_clipping_ratio": 0.008},
    )
    chks_bad = {c["rule_id"]: c for c in res_bad["checks"]}
    assert chks_bad["RIG_HEAD_BONE_SPAN"]["passed"] is False
    assert chks_bad["RIG_STRESS_CLIPPING"]["passed"] is False

    # Fix: full 26cm head bone + remove blocking rigid skirt wall -> BOTH new rules PASS!
    verts_ok, tris_ok, pids_ok = _merge_meshes(parts[:4])
    edges_ok = np.vstack([tris_ok[:, [0, 1]], tris_ok[:, [1, 2]], tris_ok[:, [2, 0]]])
    tails_ok = tails_bad.copy()
    tails_ok[1] = [0.0, 1.06, 0.0]  # 28cm / 52cm = 0.54 >= 0.35
    res_ok = rlvr_rewards.evaluate_rig_rewards(
        verts_ok,
        edges_ok,
        bone_names,
        heads_bad,
        tails_ok,
        bone_parents,
        j_idx[: verts_ok.shape[0]],
        j_wgt[: verts_ok.shape[0]],
        tris=tris_ok,
        part_ids=pids_ok,
        thresholds={"min_head_bone_span_ratio": 0.35, "max_posed_clipping_ratio": 0.008},
    )
    chks_ok = {c["rule_id"]: c for c in res_ok["checks"]}
    assert chks_ok["RIG_HEAD_BONE_SPAN"]["passed"] is True
    assert chks_ok["RIG_STRESS_CLIPPING"]["passed"] is True
