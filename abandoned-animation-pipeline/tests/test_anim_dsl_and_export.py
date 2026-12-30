"""Blender 5.3 Slotted Actions, IK foot lock, spring-damper, 360 spin, retargeting, merge, and export tests."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import jsonschema

ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT / "evals" / "fixtures" / "generated"
MANIFEST_SCHEMA = json.loads((ROOT / "_shared" / "schemas" / "asset-manifest.schema.json").read_text(encoding="utf-8"))
METRICS_SCHEMA = json.loads((ROOT / "_shared" / "schemas" / "eval-metrics.schema.json").read_text(encoding="utf-8"))
MOTION_PLAN_SCHEMA = json.loads((ROOT / "_shared" / "schemas" / "motion-plan.schema.json").read_text(encoding="utf-8"))

sys.path.insert(0, str(ROOT / "_tools"))
sys.path.insert(0, str(ROOT / "evals" / "fixtures"))

import build_fixtures  # noqa: E402
import export_asset  # noqa: E402
import motion_presets  # noqa: E402
import validate_gltf  # noqa: E402


def _run_blender(script: Path, args: list[str] | None = None) -> subprocess.CompletedProcess[str]:
    cmd = [str(ROOT / "_tools" / "run_blender.sh"), "--python", str(script)]
    if args:
        cmd.extend(["--", *args])
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)


def _make_humanoid_with_cape_glb(out_path: Path, scale: float = 1.0, include_sockets: bool = True) -> None:
    raw_bones = [
        ("root", None, (0.0, 0.0, 0.0)),
        ("hips", 0, (0.0, 0.92, 0.0)),
        ("spine", 1, (0.0, 1.04, 0.0)),
        ("chest", 2, (0.0, 1.22, 0.0)),
        ("cape_01", 3, (0.0, 1.38, -0.10)),
        ("cape_02", 4, (0.0, 1.05, -0.14)),
        ("cape_03", 5, (0.0, 0.72, -0.16)),
        ("neck", 3, (0.0, 1.44, 0.0)),
        ("head", 7, (0.0, 1.54, 0.0)),
        ("shoulder_l", 3, (0.04, 1.40, 0.0)),
        ("upper_arm_l", 9, (0.18, 1.41, 0.0)),
        ("lower_arm_l", 10, (0.38, 1.22, 0.0)),
        ("hand_l", 11, (0.56, 1.06, 0.0)),
        ("shoulder_r", 3, (-0.04, 1.40, 0.0)),
        ("upper_arm_r", 13, (-0.18, 1.41, 0.0)),
        ("lower_arm_r", 14, (-0.38, 1.22, 0.0)),
        ("hand_r", 15, (-0.56, 1.06, 0.0)),
        ("thigh_l", 1, (0.095, 0.90, 0.0)),
        ("shin_l", 17, (0.095, 0.47, 0.0)),
        ("foot_l", 18, (0.095, 0.07, 0.0)),
        ("toe_l", 19, (0.095, 0.015, 0.11)),
        ("thigh_r", 1, (-0.095, 0.90, 0.0)),
        ("shin_r", 21, (-0.095, 0.47, 0.0)),
        ("foot_r", 22, (-0.095, 0.07, 0.0)),
        ("toe_r", 23, (-0.095, 0.015, 0.11)),
    ]
    bones = [(n, p, (x * scale, y * scale, z * scale)) for (n, p, (x, y, z)) in raw_bones]

    # Build separate torso + left leg + right leg boxes so leg bones drive the feet
    pos: list[tuple[float, float, float]] = []
    norm: list[tuple[float, float, float]] = []
    uv: list[tuple[float, float]] = []
    idx: list[int] = []
    joints: list[tuple[int, int, int, int]] = []
    weights: list[tuple[float, float, float, float]] = []

    # Torso (y: 0.90..1.80)
    tp, tn, tu, ti = build_fixtures.box_geometry(0.22 * scale, 0.90 * scale, 1.80 * scale, 0.14 * scale)
    base = len(pos)
    pos.extend(tp)
    norm.extend(tn)
    uv.extend(tu)
    idx.extend(base + i for i in ti)
    for _, y, _ in tp:
        if y < 1.15 * scale:
            joints.append((1, 0, 0, 0))
            weights.append((1.0, 0.0, 0.0, 0.0))
        else:
            joints.append((3, 8, 0, 0))
            weights.append((0.5, 0.5, 0.0, 0.0))

    # Left and right leg boxes (y: 0.0..0.90)
    for ox, thigh_i, foot_i in ((0.095 * scale, 17, 19), (-0.095 * scale, 21, 23)):
        lp, ln, lu, li = build_fixtures.box_geometry(0.06 * scale, 0.0, 0.90 * scale, 0.08 * scale)
        base = len(pos)
        pos.extend((x + ox, y, z) for (x, y, z) in lp)
        norm.extend(ln)
        uv.extend(lu)
        idx.extend(base + i for i in li)
        for _, y, _ in lp:
            if y < 0.20 * scale:
                joints.append((foot_i, 0, 0, 0))
            else:
                joints.append((thigh_i, 0, 0, 0))
            weights.append((1.0, 0.0, 0.0, 0.0))

    sockets = (
        [
            {
                "name": "hand_r",
                "pos": (-0.56 * scale, 1.06 * scale, 0.0),
                "parent_joint_idx": 16,
                "extras": {"socket_type": "equip", "mate_mode": "aligned", "handedness": "right"},
            }
        ]
        if include_sockets
        else []
    )
    out_path.write_bytes(
        build_fixtures.build_rigged_socketed_glb(
            pos, norm, uv, idx, bones=bones, joints_per_vertex=joints, weights_per_vertex=weights, sockets=sockets, seed=501
        )
    )


def _make_windmill_glb(out_path: Path) -> None:
    pos, norm, uv, idx = build_fixtures.box_geometry(0.45, 0.0, 2.0, 0.45)
    bones = [
        ("root", None, (0.0, 0.0, 0.0)),
        ("tower", 0, (0.0, 0.2, 0.0)),
        ("rotor", 1, (0.0, 1.4, 0.4)),
    ]
    joints = [(1, 0, 0, 0) if y < 1.2 else (2, 0, 0, 0) for (_, y, _) in pos]
    weights = [(1.0, 0.0, 0.0, 0.0) for _ in pos]
    out_path.write_bytes(
        build_fixtures.build_rigged_socketed_glb(
            pos, norm, uv, idx, bones=bones, joints_per_vertex=joints, weights_per_vertex=weights, seed=502
        )
    )


def test_blender_slotted_actions_heterogeneous_durations(tmp_path: Path) -> None:
    in_glb = FIXTURES_DIR / "good_rigged_char.glb"
    out_glb = tmp_path / "multi_slot.glb"
    helper_py = tmp_path / "make_multi_slot.py"
    helper_py.write_text(
        f"""
import math
import sys
from pathlib import Path
from mathutils import Quaternion
sys.path.insert(0, str(Path("{ROOT / '_tools' / 'blender'}")))
import kit
import anim_actions

kit.clear_scene()
kit.import_glb("{in_glb}")
arm = kit.get_armature_objects()[0]

# Clip 1: 0.8s (24 frames @ 30fps)
a1, s1, cb1 = anim_actions.create_clip_action(arm, "quick_nod", frame_end=24, loop=True, fps=30)
anim_actions.write_bone_track(
    cb1, "head", [0, 12, 24],
    rotations=[Quaternion((1,0,0,0)), Quaternion((0.996, 0.087, 0, 0)), Quaternion((1,0,0,0))]
)

# Clip 2: 2.0s (60 frames @ 30fps)
a2, s2, cb2 = anim_actions.create_clip_action(arm, "slow_turn", frame_end=60, loop=True, fps=30)
anim_actions.write_bone_track(
    cb2, "hips", [0, 30, 60],
    rotations=[Quaternion((1,0,0,0)), Quaternion((0.966, 0, 0, 0.259)), Quaternion((1,0,0,0))]
)

kit.export_glb("{out_glb}", rigged=True, export_animations=True, animation_mode="ACTIONS")
""",
        encoding="utf-8",
    )
    res = _run_blender(helper_py)
    assert res.returncode == 0, f"Blender script failed:\n{res.stdout}\n{res.stderr}"
    assert out_glb.is_file()

    gltf_json, bin_blob, _, err = validate_gltf._parse_glb_file(out_glb)
    assert err is None and gltf_json is not None
    anims = gltf_json.get("animations") or []
    assert len(anims) == 2
    by_name = {a["name"]: a for a in anims}
    assert set(by_name.keys()) == {"quick_nod", "slow_turn"}

    def _anim_dur(a: dict) -> float:
        d = 0.0
        for s in a["samplers"]:
            rows = validate_gltf._decode_accessor(gltf_json, bin_blob, s["input"])
            d = max(d, float(rows[-1][0]))
        return d

    assert abs(_anim_dur(by_name["quick_nod"]) - 0.8) < 1e-3
    assert abs(_anim_dur(by_name["slow_turn"]) - 2.0) < 1e-3
    res_val = validate_gltf.validate_glb(out_glb, category="character", rig_archetype="humanoid_core")
    assert res_val["passed"] is True


def test_walk_ik_foot_lock_and_spring_damper_loop_closure(tmp_path: Path) -> None:
    char_glb = tmp_path / "knight_cape.glb"
    _make_humanoid_with_cape_glb(char_glb, scale=1.0)

    plan = motion_presets.generate_motion_plan(
        "walk_cycle", clip_name="walk", duration_sec=1.0, fps=30, params={"include_cape": True}
    )
    jsonschema.validate(instance=plan, schema=MOTION_PLAN_SCHEMA)
    plan_path = tmp_path / "walk_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    clip_glb = tmp_path / "walk.glb"
    meta_path = tmp_path / "clip_meta.json"
    res = _run_blender(
        ROOT / "_tools" / "blender" / "anim_dsl.py",
        ["--input", str(char_glb), "--plan", str(plan_path), "--out", str(clip_glb), "--meta-out", str(meta_path)],
    )
    assert res.returncode == 0, f"anim_dsl.py walk failed:\n{res.stdout}\n{res.stderr}"
    assert clip_glb.is_file() and meta_path.is_file()

    # Validate in Blender validate_3d.py
    metrics_path = tmp_path / "walk_metrics.json"
    v_res = _run_blender(
        ROOT / "_tools" / "blender" / "validate_3d.py",
        [
            "--input", str(clip_glb),
            "--category", "character",
            "--rig-archetype", "humanoid_core",
            "--check-animations",
            "--expect-animations",
            "--clip-meta", str(meta_path),
            "--out", str(metrics_path),
        ],
    )
    assert v_res.returncode == 0, f"validate_3d walk failed:\n{v_res.stdout}\n{v_res.stderr}"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    jsonschema.validate(instance=metrics, schema=METRICS_SCHEMA)
    assert metrics["passed"] is True
    floor_chk = next(c for c in metrics["checks"] if c["rule_id"] == "ANIM_FLOOR_CONTACT_SANITY")
    assert floor_chk["actual"]["min_y_yup"] >= -0.03

    # Verify cape spring-damper loop closure q[0] == q[-1] (double-cover aware)
    gltf_json, bin_blob, _, _ = validate_gltf._parse_glb_file(clip_glb)
    nodes = gltf_json["nodes"]
    cape_nodes = {i for i, n in enumerate(nodes) if str(n.get("name", "")).startswith("cape_")}
    assert len(cape_nodes) == 3
    anim0 = gltf_json["animations"][0]
    cape_rot_checked = 0
    for ch in anim0["channels"]:
        if ch["target"]["node"] in cape_nodes and ch["target"]["path"] == "rotation":
            rows = validate_gltf._decode_accessor(gltf_json, bin_blob, anim0["samplers"][ch["sampler"]]["output"])
            dot_abs = abs(sum(float(a) * float(b) for a, b in zip(rows[0], rows[-1])))
            assert dot_abs > 0.9999, f"Cape bone loop seam failed: |dot|={dot_abs}"
            cape_rot_checked += 1
    assert cape_rot_checked == 3


def test_360_euler_continuous_spin_and_retargeting(tmp_path: Path) -> None:
    # 1. 360-degree continuous spin on windmill rotor
    wm_glb = tmp_path / "windmill.glb"
    _make_windmill_glb(wm_glb)
    spin_plan = motion_presets.generate_motion_plan("continuous_spin", clip_name="spin_loop", duration_sec=2.0, fps=24)
    jsonschema.validate(instance=spin_plan, schema=MOTION_PLAN_SCHEMA)
    spin_plan_path = tmp_path / "spin_plan.json"
    spin_plan_path.write_text(json.dumps(spin_plan), encoding="utf-8")

    spin_glb = tmp_path / "spin.glb"
    spin_meta = tmp_path / "spin_meta.json"
    r_spin = _run_blender(
        ROOT / "_tools" / "blender" / "anim_dsl.py",
        ["--input", str(wm_glb), "--plan", str(spin_plan_path), "--out", str(spin_glb), "--meta-out", str(spin_meta)],
    )
    assert r_spin.returncode == 0, f"spin anim_dsl failed:\n{r_spin.stderr}"

    # Verify rotor preserves continuous 360deg rotation (-q0 at end) rather than collapsing to 0
    gj, bb, _, _ = validate_gltf._parse_glb_file(spin_glb)
    rotor_idx = next(i for i, n in enumerate(gj["nodes"]) if n.get("name") == "rotor")
    rotor_ch = next(c for c in gj["animations"][0]["channels"] if c["target"]["node"] == rotor_idx and c["target"]["path"] == "rotation")
    rots = validate_gltf._decode_accessor(gj, bb, gj["animations"][0]["samplers"][rotor_ch["sampler"]]["output"])
    assert len(rots) >= 5
    dot_end = sum(float(a) * float(b) for a, b in zip(rots[0], rots[-1]))
    assert dot_end < -0.999, f"Expected 360deg spin double-cover -q0 at t=1.0, got dot={dot_end}"
    assert validate_gltf.validate_glb(spin_glb, rig_archetype="kinetic_structure", clip_meta=json.loads(spin_meta.read_text()))["passed"] is True

    # 2. humanoid_core retargeting from 1.8m char to 1.2m char
    src_glb = tmp_path / "tall_char.glb"
    dst_glb = tmp_path / "short_char.glb"
    _make_humanoid_with_cape_glb(src_glb, scale=1.0, include_sockets=False)
    _make_humanoid_with_cape_glb(dst_glb, scale=0.667, include_sockets=True)

    src_plan = motion_presets.generate_motion_plan("idle_breathe", clip_name="idle", duration_sec=1.0, fps=30)
    src_plan_p = tmp_path / "idle_plan.json"
    src_plan_p.write_text(json.dumps(src_plan), encoding="utf-8")
    src_clip = tmp_path / "tall_idle.glb"
    r_src = _run_blender(
        ROOT / "_tools" / "blender" / "anim_dsl.py",
        ["--input", str(src_glb), "--plan", str(src_plan_p), "--out", str(src_clip)],
    )
    assert r_src.returncode == 0, r_src.stderr

    ret_clip = tmp_path / "short_idle.glb"
    ret_meta = tmp_path / "short_idle_meta.json"
    r_ret = _run_blender(
        ROOT / "_tools" / "blender" / "anim_dsl.py",
        [
            "--input", str(dst_glb),
            "--plan", str(src_plan_p),
            "--retarget-from", str(src_clip),
            "--out", str(ret_clip),
            "--meta-out", str(ret_meta),
        ],
    )
    assert r_ret.returncode == 0, f"retarget failed:\n{r_ret.stdout}\n{r_ret.stderr}"

    # Verify hips Y translation range scaled proportionally (~0.667x)
    def _hips_y_range(glb_p: Path) -> float:
        g_j, b_b, _, _ = validate_gltf._parse_glb_file(glb_p)
        h_idx = next(i for i, n in enumerate(g_j["nodes"]) if n.get("name") == "hips")
        h_ch = next(c for c in g_j["animations"][0]["channels"] if c["target"]["node"] == h_idx and c["target"]["path"] == "translation")
        vals = validate_gltf._decode_accessor(g_j, b_b, g_j["animations"][0]["samplers"][h_ch["sampler"]]["output"])
        ys = [float(v[1]) for v in vals]
        return max(ys) - min(ys)

    src_y_span = _hips_y_range(src_clip)
    dst_y_span = _hips_y_range(ret_clip)
    assert src_y_span > 0.005
    assert abs((dst_y_span / src_y_span) - 0.667) < 0.05, f"Expected ~0.667 ratio, got {dst_y_span}/{src_y_span}"

    v_ret = _run_blender(
        ROOT / "_tools" / "blender" / "validate_3d.py",
        [
            "--input", str(ret_clip),
            "--category", "character",
            "--rig-archetype", "humanoid_core",
            "--check-animations",
            "--expect-animations",
            "--clip-meta", str(ret_meta),
        ],
    )
    assert v_ret.returncode == 0, f"retargeted clip failed validation:\n{v_ret.stdout}\n{v_ret.stderr}"


def test_merge_idempotency_and_export_with_animations_and_manifest_only(tmp_path: Path) -> None:
    asset_id = "knight-anim-test"
    asset_dir = tmp_path / asset_id
    (asset_dir / "03_normalize").mkdir(parents=True)
    (asset_dir / "04_eval").mkdir(parents=True)
    (asset_dir / "05_export").mkdir(parents=True)
    (asset_dir / "06_animate" / "clips" / "idle").mkdir(parents=True)
    (asset_dir / "06_animate" / "clips" / "walk").mkdir(parents=True)
    (asset_dir / "06_animate" / "merged").mkdir(parents=True)

    (asset_dir / "CONTEXT.md").write_text(
        f"---\nid: {asset_id}\nkind: 3d\ncategory: character\nprofile: default-lowpoly\n"
        "rig_archetype: humanoid_core\nsockets: [hand_r]\nstatus: passed\npivot: bottom-center\n---\n",
        encoding="utf-8",
    )

    base_glb = asset_dir / "03_normalize" / "normalized.glb"
    _make_humanoid_with_cape_glb(base_glb, scale=1.0)

    # Compile 2 clips with heterogeneous durations (idle=1.2s, walk=1.0s)
    for cname, preset, dur in (("idle", "idle_breathe", 1.2), ("walk", "walk_cycle", 1.0)):
        cdir = asset_dir / "06_animate" / "clips" / cname
        pl = motion_presets.generate_motion_plan(preset, clip_name=cname, duration_sec=dur, fps=30)
        (cdir / "motion_plan.json").write_text(json.dumps(pl), encoding="utf-8")
        res = _run_blender(
            ROOT / "_tools" / "blender" / "anim_dsl.py",
            [
                "--input", str(base_glb),
                "--plan", str(cdir / "motion_plan.json"),
                "--out", str(cdir / "clip.glb"),
                "--meta-out", str(cdir / "clip_meta.json"),
            ],
        )
        assert res.returncode == 0, res.stderr
        (cdir / f"anim_{cname}.gif").write_bytes(b"GIF89a_stub")
        (cdir / "check.md").write_text("pass\n", encoding="utf-8")

    # Merge twice to assert strict idempotency
    merged_glb = asset_dir / "06_animate" / "merged" / "animated.glb"
    clips_meta_path = asset_dir / "06_animate" / "merged" / "clips_meta.json"
    for run_i in range(2):
        m_res = subprocess.run(
            [
                sys.executable,
                "_tools/blender/merge_anim_clips.py",
                "--base", str(base_glb),
                "--asset-dir", str(asset_dir),
                "--out", str(merged_glb),
                "--meta-out", str(clips_meta_path),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert m_res.returncode == 0, f"merge run {run_i} failed: {m_res.stderr}"
        if run_i == 0:
            first_bytes = merged_glb.read_bytes()
            first_meta = clips_meta_path.read_text(encoding="utf-8")
        else:
            assert merged_glb.read_bytes() == first_bytes, "merge_anim_clips.py is not idempotent!"
            assert clips_meta_path.read_text(encoding="utf-8") == first_meta

    # Validate merged GLB in Blender
    merged_metrics_path = asset_dir / "06_animate" / "merged" / "metrics.json"
    vm_res = _run_blender(
        ROOT / "_tools" / "blender" / "validate_3d.py",
        [
            "--input", str(merged_glb),
            "--asset-dir", str(asset_dir),
            "--check-animations",
            "--expect-animations",
            "--clip-meta", str(clips_meta_path),
            "--out", str(merged_metrics_path),
        ],
    )
    assert vm_res.returncode == 0, f"merged validate_3d failed:\n{vm_res.stdout}\n{vm_res.stderr}"
    merged_metrics = json.loads(merged_metrics_path.read_text(encoding="utf-8"))
    assert merged_metrics["stats"]["clip_count"] == 2
    assert len(merged_metrics["extensions_preview"]["animations"]) == 2

    # Populate base eval & export checks
    from PIL import Image
    Image.new("RGBA", (64, 64), (100, 120, 140, 255)).save(asset_dir / "04_eval" / "preview.png")
    shutil.copy2(merged_metrics_path, asset_dir / "04_eval" / "metrics.json")
    (asset_dir / "04_eval" / "visual_eval.md").write_text(
        "---\nverdict: pass\nroute_on_fail: none\nchecks_passed: 5\nchecks_total: 5\n---\n",
        encoding="utf-8",
    )
    (asset_dir / "04_eval" / "check.md").write_text("pass\n", encoding="utf-8")
    (asset_dir / "05_export" / "check.md").write_text("pass\n", encoding="utf-8")

    # --merged gate passes and writes 06_animate/check.md
    g_res = subprocess.run(
        [sys.executable, "_tools/eval_gate.py", str(asset_dir), "--merged"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert g_res.returncode == 0, g_res.stderr
    assert (asset_dir / "06_animate" / "check.md").read_text(encoding="utf-8").splitlines()[0] == "pass"

    # Export with animations
    out_root = tmp_path / "exports"
    ex_res = subprocess.run(
        [
            sys.executable,
            "_tools/export_asset.py",
            str(asset_dir),
            "--with-animations",
            "--out-root", str(out_root),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ex_res.returncode == 0, f"export_asset --with-animations failed:\n{ex_res.stdout}\n{ex_res.stderr}"

    exp_dir = out_root / "default-lowpoly" / asset_id
    exp_glb = exp_dir / f"{asset_id}.glb"
    exp_manifest_path = exp_dir / "manifest.json"
    assert exp_glb.is_file() and exp_manifest_path.is_file()
    assert (exp_dir / "anim_idle.gif").is_file() and (exp_dir / "anim_walk.gif").is_file()

    manifest = json.loads(exp_manifest_path.read_text(encoding="utf-8"))
    jsonschema.validate(instance=manifest, schema=MANIFEST_SCHEMA)
    assert len(manifest["extensions"]["animations"]) == 2

    # Test manifest_only socket stripping preserves valid animation channel target.node remapping
    stripped_glb = tmp_path / "stripped.glb"
    shutil.copy2(exp_glb, stripped_glb)
    did_strip = export_asset._strip_socket_nodes_from_glb(stripped_glb)
    assert did_strip is True
    gj_st, _, _, _ = validate_gltf._parse_glb_file(stripped_glb)
    assert not any(str(n.get("name", "")).startswith("socket_") for n in gj_st["nodes"])

    sync_chk = validate_gltf.check_anim_manifest_sync(
        stripped_glb, manifest, validate_gltf.load_profile("default-lowpoly"), export_dir=exp_dir
    )
    assert sync_chk["passed"] is True, sync_chk["message"]
    v_st = _run_blender(
        ROOT / "_tools" / "blender" / "validate_3d.py",
        [
            "--input", str(stripped_glb),
            "--category", "character",
            "--rig-archetype", "humanoid_core",
            "--check-animations",
            "--expect-animations",
            "--manifest", str(exp_manifest_path),
        ],
    )
    assert v_st.returncode == 0, f"stripped animated GLB failed validate_3d:\n{v_st.stdout}\n{v_st.stderr}"


def test_root_motion_composition_and_loop_seam_preservation(tmp_path: Path) -> None:
    char_glb = tmp_path / "knight_rm.glb"
    _make_humanoid_with_cape_glb(char_glb, scale=1.0)

    # 1. root_motion=True on both "hips" and "root" composes with pelvis + leg IK
    for rm_bone in ("hips", "root"):
        plan = motion_presets.generate_motion_plan(
            "walk_cycle", clip_name=f"walk_rm_{rm_bone}", duration_sec=1.0, fps=30, params={"include_cape": False}
        )
        plan["root_motion"] = True
        plan["root_motion_bone"] = rm_bone
        plan["root_motion_delta"] = [0.0, 0.0, 1.2]
        plan_p = tmp_path / f"walk_rm_{rm_bone}.json"
        plan_p.write_text(json.dumps(plan), encoding="utf-8")

        out_glb = tmp_path / f"walk_rm_{rm_bone}.glb"
        meta_p = tmp_path / f"walk_rm_{rm_bone}_meta.json"
        res = _run_blender(
            ROOT / "_tools" / "blender" / "anim_dsl.py",
            ["--input", str(char_glb), "--plan", str(plan_p), "--out", str(out_glb), "--meta-out", str(meta_p)],
        )
        assert res.returncode == 0, f"anim_dsl root_motion ({rm_bone}) failed:\n{res.stderr}"

        # Verify actual +Z_yup travel on rm_bone
        gj, bb, _, _ = validate_gltf._parse_glb_file(out_glb)
        rm_idx = next(i for i, n in enumerate(gj["nodes"]) if n.get("name") == rm_bone)
        rm_ch = next(
            c for c in gj["animations"][0]["channels"]
            if c["target"]["node"] == rm_idx and c["target"]["path"] == "translation"
        )
        locs = validate_gltf._decode_accessor(gj, bb, gj["animations"][0]["samplers"][rm_ch["sampler"]]["output"])
        dz = float(locs[-1][2]) - float(locs[0][2])
        assert abs(dz - 1.2) < 0.02, f"Expected +1.2m Z root motion on {rm_bone}, got {dz}"

        v_res = _run_blender(
            ROOT / "_tools" / "blender" / "validate_3d.py",
            [
                "--input", str(out_glb),
                "--category", "character",
                "--rig-archetype", "humanoid_core",
                "--check-animations",
                "--expect-animations",
                "--clip-meta", str(meta_p),
            ],
        )
        assert v_res.returncode == 0, f"root_motion ({rm_bone}) failed validate_3d:\n{v_res.stdout}\n{v_res.stderr}"

    # 2. 3deg loop seam mismatch is NOT masked by 1e-6 snap and fails ANIM_LOOP_CONTINUITY
    seam_plan = {
        "schema_version": "1.0.0",
        "clip_name": "seam_3deg",
        "archetype": "humanoid_core",
        "duration_sec": 1.0,
        "fps": 30,
        "loop": True,
        "keyframes": [
            {"t": 0.0, "curve_out": "ease_in_out", "chest": {"lean_fwd": 0.0}},
            {"t": 0.5, "curve_out": "ease_in_out", "chest": {"lean_fwd": 10.0}},
            {"t": 1.0, "curve_out": "ease_in_out", "chest": {"lean_fwd": 3.0}},
        ],
        "events": [],
    }
    seam_plan_p = tmp_path / "seam_plan.json"
    seam_plan_p.write_text(json.dumps(seam_plan), encoding="utf-8")
    seam_glb = tmp_path / "seam.glb"
    seam_meta = tmp_path / "seam_meta.json"
    r_seam = _run_blender(
        ROOT / "_tools" / "blender" / "anim_dsl.py",
        ["--input", str(char_glb), "--plan", str(seam_plan_p), "--out", str(seam_glb), "--meta-out", str(seam_meta)],
    )
    assert r_seam.returncode == 0, r_seam.stderr
    val_seam = validate_gltf.validate_glb(
        seam_glb,
        category="character",
        rig_archetype="humanoid_core",
        clip_meta=json.loads(seam_meta.read_text(encoding="utf-8")),
    )
    assert val_seam["passed"] is False
    failed_rules = {c["rule_id"] for c in val_seam["checks"] if not c["passed"]}
    assert "ANIM_LOOP_CONTINUITY" in failed_rules
