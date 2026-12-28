"""Reference ingester, render_anim_eval (sheet/GIF/MP4), and scene_choreo assembly tests."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import jsonschema
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = ROOT / "evals" / "fixtures" / "generated"
SCENE_MANIFEST_SCHEMA = json.loads(
    (ROOT / "_shared" / "schemas" / "scene-manifest.schema.json").read_text(encoding="utf-8")
)


def _run_blender(script: Path, args: list[str] | None = None) -> subprocess.CompletedProcess[str]:
    cmd = [str(ROOT / "_tools" / "run_blender.sh"), "--python", str(script)]
    if args:
        cmd.extend(["--", *args])
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)


def _make_synthetic_frames(count: int = 12, width: int = 128, height: int = 128, periodic: bool = True) -> list[Image.Image]:
    frames: list[Image.Image] = []
    for i in range(count):
        im = Image.new("RGB", (width, height), (28, 32, 40))
        draw = ImageDraw.Draw(im)
        phase = (i / max(1, count - 1)) * 2.0 * np.pi if periodic else (i / max(1, count - 1)) * np.pi
        cx = int(64 + 30 * np.sin(phase))
        cy = int(64 - 18 * abs(np.cos(phase)))
        draw.ellipse([cx - 18, cy - 18, cx + 18, cy + 18], fill=(220, 140, 60), outline=(255, 240, 200), width=2)
        draw.rectangle([20, 102, 108, 106], fill=(90, 160, 100))
        frames.append(im)
    return frames


def test_ingest_anim_ref_gif_mp4_and_sheet(tmp_path: Path) -> None:
    # 1. Synthetic variable-delay periodic GIF
    gif_frames = _make_synthetic_frames(count=12, periodic=True)
    delays = [40, 120, 40, 80, 40, 120, 40, 80, 40, 120, 40, 80]
    gif_path = tmp_path / "walk_ref.gif"
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=delays,
        loop=0,
    )
    out_gif_dir = tmp_path / "ref_gif"
    r_gif = subprocess.run(
        [sys.executable, "_tools/ingest_anim_ref.py", "--input", str(gif_path), "--out-dir", str(out_gif_dir)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_gif.returncode == 0, f"ingest_anim_ref GIF failed:\n{r_gif.stdout}\n{r_gif.stderr}"
    assert (out_gif_dir / "ref_strip.png").is_file()
    meta_gif = json.loads((out_gif_dir / "ref_meta.json").read_text(encoding="utf-8"))
    assert meta_gif["source_type"] == "gif"
    assert meta_gif["total_frames"] == 12
    assert len(meta_gif["variable_delays_ms"]) == 12
    assert meta_gif["variable_delays_ms"][1] == 120
    assert abs(meta_gif["duration_sec"] - sum(delays) / 1000.0) < 0.02
    assert meta_gif["loop_detected"] is True
    assert 6 <= len(meta_gif["beats"]) <= 12

    # 2. Synthetic FFmpeg MP4
    mp4_frames_dir = tmp_path / "mp4_src"
    mp4_frames_dir.mkdir()
    for idx, im in enumerate(_make_synthetic_frames(count=24, periodic=False)):
        im.save(mp4_frames_dir / f"f_{idx:03d}.png")
    mp4_path = tmp_path / "attack_ref.mp4"
    ff_res = subprocess.run(
        [
            "/usr/bin/ffmpeg",
            "-y",
            "-framerate",
            "24",
            "-i",
            str(mp4_frames_dir / "f_%03d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(mp4_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ff_res.returncode == 0, f"ffmpeg synthetic mp4 creation failed: {ff_res.stderr}"

    out_mp4_dir = tmp_path / "ref_mp4"
    r_mp4 = subprocess.run(
        [sys.executable, "_tools/ingest_anim_ref.py", "--input", str(mp4_path), "--out-dir", str(out_mp4_dir)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_mp4.returncode == 0, f"ingest_anim_ref MP4 failed:\n{r_mp4.stdout}\n{r_mp4.stderr}"
    assert (out_mp4_dir / "ref_strip.png").is_file()
    meta_mp4 = json.loads((out_mp4_dir / "ref_meta.json").read_text(encoding="utf-8"))
    assert meta_mp4["source_type"] == "video"
    assert meta_mp4["total_frames"] >= 20
    assert 6 <= len(meta_mp4["beats"]) <= 12

    # 3. Multi-panel pose sheet (4x1 grid with gutters)
    sheet_im = Image.new("RGB", (4 * 96 + 5 * 8, 112), (245, 245, 245))
    panel_frames = _make_synthetic_frames(count=4, width=96, height=96, periodic=False)
    for col, pf in enumerate(panel_frames):
        sheet_im.paste(pf, (8 + col * (96 + 8), 8))
    sheet_path = tmp_path / "pose_sheet.png"
    sheet_im.save(sheet_path)

    out_sheet_dir = tmp_path / "ref_sheet"
    r_sh = subprocess.run(
        [sys.executable, "_tools/ingest_anim_ref.py", "--input", str(sheet_path), "--out-dir", str(out_sheet_dir)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_sh.returncode == 0, f"ingest_anim_ref sheet failed:\n{r_sh.stdout}\n{r_sh.stderr}"
    meta_sh = json.loads((out_sheet_dir / "ref_meta.json").read_text(encoding="utf-8"))
    assert meta_sh["source_type"] == "sprite_sheet"
    assert meta_sh["total_frames"] == 4
    assert len(meta_sh["beats"]) == 4


def test_render_anim_eval_sheet_gif_mp4_and_socket_attach(tmp_path: Path) -> None:
    if not (FIXTURES_DIR / "good_anim_rig.glb").is_file():
        subprocess.run([sys.executable, "evals/fixtures/build_fixtures.py"], cwd=ROOT, check=True)

    # Create a quick ref_strip.png for Row 3 comparison
    ref_dir = tmp_path / "ref"
    ref_frames = _make_synthetic_frames(count=6, periodic=True)
    ref_gif = tmp_path / "ref.gif"
    ref_frames[0].save(ref_gif, save_all=True, append_images=ref_frames[1:], duration=100, loop=0)
    subprocess.run(
        [sys.executable, "_tools/ingest_anim_ref.py", "--input", str(ref_gif), "--out-dir", str(ref_dir)],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )

    clip_meta_path = tmp_path / "clip_meta.json"
    clip_meta_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "name": "idle_breathe",
                "duration_sec": 1.0,
                "fps": 30,
                "frame_count": 31,
                "loop": True,
                "root_motion": False,
                "events": [{"name": "breath_peak", "t_norm": 0.5, "t_sec": 0.5}],
            }
        ),
        encoding="utf-8",
    )

    sheet_out = tmp_path / "anim_idle_breathe_sheet.png"
    gif_out = tmp_path / "anim_idle_breathe.gif"
    mp4_out = tmp_path / "anim_idle_breathe.mp4"

    res = _run_blender(
        ROOT / "_tools" / "blender" / "render_anim_eval.py",
        [
            "--input", str(FIXTURES_DIR / "good_anim_rig.glb"),
            "--clip", "idle_breathe",
            "--clip-meta", str(clip_meta_path),
            "--ref-strip", str(ref_dir / "ref_strip.png"),
            "--attach", str(FIXTURES_DIR / "good_socketed_sword.glb"),
            "--parent-socket", "hand_r",
            "--child-socket", "grip_primary",
            "--sheet-out", str(sheet_out),
            "--gif-out", str(gif_out),
            "--mp4-out", str(mp4_out),
            "--fps", "12",
            "--tile-size", "128",
        ],
    )
    assert res.returncode == 0, f"render_anim_eval failed:\n{res.stdout}\n{res.stderr}"
    assert sheet_out.is_file() and sheet_out.stat().st_size > 1000
    assert gif_out.is_file() and gif_out.stat().st_size > 500
    assert mp4_out.is_file() and mp4_out.stat().st_size > 500

    with Image.open(sheet_out) as im:
        w, h = im.size
        assert w > 800 and h > 400
    with Image.open(gif_out) as gim:
        assert getattr(gim, "is_animated", False) is True

    probe = subprocess.run(
        ["/usr/bin/ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name", "-of", "json", str(mp4_out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0
    streams = json.loads(probe.stdout).get("streams", [])
    assert len(streams) == 1 and streams[0]["codec_name"] == "h264"


def test_scene_choreo_socket_mating_and_render_eval(tmp_path: Path) -> None:
    if not (FIXTURES_DIR / "good_anim_rig.glb").is_file():
        subprocess.run([sys.executable, "evals/fixtures/build_fixtures.py"], cwd=ROOT, check=True)

    scene_dir = tmp_path / "scenes" / "knight-meadow"
    (scene_dir / "02_choreo").mkdir(parents=True)
    (scene_dir / "03_eval").mkdir(parents=True)

    knight_glb = tmp_path / "knight.glb"
    sword_glb = tmp_path / "sword.glb"
    chest_glb = tmp_path / "chest.glb"
    shutil.copy2(FIXTURES_DIR / "good_anim_rig.glb", knight_glb)
    shutil.copy2(FIXTURES_DIR / "good_socketed_sword.glb", sword_glb)
    shutil.copy2(FIXTURES_DIR / "good_anim_chest.glb", chest_glb)

    # Provide canonical socket manifest for knight & sword
    knight_manifest = tmp_path / "knight_manifest.json"
    knight_manifest.write_text(
        json.dumps(
            {
                "extensions": {
                    "sockets": [
                        {
                            "name": "hand_r",
                            "mate_mode": "aligned",
                            "parent_bone": "hand_r",
                            "model_bind": {
                                "position": [-0.56, 1.06, 0.0],
                                "rotation_quat": [0.0, 0.0, 0.0, 1.0],
                                "scale": [1.0, 1.0, 1.0],
                            },
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    sword_manifest = tmp_path / "sword_manifest.json"
    sword_manifest.write_text(
        json.dumps(
            {
                "extensions": {
                    "sockets": [
                        {
                            "name": "grip_primary",
                            "mate_mode": "aligned",
                            "parent_bone": None,
                            "model_bind": {
                                "position": [0.0, 0.15, 0.0],
                                "rotation_quat": [0.0, 0.0, 0.0, 1.0],
                                "scale": [1.0, 1.0, 1.0],
                            },
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    scene_plan = {
        "schema_version": "1.0.0",
        "scene_id": "knight-meadow",
        "profile": "default-lowpoly",
        "duration_sec": 1.6,
        "fps": 24,
        "loop": True,
        "cast": [
            {
                "actor_id": "knight",
                "asset_id": "knight",
                "glb": str(knight_glb),
                "manifest": str(knight_manifest),
                "spawn_pos": [0.0, 0.0, 0.0],
                "spawn_rot_deg": [0.0, 0.0, 0.0],
            },
            {
                "actor_id": "broadsword",
                "asset_id": "broadsword",
                "glb": str(sword_glb),
                "manifest": str(sword_manifest),
                "spawn_pos": [0.0, 0.0, 0.0],
                "attach_to": {
                    "parent_actor": "knight",
                    "parent_socket": "hand_r",
                    "child_socket": "grip_primary",
                    "roll_deg": 0.0,
                },
            },
            {
                "actor_id": "chest",
                "asset_id": "chest",
                "glb": str(chest_glb),
                "spawn_pos": [1.4, 0.0, 0.4],
                "spawn_rot_deg": [0.0, -30.0, 0.0],
            },
        ],
        "timeline": [
            {
                "actor_id": "knight",
                "clip": "idle_breathe",
                "start_sec": 0.0,
                "duration_sec": 1.6,
                "loop": True,
                "world_path": [
                    {"t_sec": 0.0, "pos": [0.0, 0.0, 0.0], "rot_y_deg": 0.0},
                    {"t_sec": 1.6, "pos": [0.4, 0.0, 0.2], "rot_y_deg": 15.0},
                ],
            },
            {
                "actor_id": "chest",
                "clip": "open",
                "start_sec": 0.2,
                "duration_sec": 0.8,
                "loop": False,
            },
        ],
        "camera": {
            "mode": "static",
            "keyframes": [
                {"t_sec": 0.0, "pos": [2.2, 1.7, 3.0], "target": [0.6, 0.8, 0.2], "lens_mm": 35.0}
            ],
        },
        "outputs": {
            "preview_gif": "scene_preview.gif",
        },
    }
    plan_path = scene_dir / "02_choreo" / "scene_plan.json"
    plan_path.write_text(json.dumps(scene_plan, indent=2), encoding="utf-8")

    out_blend = scene_dir / "02_choreo" / "scene.blend"
    out_manifest = scene_dir / "02_choreo" / "scene_manifest.json"
    res = _run_blender(
        ROOT / "_tools" / "blender" / "scene_choreo.py",
        [
            "--scene-dir", str(scene_dir),
            "--plan", str(plan_path),
            "--out-blend", str(out_blend),
            "--out-manifest", str(out_manifest),
        ],
    )
    assert res.returncode == 0, f"scene_choreo failed:\n{res.stdout}\n{res.stderr}"
    assert out_blend.is_file() and out_manifest.is_file()

    manifest = json.loads(out_manifest.read_text(encoding="utf-8"))
    jsonschema.validate(instance=manifest, schema=SCENE_MANIFEST_SCHEMA)
    assert manifest["scene_id"] == "knight-meadow"
    assert len(manifest["cast"]) == 3
    assert len(manifest["timeline"]) == 2

    # Render scene visual eval sheet + GIF
    sheet_out = scene_dir / "03_eval" / "scene_eval_sheet.png"
    gif_out = scene_dir / "03_eval" / "scene_preview.gif"
    r_eval = _run_blender(
        ROOT / "_tools" / "blender" / "render_anim_eval.py",
        [
            "--scene-blend", str(out_blend),
            "--scene-manifest", str(out_manifest),
            "--sheet-out", str(sheet_out),
            "--gif-out", str(gif_out),
            "--fps", "10",
            "--tile-size", "128",
        ],
    )
    assert r_eval.returncode == 0, f"scene render_anim_eval failed:\n{r_eval.stdout}\n{r_eval.stderr}"
    assert sheet_out.is_file() and sheet_out.stat().st_size > 1000
    assert gif_out.is_file() and gif_out.stat().st_size > 500


def test_render_anim_eval_gif_anti_flicker_and_fps_snap(tmp_path: Path) -> None:
    if not (FIXTURES_DIR / "good_anim_rig.glb").is_file():
        subprocess.run([sys.executable, "evals/fixtures/build_fixtures.py"], cwd=ROOT, check=True)

    blender_tools = str(ROOT / "_tools" / "blender")
    if blender_tools not in sys.path:
        sys.path.insert(0, blender_tools)
    import render_anim_eval as rae

    # Verify centisecond FPS snapping
    assert rae.snap_gif_fps(24) == 25
    assert rae.snap_gif_fps(25) == 25
    assert rae.snap_gif_fps(12) == 10
    assert rae.snap_gif_fps(50) == 50

    # Render with --fps 24 (must snap GIF cleanly to 25fps -> uniform 40ms delays, zero judder)
    eevee_gif = tmp_path / "idle_eevee.gif"
    res_ee = _run_blender(
        ROOT / "_tools" / "blender" / "render_anim_eval.py",
        [
            "--input", str(FIXTURES_DIR / "good_anim_rig.glb"),
            "--clip", "idle_breathe",
            "--gif-out", str(eevee_gif),
            "--fps", "24",
            "--preview-width", "256",
            "--preview-height", "256",
        ],
    )
    assert res_ee.returncode == 0, f"EEVEE GIF render failed:\n{res_ee.stdout}\n{res_ee.stderr}"
    m_ee = rae.measure_gif_flicker(eevee_gif)
    assert m_ee["frame_count"] >= 20
    assert m_ee["unique_durations_ms"] == {40}, f"Expected uniform 40ms delays, got {m_ee['unique_durations_ms']}"
    assert m_ee["max_osc_ratio"] < 0.005, f"EEVEE GIF flicker too high: {m_ee}"

    # Also verify Workbench animated sequence disables cavity noise and has uniform delays
    wb_gif = tmp_path / "idle_workbench.gif"
    res_wb = _run_blender(
        ROOT / "_tools" / "blender" / "render_anim_eval.py",
        [
            "--input", str(FIXTURES_DIR / "good_anim_rig.glb"),
            "--clip", "idle_breathe",
            "--gif-out", str(wb_gif),
            "--fps", "25",
            "--render-engine", "workbench",
            "--preview-width", "256",
            "--preview-height", "256",
        ],
    )
    assert res_wb.returncode == 0, f"Workbench GIF render failed:\n{res_wb.stdout}\n{res_wb.stderr}"
    m_wb = rae.measure_gif_flicker(wb_gif)
    assert len(m_wb["unique_durations_ms"]) == 1, f"Workbench GIF judder: {m_wb['unique_durations_ms']}"
    assert m_wb["max_osc_ratio"] < 0.005, f"Workbench GIF flicker too high: {m_wb}"


def test_scene_choreo_nla_crossfade_atmosphere_and_wind(tmp_path: Path) -> None:
    # Build a deterministic 2-clip rigged GLB (pose_low -> pose_high) and a foliage_vertex_wind GLB
    rig_glb = tmp_path / "two_clip_actor.glb"
    foliage_glb = tmp_path / "wind_tuft.glb"
    build_script = tmp_path / "build_two_clip.py"
    build_script.write_text(
        f"""
import math, sys
from pathlib import Path
import bmesh, bpy
from bpy_extras import anim_utils
from mathutils import Euler

sys.path.insert(0, {str(ROOT / "_tools" / "blender")!r})
import kit

# 1. Two-clip rigged actor with dramatically different poses
kit.clear_scene()
scene = bpy.context.scene
scene.render.fps = 30
arm_d = bpy.data.armatures.new("TestArm")
arm_o = bpy.data.objects.new("TestArm", arm_d)
scene.collection.objects.link(arm_o)
bpy.context.view_layer.objects.active = arm_o
bpy.ops.object.mode_set(mode="EDIT")
b_root = arm_d.edit_bones.new("root")
b_root.head = (0, 0, 0); b_root.tail = (0, 0, 0.4)
b_arm = arm_d.edit_bones.new("arm_r")
b_arm.parent = b_root
b_arm.head = (0, 0, 0.4); b_arm.tail = (0.6, 0, 0.4)
bpy.ops.object.mode_set(mode="OBJECT")

mesh_d = bpy.data.meshes.new("ArmMesh")
bm = bmesh.new()
bmesh.ops.create_cube(bm, size=0.3)
bm.to_mesh(mesh_d); bm.free()
mesh_o = bpy.data.objects.new("ArmMesh", mesh_d)
scene.collection.objects.link(mesh_o)
vg = mesh_o.vertex_groups.new(name="arm_r")
vg.add([v.index for v in mesh_d.vertices], 1.0, "REPLACE")
mesh_o.parent = arm_o
mod = mesh_o.modifiers.new("Armature", "ARMATURE")
mod.object = arm_o

arm_o.animation_data_create()
for cname, angle_deg in (("pose_low", -60.0), ("pose_high", 75.0)):
    act = bpy.data.actions.new(cname)
    act.use_fake_user = True
    slot = act.slots.new(id_type="OBJECT", name=arm_o.name)
    cb = anim_utils.action_ensure_channelbag_for_slot(act, slot)
    q = Euler((math.radians(angle_deg), 0.0, 0.0), "XYZ").to_quaternion()
    for ci in range(4):
        fc = cb.fcurves.ensure('pose.bones["arm_r"].rotation_quaternion', index=ci, group_name="arm_r")
        for f in (0.0, 30.0):
            kp = fc.keyframe_points.insert(f, float(q[ci]), options={{"FAST"}})
            kp.interpolation = "LINEAR"
        fc.update()
    act.use_frame_range = True
    act.frame_start = 0.0; act.frame_end = 30.0
    tr = arm_o.animation_data.nla_tracks.new()
    tr.name = cname
    st = tr.strips.new(cname, 0, act)
    st.action_slot = slot

kit.export_glb({str(rig_glb)!r}, [arm_o, mesh_o], rigged=True, export_animations=True, animation_mode="NLA_TRACKS")

# 2. Foliage mesh with COLOR_0 height gradient (A=0 at z=0, A=1 at z=1)
kit.clear_scene()
f_mesh = bpy.data.meshes.new("TuftMesh")
bm2 = bmesh.new()
bmesh.ops.create_cube(bm2, size=0.4)
for v in bm2.verts:
    v.co.z = (v.co.z + 0.2) * 2.5  # z in [0, 1]
bm2.to_mesh(f_mesh); bm2.free()
f_obj = bpy.data.objects.new("TuftMesh", f_mesh)
bpy.context.scene.collection.objects.link(f_obj)
ca = f_mesh.color_attributes.new(name="Color", type="BYTE_COLOR", domain="CORNER")
for poly in f_mesh.polygons:
    for li in poly.loop_indices:
        v = f_mesh.vertices[f_mesh.loops[li].vertex_index]
        h = max(0.0, min(1.0, v.co.z))
        ca.data[li].color = (0.5, 0.5, h, h)
kit.export_glb({str(foliage_glb)!r}, [f_obj], rigged=False, export_animations=False)
""",
        encoding="utf-8",
    )
    r_build = _run_blender(build_script)
    assert r_build.returncode == 0, f"Fixture build failed:\n{r_build.stdout}\n{r_build.stderr}"

    def _assemble_and_measure(blend_in_override: float | None, tag: str) -> dict:
        sc_dir = tmp_path / f"scene_{tag}"
        (sc_dir / "02_choreo").mkdir(parents=True)
        tl_second: dict = {
            "actor_id": "hero",
            "clip": "pose_high",
            "start_sec": 1.0,
            "duration_sec": 1.0,
            "loop": False,
        }
        if blend_in_override is not None:
            tl_second["blend_in_sec"] = blend_in_override
        plan = {
            "schema_version": "1.0.0",
            "scene_id": f"crossfade-{tag}",
            "profile": "default-lowpoly",
            "duration_sec": 2.0,
            "fps": 30,
            "loop": False,
            "cast": [
                {"actor_id": "hero", "asset_id": "hero", "glb": str(rig_glb), "spawn_pos": [0.0, 0.0, 0.0]},
                {"actor_id": "tuft", "asset_id": "tuft", "glb": str(foliage_glb), "spawn_pos": [1.0, 0.0, 0.0]},
            ],
            "timeline": [
                {"actor_id": "hero", "clip": "pose_low", "start_sec": 0.0, "duration_sec": 1.0, "loop": True},
                tl_second,
            ],
        }
        plan_p = sc_dir / "02_choreo" / "scene_plan.json"
        plan_p.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        out_b = sc_dir / "02_choreo" / "scene.blend"
        out_m = sc_dir / "02_choreo" / "scene_manifest.json"
        r = _run_blender(
            ROOT / "_tools" / "blender" / "scene_choreo.py",
            ["--scene-dir", str(sc_dir), "--plan", str(plan_p), "--out-blend", str(out_b), "--out-manifest", str(out_m)],
        )
        assert r.returncode == 0, f"scene_choreo ({tag}) failed:\n{r.stdout}\n{r.stderr}"
        jsonschema.validate(instance=json.loads(out_m.read_text(encoding="utf-8")), schema=SCENE_MANIFEST_SCHEMA)

        probe_out = sc_dir / "probe.json"
        probe_py = sc_dir / "probe.py"
        probe_py.write_text(
            f"""
import json, bpy
bpy.ops.wm.open_mainfile(filepath={str(out_b)!r})
scene = bpy.context.scene
arm = [o for o in scene.objects if o.type == "ARMATURE"][0]
prev = None
deltas = []
for f in range(28, 39):
    scene.frame_set(f)
    bpy.context.view_layer.update()
    p = (arm.matrix_world @ arm.pose.bones["arm_r"].tail).copy()
    if prev is not None:
        deltas.append(float((p - prev).length))
    prev = p

strips = [st for tr in arm.animation_data.nla_tracks for st in tr.strips]
tuft = [o for o in scene.objects if o.type == "MESH" and "TuftMesh" in o.name][0]
scene.frame_set(0)
dg0 = bpy.context.evaluated_depsgraph_get()
m0 = tuft.evaluated_get(dg0).to_mesh()
v0 = [(v.co.x, v.co.z) for v in m0.vertices]
tuft.evaluated_get(dg0).to_mesh_clear()

scene.frame_set(20)
dg1 = bpy.context.evaluated_depsgraph_get()
m1 = tuft.evaluated_get(dg1).to_mesh()
v1 = [(v.co.x, v.co.z) for v in m1.vertices]
tuft.evaluated_get(dg1).to_mesh_clear()

base_move = max(abs(a[0] - b[0]) for a, b in zip(v0, v1) if a[1] < 0.05)
tip_move = max(abs(a[0] - b[0]) for a, b in zip(v0, v1) if a[1] > 0.9)

res = {{
    "max_delta": max(deltas),
    "boundary_delta_30": deltas[1],  # frame 29 -> 30
    "strip_blend_ins": [float(s.blend_in) for s in strips],
    "has_nordic_world": scene.world is not None and scene.world.name == "NordicDaylightWorld",
    "has_sun": any(o.type == "LIGHT" and o.data.type == "SUN" for o in scene.objects),
    "has_skirt": any(bool(o.get("af_env_backdrop")) for o in scene.objects),
    "has_wind_mod": any(m.name == "FoliageWind" for m in tuft.modifiers),
    "tuft_base_move": float(base_move),
    "tuft_tip_move": float(tip_move),
}}
with open({str(probe_out)!r}, "w") as fh:
    json.dump(res, fh)
""",
            encoding="utf-8",
        )
        rp = _run_blender(probe_py)
        assert rp.returncode == 0, f"probe ({tag}) failed:\n{rp.stdout}\n{rp.stderr}"
        return json.loads(probe_out.read_text(encoding="utf-8"))

    hard_cut = _assemble_and_measure(0.0, "hard")
    smooth = _assemble_and_measure(None, "smooth")  # defaults to 0.20s -> 6 frames at 30fps

    # Hard cut snaps in 1 frame; smooth default crossfade reduces max per-frame jump by > 3x
    assert hard_cut["max_delta"] > 0.6
    assert smooth["strip_blend_ins"] == [0.0, 6.0]
    assert smooth["max_delta"] < hard_cut["max_delta"] * 0.35, (
        f"Crossfade did not smooth transition: smooth={smooth['max_delta']:.4f} vs hard={hard_cut['max_delta']:.4f}"
    )
    assert smooth["boundary_delta_30"] < 0.05, f"Unexpected pop right at transition frame: {smooth['boundary_delta_30']}"

    # Verify Nordic atmosphere and foliage vertex wind sway
    assert smooth["has_nordic_world"] is True
    assert smooth["has_sun"] is True
    assert smooth["has_skirt"] is True
    assert smooth["has_wind_mod"] is True
    assert smooth["tuft_base_move"] < 1e-4, f"Foliage base moved: {smooth['tuft_base_move']}"
    assert smooth["tuft_tip_move"] > 0.005, f"Foliage tip did not sway: {smooth['tuft_tip_move']}"
