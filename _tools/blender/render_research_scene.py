#!/usr/bin/env python3
"""Deterministic apples-to-apples EEVEE scene renderer for BEFORE vs AFTER RLVR research comparisons.

Loads the dojo courtyard, samurai bamboo stand, katana (attached to `hand_r`), and any
retargeted Yami clip GLB, rendering a locked-camera 6-panel keyframe strip + smooth GIF.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

if "--_compose" not in sys.argv:
    import bpy
    from mathutils import Euler, Matrix, Vector

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import kit  # noqa: E402


def _import_glb_group(filepath: Path, name_prefix: str) -> list[bpy.types.Object]:
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(
        filepath=str(filepath),
        import_pack_images=True,
        import_shading="NORMALS",
        disable_bone_shape=True,
    )
    added = [o for o in bpy.data.objects if o not in before]
    for o in added:
        o.name = f"{name_prefix}_{o.name}"
    return added


def _roots_of(objs: list[bpy.types.Object]) -> list[bpy.types.Object]:
    obj_set = set(objs)
    return [o for o in objs if o.parent not in obj_set]


def _setup_lighting_and_world(scene: bpy.types.Scene) -> None:
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 16
    if hasattr(scene.eevee, "use_shadows"):
        scene.eevee.use_shadows = True
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.view_settings.exposure = 0.15

    # Warm dusk-dojo sky world
    if scene.world is None:
        scene.world = bpy.data.worlds.new("DojoWorld")
    scene.world.use_nodes = True
    nt = scene.world.node_tree
    bg = next((n for n in nt.nodes if n.type == "BACKGROUND"), None)
    if bg is not None:
        bg.inputs["Color"].default_value = (0.14, 0.16, 0.22, 1.0)
        bg.inputs["Strength"].default_value = 0.65

    def _add_light(name: str, ltype: str, energy: float, color: tuple[float, float, float], loc: tuple[float, float, float], rot_deg: tuple[float, float, float], size: float = 2.0) -> None:
        ld = bpy.data.lights.new(name=name, type=ltype)
        ld.energy = energy
        ld.color = color
        if ltype == "AREA":
            ld.size = size
        elif ltype == "SUN":
            ld.angle = math.radians(2.0)
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        scene.collection.objects.link(lo)

    _add_light("KeySun", "SUN", 3.4, (1.0, 0.90, 0.76), (4.0, -4.0, 6.0), (52.0, 12.0, 35.0))
    _add_light("RimBack", "AREA", 240.0, (0.68, 0.52, 1.0), (-2.2, 2.8, 2.6), (62.0, 0.0, -145.0), size=2.4)
    _add_light("FillFront", "AREA", 95.0, (0.78, 0.86, 1.0), (2.6, -2.5, 2.0), (70.0, 0.0, 42.0), size=3.0)


def _attach_katana_to_hand(arm_obj: bpy.types.Object, katana_objs: list[bpy.types.Object]) -> None:
    """Attach katana root cleanly to Yami's right hand bone (`hand_r`) aligned along sword grip."""
    hand_bone = None
    for cand in ("hand_r", "mixamorig_righthand"):
        if cand in arm_obj.data.bones:
            hand_bone = cand
            break
    if not hand_bone:
        return
    roots = _roots_of(katana_objs)
    if not roots:
        return
    # Create holder empty parented to bone `hand_r`
    holder = bpy.data.objects.new("KatanaHandHolder", None)
    bpy.context.scene.collection.objects.link(holder)
    holder.parent = arm_obj
    holder.parent_type = "BONE"
    holder.parent_bone = hand_bone
    holder.matrix_parent_inverse = Matrix.Identity(4)
    # Place hilt grip in palm and point blade FORWARD/OUTWARD along thumb-side of hand (not backward!)
    holder.location = Vector((0.0, 0.03, 0.0))
    holder.rotation_euler = Euler((math.radians(-85.0), math.radians(180.0), math.radians(12.0)), "XYZ")

    for r in roots:
        r.parent = holder
        r.matrix_parent_inverse = Matrix.Identity(4)
        # Shift katana so grip (~0.20m up from pommel) sits in palm and blade extends forward (+Z in local)
        r.location = Vector((0.0, 0.0, -0.22))
        r.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
        r.scale = Vector((1.05, 1.05, 1.05))


def _compose_strip_and_gif(
    strip_frames: list[tuple[Path, str]],
    gif_frames_dir: Path | None,
    sheet_out: Path | None,
    gif_out: Path | None,
    mp4_out: Path | None,
    title: str,
    subtitle: str,
    gif_fps: int = 20,
) -> None:
    from PIL import Image, ImageDraw

    if sheet_out is not None and strip_frames:
        imgs = [Image.open(p).convert("RGB") for p, _ in strip_frames]
        tw, th = imgs[0].size
        cols = 3
        rows = (len(imgs) + cols - 1) // cols
        pad = 10
        header_h = 56
        label_h = 22
        canvas = Image.new("RGB", (cols * tw + (cols + 1) * pad, header_h + rows * (th + label_h + pad) + pad), (18, 20, 26))
        draw = ImageDraw.Draw(canvas)
        draw.text((pad + 4, 10), title, fill=(240, 242, 248))
        draw.text((pad + 4, 30), subtitle, fill=(170, 195, 225))
        for idx, (im, lbl) in enumerate(zip(imgs, [l for _, l in strip_frames])):
            r = idx // cols
            c = idx % cols
            x = pad + c * (tw + pad)
            y = header_h + r * (th + label_h + pad)
            canvas.paste(im, (x, y))
            draw.rectangle([x, y + th, x + tw, y + th + label_h], fill=(28, 32, 42))
            draw.text((x + 8, y + th + 4), lbl, fill=(220, 226, 235))
        sheet_out.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(sheet_out)
        print(f"pass: saved scene sheet -> {sheet_out}")

    if gif_out is not None and gif_frames_dir is not None:
        gif_out.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            pal = gif_frames_dir / "palette.png"
            subprocess.run(
                [ffmpeg, "-y", "-framerate", str(gif_fps), "-i", str(gif_frames_dir / "frame_%04d.png"),
                 "-vf", "palettegen=stats_mode=diff", str(pal)],
                check=True, capture_output=True,
            )
            subprocess.run(
                [ffmpeg, "-y", "-framerate", str(gif_fps), "-i", str(gif_frames_dir / "frame_%04d.png"),
                 "-i", str(pal), "-lavfi", "paletteuse=dither=bayer:bayer_scale=3", "-loop", "0", str(gif_out)],
                check=True, capture_output=True,
            )
            print(f"pass: saved scene GIF -> {gif_out}")

    if mp4_out is not None and gif_frames_dir is not None:
        mp4_out.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            subprocess.run(
                [ffmpeg, "-y", "-framerate", str(gif_fps), "-i", str(gif_frames_dir / "frame_%04d.png"),
                 "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4_out)],
                check=True, capture_output=True,
            )
            print(f"pass: saved scene MP4 -> {mp4_out}")


def _blender_main() -> int:
    parser = argparse.ArgumentParser(description="Render locked-camera BEFORE/AFTER Yami dojo slash scene.")
    parser.add_argument("--yami-clip", type=Path, required=True)
    parser.add_argument("--katana", type=Path, default=Path("assets/yami-katana/03_normalize/normalized.glb"))
    parser.add_argument("--bamboo", type=Path, default=Path("assets/samurai-bamboo-stand/03_normalize/normalized.glb"))
    parser.add_argument("--dojo", type=Path, default=Path("assets/dojo-courtyard-map/03_normalize/normalized.glb"))
    parser.add_argument("--label", type=str, default="BEFORE (Base MoMask)")
    parser.add_argument("--subtitle", type=str, default="")
    parser.add_argument("--sheet-out", type=Path, default=None)
    parser.add_argument("--gif-out", type=Path, default=None)
    parser.add_argument("--mp4-out", type=Path, default=None)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--video-width", type=int, default=480)
    parser.add_argument("--video-height", type=int, default=270)
    args = parser.parse_args(kit.parse_blender_argv())

    kit.clear_scene()
    scene = bpy.context.scene
    scene.render.fps = 30
    scene.render.fps_base = 1.0
    _setup_lighting_and_world(scene)

    # 1. Import Dojo Courtyard backdrop
    if args.dojo.is_file():
        dojo_objs = _import_glb_group(args.dojo, "Dojo")
        for r in _roots_of(dojo_objs):
            r.location = Vector((0.0, 0.0, 0.0))

    # 2. Import Animated Yami Clip
    yami_objs = _import_glb_group(args.yami_clip, "Yami")
    arm_obj = next((o for o in yami_objs if o.type == "ARMATURE"), None)
    if arm_obj is None:
        print("fail: yami clip has no armature", file=sys.stderr)
        return 1

    # Activate clip action cleanly
    act = bpy.data.actions[0] if bpy.data.actions else None
    if act is not None:
        ad = arm_obj.animation_data_create()
        for tr in ad.nla_tracks:
            tr.mute = True
        ad.action = act
        for sl in act.slots:
            if sl.target_id_type == "OBJECT":
                ad.action_slot = sl
                break
        fr0, fr1 = int(round(act.frame_range[0])), int(round(act.frame_range[1]))
    else:
        fr0, fr1 = 0, 100

    # 3. Attach Katana to hand_r
    if args.katana.is_file():
        kat_objs = _import_glb_group(args.katana, "Katana")
        _attach_katana_to_hand(arm_obj, kat_objs)

    # 4. Sample Yami's full forward trajectory so bamboo stand sits in katana reach without body clipping
    hips_pb = arm_obj.pose.bones.get("hips") or arm_obj.pose.bones[0]
    scene.frame_set(fr0)
    bpy.context.view_layer.update()
    start_pos = (arm_obj.matrix_world @ hips_pb.head).copy()
    mid_f = int(round(fr0 + 0.56 * (fr1 - fr0)))
    scene.frame_set(mid_f)
    bpy.context.view_layer.update()
    mid_pos = (arm_obj.matrix_world @ hips_pb.head).copy()
    scene.frame_set(fr1)
    bpy.context.view_layer.update()
    end_pos = (arm_obj.matrix_world @ hips_pb.head).copy()

    fwd_v = Vector((mid_pos.x - start_pos.x, mid_pos.y - start_pos.y, 0.0))
    if fwd_v.length < 0.15:
        fwd_v = Vector((0.0, -1.0, 0.0))
    else:
        fwd_v.normalize()
    # Measure furthest hip projection along fwd_v so Yami never walks through the bamboo stand
    max_proj = max(
        (mid_pos - start_pos).dot(fwd_v),
        (end_pos - start_pos).dot(fwd_v),
    )
    bamboo_pos = Vector((
        start_pos.x + fwd_v.x * (max_proj + 0.92),
        start_pos.y + fwd_v.y * (max_proj + 0.92),
        0.0,
    ))

    if args.bamboo.is_file():
        bam_objs = _import_glb_group(args.bamboo, "Bamboo")
        for r in _roots_of(bam_objs):
            r.location = bamboo_pos

    # 5. Locked Hero 3/4 Samurai Camera framing Yami's full body (head to boots) + bamboo stand
    cam_center = Vector(((start_pos.x + bamboo_pos.x) * 0.5, (start_pos.y + bamboo_pos.y) * 0.5, 0.92))
    side_v = Vector((-fwd_v.y, fwd_v.x, 0.0)).normalized()
    cam_loc = cam_center + side_v * 3.85 - fwd_v * 1.65 + Vector((0.0, 0.0, 0.95))
    cam_target = bpy.data.objects.new("SceneCamTarget", None)
    cam_target.location = cam_center
    scene.collection.objects.link(cam_target)

    cam_data = bpy.data.cameras.new("SceneCam")
    cam_data.lens = 35.0
    cam_obj = bpy.data.objects.new("SceneCam", cam_data)
    cam_obj.location = cam_loc
    scene.collection.objects.link(cam_obj)
    trk = cam_obj.constraints.new(type="TRACK_TO")
    trk.target = cam_target
    trk.track_axis = "TRACK_NEGATIVE_Z"
    trk.up_axis = "UP_Y"
    scene.camera = cam_obj

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    with tempfile.TemporaryDirectory(prefix="af_res_scene_") as tmp_s:
        tmp = Path(tmp_s)
        # Render 6-panel keyframe strip if requested
        strip_items: list[tuple[Path, str]] = []
        if args.sheet_out is not None:
            scene.render.resolution_x = 512
            scene.render.resolution_y = 288
            fracs = [0.0, 0.24, 0.45, 0.58, 0.74, 0.95]
            for idx, frac in enumerate(fracs):
                f_val = fr0 + frac * (fr1 - fr0)
                scene.frame_set(int(round(f_val)))
                bpy.context.view_layer.update()
                out_p = tmp / f"strip_{idx}.png"
                scene.render.filepath = str(out_p)
                bpy.ops.render.render(write_still=True)
                t_sec = (f_val - fr0) / 30.0
                strip_items.append((out_p, f"t={t_sec:.2f}s ({int(round(frac * 100))}%)"))

        # Render video frames for GIF and/or MP4
        gif_dir = None
        if args.gif_out is not None or args.mp4_out is not None:
            gif_dir = tmp / "gif"
            gif_dir.mkdir(parents=True, exist_ok=True)
            scene.render.resolution_x = args.video_width
            scene.render.resolution_y = args.video_height
            dur_sec = max(0.5, (fr1 - fr0) / 30.0)
            n_gif = max(20, int(round(dur_sec * args.fps)))
            for gi in range(n_gif):
                f_val = fr0 + (gi / float(max(1, n_gif - 1))) * (fr1 - fr0)
                scene.frame_set(int(round(f_val)))
                bpy.context.view_layer.update()
                scene.render.filepath = str(gif_dir / f"frame_{gi:04d}.png")
                bpy.ops.render.render(write_still=True)

        # Composite via repo venv Python (has Pillow)
        py_bin = Path(__file__).resolve().parents[2] / ".venv" / "bin" / "python"
        payload = {
            "strip": [[str(p), l] for p, l in strip_items],
            "gif_dir": str(gif_dir) if gif_dir else None,
            "sheet_out": str(args.sheet_out) if args.sheet_out else None,
            "gif_out": str(args.gif_out) if args.gif_out else None,
            "mp4_out": str(args.mp4_out) if args.mp4_out else None,
            "title": args.label,
            "subtitle": args.subtitle,
            "gif_fps": args.fps,
        }
        cfg_p = tmp / "comp.json"
        cfg_p.write_text(json.dumps(payload), encoding="utf-8")
        subprocess.run([str(py_bin), str(Path(__file__).resolve()), "--_compose", str(cfg_p)], check=True)

    return 0


def _compose_cli(cfg_path: str) -> int:
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    _compose_strip_and_gif(
        strip_frames=[(Path(p), l) for p, l in cfg["strip"]],
        gif_frames_dir=Path(cfg["gif_dir"]) if cfg["gif_dir"] else None,
        sheet_out=Path(cfg["sheet_out"]) if cfg["sheet_out"] else None,
        gif_out=Path(cfg["gif_out"]) if cfg["gif_out"] else None,
        mp4_out=Path(cfg["mp4_out"]) if cfg.get("mp4_out") else None,
        title=cfg["title"],
        subtitle=cfg["subtitle"],
        gif_fps=int(cfg["gif_fps"]),
    )
    return 0


if __name__ == "__main__":
    if "--_compose" in sys.argv:
        idx = sys.argv.index("--_compose")
        raise SystemExit(_compose_cli(sys.argv[idx + 1]))
    raise SystemExit(_blender_main())
