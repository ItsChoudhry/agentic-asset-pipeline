#!/usr/bin/env python3
"""Deterministic apples-to-apples EEVEE scene renderer with Two-Handed Katana Grip IK & Torso Collision Guard.

Fixes raw single-hand sword misalignment and bulky-character arm-torso clipping by:
  1. Pushing both wrist targets cleanly outside Yami's chest/head/pelvis collision capsules.
  2. Solving exact katana orientation from the natural two-handed hilt vector (or forearm outward
     aim when hands separate), pinning `socket_grip` (Z=0.24m) to `hand_r` palm.
  3. Solving analytical 2-bone Arm IK (`upper_arm_l -> forearm_l -> hand_l`) so the left hand
     physically grips the katana's lower hilt (Z=0.07m) without floating or torso clipping.
  4. Placing the samurai bamboo stand strictly outside Yami's full-clip body envelope right at
     the katana blade's peak forward cutting reach.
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
    from mathutils import Euler, Matrix, Quaternion, Vector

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

    if scene.world is None:
        scene.world = bpy.data.worlds.new("DojoWorld")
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


def _solve_bone_aim(pb: bpy.types.PoseBone, target_dir_arm: Vector) -> Quaternion:
    pb.rotation_mode = "QUATERNION"
    pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
    bpy.context.view_layer.update()
    cur_dir = (pb.matrix.to_3x3() @ Vector((0.0, 1.0, 0.0))).normalized()
    delta_arm = cur_dir.rotation_difference(target_dir_arm.normalized())
    new_q_arm = (delta_arm @ pb.matrix.to_quaternion()).normalized()
    parent_q_arm = pb.parent.matrix.to_quaternion() if pb.parent else Quaternion((1.0, 0.0, 0.0, 0.0))
    rest_rel = (
        (pb.bone.parent.matrix_local.to_quaternion().inverted() @ pb.bone.matrix_local.to_quaternion())
        if pb.bone.parent
        else pb.bone.matrix_local.to_quaternion()
    )
    return (rest_rel.inverted() @ parent_q_arm.inverted() @ new_q_arm).normalized()


def _solve_two_bone_arm_ik(
    arm_obj: bpy.types.Object,
    upper_name: str,
    fore_name: str,
    hand_name: str,
    target_wrist_world: Vector,
    elbow_pole_world: Vector,
) -> None:
    """Analytical Law-of-Cosines 2-bone Arm IK keeping elbow outward (never clipping torso)."""
    amw = arm_obj.matrix_world
    amw_inv = amw.inverted()
    mat3_inv = amw_inv.to_3x3()

    pb_u = arm_obj.pose.bones[upper_name]
    pb_f = arm_obj.pose.bones[fore_name]
    b_u = arm_obj.data.bones[upper_name]
    b_f = arm_obj.data.bones[fore_name]
    b_h = arm_obj.data.bones[hand_name]

    l1 = float((b_f.head_local - b_u.head_local).length)
    l2 = float((b_h.head_local - b_f.head_local).length)

    S = amw @ pb_u.head
    D = target_wrist_world - S
    dist = D.length
    if dist < 1e-4:
        return
    min_r = abs(l1 - l2) + 0.04
    max_r = 0.985 * (l1 + l2)
    d_c = max(min_r, min(max_r, dist))
    D_hat = D / dist
    T_c = S + D_hat * d_c

    pole = elbow_pole_world - elbow_pole_world.dot(D_hat) * D_hat
    if pole.length < 1e-4:
        pole = Vector((0.0, 0.0, -1.0)) - Vector((0.0, 0.0, -1.0)).dot(D_hat) * D_hat
    pole.normalize()

    cos_a = max(-1.0, min(1.0, (l1 * l1 + d_c * d_c - l2 * l2) / max(2.0 * l1 * d_c, 1e-6)))
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    E_w = S + l1 * (cos_a * D_hat + sin_a * pole)

    u_dir = (mat3_inv @ (E_w - S)).normalized()
    f_dir = (mat3_inv @ (T_c - E_w)).normalized()

    pb_u.rotation_quaternion = _solve_bone_aim(pb_u, u_dir)
    bpy.context.view_layer.update()
    pb_f.rotation_quaternion = _solve_bone_aim(pb_f, f_dir)
    bpy.context.view_layer.update()


def _push_out_of_capsule(pt: Vector, a: Vector, b: Vector, radius: float, fwd_bias: Vector) -> Vector:
    """Push world point `pt` cleanly outside line-segment capsule (a, b, radius) biased forward."""
    ab = b - a
    ab_len2 = ab.length_squared
    t = max(0.0, min(1.0, (pt - a).dot(ab) / ab_len2)) if ab_len2 > 1e-6 else 0.0
    closest = a + ab * t
    diff = pt - closest
    d = diff.length
    if d < radius:
        push_dir = diff.normalized() if d > 1e-4 else fwd_bias.normalized()
        # Bias outward push forward so hands never snap behind Yami's back!
        if push_dir.dot(fwd_bias) < 0.2:
            push_dir = (push_dir + fwd_bias * 0.85).normalized()
        return closest + push_dir * radius
    return pt


def _bake_two_handed_katana_and_collision_guard(
    scene: bpy.types.Scene,
    arm_obj: bpy.types.Object,
    katana_objs: list[bpy.types.Object],
    fr0: int,
    fr1: int,
) -> tuple[list[Vector], list[Vector]]:
    """Bake collision-free 2-handed katana grip + world-space katana keyframes across [fr0, fr1].

    Returns (body_hip_positions, katana_tip_positions) across all frames for collision-free bamboo placement.
    """
    kat_roots = _roots_of(katana_objs)
    if not kat_roots:
        return [], []
    # Create clean world-space animated parent for the katana (zero weird bone-tail offset!)
    kat_ctrl = bpy.data.objects.new("KatanaWorldCtrl", None)
    scene.collection.objects.link(kat_ctrl)
    kat_ctrl.rotation_mode = "QUATERNION"
    for r in kat_roots:
        r.parent = kat_ctrl
        r.matrix_parent_inverse = Matrix.Identity(4)
        # Shift katana so socket_grip (Z=0.24m) sits at kat_ctrl origin; blade extends +Z (+1.04m)
        r.location = Vector((0.0, 0.0, -0.24))
        r.rotation_euler = Euler((0.0, 0.0, 0.0), "XYZ")
        r.scale = Vector((1.0, 1.0, 1.0))

    needed = ("hips", "spine", "chest", "head", "upper_arm_r", "forearm_r", "hand_r", "upper_arm_l", "forearm_l", "hand_l")
    if not all(b in arm_obj.pose.bones for b in needed):
        return [], []

    hip_pts: list[Vector] = []
    tip_pts: list[Vector] = []
    prev_blade_dir: Vector | None = None
    prev_kat_q: Quaternion | None = None

    for f in range(fr0, fr1 + 1):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        amw = arm_obj.matrix_world

        p_hips = amw @ arm_obj.pose.bones["hips"].head
        p_chest = amw @ arm_obj.pose.bones["chest"].head
        p_chest_top = amw @ arm_obj.pose.bones["chest"].tail
        p_head = amw @ arm_obj.pose.bones["head"].head
        p_head_top = amw @ arm_obj.pose.bones["head"].tail
        p_sh_r = amw @ arm_obj.pose.bones["upper_arm_r"].head
        p_sh_l = amw @ arm_obj.pose.bones["upper_arm_l"].head

        # Character's true horizontal forward & right vectors at frame f
        right_v = (p_sh_r - p_sh_l)
        right_v.z = 0.0
        if right_v.length < 1e-4:
            right_v = Vector((-1.0, 0.0, 0.0))
        else:
            right_v.normalize()
        fwd_v = right_v.cross(Vector((0.0, 0.0, 1.0))).normalized()
        # In Blender rest pose, sh_r is -X, sh_l is +X -> right_v = (-1,0,0), right x up = (0, 1, 0)? Wait: (-1,0,0)x(0,0,1) = (0,+1,0) which is BACK!
        # Character rest faces -Y, so fwd = up x right = (0,0,1) x (-1,0,0) = (0, -1, 0)!
        fwd_v = Vector((0.0, 0.0, 1.0)).cross(right_v).normalized()

        # Raw right-hand & left-hand palm centers from base clip
        p_hr_raw = amw @ arm_obj.pose.bones["hand_r"].tail
        p_hl_raw = amw @ arm_obj.pose.bones["hand_l"].tail

        # 1. Push right hand cleanly outside bulky torso (r=0.29m) & head (r=0.22m) capsules so arms NEVER clip chest/face!
        p_hr = _push_out_of_capsule(p_hr_raw, p_hips, p_chest_top, radius=0.31, fwd_bias=fwd_v)
        p_hr = _push_out_of_capsule(p_hr, p_head, p_head_top, radius=0.24, fwd_bias=fwd_v)
        # Keep right hand comfortably in front of chest plane (at least +0.16m forward when low/mid)
        rel_r = p_hr - p_chest
        if rel_r.dot(fwd_v) < 0.14 and p_hr.z < p_head.z:
            p_hr = p_hr + fwd_v * (0.14 - rel_r.dot(fwd_v))

        # 2. Solve right arm 2-bone IK with outward-downward elbow pole (eliminates shoulder/bicep chest clipping!)
        el_pole_r = (right_v * 0.85 - fwd_v * 0.25 + Vector((0.0, 0.0, -0.55))).normalized()
        _solve_two_bone_arm_ik(arm_obj, "upper_arm_r", "forearm_r", "hand_r", p_hr, el_pole_r)
        # Re-read exact achieved right palm center
        p_palm_r = amw @ arm_obj.pose.bones["hand_r"].tail
        p_elbow_r = amw @ arm_obj.pose.bones["forearm_r"].head

        # 3. Compute natural physical katana blade direction (+Z of katana = pommel -> grip -> tip):
        #    Aim cleanly forward & slightly upward/outward from forearm + chest facing, blended smoothly!
        fore_dir = (p_palm_r - p_elbow_r)
        fore_dir = fore_dir.normalized() if fore_dir.length > 1e-4 else fwd_v
        # Raise blade naturally when hands are overhead (chamber), sweep forward-downward during strike!
        hand_elev = (p_palm_r.z - p_chest.z)
        if hand_elev > 0.25:
            # High overhead chamber: blade angled upward & forward-back like samurai jodan-no-kamae
            raw_blade = (fwd_v * 0.65 + Vector((0.0, 0.0, 0.76)) - right_v * 0.12).normalized()
        else:
            # Mid/low guard or slash: blade extends forward along forearm + forward bias, NEVER into ground or body!
            raw_blade = (fore_dir * 0.55 + fwd_v * 0.75 + Vector((0.0, 0.0, max(-0.18, hand_elev * 0.6)))).normalized()
        # Prevent blade from ever pointing backward into torso
        if raw_blade.dot(fwd_v) < 0.25:
            raw_blade = (raw_blade + fwd_v * 0.75).normalized()
        if prev_blade_dir is not None:
            blade_dir = (prev_blade_dir * 0.55 + raw_blade * 0.45).normalized()
        else:
            blade_dir = raw_blade
        prev_blade_dir = blade_dir.copy()

        # 4. Construct orthonormal katana frame: +Z = blade_dir, +Y = cutting edge (aligned toward forward-down)
        z_ax = blade_dir
        edge_hint = (fwd_v * 0.5 + Vector((0.0, 0.0, -0.85))).normalized()
        x_ax = edge_hint.cross(z_ax)
        if x_ax.length < 1e-4:
            x_ax = right_v
        x_ax.normalize()
        y_ax = z_ax.cross(x_ax).normalized()
        kat_mat3 = Matrix((
            (x_ax.x, y_ax.x, z_ax.x),
            (x_ax.y, y_ax.y, z_ax.y),
            (x_ax.z, y_ax.z, z_ax.z),
        ))
        kat_q = kat_mat3.to_quaternion().normalized()
        if prev_kat_q is not None and kat_q.dot(prev_kat_q) < 0.0:
            kat_q = -kat_q
        prev_kat_q = kat_q.copy()

        kat_ctrl.location = p_palm_r
        kat_ctrl.rotation_quaternion = kat_q
        kat_ctrl.keyframe_insert(data_path="location", frame=f)
        kat_ctrl.keyframe_insert(data_path="rotation_quaternion", frame=f)

        # 5. Pin LEFT HAND (`hand_l`) onto katana's lower hilt (16cm below right hand along -blade_dir)!
        p_grip_2 = p_palm_r - blade_dir * 0.16
        # Guard left grip against torso capsule too
        p_grip_2 = _push_out_of_capsule(p_grip_2, p_hips, p_chest_top, radius=0.28, fwd_bias=fwd_v)
        el_pole_l = (-right_v * 0.85 - fwd_v * 0.25 + Vector((0.0, 0.0, -0.55))).normalized()
        _solve_two_bone_arm_ik(arm_obj, "upper_arm_l", "forearm_l", "hand_l", p_grip_2, el_pole_l)

        # Keyframe both solved arm chains so Blender plays them cleanly during render
        for bn in ("upper_arm_r", "forearm_r", "upper_arm_l", "forearm_l"):
            arm_obj.pose.bones[bn].keyframe_insert(data_path="rotation_quaternion", frame=f)

        hip_pts.append(p_hips.copy())
        tip_pts.append((p_palm_r + blade_dir * 1.04).copy())

    return hip_pts, tip_pts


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
    parser = argparse.ArgumentParser(description="Render locked-camera BEFORE/AFTER Yami dojo slash scene with 2H Katana IK.")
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

    if args.dojo.is_file():
        dojo_objs = _import_glb_group(args.dojo, "Dojo")
        for r in _roots_of(dojo_objs):
            r.location = Vector((0.0, 0.0, 0.0))

    yami_objs = _import_glb_group(args.yami_clip, "Yami")
    arm_obj = next((o for o in yami_objs if o.type == "ARMATURE"), None)
    if arm_obj is None:
        print("fail: yami clip has no armature", file=sys.stderr)
        return 1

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

    kat_objs: list[bpy.types.Object] = []
    if args.katana.is_file():
        kat_objs = _import_glb_group(args.katana, "Katana")

    # Bake 2-handed katana grip IK + torso/head self-collision push-out across every frame!
    hip_pts, tip_pts = _bake_two_handed_katana_and_collision_guard(scene, arm_obj, kat_objs, fr0, fr1)

    start_pos = hip_pts[0] if hip_pts else Vector((0.0, 0.0, 0.98))
    end_pos = hip_pts[-1] if hip_pts else Vector((0.0, -1.0, 0.98))
    fwd_v = Vector((end_pos.x - start_pos.x, end_pos.y - start_pos.y, 0.0))
    if fwd_v.length < 0.25:
        fwd_v = Vector((0.0, -1.0, 0.0))
    else:
        fwd_v.normalize()

    # Place bamboo stand strictly BEYOND Yami's maximum body hip reach (+1.15m) so body NEVER clips stand,
    # while staying right inside the 1.28m katana blade's cutting arc!
    max_hip_proj = max(((p - start_pos).dot(fwd_v) for p in hip_pts), default=0.0)
    mean_lat = sum((p - start_pos).dot(Vector((-fwd_v.y, fwd_v.x, 0.0))) for p in hip_pts) / max(1, len(hip_pts))
    side_v = Vector((-fwd_v.y, fwd_v.x, 0.0)).normalized()
    bamboo_pos = Vector((
        start_pos.x + fwd_v.x * (max_hip_proj + 1.42) + side_v.x * mean_lat,
        start_pos.y + fwd_v.y * (max_hip_proj + 1.42) + side_v.y * mean_lat,
        0.0,
    ))

    if args.bamboo.is_file():
        bam_objs = _import_glb_group(args.bamboo, "Bamboo")
        for r in _roots_of(bam_objs):
            r.location = bamboo_pos

    # Locked Hero 3/4 Samurai Camera framing Yami + full katana arc + bamboo stand
    cam_center = Vector(((start_pos.x + bamboo_pos.x) * 0.5, (start_pos.y + bamboo_pos.y) * 0.5, 0.95))
    cam_loc = cam_center + side_v * 4.10 - fwd_v * 1.55 + Vector((0.0, 0.0, 0.95))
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
