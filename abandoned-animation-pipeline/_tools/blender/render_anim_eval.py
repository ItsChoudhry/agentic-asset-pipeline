#!/usr/bin/env python3
"""Render Animation & Scene Visual QA Sheet, GIF, and MP4 via Blender 5.3 EEVEE/Workbench + Pillow + FFmpeg."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# Exact GIF centisecond (10ms) frame-rate divisors of 100 Hz
GIF_VALID_FPS: tuple[int, ...] = (1, 2, 4, 5, 10, 20, 25, 50)
GIF_PREVIEW_FPS: tuple[int, ...] = (10, 20, 25, 50)


def snap_gif_fps(fps: float, max_fps: float | None = None) -> int:
    """Snap a requested FPS to the nearest exact GIF centisecond divisor (10, 20, 25, 50)."""
    candidates = list(GIF_PREVIEW_FPS)
    if max_fps is not None:
        capped = [f for f in GIF_PREVIEW_FPS if float(f) <= max_fps + 1e-6]
        if capped:
            candidates = capped
        else:
            valid = [f for f in GIF_VALID_FPS if float(f) <= max_fps + 1e-6]
            candidates = valid if valid else [1]
    target = float(max(1.0, fps))
    return min(candidates, key=lambda c: (abs(float(c) - target), -c))


def measure_gif_flicker(gif_path: Path | str) -> dict[str, Any]:
    """Measure GIF frame-delay uniformity and 2-frame A->B->A pixel oscillation flicker."""
    import numpy as np
    from PIL import Image

    path = Path(gif_path)
    frames: list[np.ndarray] = []
    durations_ms: list[int] = []
    with Image.open(path) as im:
        n_frames = int(getattr(im, "n_frames", 1))
        for idx in range(n_frames):
            im.seek(idx)
            durations_ms.append(int(im.info.get("duration", 0)))
            frames.append(np.asarray(im.convert("RGB"), dtype=np.int16))

    osc_ratios: list[float] = []
    for t in range(2, len(frames)):
        d1 = np.max(np.abs(frames[t] - frames[t - 1]), axis=-1)
        d2 = np.max(np.abs(frames[t] - frames[t - 2]), axis=-1)
        osc_ratios.append(float(np.mean((d1 > 15) & (d2 < 5))))

    return {
        "frame_count": len(frames),
        "unique_durations_ms": set(durations_ms),
        "max_osc_ratio": max(osc_ratios) if osc_ratios else 0.0,
        "mean_osc_ratio": float(sum(osc_ratios) / len(osc_ratios)) if osc_ratios else 0.0,
    }


def _read_glb_json(glb_path: Path) -> dict[str, Any]:
    try:
        data = glb_path.read_bytes()
    except OSError:
        return {}
    if len(data) < 20 or data[:4] != b"glTF":
        return {}
    offset = 12
    total_len = len(data)
    while offset + 8 <= total_len:
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        if chunk_type == 0x4E4F534A:
            raw = data[offset : offset + chunk_len]
            try:
                return json.loads(raw.decode("utf-8"))
            except Exception:
                return {}
        offset += chunk_len
    return {}


def _run_gif_fallback_mode(argv: list[str]) -> int:
    """Pillow-only GIF fallback invoked via <repo_root>/.venv/bin/python."""
    from PIL import Image

    parser = argparse.ArgumentParser(description="Encode PNG frames into a looping GIF via Pillow.")
    parser.add_argument("--_gif-fallback", action="store_true")
    parser.add_argument("--frames-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=25.0)
    args = parser.parse_args(argv)

    frame_paths = sorted(args.frames_dir.glob("frame_*.png"))
    if not frame_paths:
        print("fail: no frames found for Pillow GIF fallback", file=sys.stderr)
        return 1

    imgs: list[Image.Image] = []
    for p in frame_paths:
        with Image.open(p) as im:
            imgs.append(im.convert("P", palette=Image.Palette.ADAPTIVE, colors=256))

    snapped_fps = snap_gif_fps(args.fps)
    duration_ms = max(20, int(round(1000.0 / float(snapped_fps))))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    imgs[0].save(
        args.out,
        save_all=True,
        append_images=imgs[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return 0


def _compose_ghost_tile(
    start_path: Path,
    end_path: Path,
    size: int,
) -> tuple[Any, float]:
    """Composite Start (Blue) vs End (Orange) RGBA silhouettes and return (PIL.Image, diff_pct)."""
    from PIL import Image

    bg_col = (24, 26, 30)
    if not start_path.is_file() or not end_path.is_file():
        return Image.new("RGB", (size, size), bg_col), 0.0

    with Image.open(start_path) as s_im, Image.open(end_path) as e_im:
        s_rgba = s_im.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
        e_rgba = e_im.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)

    s_px = s_rgba.load()
    e_px = e_rgba.load()
    out = Image.new("RGB", (size, size), bg_col)
    o_px = out.load()

    union_cnt = 0
    diff_sum = 0.0
    for y in range(size):
        for x in range(size):
            a0 = s_px[x, y][3] / 255.0
            a1 = e_px[x, y][3] / 255.0
            if a0 > 0.02 or a1 > 0.02:
                union_cnt += 1
                diff_sum += abs(a0 - a1)
            # Start = Blue (55, 165, 255), End = Orange (255, 145, 45)
            w0 = a0 * 0.65
            w1 = a1 * 0.65
            r = int(min(255, bg_col[0] * max(0.0, 1.0 - max(w0, w1)) + 55 * w0 + 255 * w1))
            g = int(min(255, bg_col[1] * max(0.0, 1.0 - max(w0, w1)) + 165 * w0 + 145 * w1))
            b = int(min(255, bg_col[2] * max(0.0, 1.0 - max(w0, w1)) + 255 * w0 + 45 * w1))
            o_px[x, y] = (r, g, b)

    diff_pct = (diff_sum / max(union_cnt, 1)) * 100.0
    return out, diff_pct


def _run_composite_mode(argv: list[str]) -> int:
    """Pillow-only compositing entrypoint invoked via <repo_root>/.venv/bin/python."""
    from PIL import Image, ImageDraw, ImageFont

    parser = argparse.ArgumentParser(description="Composite animation eval sheet via Pillow.")
    parser.add_argument("--_composite", type=Path, required=True, help="Path to composite spec JSON")
    args = parser.parse_args(argv)

    spec: dict[str, Any] = json.loads(args._composite.read_text(encoding="utf-8"))
    header: dict[str, Any] = spec.get("header", {})
    hero_tiles: list[dict[str, Any]] = spec.get("hero_tiles", [])
    side_tiles: list[dict[str, Any]] = spec.get("side_tiles", [])
    ref_strip_raw = spec.get("ref_strip")
    events: list[dict[str, Any]] = spec.get("events", [])
    loop_ghost: dict[str, Any] | None = spec.get("loop_ghost")
    trail_legend: list[dict[str, Any]] = spec.get("trail_legend", [])
    sheet_out = Path(spec["sheet_out"])
    tile_sz = int(spec.get("tile_size", 256))

    cols = 8
    pad = 8
    label_h = 22
    section_h = 22
    header_h = 36

    cell_w = tile_sz
    cell_h = tile_sz + label_h
    sheet_w = pad + cols * (cell_w + pad)

    # Optional Row 3 dimensions
    ref_im: Image.Image | None = None
    ref_band_h = 0
    if ref_strip_raw:
        ref_path = Path(str(ref_strip_raw))
        if ref_path.is_file():
            with Image.open(ref_path) as raw_ref:
                rgb_ref = raw_ref.convert("RGB")
                max_w = sheet_w - 2 * pad
                max_h = max(200, int(tile_sz * 1.15))
                scale = min(max_w / max(rgb_ref.width, 1), max_h / max(rgb_ref.height, 1))
                new_w = max(1, int(round(rgb_ref.width * scale)))
                new_h = max(1, int(round(rgb_ref.height * scale)))
                ref_im = rgb_ref.resize((new_w, new_h), Image.Resampling.LANCZOS)
                ref_band_h = section_h + new_h + pad

    # Footer dimensions
    ghost_sz = min(148, max(112, int(tile_sz * 0.58)))
    footer_h = max(140, ghost_sz + label_h + 18)

    sheet_h = (
        header_h
        + pad
        + section_h
        + cell_h
        + pad
        + section_h
        + cell_h
        + pad
        + ref_band_h
        + footer_h
        + pad
    )

    canvas = Image.new("RGB", (sheet_w, sheet_h), (22, 24, 28))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    # Header bar
    draw.rectangle([0, 0, sheet_w - 1, header_h - 1], fill=(30, 34, 40))
    id_str = str(header.get("id", "asset"))
    clip_str = str(header.get("clip", "clip"))
    dur_val = float(header.get("duration_sec", 0.0))
    fps_val = header.get("fps", 30)
    fc_val = header.get("frame_count", 0)
    loop_bool = bool(header.get("loop", False))
    ev_cnt = int(header.get("events_count", len(events)))
    mode_tag = "Scene Eval" if header.get("mode") == "scene" else "Anim Eval"
    title = (
        f"{mode_tag} | {id_str} | clip={clip_str} | dur={dur_val:.2f}s | "
        f"fps={fps_val} | frames={fc_val} | loop={str(loop_bool).lower()} | events={ev_cnt}"
    )
    draw.text((pad, 11), title, fill=(236, 240, 246), font=font)

    # Row 1: 8-frame 3/4 Hero + Motion Arcs
    y_cur = header_h + pad
    draw.text((pad, y_cur + 4), "Row 1: 3/4 Hero + Motion Arc Trails", fill=(215, 224, 236), font=font)
    # Draw trail color legend on the right side of Row 1 header
    lx = 270
    for leg in trail_legend:
        if lx + 90 > sheet_w - pad:
            break
        col = tuple(int(c) for c in leg.get("color", [255, 220, 60]))
        draw.ellipse([lx, y_cur + 5, lx + 10, y_cur + 15], fill=col)
        lbl_txt = str(leg.get("name", ""))[:14]
        draw.text((lx + 14, y_cur + 4), lbl_txt, fill=(205, 212, 222), font=font)
        lx += 24 + max(42, len(lbl_txt) * 7)

    y_cur += section_h
    for idx, tile in enumerate(hero_tiles[:cols]):
        x0 = pad + idx * (cell_w + pad)
        y0 = y_cur
        tpath = Path(str(tile.get("path", "")))
        if tpath.is_file():
            with Image.open(tpath) as im:
                im_rgb = im.convert("RGB").resize((tile_sz, tile_sz), Image.Resampling.LANCZOS)
                canvas.paste(im_rgb, (x0, y0))

        # Overlay 2D-projected motion arcs
        for tr in tile.get("trails", []):
            pts = tr.get("pts", [])
            if not pts:
                continue
            col = tuple(int(c) for c in tr.get("color", [255, 220, 60]))
            faint_col = (max(30, col[0] // 3), max(30, col[1] // 3), max(30, col[2] // 3))
            cur_idx = max(0, min(len(pts) - 1, int(tr.get("cur_idx", 0))))
            abs_pts = [(x0 + float(px), y0 + float(py)) for px, py in pts]
            if len(abs_pts) >= 2:
                draw.line(abs_pts, fill=faint_col, width=1)
            if cur_idx >= 1:
                draw.line(abs_pts[: cur_idx + 1], fill=col, width=2)
            cx, cy = abs_pts[cur_idx]
            if x0 <= cx < x0 + tile_sz and y0 <= cy < y0 + tile_sz:
                draw.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=col, outline=(255, 255, 255))

        draw.rectangle([x0, y0 + tile_sz, x0 + cell_w - 1, y0 + cell_h - 1], fill=(36, 40, 46))
        draw.text((x0 + 6, y0 + tile_sz + 5), str(tile.get("label", ""))[:36], fill=(224, 230, 236), font=font)

    y_cur += cell_h + pad

    # Row 2: 8-frame Locked Ortho Side Profile + Red y=0 Ground Datum
    draw.text(
        (pad, y_cur + 4),
        "Row 2: Locked Ortho Side Profile + y=0 Ground Datum (Red)",
        fill=(215, 224, 236),
        font=font,
    )
    y_cur += section_h
    for idx, tile in enumerate(side_tiles[:cols]):
        x0 = pad + idx * (cell_w + pad)
        y0 = y_cur
        tpath = Path(str(tile.get("path", "")))
        if tpath.is_file():
            with Image.open(tpath) as im:
                im_rgb = im.convert("RGB").resize((tile_sz, tile_sz), Image.Resampling.LANCZOS)
                canvas.paste(im_rgb, (x0, y0))

        datum_y = tile.get("datum_y_px")
        if datum_y is not None:
            dy = float(datum_y)
            if 0.0 <= dy < float(tile_sz):
                ly = y0 + int(round(dy))
                draw.line([(x0, ly), (x0 + tile_sz - 1, ly)], fill=(240, 52, 52), width=2)
                if idx == 0:
                    draw.rectangle([x0 + 3, max(y0 + 2, ly - 15), x0 + 36, max(y0 + 14, ly - 2)], fill=(150, 26, 26))
                    draw.text((x0 + 6, max(y0 + 3, ly - 14)), "y=0", fill=(255, 240, 240), font=font)

        draw.rectangle([x0, y0 + tile_sz, x0 + cell_w - 1, y0 + cell_h - 1], fill=(36, 40, 46))
        draw.text((x0 + 6, y0 + tile_sz + 5), str(tile.get("label", ""))[:36], fill=(224, 230, 236), font=font)

    y_cur += cell_h + pad

    # Row 3 (conditional): Reference vs Generated beat comparison
    if ref_im is not None:
        draw.text(
            (pad, y_cur + 4),
            "Row 3: Reference Strip vs. Generated Beats",
            fill=(215, 224, 236),
            font=font,
        )
        y_cur += section_h
        panel_h = ref_im.height
        draw.rectangle([pad, y_cur, sheet_w - pad - 1, y_cur + panel_h - 1], fill=(30, 33, 39))
        ox = pad + ((sheet_w - 2 * pad) - ref_im.width) // 2
        canvas.paste(ref_im, (ox, y_cur))
        y_cur += panel_h + pad

    # Footer: Event Timeline Bar + Start (Blue) vs End (Orange) Loop Ghost Overlay
    fy0 = y_cur
    fy1 = fy0 + footer_h - 1
    ghost_box_w = 2 * ghost_sz + 3 * 8 if (loop_bool and loop_ghost) else ghost_sz + 24
    tl_x0 = pad
    tl_x1 = max(tl_x0 + 300, sheet_w - pad - ghost_box_w - pad)

    draw.rectangle([tl_x0, fy0, tl_x1, fy1], fill=(30, 34, 40), outline=(52, 58, 68))
    draw.text((tl_x0 + 10, fy0 + 8), "Event Timeline (t_norm 0.0 -> 1.0)", fill=(230, 236, 244), font=font)

    bar_x0 = tl_x0 + 28
    bar_x1 = tl_x1 - 28
    bar_y = fy0 + int(footer_h * 0.52)
    draw.line([(bar_x0, bar_y), (bar_x1, bar_y)], fill=(110, 122, 138), width=3)

    # Quarter ticks + 8-beat markers
    for bi in range(8):
        tn = bi / 7.0
        tx = int(round(bar_x0 + tn * (bar_x1 - bar_x0)))
        draw.line([(tx, bar_y - 6), (tx, bar_y + 6)], fill=(90, 100, 115), width=1)
        if bi in (0, 7) or bi % 2 == 0:
            draw.text((tx - 10, bar_y + 10), f"{int(round(tn * 100))}%", fill=(150, 160, 175), font=font)

    if events:
        for ei, ev in enumerate(events):
            tn = max(0.0, min(1.0, float(ev.get("t_norm", 0.0))))
            ex = int(round(bar_x0 + tn * (bar_x1 - bar_x0)))
            ev_col = (80, 225, 255) if ei % 2 == 0 else (255, 200, 75)
            draw.polygon([(ex, bar_y - 9), (ex + 6, bar_y), (ex, bar_y + 9), (ex - 6, bar_y)], fill=ev_col)
            row_off = -28 if (ei % 2 == 0) else 24
            elabel = f"{str(ev.get('name', 'event'))[:16]}@{tn:.2f}"
            draw.text((max(bar_x0, min(bar_x1 - 95, ex - 24)), bar_y + row_off), elabel, fill=ev_col, font=font)
    else:
        draw.text((bar_x0, bar_y - 22), "(no events authored)", fill=(145, 155, 168), font=font)

    # Loop Ghost Overlay panel
    gx0 = tl_x1 + pad
    gx1 = sheet_w - pad - 1
    draw.rectangle([gx0, fy0, gx1, fy1], fill=(30, 34, 40), outline=(52, 58, 68))

    if loop_bool and loop_ghost:
        hero_s = Path(str(loop_ghost.get("hero_start_rgba", "")))
        hero_e = Path(str(loop_ghost.get("hero_end_rgba", "")))
        side_s = Path(str(loop_ghost.get("side_start_rgba", "")))
        side_e = Path(str(loop_ghost.get("side_end_rgba", "")))
        g_hero, diff_h = _compose_ghost_tile(hero_s, hero_e, ghost_sz)
        g_side, diff_s = _compose_ghost_tile(side_s, side_e, ghost_sz)

        tx_start = gx0 + 8
        ty_start = fy0 + 8
        canvas.paste(g_hero, (tx_start, ty_start))
        draw.text((tx_start + 2, ty_start + ghost_sz + 3), f"Hero Ghost ({diff_h:.1f}%)", fill=(205, 220, 240), font=font)

        tx_side = tx_start + ghost_sz + 8
        canvas.paste(g_side, (tx_side, ty_start))
        draw.text((tx_side + 2, ty_start + ghost_sz + 3), f"Side Ghost ({diff_s:.1f}%)", fill=(205, 220, 240), font=font)

        draw.text(
            (tx_start + 2, fy1 - 16),
            "Start=Blue  End=Orange  Overlap=White",
            fill=(170, 195, 225),
            font=font,
        )
    else:
        draw.text((gx0 + 12, fy0 + 14), "Loop Seam Ghost", fill=(215, 224, 236), font=font)
        draw.text((gx0 + 12, fy0 + 40), "One-shot clip", fill=(155, 165, 178), font=font)
        draw.text((gx0 + 12, fy0 + 58), "(loop=false)", fill=(155, 165, 178), font=font)

    sheet_out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(sheet_out, format="PNG")
    return 0


def _blender_main() -> int:
    import bmesh
    import bpy
    from bpy_extras.object_utils import world_to_camera_view
    from mathutils import Matrix, Vector

    blender_dir = Path(__file__).resolve().parent
    if str(blender_dir) not in sys.path:
        sys.path.insert(0, str(blender_dir))
    import kit  # noqa: E402

    parser = argparse.ArgumentParser(
        description="Render animation/scene visual QA sheet, GIF, and MP4 via Blender 5.3 EEVEE/Workbench."
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--input", type=Path, help="Input animated/rigged .glb path")
    src_group.add_argument("--scene-blend", type=Path, help="Input multi-asset .blend scene path")
    parser.add_argument("--clip", type=str, default=None, help="Target clip name in GLB")
    parser.add_argument("--clip-meta", type=Path, default=None, help="Optional clip_meta.json")
    parser.add_argument("--scene-manifest", type=Path, default=None, help="Optional scene_manifest.json")
    parser.add_argument("--ref-strip", type=Path, default=None, help="Optional ref_strip.png for Row 3")
    parser.add_argument("--attach", type=Path, default=None, help="Optional prop .glb to attach via sockets")
    parser.add_argument("--parent-socket", type=str, default=None, help="Parent socket name on main asset")
    parser.add_argument("--child-socket", type=str, default=None, help="Child socket name on --attach prop")
    parser.add_argument("--sheet-out", type=Path, default=None, help="Output anim_<clip>_sheet.png path")
    parser.add_argument("--gif-out", type=Path, default=None, help="Output anim_<clip>.gif path")
    parser.add_argument("--mp4-out", type=Path, default=None, help="Output anim_<clip>.mp4 path")
    parser.add_argument("--fps", type=int, default=25, help="Preview GIF/MP4 FPS (default: 25; GIF snaps to 10/20/25/50)")
    parser.add_argument("--tile-size", type=int, default=256, help="Sheet tile square size (default: 256)")
    parser.add_argument(
        "--render-engine",
        choices=("eevee", "workbench"),
        default=None,
        help="Render engine override (default: eevee for --scene-blend and GIF/MP4 previews; workbench for single-asset sheets)",
    )
    parser.add_argument("--preview-width", type=int, default=None, help="Preview GIF/MP4 width (default: 640 scene / 512 asset)")
    parser.add_argument("--preview-height", type=int, default=None, help="Preview GIF/MP4 height (default: 360 scene / 512 asset)")
    args = parser.parse_args(kit.parse_blender_argv())

    if args.attach is not None and (not args.parent_socket or not args.child_socket):
        print("fail: --attach requires both --parent-socket and --child-socket", file=sys.stderr)
        return 1

    clip_meta: dict[str, Any] = {}
    if args.clip_meta is not None and args.clip_meta.is_file():
        clip_meta = json.loads(args.clip_meta.read_text(encoding="utf-8"))

    scene_manifest: dict[str, Any] = {}
    if args.scene_manifest is not None and args.scene_manifest.is_file():
        scene_manifest = json.loads(args.scene_manifest.read_text(encoding="utf-8"))

    is_scene_mode = args.scene_blend is not None
    import_fps = 30
    clip_name = args.clip or str(clip_meta.get("name") or ("scene" if is_scene_mode else "rest"))
    duration_sec = 0.0
    loop = False
    events: list[dict[str, Any]] = []
    frame_count = 0
    asset_or_scene_id = ""
    glb_json: dict[str, Any] = {}
    selected_anim_idx = 0

    if not is_scene_mode:
        if not args.input.is_file():
            print(f"fail: missing input GLB {args.input}", file=sys.stderr)
            return 1

        glb_json = _read_glb_json(args.input)
        anims = glb_json.get("animations") or []
        if anims:
            if args.clip:
                matched = [i for i, a in enumerate(anims) if a.get("name") == args.clip]
                if not matched:
                    avail = [a.get("name") for a in anims]
                    print(f"fail: clip '{args.clip}' not found in GLB animations {avail}", file=sys.stderr)
                    return 1
                selected_anim_idx = matched[0]
            anim_entry = anims[selected_anim_idx]
            clip_name = args.clip or str(anim_entry.get("name") or clip_name)
            anim_extras = anim_entry.get("extras") if isinstance(anim_entry.get("extras"), dict) else {}
        else:
            anim_entry = {}
            anim_extras = {}

        # Resolve target FPS BEFORE kit.import_glb() (--clip-meta -> anim.extras.fps -> 30)
        raw_fps = clip_meta.get("fps") or anim_extras.get("fps") or 30
        import_fps = max(1, int(round(float(raw_fps))))

        kit.clear_scene()
        bpy.context.scene.render.fps = import_fps
        bpy.context.scene.render.fps_base = 1.0
        try:
            kit.import_glb(args.input)
        except Exception as exc:
            print(f"fail: could not import GLB ({exc})", file=sys.stderr)
            return 1

        # Compute GLB sampler duration fallback
        accessors = glb_json.get("accessors") or []
        max_sampler_t = 0.0
        for samp in anim_entry.get("samplers") or []:
            in_idx = samp.get("input")
            if isinstance(in_idx, int) and 0 <= in_idx < len(accessors):
                mx_list = accessors[in_idx].get("max")
                if isinstance(mx_list, list) and mx_list:
                    max_sampler_t = max(max_sampler_t, float(mx_list[0]))

        duration_sec = float(clip_meta.get("duration_sec") or max_sampler_t or 1.0)
        loop = bool(
            clip_meta["loop"]
            if "loop" in clip_meta
            else anim_extras.get("loop", False)
        )
        events = list(clip_meta.get("events") or anim_extras.get("events") or [])
        frame_count = int(
            clip_meta.get("frame_count")
            or anim_extras.get("frame_count")
            or (round(duration_sec * import_fps) + 1)
        )
        asset_or_scene_id = args.input.parent.parent.parent.parent.name if "06_animate" in args.input.parts else args.input.stem
    else:
        if not args.scene_blend.is_file():
            print(f"fail: missing scene blend {args.scene_blend}", file=sys.stderr)
            return 1
        bpy.ops.wm.open_mainfile(filepath=str(args.scene_blend))
        scene = bpy.context.scene
        import_fps = int(round(float(scene_manifest.get("fps") or scene.render.fps or 30)))
        if scene_manifest:
            scene.render.fps = import_fps
            scene.render.fps_base = 1.0
        duration_sec = float(
            scene_manifest.get("duration_sec")
            or max(0.05, (scene.frame_end - scene.frame_start) / max(import_fps, 1))
        )
        loop = bool(scene_manifest.get("loop", False))
        clip_name = args.clip or str(scene_manifest.get("scene_id") or args.scene_blend.stem)
        asset_or_scene_id = str(scene_manifest.get("scene_id") or args.scene_blend.stem)
        frame_count = int(round(duration_sec * import_fps)) + 1
        events = list(scene_manifest.get("events") or [])
        if not events and isinstance(scene_manifest.get("timeline"), list):
            for tl in scene_manifest["timeline"]:
                if isinstance(tl, dict) and duration_sec > 0:
                    st = float(tl.get("start_sec", 0.0))
                    events.append(
                        {
                            "name": f"{tl.get('actor_id', 'act')}:{tl.get('clip', 'clip')}",
                            "t_norm": max(0.0, min(1.0, st / duration_sec)),
                            "t_sec": st,
                        }
                    )

    scene = bpy.context.scene
    arms = kit.get_armature_objects(scene)
    arm_obj = arms[0] if arms else None

    # Activate selected clip solely on primary armature when in single-asset mode
    frame_start = float(scene.frame_start)
    frame_end = float(scene.frame_end)
    if not is_scene_mode:
        target_action = None
        if bpy.data.actions:
            for act in bpy.data.actions:
                if act.name == clip_name:
                    target_action = act
                    break
            if target_action is None and 0 <= selected_anim_idx < len(bpy.data.actions):
                target_action = bpy.data.actions[selected_anim_idx]

        for obj in scene.objects:
            ad = getattr(obj, "animation_data", None)
            if ad is None:
                continue
            for tr in ad.nla_tracks:
                tr.mute = True
            if obj == arm_obj and target_action is not None:
                ad.action = target_action
                for sl in target_action.slots:
                    if sl.target_id_type == "OBJECT":
                        ad.action_slot = sl
                        break

        if target_action is not None:
            fr0, fr1 = float(target_action.frame_range[0]), float(target_action.frame_range[1])
            frame_start = fr0
            frame_end = max(fr1, fr0 + duration_sec * import_fps)
        else:
            frame_start = 0.0
            frame_end = max(1.0, duration_sec * import_fps)
    else:
        frame_start = float(scene.frame_start)
        frame_end = max(float(scene.frame_end), frame_start + duration_sec * import_fps)

    # Optional --attach <prop.glb> --parent-socket <sock> --child-socket <sock>
    attached_meshes: list[bpy.types.Object] = []
    prop_tip_socket: bpy.types.Object | None = None
    if args.attach is not None:
        if not args.attach.is_file():
            print(f"fail: missing --attach GLB {args.attach}", file=sys.stderr)
            return 1

        def _find_socket(objs: Any, sock_name: str) -> bpy.types.Object | None:
            clean = sock_name[len("socket_") :] if sock_name.startswith("socket_") else sock_name
            for o in objs:
                if o.type == "EMPTY" and (o.name == f"socket_{clean}" or o.name == clean):
                    return o
            for o in objs:
                if o.type == "EMPTY" and o.name.startswith(f"socket_{clean}."):
                    return o
            return None

        parent_emp = _find_socket(scene.objects, args.parent_socket)
        if parent_emp is None:
            print(f"fail: parent socket '{args.parent_socket}' not found in scene", file=sys.stderr)
            return 1

        saved_fps = scene.render.fps
        saved_fps_base = scene.render.fps_base
        pre_objs = set(bpy.data.objects)
        pre_actions = set(bpy.data.actions)
        kit.import_glb(args.attach)
        scene.render.fps = saved_fps
        scene.render.fps_base = saved_fps_base

        new_objs = [o for o in bpy.data.objects if o not in pre_objs]
        child_emp = _find_socket(new_objs, args.child_socket)
        if child_emp is None:
            print(f"fail: child socket '{args.child_socket}' not found in {args.attach}", file=sys.stderr)
            return 1

        for o in new_objs:
            if o.type == "EMPTY" and "fx_" in o.name:
                prop_tip_socket = o
                break

        # Remove imported actions from prop so they do not interfere
        for act in list(bpy.data.actions):
            if act not in pre_actions:
                bpy.data.actions.remove(act)

        mate_mode = str(parent_emp.get("mate_mode") or "aligned").lower()
        mate_rot = Matrix.Rotation(math.pi, 4, "Z") if mate_mode == "opposing" else Matrix.Identity(4)
        child_local_m = child_emp.matrix_world.copy()

        prop_root = bpy.data.objects.new("AnimEvalAttachRoot", None)
        scene.collection.objects.link(prop_root)
        prop_root.hide_render = True

        for o in new_objs:
            if o.parent is None:
                o_mw = o.matrix_world.copy()
                o.parent = prop_root
                o.parent_type = "OBJECT"
                o.matrix_parent_inverse = Matrix.Identity(4)
                o.matrix_basis = o_mw
            if o.type == "MESH":
                attached_meshes.append(o)

        # Parent prop_root directly to parent socket (or bone) so it tracks live skeletal pose
        if parent_emp.parent is not None and parent_emp.parent_type == "BONE" and parent_emp.parent_bone:
            p_arm = parent_emp.parent
            p_bone = p_arm.data.bones.get(parent_emp.parent_bone)
            p_pose_bone = p_arm.pose.bones.get(parent_emp.parent_bone)
            prop_root.parent = p_arm
            prop_root.parent_type = "BONE"
            prop_root.parent_bone = parent_emp.parent_bone
            prop_root.matrix_parent_inverse = Matrix.Identity(4)
            if p_bone is not None and p_pose_bone is not None:
                bpy.context.view_layer.update()
                tail_mw = p_arm.matrix_world @ p_pose_bone.matrix @ Matrix.Translation((0.0, p_bone.length, 0.0))
                sock_in_tail = tail_mw.inverted() @ parent_emp.matrix_world
                prop_root.matrix_basis = sock_in_tail @ mate_rot @ child_local_m.inverted()
            else:
                prop_root.matrix_basis = (
                    parent_emp.matrix_parent_inverse @ parent_emp.matrix_basis @ mate_rot @ child_local_m.inverted()
                )
        else:
            prop_root.parent = parent_emp
            prop_root.parent_type = "OBJECT"
            prop_root.matrix_parent_inverse = Matrix.Identity(4)
            prop_root.matrix_basis = mate_rot @ child_local_m.inverted()

    for obj in list(scene.objects):
        if obj.type in ("ARMATURE", "EMPTY"):
            obj.hide_render = True

    meshes = kit.get_mesh_objects(scene)
    if not meshes:
        print("fail: no mesh objects in scene", file=sys.stderr)
        return 1

    # Sync Principled BSDF Base Color -> material.diffuse_color for Workbench shading
    for obj in meshes:
        if obj.data is None:
            continue
        for mat in obj.data.materials:
            if mat is None or getattr(mat, "node_tree", None) is None:
                continue
            for node in mat.node_tree.nodes:
                if node.type == "BSDF_PRINCIPLED" and "Base Color" in node.inputs:
                    col = node.inputs["Base Color"].default_value
                    mat.diffuse_color = (col[0], col[1], col[2], col[3])
                    break

    def _set_frame_at_tnorm(t_norm: float) -> None:
        t_clamped = max(0.0, min(1.0, float(t_norm)))
        f = frame_start + t_clamped * (frame_end - frame_start)
        int_f = math.floor(f)
        sub = f - int_f
        if sub > 0.999999:
            int_f += 1
            sub = 0.0
        scene.frame_set(int(int_f), subframe=float(sub))
        bpy.context.view_layer.update()

    # Separate foreground subject meshes from optional environment backdrop skirts
    backdrop_objs: list[bpy.types.Object] = [
        o for o in meshes if bool(o.get("af_env_backdrop"))
    ]
    subject_meshes = [o for o in meshes if not bool(o.get("af_env_backdrop"))]
    if not subject_meshes:
        subject_meshes = list(meshes)

    # Compute union world bounds across 9 sampled frames for reliable framing
    union_min = Vector((float("inf"), float("inf"), float("inf")))
    union_max = Vector((float("-inf"), float("-inf"), float("-inf")))
    for si in range(9):
        _set_frame_at_tnorm(si / 8.0)
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for obj in subject_meshes:
            if obj.hide_render:
                continue
            ev = obj.evaluated_get(depsgraph)
            me = ev.to_mesh()
            mw = ev.matrix_world
            for v in me.vertices:
                w = mw @ v.co
                if math.isfinite(w.x) and math.isfinite(w.y) and math.isfinite(w.z):
                    union_min.x = min(union_min.x, w.x)
                    union_min.y = min(union_min.y, w.y)
                    union_min.z = min(union_min.z, w.z)
                    union_max.x = max(union_max.x, w.x)
                    union_max.y = max(union_max.y, w.y)
                    union_max.z = max(union_max.z, w.z)
            ev.to_mesh_clear()

    if not math.isfinite(union_min.x):
        union_min = Vector((-0.5, -0.5, 0.0))
        union_max = Vector((0.5, 0.5, 1.0))

    sz_bl = union_max - union_min
    center = (union_min + union_max) * 0.5
    radius = max(sz_bl.length * 0.5, 0.25)

    # Create subtle 1m floor grid in single-asset mode
    grid_obj: bpy.types.Object | None = None
    if not is_scene_mode:
        grid_mesh = bpy.data.meshes.new("AnimEvalGridMesh")
        bm = bmesh.new()
        extent_i = int(max(1.5, math.ceil(max(abs(union_min.x), abs(union_max.x), abs(union_min.y), abs(union_max.y)) + 0.5)))
        half_w = 0.005
        z_pos = -0.002

        def _add_strip(x0: float, y0: float, x1: float, y1: float, mat_idx: int) -> None:
            v1 = bm.verts.new((x0, y0, z_pos))
            v2 = bm.verts.new((x1, y0, z_pos))
            v3 = bm.verts.new((x1, y1, z_pos))
            v4 = bm.verts.new((x0, y1, z_pos))
            f = bm.faces.new((v1, v2, v3, v4))
            f.material_index = mat_idx

        coord = -float(extent_i)
        while coord <= float(extent_i) + 1e-5:
            is_major = abs(coord - round(coord)) < 1e-4
            w = half_w * (1.5 if is_major else 0.8)
            m_idx = 1 if abs(abs(coord) - 0.5) < 1e-4 else 0
            _add_strip(-extent_i, coord - w, extent_i, coord + w, m_idx)
            _add_strip(coord - w, -extent_i, coord + w, extent_i, m_idx)
            coord += 0.5
        bm.to_mesh(grid_mesh)
        bm.free()

        g_minor = kit.create_pbr_material("AnimGridMinor", base_color=(0.18, 0.20, 0.24, 1.0), roughness=0.92)
        g_minor.diffuse_color = (0.30, 0.32, 0.36, 1.0)
        g_major = kit.create_pbr_material("AnimGridMajor", base_color=(0.20, 0.36, 0.56, 1.0), roughness=0.88)
        g_major.diffuse_color = (0.28, 0.50, 0.76, 1.0)
        grid_mesh.materials.append(g_minor)
        grid_mesh.materials.append(g_major)
        grid_obj = bpy.data.objects.new("AnimEvalGrid", grid_mesh)
        scene.collection.objects.link(grid_obj)

    # Create animated RGB socket gizmo meshes when no --attach prop is used
    gizmo_objs: list[bpy.types.Object] = []
    if args.attach is None and not is_scene_mode:
        sockets = kit.get_socket_objects(scene)
        if sockets:
            bm_g = bmesh.new()
            g_mesh = bpy.data.meshes.new("AnimEvalSocketGizmoMesh")
            for name_m, rgba_m in (
                ("AnimSockX", (0.96, 0.14, 0.14, 1.0)),
                ("AnimSockY", (0.14, 0.92, 0.22, 1.0)),
                ("AnimSockZ", (0.16, 0.48, 1.00, 1.0)),
            ):
                mat = kit.create_pbr_material(
                    name_m,
                    base_color=rgba_m,
                    roughness=0.45,
                    emission_color=rgba_m,
                    emission_strength=0.35,
                )
                mat.diffuse_color = rgba_m
                g_mesh.materials.append(mat)

            g_scale = max(0.08, min(0.20, radius * 0.16))
            shaft_r = g_scale * 0.05
            tip_r = g_scale * 0.12
            shaft_len = g_scale * 0.72
            tip_len = g_scale * 0.28

            def _tag(verts: list[Any], mat_idx: int) -> None:
                seen_f: set[Any] = set()
                for v in verts:
                    for f in v.link_faces:
                        if f not in seen_f:
                            seen_f.add(f)
                            f.material_index = mat_idx

            for axis_vec, mat_i in (
                (Vector((1.0, 0.0, 0.0)), 0),
                (Vector((0.0, 1.0, 0.0)), 1),
                (Vector((0.0, 0.0, 1.0)), 2),
            ):
                rot_q = Vector((0.0, 0.0, 1.0)).rotation_difference(axis_vec).to_matrix().to_4x4()
                res_s = bmesh.ops.create_cone(
                    bm_g,
                    cap_ends=True,
                    cap_tris=False,
                    segments=8,
                    radius1=shaft_r,
                    radius2=shaft_r,
                    depth=shaft_len,
                    matrix=rot_q @ Matrix.Translation((0.0, 0.0, shaft_len * 0.5)),
                )
                _tag(res_s["verts"], mat_i)
                res_t = bmesh.ops.create_cone(
                    bm_g,
                    cap_ends=True,
                    cap_tris=False,
                    segments=8,
                    radius1=tip_r,
                    radius2=0.0,
                    depth=tip_len,
                    matrix=rot_q @ Matrix.Translation((0.0, 0.0, shaft_len + tip_len * 0.5)),
                )
                _tag(res_t["verts"], mat_i)
            bmesh.ops.recalc_face_normals(bm_g, faces=bm_g.faces)
            bm_g.to_mesh(g_mesh)
            bm_g.free()

            p_inv = Matrix.Rotation(math.pi / 2.0, 4, "X")
            for idx_s, emp in enumerate(sockets):
                gobj = bpy.data.objects.new(f"AnimGizmo_{idx_s}", g_mesh)
                scene.collection.objects.link(gobj)
                gobj.parent = emp
                gobj.parent_type = "OBJECT"
                gobj.matrix_parent_inverse = Matrix.Identity(4)
                gobj.matrix_basis = p_inv
                gizmo_objs.append(gobj)

    # Cameras setup
    hero_dist = radius * 3.35 + 0.40
    hero_dir = Vector((0.75, -0.85, 0.55)).normalized()

    hero_target = bpy.data.objects.new("AnimHeroTarget", None)
    hero_target.location = center
    scene.collection.objects.link(hero_target)

    hero_cam_data = bpy.data.cameras.new("AnimHeroCam")
    hero_cam_data.lens = 50.0
    hero_cam_data.sensor_width = 36.0
    hero_cam_data.clip_start = 0.01
    hero_cam_data.clip_end = 1000.0
    auto_hero_cam = bpy.data.objects.new("AnimHeroCam", hero_cam_data)
    auto_hero_cam.location = center + hero_dir * hero_dist
    scene.collection.objects.link(auto_hero_cam)
    h_trk = auto_hero_cam.constraints.new(type="TRACK_TO")
    h_trk.target = hero_target
    h_trk.track_axis = "TRACK_NEGATIVE_Z"
    h_trk.up_axis = "UP_Y"

    # Use authored scene.camera in --scene-blend when present
    if is_scene_mode and scene.camera is not None:
        hero_cam = scene.camera
    else:
        hero_cam = auto_hero_cam

    # Locked Orthographic Side Profile Camera (looking from -X toward +X, character faces right)
    min_z_inc0 = min(union_min.z, -0.05)
    max_z_inc0 = max(union_max.z, 0.10)
    side_mid_z = (min_z_inc0 + max_z_inc0) * 0.5
    side_center = Vector((center.x, center.y, side_mid_z))

    side_target = bpy.data.objects.new("AnimSideTarget", None)
    side_target.location = side_center
    scene.collection.objects.link(side_target)

    side_cam_data = bpy.data.cameras.new("AnimSideCam")
    side_cam_data.type = "ORTHO"
    side_cam_data.ortho_scale = max(max_z_inc0 - min_z_inc0, sz_bl.y, 0.5) * 1.28
    side_cam_data.clip_start = 0.01
    side_cam_data.clip_end = 1000.0
    side_cam = bpy.data.objects.new("AnimSideCam", side_cam_data)
    side_cam.location = Vector((center.x - max(radius * 3.2, 3.0), center.y, side_mid_z))
    scene.collection.objects.link(side_cam)
    s_trk = side_cam.constraints.new(type="TRACK_TO")
    s_trk.target = side_target
    s_trk.track_axis = "TRACK_NEGATIVE_Z"
    s_trk.up_axis = "UP_Y"

    # Common render output settings
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False

    studio_rig_ready = False
    studio_floor_obj: bpy.types.Object | None = None

    def _ensure_eevee_studio_lighting() -> None:
        nonlocal studio_rig_ready, studio_floor_obj
        if studio_rig_ready:
            return
        studio_rig_ready = True

        has_lights = any(o.type == "LIGHT" for o in scene.objects)
        if not has_lights:
            def _make_light(
                name: str,
                ltype: str,
                loc: Vector,
                target: Vector,
                energy: float,
                color: tuple[float, float, float],
                *,
                angle: float = 0.12,
                size: float = 2.5,
                use_shadow: bool = True,
            ) -> bpy.types.Object:
                ld = bpy.data.lights.new(name, type=ltype)
                ld.energy = energy
                ld.color = color
                ld.use_shadow = use_shadow
                if ltype == "SUN":
                    ld.angle = angle
                elif ltype == "AREA":
                    ld.size = size
                lo = bpy.data.objects.new(name, ld)
                scene.collection.objects.link(lo)
                lo.location = loc
                lo.rotation_mode = "QUATERNION"
                lo.rotation_quaternion = (target - loc).to_track_quat("-Z", "Y")
                return lo

            d = max(radius * 3.0, 2.5)
            # 3-point studio light rig + soft ground bounce
            _make_light(
                "AnimStudioKeySun",
                "SUN",
                center + Vector((d * 0.9, -d * 1.0, d * 1.25)),
                center,
                2.8,
                (1.0, 0.94, 0.86),
                angle=0.12,
                use_shadow=True,
            )
            _make_light(
                "AnimStudioFillArea",
                "AREA",
                center + Vector((-d * 1.1, -d * 0.7, d * 0.65)),
                center,
                55.0 * max(1.0, radius),
                (0.76, 0.86, 1.0),
                size=max(2.5, radius * 2.2),
                use_shadow=False,
            )
            _make_light(
                "AnimStudioRimArea",
                "AREA",
                center + Vector((-d * 0.55, d * 1.1, d * 0.85)),
                center,
                75.0 * max(1.0, radius),
                (0.88, 0.94, 1.0),
                size=max(2.0, radius * 1.6),
                use_shadow=False,
            )
            _make_light(
                "AnimStudioBounceArea",
                "AREA",
                center + Vector((0.0, -d * 0.4, -d * 0.6)),
                center,
                18.0 * max(1.0, radius),
                (0.72, 0.74, 0.78),
                size=max(3.0, radius * 2.5),
                use_shadow=False,
            )

        # Preserve authored scene World sky in --scene-blend; add clean dark-slate studio world otherwise
        if scene.world is None or (not is_scene_mode and scene.world.node_tree is None):
            world = bpy.data.worlds.new("AnimStudioWorld")
            scene.world = world
            nt = world.node_tree
            if nt is None:
                world.use_nodes = True
                nt = world.node_tree
            bg = next((n for n in nt.nodes if n.type == "BACKGROUND"), None)
            if bg is None:
                nt.nodes.clear()
                bg = nt.nodes.new(type="ShaderNodeBackground")
                out_w = nt.nodes.new(type="ShaderNodeOutputWorld")
                nt.links.new(bg.outputs["Background"], out_w.inputs["Surface"])
            bg.inputs["Color"].default_value = (0.048, 0.056, 0.072, 1.0)
            bg.inputs["Strength"].default_value = 0.90

        # Subtle matte studio floor disc beneath single-asset grid for grounded contact shadows
        if not is_scene_mode and studio_floor_obj is None:
            floor_mesh = bpy.data.meshes.new("AnimStudioFloorMesh")
            bm_f = bmesh.new()
            fl_r = max(radius * 4.5, 4.0)
            bmesh.ops.create_circle(
                bm_f,
                cap_ends=True,
                cap_tris=False,
                segments=32,
                radius=fl_r,
                matrix=Matrix.Translation((center.x, center.y, -0.004)),
            )
            bm_f.to_mesh(floor_mesh)
            bm_f.free()
            fl_mat = kit.create_pbr_material(
                "AnimStudioFloorMat",
                base_color=(0.085, 0.095, 0.115, 1.0),
                roughness=0.94,
                specular_ior_level=0.15,
            )
            fl_mat.diffuse_color = (0.14, 0.15, 0.18, 1.0)
            floor_mesh.materials.append(fl_mat)
            studio_floor_obj = bpy.data.objects.new("AnimStudioFloor", floor_mesh)
            studio_floor_obj["af_env_backdrop"] = True
            scene.collection.objects.link(studio_floor_obj)
            backdrop_objs.append(studio_floor_obj)

    def _configure_render_engine(engine_mode: str, *, for_sequence: bool) -> None:
        if engine_mode == "eevee":
            scene.render.engine = "BLENDER_EEVEE"
            ee = scene.eevee
            ee.taa_render_samples = 16
            if hasattr(ee, "use_shadows"):
                ee.use_shadows = True
            if hasattr(ee, "use_shadow_jitter_viewport"):
                ee.use_shadow_jitter_viewport = False
            if hasattr(ee, "use_taa_reprojection"):
                ee.use_taa_reprojection = False
            if hasattr(ee, "use_raytracing"):
                ee.use_raytracing = False
            if hasattr(ee, "use_volumetric_shadows"):
                ee.use_volumetric_shadows = False
            try:
                scene.view_settings.view_transform = "AgX"
            except Exception:
                try:
                    scene.view_settings.view_transform = "Filmic"
                except Exception:
                    pass
            try:
                scene.view_settings.look = "None"
            except Exception:
                pass
            scene.view_settings.exposure = 0.0
            _ensure_eevee_studio_lighting()
            if studio_floor_obj is not None:
                studio_floor_obj.hide_render = False
        else:
            scene.render.engine = "BLENDER_WORKBENCH"
            scene.display.render_aa = "8"
            shading = scene.display.shading
            shading.light = "STUDIO"
            shading.color_type = "TEXTURE"
            shading.background_type = "VIEWPORT"
            shading.background_color = (0.14, 0.15, 0.18)
            shading.show_cavity = not for_sequence
            if studio_floor_obj is not None:
                studio_floor_obj.hide_render = True

    sheet_engine = args.render_engine or ("eevee" if is_scene_mode else "workbench")
    preview_engine = args.render_engine or "eevee"

    # Identify motion-arc tracked points across the clip / scene armatures
    trail_specs: list[dict[str, Any]] = []
    candidate_defs = [
        ("hips", False, (255, 220, 60)),
        ("hand_l", True, (60, 210, 255)),
        ("hand_r", True, (255, 110, 190)),
        ("foot_l", True, (90, 240, 120)),
        ("foot_r", True, (255, 145, 75)),
    ]
    for target_arm in arms:
        pbones = target_arm.pose.bones
        used_bones: set[str] = set()
        for bname, use_tail, col in candidate_defs:
            if bname in pbones:
                trail_specs.append({"name": bname, "kind": "bone", "arm": target_arm, "bone": bname, "use_tail": use_tail, "color": col})
                used_bones.add(bname)

    extra_colors = [(195, 125, 255), (120, 255, 220), (255, 245, 140)]
    for target_arm in arms:
        pbones = target_arm.pose.bones
        leaf_bones = [
            pb.name
            for pb in pbones
            if pb.name not in {"hips", "hand_l", "hand_r", "foot_l", "foot_r"}
            and (
                not pb.children
                or any(k in pb.name.lower() for k in ("cape", "tail", "hair", "lid", "latch", "rotor", "wing"))
            )
            and pb.name.lower() not in ("root", "head", "toe_l", "toe_r")
        ]
        for lb in leaf_bones[:3]:
            col = extra_colors[len(trail_specs) % len(extra_colors)]
            trail_specs.append({"name": lb, "kind": "bone", "arm": target_arm, "bone": lb, "use_tail": True, "color": col})

    if prop_tip_socket is not None:
        trail_specs.append({"name": "prop_tip", "kind": "obj", "obj": prop_tip_socket, "color": (255, 255, 110)})

    # Sample dense 3D positions for arcs
    arc_steps = 25
    arc_positions: list[list[Vector]] = [[] for _ in trail_specs]
    for ai in range(arc_steps):
        _set_frame_at_tnorm(ai / float(arc_steps - 1))
        depsgraph = bpy.context.evaluated_depsgraph_get()
        for ti, tr in enumerate(trail_specs):
            if tr["kind"] == "bone":
                ev_arm = tr["arm"].evaluated_get(depsgraph)
                pb = ev_arm.pose.bones.get(tr["bone"])
                if pb is not None:
                    local_pt = pb.tail if tr["use_tail"] else pb.head
                    arc_positions[ti].append((ev_arm.matrix_world @ local_pt).copy())
                else:
                    arc_positions[ti].append(center.copy())
            elif tr["kind"] == "obj":
                ev_o = tr["obj"].evaluated_get(depsgraph)
                arc_positions[ti].append(ev_o.matrix_world.translation.copy())

    # Keep only trails with meaningful motion (> 1.5 cm)
    active_trails: list[tuple[dict[str, Any], list[Vector]]] = []
    for tr, pts in zip(trail_specs, arc_positions):
        if len(pts) < 2:
            continue
        p0 = pts[0]
        max_d = max((p - p0).length for p in pts)
        if max_d > 0.015:
            active_trails.append((tr, pts))
    active_trails = active_trails[:6]

    repo_root = kit.find_repo_root()
    venv_py = repo_root / ".venv" / "bin" / "python"
    py_exec = str(venv_py) if venv_py.is_file() else sys.executable

    with tempfile.TemporaryDirectory(prefix="af_animeval_") as tmp_str:
        tmp_dir = Path(tmp_str)

        # ------------------------------------------------------------------
        # 1. Sheet Rendering (--sheet-out)
        # ------------------------------------------------------------------
        if args.sheet_out is not None:
            _configure_render_engine(sheet_engine, for_sequence=False)
            for gobj in gizmo_objs:
                gobj.hide_render = False
            scene.render.resolution_x = args.tile_size
            scene.render.resolution_y = args.tile_size

            hero_tiles_spec: list[dict[str, Any]] = []
            side_tiles_spec: list[dict[str, Any]] = []

            for k in range(8):
                t_norm = k / 7.0
                t_sec = t_norm * duration_sec
                lbl = f"t={t_sec:.2f}s ({int(round(t_norm * 100))}%)"
                _set_frame_at_tnorm(t_norm)

                # Row 1: Hero tile
                scene.camera = hero_cam
                hero_png = tmp_dir / f"hero_{k}.png"
                scene.render.filepath = str(hero_png)
                bpy.ops.render.render(write_still=True)

                # Project active trails onto hero camera at this frame
                cur_arc_idx = int(round(t_norm * (arc_steps - 1)))
                trails_2d: list[dict[str, Any]] = []
                for tr, pts_3d in active_trails:
                    pts_px: list[list[float]] = []
                    for pt in pts_3d:
                        ndc = world_to_camera_view(scene, hero_cam, pt)
                        if ndc.z > 0.0:
                            px = float(ndc.x) * float(args.tile_size)
                            py = (1.0 - float(ndc.y)) * float(args.tile_size)
                            pts_px.append([round(px, 2), round(py, 2)])
                    if pts_px:
                        trails_2d.append(
                            {
                                "name": tr["name"],
                                "color": list(tr["color"]),
                                "pts": pts_px,
                                "cur_idx": min(cur_arc_idx, len(pts_px) - 1),
                            }
                        )
                hero_tiles_spec.append({"label": lbl, "path": str(hero_png), "t_norm": t_norm, "trails": trails_2d})

                # Row 2: Locked Ortho Side Profile tile + y=0 ground datum pixel Y
                scene.camera = side_cam
                side_png = tmp_dir / f"side_{k}.png"
                scene.render.filepath = str(side_png)
                bpy.ops.render.render(write_still=True)

                ndc_datum = world_to_camera_view(scene, side_cam, Vector((center.x, center.y, 0.0)))
                datum_y_px = (1.0 - float(ndc_datum.y)) * float(args.tile_size)
                side_tiles_spec.append({"label": lbl, "path": str(side_png), "t_norm": t_norm, "datum_y_px": datum_y_px})

            # Loop Ghost RGBA silhouettes (Start t=0 vs End t=duration)
            loop_ghost_spec: dict[str, str] | None = None
            if loop:
                if grid_obj is not None:
                    grid_obj.hide_render = True
                for gobj in gizmo_objs:
                    gobj.hide_render = True
                saved_backdrop_hide = [bo.hide_render for bo in backdrop_objs]
                for bo in backdrop_objs:
                    bo.hide_render = True
                scene.render.film_transparent = True
                scene.render.image_settings.color_mode = "RGBA"

                _set_frame_at_tnorm(0.0)
                scene.camera = hero_cam
                h_start = tmp_dir / "ghost_hero_start.png"
                scene.render.filepath = str(h_start)
                bpy.ops.render.render(write_still=True)

                scene.camera = side_cam
                s_start = tmp_dir / "ghost_side_start.png"
                scene.render.filepath = str(s_start)
                bpy.ops.render.render(write_still=True)

                _set_frame_at_tnorm(1.0)
                scene.camera = hero_cam
                h_end = tmp_dir / "ghost_hero_end.png"
                scene.render.filepath = str(h_end)
                bpy.ops.render.render(write_still=True)

                scene.camera = side_cam
                s_end = tmp_dir / "ghost_side_end.png"
                scene.render.filepath = str(s_end)
                bpy.ops.render.render(write_still=True)

                scene.render.film_transparent = False
                scene.render.image_settings.color_mode = "RGB"
                if grid_obj is not None:
                    grid_obj.hide_render = False
                for gobj in gizmo_objs:
                    gobj.hide_render = False
                for bo, prev_h in zip(backdrop_objs, saved_backdrop_hide):
                    bo.hide_render = prev_h

                loop_ghost_spec = {
                    "hero_start_rgba": str(h_start),
                    "hero_end_rgba": str(h_end),
                    "side_start_rgba": str(s_start),
                    "side_end_rgba": str(s_end),
                }

            comp_spec = {
                "header": {
                    "id": asset_or_scene_id,
                    "clip": clip_name,
                    "duration_sec": duration_sec,
                    "fps": import_fps,
                    "frame_count": frame_count,
                    "loop": loop,
                    "events_count": len(events),
                    "mode": "scene" if is_scene_mode else "clip",
                },
                "hero_tiles": hero_tiles_spec,
                "side_tiles": side_tiles_spec,
                "trail_legend": [{"name": tr["name"], "color": list(tr["color"])} for tr, _ in active_trails],
                "ref_strip": str(args.ref_strip) if (args.ref_strip and args.ref_strip.is_file()) else None,
                "events": events,
                "loop_ghost": loop_ghost_spec,
                "sheet_out": str(args.sheet_out),
                "tile_size": args.tile_size,
            }
            spec_path = tmp_dir / "composite_spec.json"
            spec_path.write_text(json.dumps(comp_spec), encoding="utf-8")

            proc = subprocess.run(
                [py_exec, str(Path(__file__).resolve()), "--_composite", str(spec_path)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                print(f"fail: Pillow compositing failed (rc={proc.returncode}): {proc.stderr}", file=sys.stderr)
                return 1
            print(f"pass: rendered anim sheet -> {args.sheet_out}")

        # ------------------------------------------------------------------
        # 2. Animated Previews (--gif-out / --mp4-out)
        # ------------------------------------------------------------------
        if args.gif_out is not None or args.mp4_out is not None:
            _configure_render_engine(preview_engine, for_sequence=True)

            # Hide diagnostic RGB socket gizmo arrows during beauty GIF/MP4 previews
            for gobj in gizmo_objs:
                gobj.hide_render = True

            default_w, default_h = (640, 360) if is_scene_mode else (512, 512)
            prev_w = max(64, (int(args.preview_width or default_w) // 2) * 2)
            prev_h = max(64, (int(args.preview_height or default_h) // 2) * 2)
            scene.render.resolution_x = prev_w
            scene.render.resolution_y = prev_h
            scene.render.film_transparent = False
            scene.render.image_settings.color_mode = "RGB"
            scene.camera = hero_cam

            req_fps = max(1, int(args.fps))
            max_cap_fps = 599.0 / max(duration_sec, 1e-3)
            mp4_fps = float(req_fps)
            if (int(round(duration_sec * mp4_fps)) + (0 if loop else 1)) > 600:
                mp4_fps = max(1.0, max_cap_fps)

            gif_fps = float(snap_gif_fps(req_fps, max_fps=max_cap_fps))

            def _render_sequence(out_dir: Path, target_fps: float) -> int:
                out_dir.mkdir(parents=True, exist_ok=True)
                if loop:
                    n_fr = max(2, min(600, int(round(duration_sec * target_fps))))
                else:
                    n_fr = max(2, min(600, int(round(duration_sec * target_fps)) + 1))
                for fi in range(n_fr):
                    t_norm = (fi / float(n_fr)) if loop else (fi / float(max(n_fr - 1, 1)))
                    _set_frame_at_tnorm(t_norm)
                    scene.render.filepath = str(out_dir / f"frame_{fi:04d}.png")
                    bpy.ops.render.render(write_still=True)
                return n_fr

            shared_frames_dir = tmp_dir / "preview_frames"
            gif_frames_dir = shared_frames_dir
            mp4_frames_dir = shared_frames_dir

            if args.gif_out is not None and args.mp4_out is not None:
                if abs(gif_fps - mp4_fps) < 1e-6:
                    _render_sequence(shared_frames_dir, gif_fps)
                else:
                    gif_frames_dir = tmp_dir / "gif_frames"
                    mp4_frames_dir = tmp_dir / "mp4_frames"
                    _render_sequence(gif_frames_dir, gif_fps)
                    _render_sequence(mp4_frames_dir, mp4_fps)
            elif args.gif_out is not None:
                _render_sequence(gif_frames_dir, gif_fps)
            else:
                _render_sequence(mp4_frames_dir, mp4_fps)

            ffmpeg_bin = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"

            if args.gif_out is not None:
                args.gif_out.parent.mkdir(parents=True, exist_ok=True)
                palette_path = tmp_dir / "palette.png"
                gif_ok = False
                if Path(ffmpeg_bin).is_file():
                    p1 = subprocess.run(
                        [
                            ffmpeg_bin,
                            "-y",
                            "-framerate",
                            f"{int(round(gif_fps))}",
                            "-i",
                            str(gif_frames_dir / "frame_%04d.png"),
                            "-vf",
                            "palettegen=stats_mode=full:max_colors=256:reserve_transparent=0",
                            str(palette_path),
                        ],
                        capture_output=True,
                        text=True,
                    )
                    if p1.returncode == 0 and palette_path.is_file():
                        p2 = subprocess.run(
                            [
                                ffmpeg_bin,
                                "-y",
                                "-framerate",
                                f"{int(round(gif_fps))}",
                                "-i",
                                str(gif_frames_dir / "frame_%04d.png"),
                                "-i",
                                str(palette_path),
                                "-lavfi",
                                "paletteuse=dither=none:diff_mode=rectangle",
                                "-loop",
                                "0",
                                str(args.gif_out),
                            ],
                            capture_output=True,
                            text=True,
                        )
                        gif_ok = p2.returncode == 0 and args.gif_out.is_file()

                if not gif_ok:
                    fb = subprocess.run(
                        [
                            py_exec,
                            str(Path(__file__).resolve()),
                            "--_gif-fallback",
                            "--frames-dir",
                            str(gif_frames_dir),
                            "--out",
                            str(args.gif_out),
                            "--fps",
                            f"{int(round(gif_fps))}",
                        ],
                        capture_output=True,
                        text=True,
                    )
                    if fb.returncode != 0:
                        print(f"fail: GIF encoding failed: {fb.stderr}", file=sys.stderr)
                        return 1
                print(f"pass: rendered anim GIF -> {args.gif_out}")

            if args.mp4_out is not None:
                args.mp4_out.parent.mkdir(parents=True, exist_ok=True)
                if not Path(ffmpeg_bin).is_file():
                    print(f"fail: ffmpeg not found at {ffmpeg_bin} for --mp4-out", file=sys.stderr)
                    return 1
                mp4_proc = subprocess.run(
                    [
                        ffmpeg_bin,
                        "-y",
                        "-framerate",
                        f"{mp4_fps:.4f}",
                        "-i",
                        str(mp4_frames_dir / "frame_%04d.png"),
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        str(args.mp4_out),
                    ],
                    capture_output=True,
                    text=True,
                )
                if mp4_proc.returncode != 0 or not args.mp4_out.is_file():
                    print(f"fail: MP4 encoding failed: {mp4_proc.stderr}", file=sys.stderr)
                    return 1
                print(f"pass: rendered anim MP4 -> {args.mp4_out}")

    return 0


if __name__ == "__main__":
    if "--_composite" in sys.argv:
        sys.exit(_run_composite_mode(sys.argv[1:]))
    if "--_gif-fallback" in sys.argv:
        sys.exit(_run_gif_fallback_mode(sys.argv[1:]))
    sys.exit(_blender_main())
