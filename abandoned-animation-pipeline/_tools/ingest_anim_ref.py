#!/usr/bin/env python3
"""Local multimodal animation reference ingester (GIF/WebP/Video/Sprite-Sheet).

Uses /usr/bin/ffmpeg, /usr/bin/ffprobe, Pillow, and NumPy to extract
keyframe beats via a 3-signal hybrid selector (motion energy E(t), Laplacian
sharpness gate S(t), and jerk |dE/dt|), detect periodicity, and emit
ref_strip.png + ref_meta.json.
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

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageSequence

FFMPEG_BIN = "/usr/bin/ffmpeg"
FFPROBE_BIN = "/usr/bin/ffprobe"

GIF_WEBP_EXTS = {".gif", ".webp"}
VIDEO_EXTS = {".mp4", ".webm", ".mov", ".avi", ".mkv"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tga"}


def _load_font(size: int = 12) -> ImageFont.ImageFont:
    for cand in (
        "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(cand).is_file():
            try:
                return ImageFont.truetype(cand, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _parse_rate(rate_str: str | None) -> float | None:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return None
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d > 0 else None
        except ValueError:
            return None
    try:
        v = float(rate_str)
        return v if v > 0 else None
    except ValueError:
        return None


def _load_gif_or_webp(path: Path) -> tuple[list[Image.Image], list[int], str]:
    frames: list[Image.Image] = []
    delays_ms: list[int] = []
    with Image.open(path) as im:
        for frame in ImageSequence.Iterator(im):
            raw_dur = frame.info.get("duration", im.info.get("duration", 100))
            try:
                dur = int(round(float(raw_dur)))
            except (TypeError, ValueError):
                dur = 100
            if dur <= 0:
                dur = delays_ms[-1] if delays_ms else 100
            delays_ms.append(max(10, dur))
            frames.append(frame.convert("RGB"))
    stype = path.suffix.lower().lstrip(".")
    return frames, delays_ms, stype


def _load_video(path: Path, max_fps: float = 60.0, max_frames: int = 600) -> tuple[list[Image.Image], list[int], str]:
    ffprobe = FFMPEG_BIN.replace("ffmpeg", "ffprobe") if Path(FFPROBE_BIN).is_file() else (shutil.which("ffprobe") or FFPROBE_BIN)
    ffmpeg = FFMPEG_BIN if Path(FFMPEG_BIN).is_file() else (shutil.which("ffmpeg") or FFMPEG_BIN)

    src_fps = 30.0
    duration_sec = 0.0
    if Path(ffprobe).is_file():
        probe_cmd = [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ]
        res = subprocess.run(probe_cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            try:
                info = json.loads(res.stdout)
                streams = info.get("streams") or []
                if streams:
                    st = streams[0]
                    parsed = _parse_rate(st.get("avg_frame_rate")) or _parse_rate(st.get("r_frame_rate"))
                    if parsed is not None:
                        src_fps = parsed
                    if st.get("duration") not in (None, "N/A"):
                        duration_sec = max(duration_sec, float(st["duration"]))
                fmt_dur = (info.get("format") or {}).get("duration")
                if fmt_dur not in (None, "N/A"):
                    duration_sec = max(duration_sec, float(fmt_dur))
            except (json.JSONDecodeError, ValueError, TypeError):
                pass

    target_fps = min(max(src_fps, 1.0), max_fps)
    if duration_sec > 0.0 and duration_sec * target_fps > max_frames:
        target_fps = max(1.0, (max_frames - 1) / duration_sec)

    with tempfile.TemporaryDirectory(prefix="ingest_anim_ref_") as tmp_dir:
        out_pattern = str(Path(tmp_dir) / "frame_%05d.png")
        cmd = [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(path),
            "-vf",
            f"fps={target_fps:.6f}",
            "-frames:v",
            str(max_frames),
            out_pattern,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed on {path}: {proc.stderr.strip()}")
        frame_paths = sorted(Path(tmp_dir).glob("frame_*.png"))
        if not frame_paths:
            raise RuntimeError(f"ffmpeg extracted 0 frames from {path}")
        frames = [Image.open(fp).convert("RGB") for fp in frame_paths]

    delay_ms = max(10, int(round(1000.0 / target_fps)))
    delays_ms = [delay_ms] * len(frames)
    return frames, delays_ms, "video"


def _find_gutter_segments(is_sep: np.ndarray, total_len: int, min_cell: int = 24) -> list[tuple[int, int]]:
    """Split [0, total_len) by contiguous separator runs into non-empty content spans."""
    if not np.any(is_sep):
        return [(0, total_len)]
    spans: list[tuple[int, int]] = []
    in_seg = False
    seg_start = 0
    for idx in range(total_len):
        if not is_sep[idx]:
            if not in_seg:
                in_seg = True
                seg_start = idx
        else:
            if in_seg:
                if idx - seg_start >= min_cell:
                    spans.append((seg_start, idx))
                in_seg = False
    if in_seg and (total_len - seg_start) >= min_cell:
        spans.append((seg_start, total_len))
    return spans if spans else [(0, total_len)]


def _is_blank_cell(
    rgb_crop: Image.Image,
    bg_color: np.ndarray | None = None,
    alpha_crop: np.ndarray | None = None,
) -> bool:
    if alpha_crop is not None:
        return bool(np.mean(alpha_crop < 8.0) > 0.98)
    crop_arr = np.asarray(rgb_crop, dtype=np.float32)
    if bg_color is not None:
        return bool(np.mean(np.max(np.abs(crop_arr - bg_color[None, None, :]), axis=2) < 8.0) > 0.98)
    return bool(float(np.std(crop_arr)) < 1.0)


def _load_image_or_sheet(path: Path, grid_cols: int = 0) -> tuple[list[Image.Image], list[int], str]:
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        rgba = im.convert("RGBA") if "A" in im.getbands() else None

    w, h = rgb.size
    arr = np.asarray(rgb, dtype=np.float32)
    corners = np.array([arr[0, 0], arr[0, -1], arr[-1, 0], arr[-1, -1]], dtype=np.float32)
    bg = np.median(corners, axis=0)
    alpha = np.asarray(rgba, dtype=np.float32)[:, :, 3] if rgba is not None else None

    if grid_cols > 0:
        cols = int(grid_cols)
        cell_w = w / cols
        # Detect row separators if alpha or uniform rows exist; else infer square-ish rows
        if alpha is not None:
            row_sep = np.mean(alpha < 8.0, axis=1) > 0.96
            row_spans = _find_gutter_segments(row_sep, h, min_cell=max(16, int(cell_w * 0.25)))
        else:
            row_spans = [(0, h)]
        if len(row_spans) > 1:
            rows = len(row_spans)
        else:
            rows = max(1, int(round(h / max(cell_w, 1.0)))) if h > cell_w * 1.35 else 1
            row_spans = [(int(round(r * h / rows)), int(round((r + 1) * h / rows))) for r in range(rows)]

        frames: list[Image.Image] = []
        for y0, y1 in row_spans:
            for c in range(cols):
                x0 = int(round(c * w / cols))
                x1 = int(round((c + 1) * w / cols))
                if x1 - x0 < 8 or y1 - y0 < 8:
                    continue
                crop = rgb.crop((x0, y0, x1, y1))
                a_crop = alpha[y0:y1, x0:x1] if alpha is not None else None
                if _is_blank_cell(crop, bg_color=bg, alpha_crop=a_crop):
                    continue
                frames.append(crop)
        if len(frames) >= 2:
            return frames, [120] * len(frames), "sprite_sheet"
        return [rgb], [100], "image"

    # Auto-detect whitespace / uniform grid dividers
    if alpha is not None:
        col_sep = np.mean(alpha < 8.0, axis=0) > 0.96
        row_sep = np.mean(alpha < 8.0, axis=1) > 0.96
    else:
        dist = np.max(np.abs(arr - bg[None, None, :]), axis=2)
        col_uniform = np.std(arr, axis=(0, 2)) < 3.0
        row_uniform = np.std(arr, axis=(1, 2)) < 3.0
        col_sep = (np.mean(dist < 12.0, axis=0) > 0.96) | col_uniform
        row_sep = (np.mean(dist < 12.0, axis=1) > 0.96) | row_uniform

    col_spans = _find_gutter_segments(col_sep, w, min_cell=max(24, w // 24))
    row_spans = _find_gutter_segments(row_sep, h, min_cell=max(24, h // 24))

    if len(col_spans) * len(row_spans) >= 2:
        frames = []
        for y0, y1 in row_spans:
            for x0, x1 in col_spans:
                crop = rgb.crop((x0, y0, x1, y1))
                a_crop = alpha[y0:y1, x0:x1] if alpha is not None else None
                if not _is_blank_cell(crop, bg_color=bg, alpha_crop=a_crop):
                    frames.append(crop)
        if len(frames) >= 2:
            return frames, [120] * len(frames), "sprite_sheet"

    # Horizontal square-tile strip heuristic (e.g. 4x1 512x128 sprite strip)
    if h >= 32 and w >= h * 2 and (w % h == 0) and (w // h) <= 16:
        cols = w // h
        frames = [rgb.crop((c * h, 0, (c + 1) * h, h)) for c in range(cols)]
        return frames, [120] * len(frames), "sprite_sheet"

    return [rgb], [100], "image"


def _compute_signals(frames: list[Image.Image]) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute motion energy E(t), Laplacian sharpness S(t), jerk J(t), and loop_diff."""
    n = len(frames)
    small_64: list[np.ndarray] = []
    sharp_arr = np.zeros(n, dtype=np.float64)

    for idx, im in enumerate(frames):
        g64 = np.asarray(im.resize((64, 64), Image.Resampling.BILINEAR).convert("L"), dtype=np.float64) / 255.0
        small_64.append(g64)

        w, h = im.size
        scale = min(1.0, 256.0 / max(w, h, 1))
        sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
        g_sharp = np.asarray(im.resize((sw, sh), Image.Resampling.BILINEAR).convert("L"), dtype=np.float64) / 255.0
        if g_sharp.shape[0] >= 3 and g_sharp.shape[1] >= 3:
            lap = (
                g_sharp[:-2, 1:-1]
                + g_sharp[2:, 1:-1]
                + g_sharp[1:-1, :-2]
                + g_sharp[1:-1, 2:]
                - 4.0 * g_sharp[1:-1, 1:-1]
            )
            sharp_arr[idx] = float(np.var(lap) * 10000.0)
        else:
            sharp_arr[idx] = 0.0

    if n < 2:
        return np.zeros(n, dtype=np.float64), sharp_arr, np.zeros(n, dtype=np.float64), 0.0

    raw_e = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        raw_e[t] = float(np.mean(np.abs(small_64[t] - small_64[t - 1])))
    raw_e[0] = raw_e[1]

    if n >= 5:
        energy = raw_e.copy()
        energy[1:-1] = 0.25 * raw_e[:-2] + 0.5 * raw_e[1:-1] + 0.25 * raw_e[2:]
    else:
        energy = raw_e

    jerk = np.zeros(n, dtype=np.float64)
    if n >= 3:
        jerk[1:-1] = np.abs(energy[2:] - energy[:-2]) * 0.5
        jerk[0] = abs(energy[1] - energy[0])
        jerk[-1] = abs(energy[-1] - energy[-2])
    else:
        jerk[:] = np.abs(energy[-1] - energy[0])

    loop_diff = float(np.mean(np.abs(small_64[0] - small_64[-1])))
    return energy, sharp_arr, jerk, loop_diff


def _select_beats(
    frames: list[Image.Image],
    delays_ms: list[int],
    source_type: str,
    energy: np.ndarray,
    sharpness: np.ndarray,
    jerk: np.ndarray,
    max_beats: int = 10,
) -> list[dict[str, Any]]:
    n = len(frames)
    t_starts_sec: list[float] = [0.0]
    for d in delays_ms[:-1]:
        t_starts_sec.append(t_starts_sec[-1] + d / 1000.0)
    total_dur_sec = max(sum(delays_ms) / 1000.0, 1e-4)

    if n == 1:
        return [
            {
                "index": 0,
                "frame": 0,
                "t_sec": 0.0,
                "t_norm": 0.0,
                "tag": "key_pose",
                "energy": round(float(energy[0]), 6),
                "sharpness": round(float(sharpness[0]), 3),
            }
        ]

    if source_type == "sprite_sheet" and n <= max_beats:
        beats = []
        for idx in range(n):
            tag = "start" if idx == 0 else ("end" if idx == n - 1 else "panel")
            t_sec = t_starts_sec[idx]
            t_norm = 0.0 if idx == 0 else (1.0 if idx == n - 1 else idx / max(1, n - 1))
            beats.append(
                {
                    "index": idx,
                    "frame": idx,
                    "t_sec": round(t_sec, 4),
                    "t_norm": round(t_norm, 6),
                    "tag": tag,
                    "energy": round(float(energy[idx]), 6),
                    "sharpness": round(float(sharpness[idx]), 3),
                }
            )
        return beats

    # 3-signal hybrid selector for animated clips (6..max_beats)
    candidates: list[tuple[int, str, float]] = []
    e_span = max(float(np.max(energy) - np.min(energy)), 1e-6)
    j_thresh = float(np.mean(jerk) + 0.5 * np.std(jerk))

    for i in range(1, n - 1):
        if energy[i] <= energy[i - 1] and energy[i] < energy[i + 1]:
            prom = min(energy[i - 1] - energy[i], energy[i + 1] - energy[i]) / e_span
            candidates.append((i, "hold/apex", 1.0 + prom))
        elif energy[i] >= energy[i - 1] and energy[i] > energy[i + 1]:
            prom = min(energy[i] - energy[i - 1], energy[i] - energy[i + 1]) / e_span
            candidates.append((i, "peak_vel", 1.0 + prom))
        if jerk[i] >= j_thresh and jerk[i] >= jerk[i - 1] and jerk[i] >= jerk[i + 1]:
            candidates.append((i, "contact/reversal", 0.9 + float(jerk[i]) / max(e_span, 1e-6)))

    # Snap each candidate within +-2 frames to sharpest nearby frame
    snapped: list[tuple[int, str, float]] = []
    for frame_idx, tag, score in candidates:
        lo = max(1, frame_idx - 2)
        hi = min(n - 2, frame_idx + 2)
        best_f = max(range(lo, hi + 1), key=lambda f: float(sharpness[f]))
        snapped.append((best_f, tag, score))

    # Deduplicate with temporal spacing & pick top interior beats
    target_total = min(max_beats, n)
    if n >= 6:
        target_total = max(6, min(max_beats, n))
    interior_budget = max(0, target_total - 2)
    min_sep = max(1, int(round(n / max(target_total * 1.6, 2.0))))

    selected_interior: dict[int, str] = {}
    for frame_idx, tag, _score in sorted(snapped, key=lambda x: x[2], reverse=True):
        if len(selected_interior) >= interior_budget:
            break
        if any(abs(frame_idx - kept) < min_sep for kept in selected_interior):
            continue
        selected_interior[frame_idx] = tag

    # Fill evenly spaced sharp frames if signal candidates were sparse
    if len(selected_interior) < interior_budget:
        for slot in range(1, interior_budget + 1):
            if len(selected_interior) >= interior_budget:
                break
            approx = int(round(slot * (n - 1) / (interior_budget + 1)))
            approx = max(1, min(n - 2, approx))
            lo = max(1, approx - 2)
            hi = min(n - 2, approx + 2)
            best_f = max(range(lo, hi + 1), key=lambda f: float(sharpness[f]))
            if best_f not in selected_interior and not any(abs(best_f - k) < max(1, min_sep // 2) for k in selected_interior):
                selected_interior[best_f] = "beat"

    ordered_frames = [0] + sorted(selected_interior.keys()) + [n - 1]
    beats: list[dict[str, Any]] = []
    span_t = max(t_starts_sec[-1], total_dur_sec - delays_ms[-1] / 1000.0, 1e-6)
    for b_idx, f_idx in enumerate(ordered_frames):
        if f_idx == 0:
            tag = "start"
            t_norm = 0.0
        elif f_idx == n - 1:
            tag = "end"
            t_norm = 1.0
        else:
            tag = selected_interior[f_idx]
            t_norm = t_starts_sec[f_idx] / span_t
        beats.append(
            {
                "index": b_idx,
                "frame": int(f_idx),
                "t_sec": round(float(t_starts_sec[f_idx]), 4),
                "t_norm": round(float(min(1.0, max(0.0, t_norm))), 6),
                "tag": tag,
                "energy": round(float(energy[f_idx]), 6),
                "sharpness": round(float(sharpness[f_idx]), 3),
            }
        )
    return beats


def _fit_tile(im: Image.Image, tile_size: int) -> Image.Image:
    canvas = Image.new("RGB", (tile_size, tile_size), (28, 31, 38))
    w, h = im.size
    if w <= 0 or h <= 0:
        return canvas
    scale = min((tile_size - 8) / w, (tile_size - 8) / h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = im.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas.paste(resized, ((tile_size - nw) // 2, (tile_size - nh) // 2))
    return canvas


def _render_ref_strip(
    frames: list[Image.Image],
    beats: list[dict[str, Any]],
    energy: np.ndarray,
    meta: dict[str, Any],
    out_path: Path,
    tile_size: int = 192,
) -> None:
    font = _load_font(12)
    font_sm = _load_font(11)

    num_beats = len(beats)
    cols = min(6, max(1, num_beats))
    rows = int(math.ceil(num_beats / cols))

    pad = 10
    header_h = 34
    label_h = 22
    spark_h = 68 if len(frames) >= 2 else 0
    cell_w = tile_size
    cell_h = tile_size + label_h

    sheet_w = max(560, cols * cell_w + (cols + 1) * pad)
    sheet_h = header_h + rows * cell_h + (rows + 1) * pad + (spark_h + pad if spark_h else 0)

    canvas = Image.new("RGB", (sheet_w, sheet_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)

    header_txt = (
        f"REF: {Path(meta['source_file']).name} ({meta['source_type']}) | "
        f"{meta['width']}x{meta['height']} | {meta['total_frames']}f | "
        f"{meta['duration_sec']:.2f}s @ {meta['effective_fps']:.1f}fps | "
        f"loop={'YES' if meta['loop_detected'] else 'NO'} (diff={meta['loop_diff']:.3f})"
    )
    draw.rectangle([0, 0, sheet_w, header_h], fill=(28, 32, 42))
    draw.text((pad, 9), header_txt, fill=(235, 240, 250), font=font)

    tag_colors = {
        "start": (90, 175, 255),
        "end": (255, 165, 80),
        "hold/apex": (130, 230, 150),
        "peak_vel": (255, 105, 135),
        "contact/reversal": (245, 215, 95),
        "key_pose": (160, 220, 255),
        "panel": (180, 200, 240),
        "beat": (200, 205, 220),
    }

    for b in beats:
        i = b["index"]
        r = i // cols
        c = i % cols
        x = pad + c * (cell_w + pad)
        y = header_h + pad + r * (cell_h + pad)
        tile = _fit_tile(frames[b["frame"]], tile_size)
        canvas.paste(tile, (x, y + label_h))
        accent = tag_colors.get(b["tag"], (200, 205, 220))
        draw.rectangle([x, y, x + cell_w, y + label_h], fill=(34, 38, 48))
        draw.rectangle([x, y, x + 4, y + label_h], fill=accent)
        pct = int(round(b["t_norm"] * 100))
        lbl = f"{i} | {b['t_sec']:.2f}s | {pct}% | {b['tag']}"
        draw.text((x + 8, y + 4), lbl[:32], fill=(240, 244, 252), font=font_sm)
        draw.rectangle([x, y, x + cell_w, y + cell_h], outline=(58, 64, 78), width=1)

    if spark_h > 0:
        sx0 = pad
        sx1 = sheet_w - pad
        sy0 = sheet_h - spark_h - pad
        sy1 = sheet_h - pad
        draw.rectangle([sx0, sy0, sx1, sy1], fill=(26, 29, 36), outline=(58, 64, 78))
        draw.text((sx0 + 6, sy0 + 4), "Motion Energy E(t) & Selected Beats", fill=(175, 185, 205), font=font_sm)
        gx0, gx1 = sx0 + 10, sx1 - 10
        gy0, gy1 = sy0 + 22, sy1 - 8
        e_max = max(float(np.max(energy)), 1e-6)
        n = len(energy)
        pts = []
        for idx in range(n):
            px = gx0 + (gx1 - gx0) * (idx / max(1, n - 1))
            py = gy1 - (gy1 - gy0) * (float(energy[idx]) / e_max)
            pts.append((px, py))
        if len(pts) >= 2:
            draw.line(pts, fill=(100, 195, 255), width=2)
        for b in beats:
            f = b["frame"]
            px = gx0 + (gx1 - gx0) * (f / max(1, n - 1))
            py = gy1 - (gy1 - gy0) * (float(energy[f]) / e_max)
            col = tag_colors.get(b["tag"], (255, 255, 255))
            draw.line([(px, gy0), (px, gy1)], fill=(65, 72, 88), width=1)
            draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=col, outline=(18, 20, 26))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def ingest_reference(
    input_path: Path,
    out_dir: Path,
    max_beats: int = 10,
    tile_size: int = 192,
    grid_cols: int = 0,
) -> dict[str, Any]:
    src = input_path.resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Reference input not found: {src}")

    ext = src.suffix.lower()
    if ext in GIF_WEBP_EXTS:
        frames, delays_ms, stype = _load_gif_or_webp(src)
    elif ext in VIDEO_EXTS:
        frames, delays_ms, stype = _load_video(src)
    elif ext in IMAGE_EXTS:
        frames, delays_ms, stype = _load_image_or_sheet(src, grid_cols=grid_cols)
    else:
        raise ValueError(f"Unsupported animation reference format '{ext}' for {src}")

    if not frames:
        raise RuntimeError(f"No frames decoded from {src}")

    w, h = frames[0].size
    total_dur_sec = round(sum(delays_ms) / 1000.0, 4)
    eff_fps = round(len(frames) / max(total_dur_sec, 1e-4), 3)
    energy, sharpness, jerk, loop_diff = _compute_signals(frames)
    beats = _select_beats(frames, delays_ms, stype, energy, sharpness, jerk, max_beats=max_beats)
    loop_detected = bool(len(frames) >= 2 and loop_diff < 0.08)

    out_dir.mkdir(parents=True, exist_ok=True)
    strip_path = out_dir / "ref_strip.png"
    meta_path = out_dir / "ref_meta.json"

    try:
        rel_src = str(src.relative_to(out_dir.parent.resolve()))
    except ValueError:
        rel_src = src.name

    meta: dict[str, Any] = {
        "schema_version": "1.0.0",
        "source_file": rel_src,
        "source_type": stype,
        "width": int(w),
        "height": int(h),
        "total_frames": int(len(frames)),
        "duration_sec": float(total_dur_sec),
        "effective_fps": float(eff_fps),
        "variable_delays_ms": [int(d) for d in delays_ms],
        "loop_detected": loop_detected,
        "loop_diff": round(float(loop_diff), 6),
        "beats": beats,
        "ref_strip": strip_path.name,
    }

    _render_ref_strip(frames, beats, energy, meta, strip_path, tile_size=tile_size)
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest GIF/WebP/Video/Sprite-Sheet animation reference into ref_strip.png + ref_meta.json")
    parser.add_argument("--input", required=True, type=Path, help="Input .gif/.webp/.mp4/.webm/.mov/.png/.jpg reference")
    parser.add_argument("--out-dir", required=True, type=Path, help="Output directory for ref_strip.png and ref_meta.json")
    parser.add_argument("--max-beats", type=int, default=10, help="Maximum beat tiles to extract (default: 10)")
    parser.add_argument("--tile-size", type=int, default=192, help="Square tile pixel size in ref_strip.png (default: 192)")
    parser.add_argument("--grid-cols", type=int, default=0, help="Explicit columns for multi-panel sprite/pose sheets (0 = auto)")
    args = parser.parse_args(argv)

    meta = ingest_reference(
        input_path=args.input,
        out_dir=args.out_dir,
        max_beats=max(1, args.max_beats),
        tile_size=max(64, args.tile_size),
        grid_cols=max(0, args.grid_cols),
    )
    print(f"Ingested {meta['source_type']} ({meta['total_frames']}f, {meta['duration_sec']}s) -> {len(meta['beats'])} beats in {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
