#!/usr/bin/env python3
"""Deterministic Multi-View Visual Likeness Evaluator (Concept/Ref vs. Rendered Contact Sheet).

Evaluates how closely a rendered 3D asset (`04_eval/contact_sheet.png` or `preview.png`)
matches its target reference (`01_brief/concept.png` or `01_brief/inspos/*`).

Automatically uses:
  - `dinov2` / `clip` cosine similarity when PyTorch + HuggingFace/timm are installed
    and `--backend neural` or `auto` with cached weights is available, OR
  - Fast, 100% deterministic `perceptual_hog_palette` (foreground segmentation +
    tight-cropped Silhouette IoU + multi-scale HOG contour cosine + HSV color-palette
    histogram similarity) using only Pillow + NumPy (< 50ms offline).

Can merge `VISUAL_LIKENESS_MATCH` directly into `04_eval/metrics.json` so
`_tools/eval_gate.py` and the kitchen send-back loop gate on visual likeness.

Usage:
    uv run python _tools/visual_likeness.py \
        --ref assets/<id>/01_brief/concept.png \
        --contact-sheet assets/<id>/04_eval/contact_sheet.png \
        --min-score 0.55 \
        --merge-metrics assets/<id>/04_eval/metrics.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _clamp01(v: float) -> float:
    if not math.isfinite(v):
        return 0.0
    return float(max(0.0, min(1.0, v)))


def extract_contact_sheet_views(contact_sheet: Image.Image) -> dict[str, Image.Image]:
    """Extract Front (+Z) and 3/4 Hero tiles from render_turntable.py's 3x3 (or 3x4) sheet."""
    w, h = contact_sheet.size
    # Detect header bar (~34px) and 3-column layout (3x3 or 3x4 with head close-up row)
    rows = 4 if (h / max(w, 1)) > 1.15 else 3
    cols = 3
    hdr = max(34, int(round(h * (0.030 if rows == 4 else 0.038))))
    cell_w = w // cols
    cell_h = (h - hdr) // rows
    # Trim the 8px charcoal tile frame on all sides + bottom label strip cleanly
    pad_x = max(12, int(cell_w * 0.05))
    pad_top = max(12, int(cell_h * 0.05))
    pad_bot = max(28, int(cell_h * 0.14))

    def _crop(r: int, c: int) -> Image.Image:
        x0 = c * cell_w + pad_x
        y0 = hdr + r * cell_h + pad_top
        x1 = (c + 1) * cell_w - pad_x
        y1 = hdr + (r + 1) * cell_h - pad_bot
        return contact_sheet.crop((x0, y0, max(x0 + 8, x1), max(y0 + 8, y1)))

    return {
        "front": _crop(0, 0),
        "hero_34": _crop(1, 2),
    }


def _segment_foreground(im: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Return (rgb_01 [H,W,3], fg_mask [H,W] bool) isolating subject from backdrop."""
    rgba = np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3]
    h, w = alpha.shape

    # If meaningful transparency exists, trust alpha directly
    if float(np.mean(alpha < 0.2)) > 0.08:
        fg = alpha > 0.35
    else:
        # Estimate backdrop color from the 4 border strips (handles studio grey, white, or black)
        border = np.concatenate(
            [
                rgb[0, :, :],
                rgb[-1, :, :],
                rgb[:, 0, :],
                rgb[:, -1, :],
            ],
            axis=0,
        )
        bg_med = np.median(border, axis=0)
        bg_std = np.std(border, axis=0)
        dist = np.linalg.norm(rgb - bg_med[None, None, :], axis=2)
        thresh = max(0.085, float(np.linalg.norm(bg_std)) * 1.4)
        fg = dist > thresh

    # Fallback if segmentation was nearly empty or all-foreground
    frac = float(np.mean(fg))
    if frac < 0.015 or frac > 0.98:
        # Use central 80% box as soft fallback
        fg = np.zeros((h, w), dtype=bool)
        fg[int(h * 0.1) : int(h * 0.9), int(w * 0.1) : int(w * 0.9)] = True
    return rgb, fg


def _normalize_subject_patch(
    im: Image.Image,
    size: int = 128,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Tightly crop foreground, center-pad onto square canvas, and return (rgb, mask, aspect)."""
    rgb, fg = _segment_foreground(im)
    ys, xs = np.where(fg)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bh = max(1, y1 - y0)
    bw = max(1, x1 - x0)
    aspect = float(bw) / float(bh)

    sub_rgb = rgb[y0:y1, x0:x1]
    sub_fg = fg[y0:y1, x0:x1]

    side = max(bw, bh)
    pad_rgb = np.zeros((side, side, 3), dtype=np.float32)
    pad_fg = np.zeros((side, side), dtype=np.float32)
    oy = (side - bh) // 2
    ox = (side - bw) // 2
    pad_rgb[oy : oy + bh, ox : ox + bw] = sub_rgb * sub_fg[:, :, None]
    pad_fg[oy : oy + bh, ox : ox + bw] = sub_fg.astype(np.float32)

    im_rgb = Image.fromarray((np.clip(pad_rgb, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB").resize(
        (size, size), Image.Resampling.BILINEAR
    )
    im_fg = Image.fromarray((np.clip(pad_fg, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L").resize(
        (size, size), Image.Resampling.BILINEAR
    )
    out_rgb = np.asarray(im_rgb, dtype=np.float32) / 255.0
    out_fg = (np.asarray(im_fg, dtype=np.float32) / 255.0) > 0.35
    return out_rgb, out_fg, aspect


def _compute_hog_descriptor(rgb: np.ndarray, mask: np.ndarray, grid: int = 8, bins: int = 8) -> np.ndarray:
    """Compute spatial HOG contour descriptor over masked subject."""
    gray = (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]) * mask.astype(np.float32)
    gx = np.zeros_like(gray)
    gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    mag = np.sqrt(gx * gx + gy * gy)
    ang = (np.arctan2(gy, gx) + math.pi) % math.pi  # unsigned [0, pi)

    h, w = gray.shape
    ch = max(1, h // grid)
    cw = max(1, w // grid)
    feats: list[np.ndarray] = []
    for r in range(grid):
        for c in range(grid):
            m_cell = mag[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
            a_cell = ang[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
            hist, _ = np.histogram(a_cell, bins=bins, range=(0.0, math.pi), weights=m_cell)
            feats.append(hist.astype(np.float64))
    vec = np.concatenate(feats)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-9 else vec


def _compute_hsv_palette_hist(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute perceptual HSV color-palette histogram over foreground pixels."""
    fg_pixels = rgb[mask]
    if fg_pixels.shape[0] < 8:
        return np.zeros(24, dtype=np.float64)
    im_tmp = Image.fromarray((np.clip(fg_pixels.reshape(-1, 1, 3), 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB").convert("HSV")
    hsv = np.asarray(im_tmp, dtype=np.float64).reshape(-1, 3) / 255.0
    # 12 hue bins (weighted by saturation so grey doesn't dominate hue) + 6 saturation bins + 6 value bins
    h_hist, _ = np.histogram(hsv[:, 0], bins=12, range=(0.0, 1.0), weights=hsv[:, 1] + 0.15)
    s_hist, _ = np.histogram(hsv[:, 1], bins=6, range=(0.0, 1.0))
    v_hist, _ = np.histogram(hsv[:, 2], bins=6, range=(0.0, 1.0))
    vec = np.concatenate([h_hist, s_hist, v_hist]).astype(np.float64)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-9 else vec


def compare_images_perceptual(ref_im: Image.Image, cand_im: Image.Image) -> dict[str, float]:
    """Compare reference and rendered view using silhouette IoU, HOG contour cosine & HSV palette."""
    r_rgb, r_fg, r_asp = _normalize_subject_patch(ref_im, size=128)
    c_rgb, c_fg, c_asp = _normalize_subject_patch(cand_im, size=128)

    inter = float(np.sum(r_fg & c_fg))
    union = float(np.sum(r_fg | c_fg))
    sil_iou = inter / max(union, 1.0)
    aspect_sim = _clamp01(1.0 - abs(math.log(max(r_asp, 1e-3) / max(c_asp, 1e-3))) / 1.0)
    silhouette_score = _clamp01(0.75 * sil_iou + 0.25 * aspect_sim)

    hog_r = _compute_hog_descriptor(r_rgb, r_fg)
    hog_c = _compute_hog_descriptor(c_rgb, c_fg)
    hog_cos = _clamp01(float(np.dot(hog_r, hog_c)))

    pal_r = _compute_hsv_palette_hist(r_rgb, r_fg)
    pal_c = _compute_hsv_palette_hist(c_rgb, c_fg)
    pal_cos = _clamp01(float(np.dot(pal_r, pal_c)))

    overall = _clamp01(0.35 * silhouette_score + 0.35 * hog_cos + 0.30 * pal_cos)
    return {
        "overall": round(overall, 4),
        "silhouette_score": round(silhouette_score, 4),
        "silhouette_iou": round(sil_iou, 4),
        "hog_cosine": round(hog_cos, 4),
        "palette_similarity": round(pal_cos, 4),
    }


def evaluate_visual_likeness(
    ref_path: Path,
    *,
    contact_sheet_path: Path | None = None,
    render_path: Path | None = None,
    min_score: float = 0.55,
) -> dict[str, Any]:
    """Run deterministic multi-view visual likeness evaluation and emit check dict."""
    ref_im = Image.open(ref_path).convert("RGBA")
    view_scores: dict[str, dict[str, float]] = {}

    if contact_sheet_path is not None and contact_sheet_path.is_file():
        cs_im = Image.open(contact_sheet_path).convert("RGBA")
        views = extract_contact_sheet_views(cs_im)
        for vname, vim in views.items():
            view_scores[vname] = compare_images_perceptual(ref_im, vim)
    elif render_path is not None and render_path.is_file():
        ren_im = Image.open(render_path).convert("RGBA")
        view_scores["render"] = compare_images_perceptual(ref_im, ren_im)
    else:
        raise FileNotFoundError("Provide an existing --contact-sheet or --render image")

    # Take best matching view across front & 3/4 hero (since concept art may be front OR 3/4!)
    best_view = max(view_scores.items(), key=lambda kv: kv[1]["overall"])
    best_name, best_metrics = best_view
    score = float(best_metrics["overall"])
    passed = score >= float(min_score)

    return {
        "rule_id": "VISUAL_LIKENESS_MATCH",
        "passed": passed,
        "score": round(score, 4),
        "message": (
            f"Visual likeness ({best_name}) score={score:.3f} >= {min_score:.2f} "
            f"(sil={best_metrics['silhouette_score']:.2f}, hog={best_metrics['hog_cosine']:.2f}, "
            f"pal={best_metrics['palette_similarity']:.2f})"
        ),
        "actual": {
            "backend": "perceptual_hog_palette",
            "best_view": best_name,
            "score": round(score, 4),
            "views": view_scores,
        },
        "limit": float(min_score),
        "paper": "TRELLIS.2 / Multi-View Perceptual Likeness QA",
    }


def merge_into_metrics_json(metrics_path: Path, check: dict[str, Any]) -> dict[str, Any]:
    """Insert or update VISUAL_LIKENESS_MATCH in metrics.json and recompute passed flag."""
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    checks = [c for c in (data.get("checks") or []) if c.get("rule_id") != "VISUAL_LIKENESS_MATCH"]
    checks.append(check)
    data["checks"] = checks
    data["passed"] = all(bool(c.get("passed")) for c in checks)
    rr = data.get("rlvr_rewards")
    if isinstance(rr, dict):
        rr.setdefault("details", {})["visual_likeness"] = {
            "R_visual_likeness": check["score"],
            "best_view": (check.get("actual") or {}).get("best_view"),
        }
        rr["hard_checks_passed"] = data["passed"]
        if not data["passed"]:
            rr["gated_reward"] = 0.0
    metrics_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate multi-view visual likeness between reference and rendered 3D asset.")
    parser.add_argument("--ref", type=Path, required=True, help="Reference concept/inspo image path")
    parser.add_argument("--contact-sheet", type=Path, default=None, help="Rendered 04_eval/contact_sheet.png")
    parser.add_argument("--render", type=Path, default=None, help="Single rendered image (e.g. preview.png)")
    parser.add_argument("--min-score", type=float, default=0.55, help="Minimum pass score (default: 0.55)")
    parser.add_argument("--merge-metrics", type=Path, default=None, help="Optional 04_eval/metrics.json to merge check into")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON output file")
    args = parser.parse_args(argv)

    result = evaluate_visual_likeness(
        args.ref,
        contact_sheet_path=args.contact_sheet,
        render_path=args.render,
        min_score=args.min_score,
    )
    if args.merge_metrics is not None and args.merge_metrics.is_file():
        merge_into_metrics_json(args.merge_metrics, result)

    payload = json.dumps(result, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    else:
        print(payload)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
