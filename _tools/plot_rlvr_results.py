#!/usr/bin/env python3
"""Generate publication-grade RLVR GRPO training curves and BEFORE/AFTER visual comparison figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


def _render_curves_pil(log_rows: list[dict[str, Any]], eval_data: dict[str, Any], out_path: Path) -> None:
    """Crisp, dependency-free (Pillow-only) 3-panel dark-theme research chart."""
    W, H = 1440, 480
    bg = (16, 19, 25)
    card = (24, 28, 38)
    grid = (46, 52, 68)
    text_main = (238, 242, 248)
    text_sub = (160, 172, 194)
    cyan = (72, 210, 255)
    green = (86, 232, 140)
    amber = (255, 194, 72)
    coral = (255, 102, 112)
    violet = (182, 130, 255)

    img = Image.new("RGB", (W, H), bg)
    draw = ImageDraw.Draw(img)

    # Title banner
    hp = eval_data.get("hyperparams", {})
    title = (
        f"Phase 2 RLVR Post-Training: PyTorch GRPO + LoRA (r={hp.get('lora_rank', 8)}) on MoMask MaskTransformer "
        f"| {hp.get('steps', len(log_rows))} steps x G={hp.get('group_size', 8)} ({hp.get('total_rollouts', 0)} rollouts)"
    )
    draw.text((24, 14), title, fill=text_main)
    bt = eval_data.get("before_target", {})
    at = eval_data.get("after_target", {})
    sub = (
        f"Held-Out Target (seeds {bt.get('seeds', [])}): "
        f"Reward {bt.get('mean_train_reward', 0):.3f} -> {at.get('mean_train_reward', 0):.3f} | "
        f"Foot Slip {bt.get('mean_v_slip_mps', 0):.3f} -> {at.get('mean_v_slip_mps', 0):.3f} m/s | "
        f"p98 Jerk {bt.get('mean_p98_jerk_mps3', 0):.1f} -> {at.get('mean_p98_jerk_mps3', 0):.1f} m/s^3 | "
        f"Pass Rate {bt.get('pass_rate', 0)*100:.0f}% -> {at.get('pass_rate', 0)*100:.0f}%"
    )
    draw.text((24, 34), sub, fill=cyan)

    panels = [
        (20, 62, 468, 456),
        (486, 62, 934, 456),
        (952, 62, 1420, 456),
    ]
    for box in panels:
        draw.rounded_rectangle(box, radius=8, fill=card, outline=grid, width=1)

    steps = [r["step"] for r in log_rows]
    n_s = max(1, len(steps))

    def _draw_line_chart(
        box: tuple[int, int, int, int],
        panel_title: str,
        series: list[tuple[str, list[float], tuple[int, int, int]]],
        y_min: float,
        y_max: float,
        h_lines: list[tuple[str, float, tuple[int, int, int]]] | None = None,
        y_fmt: str = "{:.2f}",
    ) -> None:
        x0, y0, x1, y1 = box
        draw.text((x0 + 14, y0 + 10), panel_title, fill=text_main)
        px0, py0, px1, py1 = x0 + 54, y0 + 42, x1 - 18, y1 - 44
        # Gridlines
        for k in range(5):
            frac = k / 4.0
            yy = int(round(py1 - frac * (py1 - py0)))
            val = y_min + frac * (y_max - y_min)
            draw.line([(px0, yy), (px1, yy)], fill=grid, width=1)
            draw.text((x0 + 6, yy - 6), y_fmt.format(val), fill=text_sub)
        # X-axis labels
        for s_lbl in (1, max(1, n_s // 2), n_s):
            frac = (s_lbl - 1) / float(max(1, n_s - 1))
            xx = int(round(px0 + frac * (px1 - px0)))
            draw.text((xx - 10, py1 + 8), f"s{s_lbl}", fill=text_sub)

        if h_lines:
            for lbl, val, col in h_lines:
                if y_min <= val <= y_max:
                    yy = int(round(py1 - ((val - y_min) / max(1e-6, y_max - y_min)) * (py1 - py0)))
                    for xx in range(px0, px1, 10):
                        draw.line([(xx, yy), (min(px1, xx + 5), yy)], fill=col, width=1)
                    draw.text((px0 + 6, max(py0 + 2, yy - 14)), lbl, fill=col)

        for name, vals, col in series:
            if not vals:
                continue
            pts = []
            for idx, v in enumerate(vals):
                fx = idx / float(max(1, len(vals) - 1))
                fy = (max(y_min, min(y_max, float(v))) - y_min) / max(1e-6, y_max - y_min)
                pts.append((int(round(px0 + fx * (px1 - px0))), int(round(py1 - fy * (py1 - py0)))))
            if len(pts) >= 2:
                draw.line(pts, fill=col, width=2)
            for pt in pts:
                draw.ellipse([pt[0] - 2, pt[1] - 2, pt[0] + 2, pt[1] + 2], fill=col)

        # Legend
        lx = x0 + 14
        ly = y1 - 22
        for name, _, col in series:
            draw.rectangle([lx, ly + 2, lx + 12, ly + 10], fill=col)
            draw.text((lx + 16, ly), name, fill=text_sub)
            lx += 16 + len(name) * 7 + 14

    def _rolling_mean(vals: list[float], w: int = 8) -> list[float]:
        out = []
        for i in range(len(vals)):
            lo = max(0, i - w + 1)
            out.append(float(np.mean(vals[lo : i + 1])))
        return out

    # Panel 1: Mean & 8-prompt Rolling Average GRPO Reward
    mean_r = [r["mean_reward"] for r in log_rows]
    roll_r = _rolling_mean(mean_r, 8)
    max_r = [r["max_reward"] for r in log_rows]
    base_r = float(bt.get("mean_train_reward", 0.5))
    y_hi_r = max(1.05, max(max_r or [1.0]) + 0.08)
    _draw_line_chart(
        panels[0],
        "1. GRPO Verifiable Physics Reward (Training)",
        [("Step Mean", (62, 118, 158) if False else (75, 130, 170), mean_r) if False else ("8-Step Avg", roll_r, cyan), ("Step Max", max_r, green)],
        y_min=0.0,
        y_max=y_hi_r,
        h_lines=[(f"Step 0 Base ({base_r:.2f})", base_r, amber)],
        y_fmt="{:.2f}",
    )

    # Panel 2: Worst-Joint p98 Jerk (m/s^3) - 8-prompt rolling mean vs 180 hard gate
    jerks = [r["mean_p98_jerk_mps3"] for r in log_rows]
    roll_j = _rolling_mean(jerks, 8)
    base_j = float(bt.get("mean_p98_jerk_mps3", 450.0))
    y_hi_j = max(800.0, max(roll_j + [base_j]) * 1.15)
    _draw_line_chart(
        panels[1],
        "2. Mean p98 Jerk (m/s^3) - Lower Is Smoother",
        [("8-Step Avg Jerk", roll_j, coral)],
        y_min=0.0,
        y_max=y_hi_j,
        h_lines=[
            ("Hard Gate <= 180 m/s^3", 180.0, green),
            (f"Step 0 Base ({base_j:.0f})", base_j, amber),
        ],
        y_fmt="{:.0f}",
    )

    # Panel 3: Foot Skating v_slip (m/s) - 8-prompt rolling mean vs 0.35 hard gate
    slips = [r["mean_v_slip_mps"] for r in log_rows]
    roll_s = _rolling_mean(slips, 8)
    base_s = float(bt.get("mean_v_slip_mps", 0.40))
    y_hi_s = max(0.50, max(roll_s + [base_s, 0.42]) * 1.18)
    _draw_line_chart(
        panels[2],
        "3. Foot Skating v_slip (m/s) - Lower Is Better",
        [("8-Step Avg Slip", roll_s, violet)],
        y_min=0.0,
        y_max=y_hi_s,
        h_lines=[
            ("Hard Gate <= 0.35 m/s", 0.35, green),
            (f"Step 0 Base ({base_s:.2f})", base_s, amber),
        ],
        y_fmt="{:.2f}",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    print(f"pass: wrote training curves -> {out_path}")


def _stack_before_after(before_img: Path, after_img: Path, out_path: Path) -> None:
    im_b = Image.open(before_img).convert("RGB")
    im_a = Image.open(after_img).convert("RGB")
    w = max(im_b.width, im_a.width)
    if im_b.width != w:
        im_b = im_b.resize((w, int(round(im_b.height * w / im_b.width))), Image.Resampling.LANCZOS)
    if im_a.width != w:
        im_a = im_a.resize((w, int(round(im_a.height * w / im_a.width))), Image.Resampling.LANCZOS)
    gap = 12
    canvas = Image.new("RGB", (w, im_b.height + gap + im_a.height), (14, 16, 22))
    canvas.paste(im_b, (0, 0))
    canvas.paste(im_a, (0, im_b.height + gap))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"pass: wrote stacked BEFORE/AFTER comparison -> {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot GRPO RLVR training curves and BEFORE/AFTER strips.")
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--eval-json", type=Path, required=True)
    parser.add_argument("--curves-out", type=Path, required=True)
    parser.add_argument("--before-sheet", type=Path, default=None)
    parser.add_argument("--after-sheet", type=Path, default=None)
    parser.add_argument("--compare-out", type=Path, default=None)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.log.read_text(encoding="utf-8").splitlines() if line.strip()]
    ev = json.loads(args.eval_json.read_text(encoding="utf-8"))
    _render_curves_pil(rows, ev, args.curves_out)

    if args.before_sheet and args.after_sheet and args.compare_out:
        _stack_before_after(args.before_sheet, args.after_sheet, args.compare_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
