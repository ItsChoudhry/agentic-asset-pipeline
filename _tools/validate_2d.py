#!/usr/bin/env python3
"""Standalone 2D asset validation and contact sheet generator for agentic-asset-pipeline.

Validates PNG assets against _shared/profiles/<profile>.toml (budgets_2d.<category>),
emits eval-metrics.schema.json-compliant metrics.json, and renders a labeled
multi-background contact_sheet.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tomllib
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


REPO_ROOT = Path(__file__).resolve().parent.parent
PROFILES_DIR = REPO_ROOT / "_shared" / "profiles"
VALID_PNG_MODES = {"RGB", "RGBA", "L", "LA", "P"}


def _is_pot(value: int) -> bool:
    return value >= 1 and (value & (value - 1)) == 0


def _load_profile_budget(profile: str, category: str) -> dict[str, Any]:
    profile_path = PROFILES_DIR / f"{profile}.toml"
    if not profile_path.is_file():
        raise FileNotFoundError(f"Profile not found: {profile_path}")
    with profile_path.open("rb") as f:
        data = tomllib.load(f)
    budgets = data.get("budgets_2d", {})
    if category not in budgets:
        raise KeyError(
            f"Category '{category}' not defined under [budgets_2d] in {profile_path}"
        )
    return dict(budgets[category])


def _resolve_target_file(input_path: Path, asset_dir: Path) -> str:
    try:
        rel = input_path.resolve().relative_to(asset_dir.resolve())
        return rel.as_posix()
    except ValueError:
        return input_path.as_posix()


def _make_check(
    rule_id: str,
    passed: bool,
    message: str,
    actual: Any,
    limit: Any,
) -> dict[str, Any]:
    return {
        "rule_id": rule_id,
        "passed": bool(passed),
        "message": message,
        "actual": actual,
        "limit": limit,
    }


def _build_metrics(
    *,
    asset_id: str,
    category: str,
    profile: str,
    target_file: str,
    checks: list[dict[str, Any]],
    stats: dict[str, Any],
) -> dict[str, Any]:
    passed = bool(checks) and all(c["passed"] for c in checks)
    return {
        "schema_version": "1.0.0",
        "asset_id": asset_id,
        "kind": "2d",
        "category": category,
        "profile": profile,
        "target_file": target_file,
        "passed": passed,
        "checks": checks,
        "stats": stats,
    }


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _make_checkerboard(width: int, height: int, cell: int = 16) -> Image.Image:
    ys = np.arange(height)[:, None] // cell
    xs = np.arange(width)[None, :] // cell
    even = ((xs + ys) % 2) == 0
    arr = np.empty((height, width, 3), dtype=np.uint8)
    arr[even] = (204, 204, 204)
    arr[~even] = (153, 153, 153)
    return Image.fromarray(arr, mode="RGB")


def _fit_for_tile(img: Image.Image, max_dim: int) -> Image.Image:
    w, h = img.size
    if w <= 0 or h <= 0:
        return img
    scale = min(max_dim / w, max_dim / h)
    # Upscale small sprites with nearest-neighbor so pixels stay sharp;
    # downscale oversized images with Lanczos so details remain clear.
    if scale >= 1.0:
        int_scale = max(1, int(scale))
        if int_scale > 1:
            return img.resize(
                (w * int_scale, h * int_scale), resample=Image.Resampling.NEAREST
            )
        return img
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return img.resize((new_w, new_h), resample=Image.Resampling.LANCZOS)


def render_contact_sheet(
    img: Image.Image,
    out_path: Path,
    *,
    asset_id: str,
    category: str,
    profile: str,
    mode: str,
    has_alpha: bool,
    coverage: float,
    fringe_ratio: float,
    passed: bool,
) -> None:
    tile_w = 260
    tile_h = 260
    label_h = 26
    pad = 12
    header_h = 54

    swatch_specs: list[tuple[str, tuple[int, int, int] | None, tuple[int, int, int]]] = [
        ("Checkerboard", None, (20, 20, 20)),
        ("Dark #1e1e1e", (30, 30, 30), (235, 235, 235)),
        ("Light #f5f5f5", (245, 245, 245), (30, 30, 30)),
        ("Mid-Gray #808080", (128, 128, 128), (245, 245, 245)),
    ]

    sheet_w = pad * 3 + tile_w * 2
    sheet_h = header_h + pad * 3 + (tile_h + label_h) * 2
    sheet = Image.new("RGB", (sheet_w, sheet_h), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)

    title_font = _load_font(15)
    meta_font = _load_font(12)

    status_text = "PASS" if passed else "FAIL"
    status_color = (90, 210, 120) if passed else (240, 95, 95)
    draw.text(
        (pad, 10),
        f"{asset_id}  [{category} | {profile}]",
        fill=(240, 240, 245),
        font=title_font,
    )
    draw.text(
        (sheet_w - pad - 48, 10),
        status_text,
        fill=status_color,
        font=title_font,
    )
    draw.text(
        (pad, 31),
        (
            f"{img.width}x{img.height} px | mode={mode} | alpha={has_alpha} "
            f"| cov={coverage:.1%} | fringe={fringe_ratio:.3f}"
        ),
        fill=(185, 190, 200),
        font=meta_font,
    )

    display_img = _fit_for_tile(img.convert("RGBA"), tile_w - 24)

    for idx, (label, bg_color, _label_fg) in enumerate(swatch_specs):
        col = idx % 2
        row = idx // 2
        x0 = pad + col * (tile_w + pad)
        y0 = header_h + pad + row * (tile_h + label_h + pad)

        if bg_color is None:
            swatch = _make_checkerboard(tile_w, tile_h)
        else:
            swatch = Image.new("RGB", (tile_w, tile_h), bg_color)

        ox = (tile_w - display_img.width) // 2
        oy = (tile_h - display_img.height) // 2
        swatch.paste(display_img, (ox, oy), display_img)

        sheet.paste(swatch, (x0, y0))
        draw.rectangle(
            [x0, y0 + tile_h, x0 + tile_w - 1, y0 + tile_h + label_h - 1],
            fill=(38, 38, 44),
        )
        draw.text(
            (x0 + 8, y0 + tile_h + 6),
            label,
            fill=(220, 224, 230),
            font=meta_font,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG")


def validate_2d(
    input_path: Path,
    asset_dir: Path,
    *,
    profile: str = "default-lowpoly",
    category: str = "sprite",
    contact_sheet_path: Path | None = None,
    preview_out_path: Path | None = None,
) -> dict[str, Any]:
    budget = _load_profile_budget(profile, category)
    asset_id = asset_dir.name or input_path.stem or "unknown"
    target_file = _resolve_target_file(input_path, asset_dir)
    file_bytes = input_path.stat().st_size if input_path.is_file() else 0

    # 1. IMG_VALID_PNG
    if not input_path.is_file():
        checks = [
            _make_check(
                "IMG_VALID_PNG",
                False,
                f"File does not exist: {input_path}",
                None,
                "valid PNG (RGB, RGBA, L, LA, P)",
            )
        ]
        return _build_metrics(
            asset_id=asset_id,
            category=category,
            profile=profile,
            target_file=target_file,
            checks=checks,
            stats={
                "width": 0,
                "height": 0,
                "channels": 0,
                "has_alpha": False,
                "file_bytes": 0,
            },
        )

    try:
        with Image.open(input_path) as probe:
            probe.verify()
        with Image.open(input_path) as loaded:
            fmt = loaded.format
            mode = loaded.mode
            info = dict(loaded.info)
            loaded.load()
            img = loaded.copy()
    except Exception as exc:
        checks = [
            _make_check(
                "IMG_VALID_PNG",
                False,
                f"Unreadable or corrupt PNG: {type(exc).__name__}: {exc}",
                None,
                "valid PNG (RGB, RGBA, L, LA, P)",
            )
        ]
        return _build_metrics(
            asset_id=asset_id,
            category=category,
            profile=profile,
            target_file=target_file,
            checks=checks,
            stats={
                "width": 0,
                "height": 0,
                "channels": 0,
                "has_alpha": False,
                "file_bytes": int(file_bytes),
            },
        )

    png_valid = fmt == "PNG" and mode in VALID_PNG_MODES
    if not png_valid:
        checks = [
            _make_check(
                "IMG_VALID_PNG",
                False,
                f"Invalid PNG format/mode: format={fmt}, mode={mode}",
                {"format": fmt, "mode": mode},
                {"format": "PNG", "modes": sorted(VALID_PNG_MODES)},
            )
        ]
        return _build_metrics(
            asset_id=asset_id,
            category=category,
            profile=profile,
            target_file=target_file,
            checks=checks,
            stats={
                "width": int(img.width),
                "height": int(img.height),
                "channels": len(img.getbands()),
                "has_alpha": mode in {"RGBA", "LA", "PA"}
                or (mode == "P" and "transparency" in info),
                "file_bytes": int(file_bytes),
            },
        )

    width, height = int(img.width), int(img.height)
    has_alpha = mode in {"RGBA", "LA"} or (mode == "P" and "transparency" in info)
    if mode == "P":
        channels = 4 if has_alpha else 3
    else:
        channels = len(img.getbands())

    checks: list[dict[str, Any]] = [
        _make_check(
            "IMG_VALID_PNG",
            True,
            f"Valid PNG ({width}x{height}, mode={mode})",
            {"format": fmt, "mode": mode},
            {"format": "PNG", "modes": sorted(VALID_PNG_MODES)},
        )
    ]

    # 2. IMG_DIMENSIONS
    max_width = int(budget["max_width"])
    max_height = int(budget["max_height"])
    require_pot = bool(budget["require_power_of_two"])

    within_bounds = (1 <= width <= max_width) and (1 <= height <= max_height)
    pot_ok = True if not require_pot else (_is_pot(width) and _is_pot(height))
    dim_passed = within_bounds and pot_ok
    dim_reasons: list[str] = []
    if not within_bounds:
        dim_reasons.append(f"{width}x{height} exceeds max {max_width}x{max_height}")
    if not pot_ok:
        dim_reasons.append(f"{width}x{height} is not power-of-two")
    dim_msg = (
        f"Dimensions {width}x{height} within {max_width}x{max_height}"
        + (" (POT)" if require_pot else "")
        if dim_passed
        else "; ".join(dim_reasons)
    )
    checks.append(
        _make_check(
            "IMG_DIMENSIONS",
            dim_passed,
            dim_msg,
            {"width": width, "height": height, "pot": _is_pot(width) and _is_pot(height)},
            {
                "max_width": max_width,
                "max_height": max_height,
                "require_power_of_two": require_pot,
            },
        )
    )

    # 3. IMG_ALPHA_CLEAN
    require_alpha = bool(budget["require_alpha_channel"])
    max_fringe = float(budget["max_alpha_fringe_ratio"])
    fringe_ratio = 0.0

    if require_alpha and not has_alpha:
        alpha_passed = False
        alpha_msg = f"Category '{category}' requires an alpha channel (got mode={mode})"
    elif has_alpha:
        rgba = np.asarray(img.convert("RGBA"))
        alpha = rgba[:, :, 3]
        non_zero_count = int(np.count_nonzero(alpha > 0))
        if non_zero_count == 0:
            fringe_ratio = 0.0
        else:
            semi = (alpha > 0) & (alpha < 255)
            zero = alpha == 0
            padded_zero = np.pad(zero, 1, mode="constant", constant_values=False)
            adj_zero = (
                padded_zero[:-2, 1:-1]
                | padded_zero[2:, 1:-1]
                | padded_zero[1:-1, :-2]
                | padded_zero[1:-1, 2:]
            )
            fringe_count = int(np.count_nonzero(semi & adj_zero))
            fringe_ratio = fringe_count / non_zero_count
        alpha_passed = fringe_ratio <= max_fringe
        alpha_msg = (
            f"Alpha clean (fringe_ratio={fringe_ratio:.4f} <= {max_fringe})"
            if alpha_passed
            else f"Alpha fringe ratio {fringe_ratio:.4f} exceeds {max_fringe}"
        )
    else:
        alpha_passed = True
        alpha_msg = f"Alpha not required for category '{category}' (mode={mode})"

    checks.append(
        _make_check(
            "IMG_ALPHA_CLEAN",
            alpha_passed,
            alpha_msg,
            {"has_alpha": has_alpha, "fringe_ratio": round(fringe_ratio, 6)},
            {
                "require_alpha_channel": require_alpha,
                "max_alpha_fringe_ratio": max_fringe,
            },
        )
    )

    # 4. IMG_CONTENT_COVERAGE
    min_coverage = float(budget["min_content_coverage"])
    if has_alpha:
        rgba = np.asarray(img.convert("RGBA"))
        subject_mask = rgba[:, :, 3] > 0
    else:
        rgb = np.asarray(img.convert("RGB"), dtype=np.int16)
        corners = np.array(
            [rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1]], dtype=np.int16
        )
        bg = np.median(corners, axis=0)
        subject_mask = np.any(np.abs(rgb - bg) > 8, axis=2)

    total_pixels = width * height
    subject_count = int(np.count_nonzero(subject_mask))
    coverage = (subject_count / total_pixels) if total_pixels > 0 else 0.0
    coverage_ok = coverage >= min_coverage

    if category == "tile" or subject_count == 0:
        margin_ok = True
    else:
        ys, xs = np.nonzero(subject_mask)
        min_x, max_x = int(xs.min()), int(xs.max())
        min_y, max_y = int(ys.min()), int(ys.max())
        margin_ok = (
            (min_x >= 1)
            and (min_y >= 1)
            and (max_x <= width - 2)
            and (max_y <= height - 2)
        )

    cov_passed = coverage_ok and margin_ok and (subject_count > 0)
    cov_reasons: list[str] = []
    if not coverage_ok:
        cov_reasons.append(f"coverage {coverage:.4f} < {min_coverage}")
    elif subject_count == 0:
        cov_reasons.append("empty image (0 subject pixels)")
    if not margin_ok and subject_count > 0:
        cov_reasons.append("subject touches canvas edge (requires >= 1px margin)")
    cov_msg = (
        f"Content coverage {coverage:.4f} >= {min_coverage}"
        + (" with >= 1px margin" if category != "tile" else "")
        if cov_passed
        else "; ".join(cov_reasons)
    )
    checks.append(
        _make_check(
            "IMG_CONTENT_COVERAGE",
            cov_passed,
            cov_msg,
            {"coverage": round(coverage, 6), "margin_ok": margin_ok},
            {
                "min_content_coverage": min_coverage,
                "require_1px_margin": category != "tile",
            },
        )
    )

    metrics = _build_metrics(
        asset_id=asset_id,
        category=category,
        profile=profile,
        target_file=target_file,
        checks=checks,
        stats={
            "width": width,
            "height": height,
            "channels": channels,
            "has_alpha": has_alpha,
            "file_bytes": int(file_bytes),
        },
    )

    if preview_out_path is not None:
        preview_out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(input_path, preview_out_path)

    if contact_sheet_path is not None:
        render_contact_sheet(
            img,
            contact_sheet_path,
            asset_id=asset_id,
            category=category,
            profile=profile,
            mode=mode,
            has_alpha=has_alpha,
            coverage=coverage,
            fringe_ratio=fringe_ratio,
            passed=metrics["passed"],
        )

    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate a 2D PNG asset and generate metrics + contact sheet."
    )
    parser.add_argument(
        "--input", required=True, type=Path, help="Input processed PNG path"
    )
    parser.add_argument(
        "--asset-dir",
        required=True,
        type=Path,
        help="Asset root directory (e.g. assets/<id>)",
    )
    parser.add_argument(
        "--profile",
        default="default-lowpoly",
        help="Profile name matching _shared/profiles/<profile>.toml",
    )
    parser.add_argument(
        "--category",
        default="sprite",
        choices=["sprite", "tile", "ui"],
        help="2D asset category (default: sprite)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output metrics JSON path (e.g. 04_eval/metrics.json)",
    )
    parser.add_argument(
        "--contact-sheet",
        type=Path,
        default=None,
        help="Optional output contact sheet PNG path",
    )
    parser.add_argument(
        "--preview-out",
        type=Path,
        default=None,
        help="Optional output preview PNG path",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        metrics = validate_2d(
            args.input,
            args.asset_dir,
            profile=args.profile,
            category=args.category,
            contact_sheet_path=args.contact_sheet,
            preview_out_path=args.preview_out,
        )
    except Exception as exc:
        print(f"validate_2d error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    payload = json.dumps(metrics, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    else:
        sys.stdout.write(payload)

    return 0 if metrics["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
