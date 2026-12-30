#!/usr/bin/env python3
"""Standalone 2D asset processing tool for agentic-asset-pipeline.

Performs optional transparent border trimming, padding, aspect-preserving
resizing within target bounds, and optional power-of-two canvas padding.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image


VALID_INPUT_MODES = {"RGB", "RGBA", "L", "LA", "P", "PA", "1"}


def _next_pot(value: int) -> int:
    if value <= 1:
        return 1
    return 1 << (value - 1).bit_length()


def _prev_pot(value: int) -> int:
    if value <= 1:
        return 1
    return 1 << (value.bit_length() - 1)


def _write_check(out_check: Path | None, passed: bool, message: str) -> None:
    if out_check is None:
        return
    out_check.parent.mkdir(parents=True, exist_ok=True)
    line = "pass\n" if passed else f"fail: {message}\n"
    out_check.write_text(line, encoding="utf-8")


def _normalize_image_mode(img: Image.Image) -> tuple[Image.Image, bool]:
    """Normalize image mode while preserving opaque RGB/L vs alpha RGBA."""
    if img.mode in ("RGBA", "LA", "PA") or (
        img.mode == "P" and "transparency" in img.info
    ):
        return img.convert("RGBA"), True
    if img.mode in ("RGB", "L"):
        return img.copy(), False
    return img.convert("RGB"), False


def _trim_transparent(img: Image.Image, has_alpha: bool) -> Image.Image:
    if not has_alpha:
        return img
    arr = np.asarray(img)
    alpha = arr[:, :, 3]
    ys, xs = np.nonzero(alpha > 0)
    if ys.size == 0:
        return img
    xmin = int(xs.min())
    ymin = int(ys.min())
    xmax = int(xs.max())
    ymax = int(ys.max())
    return img.crop((xmin, ymin, xmax + 1, ymax + 1))


def _pad_color_for(img: Image.Image, has_alpha: bool):
    if has_alpha:
        return (0, 0, 0, 0)
    if img.mode == "L":
        return int(img.getpixel((0, 0)))
    rgb_pixel = img.getpixel((0, 0))
    if isinstance(rgb_pixel, tuple):
        return rgb_pixel[:3]
    return (0, 0, 0)


def _add_padding(img: Image.Image, pad: int, has_alpha: bool) -> Image.Image:
    if pad <= 0:
        return img
    bg = _pad_color_for(img, has_alpha)
    canvas = Image.new(img.mode, (img.width + 2 * pad, img.height + 2 * pad), bg)
    canvas.paste(img, (pad, pad))
    return canvas


def _pad_to_pot(img: Image.Image, has_alpha: bool) -> Image.Image:
    pot_w = _next_pot(img.width)
    pot_h = _next_pot(img.height)
    if pot_w == img.width and pot_h == img.height:
        return img
    bg = _pad_color_for(img, has_alpha)
    canvas = Image.new(img.mode, (pot_w, pot_h), bg)
    offset_x = (pot_w - img.width) // 2
    offset_y = (pot_h - img.height) // 2
    canvas.paste(img, (offset_x, offset_y))
    return canvas


def process_image(
    input_path: Path,
    output_path: Path,
    *,
    max_width: int = 512,
    max_height: int = 512,
    pot: bool = False,
    trim: bool = False,
    pad: int = 2,
    pixel_art: bool = False,
) -> tuple[int, int, str]:
    if max_width < 1 or max_height < 1:
        raise ValueError(
            f"max-width ({max_width}) and max-height ({max_height}) must be >= 1"
        )
    if pad < 0:
        raise ValueError(f"pad ({pad}) must be >= 0")

    target_max_w = _prev_pot(max_width) if pot else max_width
    target_max_h = _prev_pot(max_height) if pot else max_height

    avail_w = target_max_w - 2 * pad
    avail_h = target_max_h - 2 * pad
    if avail_w < 1 or avail_h < 1:
        raise ValueError(
            f"pad ({pad}) leaves no room inside target bounds "
            f"({target_max_w}x{target_max_h})"
        )

    if not input_path.is_file():
        raise FileNotFoundError(f"input file does not exist: {input_path}")

    with Image.open(input_path) as raw:
        raw.load()
        img, has_alpha = _normalize_image_mode(raw)

    if trim:
        img = _trim_transparent(img, has_alpha)

    if img.width > avail_w or img.height > avail_h:
        scale = min(avail_w / img.width, avail_h / img.height)
        new_w = min(avail_w, max(1, round(img.width * scale)))
        new_h = min(avail_h, max(1, round(img.height * scale)))
        resampling = (
            Image.Resampling.NEAREST if pixel_art else Image.Resampling.LANCZOS
        )
        img = img.resize((new_w, new_h), resample=resampling)

    if pad > 0:
        img = _add_padding(img, pad, has_alpha)

    if pot:
        img = _pad_to_pot(img, has_alpha)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG")
    return img.width, img.height, img.mode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Process a raw 2D image into a Raylib-ready PNG."
    )
    parser.add_argument("--input", required=True, type=Path, help="Raw input PNG path")
    parser.add_argument(
        "--output", required=True, type=Path, help="Processed output PNG path"
    )
    parser.add_argument(
        "--max-width", type=int, default=512, help="Maximum width (default: 512)"
    )
    parser.add_argument(
        "--max-height", type=int, default=512, help="Maximum height (default: 512)"
    )
    parser.add_argument(
        "--pot",
        action="store_true",
        help="Center-pad canvas to next power-of-two dimensions",
    )
    parser.add_argument(
        "--trim",
        action="store_true",
        help="Trim transparent borders before padding/resizing",
    )
    parser.add_argument(
        "--pad",
        type=int,
        default=2,
        help="Transparent/border padding pixels on each side (default: 2)",
    )
    parser.add_argument(
        "--pixel-art",
        action="store_true",
        help="Use nearest-neighbor resampling instead of Lanczos",
    )
    parser.add_argument(
        "--out-check",
        type=Path,
        default=None,
        help="Optional stage check output path (e.g. 03_process/check.md)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        width, height, mode = process_image(
            args.input,
            args.output,
            max_width=args.max_width,
            max_height=args.max_height,
            pot=args.pot,
            trim=args.trim,
            pad=args.pad,
            pixel_art=args.pixel_art,
        )
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        _write_check(args.out_check, False, msg)
        print(f"process_2d failed: {msg}", file=sys.stderr)
        return 1

    _write_check(args.out_check, True, f"ok {width}x{height} {mode}")
    print(f"Processed {args.input} -> {args.output} ({width}x{height} {mode})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
