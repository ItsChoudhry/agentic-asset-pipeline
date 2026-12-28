#!/usr/bin/env python3
"""Instantiate a new multi-asset choreographed scene from _templates/scene/.

Usage:
    python3 -I _tools/new_scene.py <scene-id> [--profile default-lowpoly]
        [--assets a,b,c] [--duration 5.0] [--fps 30] [--loop] [--force]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tomllib
from pathlib import Path

SCENE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def validate_kebab_id(value: str, label: str) -> str:
    cleaned = value.strip()
    if not SCENE_ID_RE.match(cleaned):
        raise ValueError(f"Invalid {label} '{value}': must match {SCENE_ID_RE.pattern}")
    return cleaned


def parse_csv_assets(raw: str) -> list[str]:
    if not raw or not raw.strip():
        return []
    items: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        cleaned = part.strip()
        if not cleaned:
            continue
        validate_kebab_id(cleaned, "asset id")
        if cleaned not in seen:
            seen.add(cleaned)
            items.append(cleaned)
    return items


def load_profile(root: Path, profile: str) -> dict:
    profile_path = root / "_shared" / "profiles" / f"{profile}.toml"
    if not profile_path.is_file():
        available = sorted(p.stem for p in (root / "_shared" / "profiles").glob("*.toml"))
        raise ValueError(
            f"Unknown profile '{profile}' (expected {profile_path}); available: {', '.join(available)}"
        )
    with profile_path.open("rb") as fh:
        return tomllib.load(fh)


def replace_frontmatter_field(text: str, key: str, value_str: str) -> str:
    pattern = re.compile(rf"^({re.escape(key)}:\s*).*$", re.M)
    if pattern.search(text):
        return pattern.sub(rf"\g<1>{value_str}", text, count=1)
    return text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Instantiate a new multi-asset choreographed scene from _templates/scene/."
    )
    parser.add_argument("scene_id", help="Scene ID in kebab-case (^[a-z0-9][a-z0-9-]*$)")
    parser.add_argument(
        "--profile", default="default-lowpoly", help="Profile name (default: default-lowpoly)"
    )
    parser.add_argument(
        "--assets", default="", help="Comma-separated cast asset IDs (e.g. a,b,c)"
    )
    parser.add_argument(
        "--duration", type=float, default=5.0, help="Scene duration in seconds (default: 5.0)"
    )
    parser.add_argument("--fps", type=int, default=30, help="Scene FPS (default: 30)")
    parser.add_argument("--loop", action="store_true", help="Mark scene timeline as looping")
    parser.add_argument(
        "--force", action="store_true", help="Overwrite existing scenes/<scene-id>/ directory"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = repo_root()

    try:
        scene_id = validate_kebab_id(args.scene_id, "scene id")
        load_profile(root, args.profile)
        assets = parse_csv_assets(args.assets)
        if args.duration <= 0:
            raise ValueError(f"--duration must be > 0 (got {args.duration})")
        if args.fps <= 0:
            raise ValueError(f"--fps must be > 0 (got {args.fps})")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    tmpl_dir = root / "_templates" / "scene"
    if not tmpl_dir.is_dir():
        print(f"error: missing template directory {tmpl_dir}", file=sys.stderr)
        return 1

    dest_dir = root / "scenes" / scene_id
    if dest_dir.exists():
        if not args.force:
            print(
                f"error: scene directory already exists: {dest_dir} (use --force to overwrite)",
                file=sys.stderr,
            )
            return 1
        shutil.rmtree(dest_dir)

    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(tmpl_dir, dest_dir)

    ctx_path = dest_dir / "CONTEXT.md"
    ctx_text = ctx_path.read_text(encoding="utf-8")
    ctx_text = ctx_text.replace("{scene-id}", scene_id)
    ctx_text = replace_frontmatter_field(ctx_text, "scene_id", scene_id)
    ctx_text = replace_frontmatter_field(ctx_text, "profile", args.profile)
    ctx_text = replace_frontmatter_field(ctx_text, "duration_sec", str(float(args.duration)))
    ctx_text = replace_frontmatter_field(ctx_text, "fps", str(int(args.fps)))
    ctx_text = replace_frontmatter_field(ctx_text, "loop", "true" if args.loop else "false")
    ctx_text = replace_frontmatter_field(ctx_text, "assets", json.dumps(assets))
    ctx_text = replace_frontmatter_field(ctx_text, "status", "briefed")
    ctx_path.write_text(ctx_text, encoding="utf-8", newline="\n")

    prompt_path = dest_dir / "01_brief" / "prompt.md"
    if prompt_path.is_file():
        prompt_text = prompt_path.read_text(encoding="utf-8").replace("{scene-id}", scene_id)
        if assets:
            prompt_text = prompt_text.rstrip() + "\n\n## Initial Cast\n\n" + "".join(
                f"- `{a}`\n" for a in assets
            )
        prompt_path.write_text(prompt_text, encoding="utf-8", newline="\n")

    print(
        f"created {dest_dir.relative_to(root).as_posix()} "
        f"(profile={args.profile}, duration={args.duration}s, fps={args.fps}, assets={len(assets)})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
