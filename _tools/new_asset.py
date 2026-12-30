#!/usr/bin/env python3
"""Instantiate a new 3D or 2D asset record (and optional pack) from _templates/.

Usage:
    python3 -I _tools/new_asset.py <id> --kind {3d,2d} --category <cat>
        [--profile default-lowpoly] [--pack <pack-id>] [--target-game <name>]
        [--rig none] [--rest-pose a_pose] [--chains <c1,c2>] [--sockets <s1,s2>] [--force]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
SNAKE_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")
VALID_CATEGORIES = {
    "3d": ("prop", "object", "character", "environment"),
    "2d": ("sprite", "tile", "ui"),
}


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def validate_id(value: str, label: str) -> None:
    if not ID_RE.match(value):
        raise ValueError(f"Invalid {label} '{value}': must match {ID_RE.pattern}")


def validate_snake_id(value: str, label: str) -> str:
    cleaned = value.strip()
    if not SNAKE_RE.match(cleaned):
        raise ValueError(f"Invalid {label} '{value}': must be snake_case matching {SNAKE_RE.pattern}")
    return cleaned


def parse_csv_identifiers(raw: str, label: str) -> list[str]:
    if not raw or not raw.strip():
        return []
    items: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        cleaned = part.strip()
        if not cleaned:
            continue
        validate_snake_id(cleaned, label)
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


def ensure_pack(root: Path, pack_id: str, profile: str, asset_id: str) -> None:
    validate_id(pack_id, "pack id")
    pack_dir = root / "packs" / pack_id
    pack_ctx = pack_dir / "CONTEXT.md"
    if not pack_ctx.is_file():
        tmpl_pack = root / "_templates" / "pack"
        if not tmpl_pack.is_dir():
            raise FileNotFoundError(f"Missing template folder: {tmpl_pack}")
        pack_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(tmpl_pack, pack_dir, dirs_exist_ok=True)
        text = pack_ctx.read_text(encoding="utf-8")
        text = text.replace("{pack-id}", pack_id)
        text = replace_frontmatter_field(text, "id", pack_id)
        text = replace_frontmatter_field(text, "profile", profile)
        text = replace_frontmatter_field(text, "status", "active")
        text = replace_frontmatter_field(text, "assets", json.dumps([asset_id]))
        pack_ctx.write_text(text, encoding="utf-8", newline="\n")
        return

    text = pack_ctx.read_text(encoding="utf-8")
    if not text.startswith("---"):
        return
    end = text.find("\n---", 3)
    if end == -1:
        return
    front = text[3:end]
    rest = text[end:]

    m_inline = re.search(r"^assets:\s*\[(.*?)\]\s*$", front, re.M)
    if m_inline:
        raw_items = [s.strip().strip("\"'") for s in m_inline.group(1).split(",") if s.strip()]
        if asset_id not in raw_items:
            raw_items.append(asset_id)
        new_front = re.sub(
            r"^assets:\s*\[.*?\]\s*$",
            f"assets: {json.dumps(raw_items)}",
            front,
            count=1,
            flags=re.M,
        )
        pack_ctx.write_text("---" + new_front + rest, encoding="utf-8", newline="\n")
        return

    m_block = re.search(r"^assets:\s*\n((?:\s*-\s+.*\n?)*)", front, re.M)
    if m_block:
        items = re.findall(r"^\s*-\s+([^\s#]+)", m_block.group(1), re.M)
        items = [i.strip("\"'") for i in items]
        if asset_id not in items:
            items.append(asset_id)
        block_lines = "assets:\n" + "".join(f"  - {i}\n" for i in items)
        new_front = front[: m_block.start()] + block_lines + front[m_block.end() :]
        pack_ctx.write_text("---" + new_front + rest, encoding="utf-8", newline="\n")


def run_index(root: Path, *folders: str) -> None:
    index_script = root / "_tools" / "index.py"
    if not index_script.is_file():
        return
    subprocess.run(
        [sys.executable, "-I", str(index_script), *folders],
        cwd=str(root),
        check=True,
        stdout=subprocess.DEVNULL,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Instantiate a new 3D or 2D asset from _templates/."
    )
    parser.add_argument("id", help="Asset ID in kebab-case (^[a-z0-9][a-z0-9-]*$)")
    parser.add_argument("--kind", required=True, choices=["3d", "2d"], help="Asset kind")
    parser.add_argument("--category", required=True, help="Asset category")
    parser.add_argument(
        "--profile", default="default-lowpoly", help="Profile name (default: default-lowpoly)"
    )
    parser.add_argument("--pack", default="", help="Optional pack ID")
    parser.add_argument("--target-game", default="", help="Optional target game name")
    parser.add_argument(
        "--rig", default="none", help="3D rig archetype (default: none)"
    )
    parser.add_argument(
        "--rest-pose", default="a_pose", help="3D rig rest pose (default: a_pose)"
    )
    parser.add_argument(
        "--chains", default="", help="Comma-separated secondary chain names (3D)"
    )
    parser.add_argument(
        "--sockets", default="", help="Comma-separated attachment socket names (3D)"
    )
    parser.add_argument(
        "--force", action="store_true", help="Overwrite existing assets/<id>/ directory"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    root = repo_root()
    try:
        validate_id(args.id, "asset id")
        valid_cats = VALID_CATEGORIES[args.kind]
        if args.category not in valid_cats:
            raise ValueError(
                f"Invalid category '{args.category}' for kind '{args.kind}'; "
                f"expected one of: {', '.join(valid_cats)}"
            )
        profile_data = load_profile(root, args.profile)
        if args.pack:
            validate_id(args.pack, "pack id")
        rig_archetype = validate_snake_id(args.rig, "rig archetype")
        rest_pose = validate_snake_id(args.rest_pose, "rest pose")
        chains = parse_csv_identifiers(args.chains, "secondary chain")
        sockets = parse_csv_identifiers(args.sockets, "socket name")
        if args.kind != "3d" and (rig_archetype != "none" or chains or sockets):
            raise ValueError("--rig, --chains, and --sockets are only valid for --kind 3d")
        if args.kind == "3d":
            rigging_3d = profile_data.get("rigging_3d", {})
            default_foliage_mode = str(
                rigging_3d.get("default_foliage_mode", "foliage_vertex_wind")
            )
            allowed_foliage_modes = [
                str(m)
                for m in rigging_3d.get(
                    "allowed_foliage_modes", ["foliage_vertex_wind", "foliage_bones"]
                )
            ]
            if rig_archetype in ("foliage", "foliage_default"):
                rig_archetype = validate_snake_id(
                    default_foliage_mode, "default_foliage_mode"
                )
            if rig_archetype.startswith("foliage_") and rig_archetype not in allowed_foliage_modes:
                raise ValueError(
                    f"Foliage rig mode '{rig_archetype}' is not allowed by profile "
                    f"'{args.profile}' (allowed: {', '.join(allowed_foliage_modes)})"
                )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    tmpl_dir = root / "_templates" / f"asset-{args.kind}"
    if not tmpl_dir.is_dir():
        print(f"error: missing template directory {tmpl_dir}", file=sys.stderr)
        return 1

    dest_dir = root / "assets" / args.id
    if dest_dir.exists():
        if not args.force:
            print(
                f"error: asset directory already exists: {dest_dir} (use --force to overwrite)",
                file=sys.stderr,
            )
            return 1
        shutil.rmtree(dest_dir)

    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(tmpl_dir, dest_dir)

    ctx_path = dest_dir / "CONTEXT.md"
    ctx_text = ctx_path.read_text(encoding="utf-8")
    ctx_text = ctx_text.replace("{id}", args.id)
    ctx_text = replace_frontmatter_field(ctx_text, "id", args.id)
    ctx_text = replace_frontmatter_field(ctx_text, "kind", args.kind)
    ctx_text = replace_frontmatter_field(ctx_text, "category", args.category)
    ctx_text = replace_frontmatter_field(ctx_text, "profile", args.profile)
    ctx_text = replace_frontmatter_field(ctx_text, "target_game", json.dumps(args.target_game))
    ctx_text = replace_frontmatter_field(ctx_text, "pack", json.dumps(args.pack))
    ctx_text = replace_frontmatter_field(ctx_text, "status", "briefed")
    if args.kind == "3d":
        default_pivot = profile_data.get("coordinate_system", {}).get(
            "default_pivot", "bottom-center"
        )
        ctx_text = replace_frontmatter_field(ctx_text, "pivot", default_pivot)
        ctx_text = replace_frontmatter_field(ctx_text, "rig_archetype", rig_archetype)
        ctx_text = replace_frontmatter_field(ctx_text, "rest_pose", rest_pose)
        ctx_text = replace_frontmatter_field(ctx_text, "secondary_chains", json.dumps(chains))
        ctx_text = replace_frontmatter_field(ctx_text, "sockets", json.dumps(sockets))
    ctx_path.write_text(ctx_text, encoding="utf-8", newline="\n")

    prompt_path = dest_dir / "01_brief" / "prompt.md"
    if prompt_path.is_file():
        prompt_text = prompt_path.read_text(encoding="utf-8").replace("{id}", args.id)
        prompt_path.write_text(prompt_text, encoding="utf-8", newline="\n")

    index_targets = ["assets"]
    if args.pack:
        ensure_pack(root, args.pack, args.profile, args.id)
        index_targets.append("packs")

    run_index(root, *index_targets)
    print(f"created {dest_dir.relative_to(root).as_posix()} ({args.kind}/{args.category}, profile={args.profile})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
