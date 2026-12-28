#!/usr/bin/env python3
"""Scan disk state across assets/*/CONTEXT.md, optional 06_animate/, and scenes/*/CONTEXT.md.

Usage:
    python3 -I _tools/status.py [--asset <id>] [--scenes] [--json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def split_frontmatter(text: str) -> tuple[str, str]:
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            return text[3:end], text[end + 4 :]
    return "", text


def fm_field(front: str, name: str) -> str:
    m = re.search(rf"^{re.escape(name)}:\s*(.+)$", front, re.M)
    if not m:
        return ""
    v = m.group(1).strip()
    if v[:1] not in "\"'":
        v = re.split(r"\s+#", v, maxsplit=1)[0].strip()
    if len(v) >= 2 and v[0] == v[-1] == '"':
        try:
            return str(json.loads(v))
        except ValueError:
            return v[1:-1]
    if len(v) >= 2 and v[0] == v[-1] == "'":
        return v[1:-1]
    return v


def read_check_line(check_file: Path) -> str | None:
    if not check_file.is_file():
        return None
    for line in check_file.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        if stripped:
            return stripped
    return None


def count_jsonl_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    return sum(
        1
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip()
    )


def scan_anim_status(asset_dir: Path) -> str:
    anim_dir = asset_dir / "06_animate"
    if not anim_dir.is_dir():
        return "-"
    clips_dir = anim_dir / "clips"
    clip_dirs = (
        sorted((d for d in clips_dir.iterdir() if d.is_dir()), key=lambda p: p.name)
        if clips_dir.is_dir()
        else []
    )
    merged_check = read_check_line(anim_dir / "check.md")
    if not clip_dirs and merged_check is None:
        return "-"

    passed_clips = 0
    any_fail = False
    for cd in clip_dirs:
        chk = read_check_line(cd / "check.md")
        if chk is None:
            continue
        low = chk.lower()
        if low.startswith("fail"):
            any_fail = True
        elif low.startswith("pass"):
            passed_clips += 1

    if merged_check is not None and merged_check.lower().startswith("fail"):
        any_fail = True
    if any_fail:
        return "fail"

    total = len(clip_dirs)
    if merged_check is not None and merged_check.lower().startswith("pass") and passed_clips == total:
        return f"pass({total})"
    return f"wip({passed_clips}/{total})"


def scan_asset(root: Path, asset_dir: Path) -> dict:
    ctx_file = asset_dir / "CONTEXT.md"
    front, _ = split_frontmatter(ctx_file.read_text(encoding="utf-8-sig", errors="replace"))
    asset_id = fm_field(front, "id") or asset_dir.name
    kind = fm_field(front, "kind") or ("3d" if (asset_dir / "03_normalize").is_dir() else "2d")
    category = fm_field(front, "category") or "-"
    profile = fm_field(front, "profile") or "default-lowpoly"
    pack = fm_field(front, "pack")
    declared_status = fm_field(front, "status") or "briefed"

    if kind == "3d":
        stage_names = ["01_brief", "02_generate", "03_normalize", "04_eval", "05_export"]
    else:
        stage_names = ["01_brief", "02_generate", "03_process", "04_eval", "05_export"]

    stages = {name: read_check_line(asset_dir / name / "check.md") for name in stage_names}
    attempts = count_jsonl_lines(asset_dir / "04_eval" / "history.jsonl")
    manifest_path = root / "exports" / profile / asset_id / "manifest.json"
    exported = manifest_path.is_file()
    anim_status = scan_anim_status(asset_dir) if kind == "3d" else "-"

    return {
        "id": asset_id,
        "kind": kind,
        "category": category,
        "profile": profile,
        "pack": pack,
        "status": declared_status,
        "attempts": attempts,
        "exported": exported,
        "anim_status": anim_status,
        "stages": stages,
    }


def scan_scene(root: Path, scene_dir: Path) -> dict:
    ctx_file = scene_dir / "CONTEXT.md"
    front, _ = split_frontmatter(ctx_file.read_text(encoding="utf-8-sig", errors="replace"))
    scene_id = fm_field(front, "scene_id") or fm_field(front, "id") or scene_dir.name
    profile = fm_field(front, "profile") or "default-lowpoly"
    status = fm_field(front, "status") or "briefed"
    duration_raw = fm_field(front, "duration_sec")
    fps_raw = fm_field(front, "fps")
    loop_raw = fm_field(front, "loop").lower()
    assets_raw = fm_field(front, "assets")
    assets: list[str] = []
    if assets_raw:
        try:
            parsed = json.loads(assets_raw)
            if isinstance(parsed, list):
                assets = [str(x) for x in parsed]
        except ValueError:
            pass

    choreo_check = read_check_line(scene_dir / "02_choreo" / "check.md")
    if choreo_check is None and (
        (scene_dir / "02_choreo" / "scene_manifest.json").is_file()
        or (scene_dir / "02_choreo" / "scene.blend").is_file()
    ):
        choreo_check = "ready"

    stages = {
        "01_brief": read_check_line(scene_dir / "01_brief" / "check.md"),
        "02_choreo": choreo_check,
        "03_eval": read_check_line(scene_dir / "03_eval" / "check.md"),
        "04_export": read_check_line(scene_dir / "04_export" / "check.md"),
    }
    attempts = count_jsonl_lines(scene_dir / "03_eval" / "history.jsonl")
    exported = (root / "exports" / profile / "scenes" / scene_id / "scene_manifest.json").is_file()

    return {
        "scene_id": scene_id,
        "profile": profile,
        "status": status,
        "assets": assets,
        "duration_sec": float(duration_raw) if duration_raw else None,
        "fps": int(float(fps_raw)) if fps_raw else None,
        "loop": loop_raw == "true",
        "attempts": attempts,
        "exported": exported,
        "stages": stages,
    }


def short_check(val: str | None) -> str:
    if val is None:
        return "-"
    if val == "pass":
        return "pass"
    if val.startswith("fail"):
        return "fail"
    return val[:12]


def print_table(records: list[dict]) -> None:
    if not records:
        print("No assets found in assets/.")
        return
    headers = ["ID", "Kind", "Category", "Profile", "Status", "Att", "01", "02", "03", "04", "05", "Anim", "Exported"]
    rows: list[list[str]] = []
    for r in records:
        s3 = "03_normalize" if r["kind"] == "3d" else "03_process"
        rows.append(
            [
                r["id"],
                r["kind"],
                r["category"],
                r["profile"],
                r["status"],
                str(r["attempts"]),
                short_check(r["stages"].get("01_brief")),
                short_check(r["stages"].get("02_generate")),
                short_check(r["stages"].get(s3)),
                short_check(r["stages"].get("04_eval")),
                short_check(r["stages"].get("05_export")),
                r.get("anim_status", "-"),
                "yes" if r["exported"] else "no",
            ]
        )
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print(fmt.format(*("-" * w for w in widths)))
    for row in rows:
        print(fmt.format(*row))


def print_scenes_table(records: list[dict]) -> None:
    if not records:
        print("No scenes found in scenes/.")
        return
    headers = ["Scene ID", "Profile", "Status", "Assets", "Att", "01", "02", "03", "04", "Exported"]
    rows: list[list[str]] = []
    for r in records:
        rows.append(
            [
                r["scene_id"],
                r["profile"],
                r["status"],
                str(len(r["assets"])),
                str(r["attempts"]),
                short_check(r["stages"].get("01_brief")),
                short_check(r["stages"].get("02_choreo")),
                short_check(r["stages"].get("03_eval")),
                short_check(r["stages"].get("04_export")),
                "yes" if r["exported"] else "no",
            ]
        )
    widths = [max(len(h), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print(fmt.format(*("-" * w for w in widths)))
    for row in rows:
        print(fmt.format(*row))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report disk status of assets/ or scenes/.")
    parser.add_argument("--asset", help="Inspect a single asset ID")
    parser.add_argument("--scenes", action="store_true", help="Inspect scenes/*/CONTEXT.md")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of table")
    args = parser.parse_args(argv)

    root = repo_root()
    if args.scenes:
        if args.asset:
            print("error: --asset and --scenes cannot be combined", file=sys.stderr)
            return 1
        scenes_dir = root / "scenes"
        scene_records: list[dict] = []
        if scenes_dir.is_dir():
            for d in sorted(scenes_dir.iterdir(), key=lambda p: p.name):
                if d.is_dir() and (d / "CONTEXT.md").is_file():
                    scene_records.append(scan_scene(root, d))
        if args.json:
            print(json.dumps(scene_records, indent=2))
        else:
            print_scenes_table(scene_records)
        return 0

    assets_dir = root / "assets"

    if args.asset:
        target = assets_dir / args.asset
        if not (target / "CONTEXT.md").is_file():
            print(f"error: asset '{args.asset}' not found under {assets_dir}", file=sys.stderr)
            return 1
        records = [scan_asset(root, target)]
    else:
        records = []
        if assets_dir.is_dir():
            for d in sorted(assets_dir.iterdir(), key=lambda p: p.name):
                if d.is_dir() and (d / "CONTEXT.md").is_file():
                    records.append(scan_asset(root, d))

    if args.json:
        print(json.dumps(records, indent=2))
    else:
        print_table(records)
    return 0


if __name__ == "__main__":
    sys.exit(main())
