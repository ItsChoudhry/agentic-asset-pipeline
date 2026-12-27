#!/usr/bin/env python3
"""Export a validated 3D or 2D asset and generate its Raylib manifest.json."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any


def find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "_shared" / "schemas").is_dir():
            return parent
    return here.parent.parent


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if not val:
        return ""
    if (val.startswith('"') and val.endswith('"')) or (
        val.startswith("'") and val.endswith("'")
    ):
        return val[1:-1]
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("null", "none", "~"):
        return None
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item) for item in inner.split(",")]
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def parse_yaml_frontmatter(md_path: Path) -> dict[str, Any]:
    if not md_path.is_file():
        return {}
    lines = md_path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}

    result: dict[str, Any] = {}
    current_dict_key: str | None = None
    for raw_line in lines[1:end_idx]:
        line = raw_line
        in_quote = False
        quote_ch = ""
        for i, ch in enumerate(raw_line):
            if ch in ('"', "'"):
                if not in_quote:
                    in_quote = True
                    quote_ch = ch
                elif quote_ch == ch:
                    in_quote = False
            elif ch == "#" and not in_quote and (i == 0 or raw_line[i - 1].isspace()):
                line = raw_line[:i]
                break
        if not line.strip():
            continue
        if line.startswith((" ", "\t")) and current_dict_key is not None:
            stripped = line.strip()
            if stripped.startswith("- "):
                if not isinstance(result[current_dict_key], list):
                    result[current_dict_key] = []
                result[current_dict_key].append(_parse_scalar(stripped[2:]))
            elif ":" in stripped:
                k, v = stripped.split(":", 1)
                if not isinstance(result[current_dict_key], dict):
                    result[current_dict_key] = {}
                result[current_dict_key][k.strip()] = _parse_scalar(v)
            continue

        current_dict_key = None
        if ":" not in line:
            continue
        key, val_part = line.split(":", 1)
        key = key.strip()
        val_stripped = val_part.strip()
        if not val_stripped:
            result[key] = {}
            current_dict_key = key
        else:
            result[key] = _parse_scalar(val_stripped)
    return result


def _first_line(path: Path) -> str:
    if not path.is_file():
        return ""
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            return s
    return ""


def _resolve_asset_dir(arg: str, repo_root: Path) -> Path:
    p = Path(arg)
    if p.is_dir() and (p / "CONTEXT.md").is_file():
        return p.resolve()
    candidate = repo_root / "assets" / arg
    if candidate.is_dir():
        return candidate.resolve()
    return p.resolve()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_manifest_basic(manifest: dict[str, Any]) -> None:
    required = [
        "schema_version",
        "id",
        "kind",
        "category",
        "profile",
        "version",
        "file",
        "sha256",
        "preview",
        "coordinate_system",
        "bounds",
        "stats",
        "eval",
        "tags",
        "extensions",
    ]
    for k in required:
        if k not in manifest:
            raise ValueError(f"Manifest missing required key: {k}")
    if manifest["schema_version"] != "1.0.0":
        raise ValueError(f"Invalid schema_version: {manifest['schema_version']}")
    if not re.match(r"^[a-z0-9][a-z0-9-]*$", str(manifest["id"])):
        raise ValueError(f"Invalid asset id: {manifest['id']}")
    if not re.match(r"^[a-f0-9]{64}$", str(manifest["sha256"])):
        raise ValueError(f"Invalid sha256: {manifest['sha256']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export verified asset and generate manifest.json under exports/<profile>/<id>/."
    )
    parser.add_argument("asset", help="Asset directory path or asset ID under assets/")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow export without human 05_export/check.md or 04_eval/check.md pass",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=None,
        help="Output exports root directory (default: <repo_root>/exports)",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="Override manifest version string (default: CONTEXT.md version or 0.1.0)",
    )
    args = parser.parse_args(argv)

    repo_root = find_repo_root()
    asset_dir = _resolve_asset_dir(args.asset, repo_root)
    context_path = asset_dir / "CONTEXT.md"
    if not context_path.is_file():
        print(f"error: asset CONTEXT.md not found in {asset_dir}", file=sys.stderr)
        return 1

    fm = parse_yaml_frontmatter(context_path)
    asset_id = str(fm.get("id") or asset_dir.name)
    kind = str(fm.get("kind") or "")
    category = str(fm.get("category") or "")
    profile = str(fm.get("profile") or "default-lowpoly")
    pivot = str(fm.get("pivot") or "bottom-center")
    version = str(args.version or fm.get("version") or "0.1.0")
    pack = str(fm.get("pack") or "")

    if kind not in ("3d", "2d"):
        print(f"error: invalid asset kind '{kind}' in {context_path}", file=sys.stderr)
        return 1

    eval_dir = asset_dir / "04_eval"
    eval_check = _first_line(eval_dir / "check.md")
    export_check = _first_line(asset_dir / "05_export" / "check.md")
    human_approved = export_check.lower().startswith("pass")

    if not args.force:
        if not eval_check.lower().startswith("pass"):
            print(
                f"error: 04_eval/check.md is '{eval_check or 'missing'}' (expected 'pass')",
                file=sys.stderr,
            )
            return 1
        if not human_approved:
            print(
                f"error: 05_export/check.md is '{export_check or 'missing'}' "
                "(must start with 'pass' or pass --force)",
                file=sys.stderr,
            )
            return 1

    if kind == "3d":
        src_artifact = asset_dir / "03_normalize" / "normalized.glb"
        out_filename = f"{asset_id}.glb"
    else:
        src_artifact = asset_dir / "03_process" / "processed.png"
        out_filename = f"{asset_id}.png"

    if not src_artifact.is_file():
        print(f"error: source artifact not found: {src_artifact}", file=sys.stderr)
        return 1

    metrics_path = eval_dir / "metrics.json"
    if not metrics_path.is_file():
        print(f"error: metrics.json not found: {metrics_path}", file=sys.stderr)
        return 1
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    raw_stats = metrics.get("stats", {})

    preview_src = eval_dir / "preview.png"
    if not preview_src.is_file():
        preview_src = eval_dir / "contact_sheet.png"
    if not preview_src.is_file():
        print(
            f"error: neither preview.png nor contact_sheet.png found in {eval_dir}",
            file=sys.stderr,
        )
        return 1

    visual_fm = parse_yaml_frontmatter(eval_dir / "visual_eval.md")
    history_path = eval_dir / "history.jsonl"
    attempts = 0
    if history_path.is_file():
        attempts = sum(
            1 for ln in history_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        )
    if attempts == 0 and visual_fm:
        attempts = 1

    out_root = args.out_root if args.out_root is not None else (repo_root / "exports")
    if not out_root.is_absolute():
        out_root = (repo_root / out_root).resolve()
    export_dir = out_root / profile / asset_id
    export_dir.mkdir(parents=True, exist_ok=True)

    dst_artifact = export_dir / out_filename
    dst_preview = export_dir / "preview.png"
    shutil.copy2(src_artifact, dst_artifact)
    shutil.copy2(preview_src, dst_preview)

    sha256_hex = _sha256_file(dst_artifact)
    file_bytes = dst_artifact.stat().st_size

    if kind == "3d":
        coordinate_system: dict[str, Any] | None = {
            "up": "+Y",
            "forward": "+Z",
            "units": "meters",
            "pivot": pivot if pivot in ("bottom-center", "center", "custom") else "bottom-center",
        }
        bounds: dict[str, Any] | None = raw_stats.get(
            "bounds",
            {"min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0], "size": [0.0, 0.0, 0.0]},
        )
        stats: dict[str, Any] = {
            "triangles": int(raw_stats.get("triangles", 0)),
            "vertices": int(raw_stats.get("vertices", 0)),
            "meshes": int(raw_stats.get("meshes", 0)),
            "materials": int(raw_stats.get("materials", 0)),
            "max_texture_px": int(raw_stats.get("max_texture_px", 0)),
            "file_bytes": int(file_bytes),
        }
    else:
        coordinate_system = None
        bounds = None
        stats = {
            "width": int(raw_stats.get("width", 1)),
            "height": int(raw_stats.get("height", 1)),
            "channels": int(raw_stats.get("channels", 4)),
            "has_alpha": bool(raw_stats.get("has_alpha", True)),
            "file_bytes": int(file_bytes),
        }

    raw_tags = fm.get("tags")
    tags: list[str] = []
    if isinstance(raw_tags, list):
        tags.extend(str(t) for t in raw_tags if str(t).strip())
    if pack and pack not in tags:
        tags.append(pack)

    manifest: dict[str, Any] = {
        "schema_version": "1.0.0",
        "id": asset_id,
        "kind": kind,
        "category": category,
        "profile": profile,
        "version": version,
        "file": out_filename,
        "sha256": sha256_hex,
        "preview": "preview.png",
        "coordinate_system": coordinate_system,
        "bounds": bounds,
        "stats": stats,
        "eval": {
            "deterministic_pass": bool(metrics.get("passed", False)),
            "visual_checks_passed": int(visual_fm.get("checks_passed", 0) or 0),
            "visual_checks_total": int(visual_fm.get("checks_total", 0) or 0),
            "attempts": int(attempts),
            "human_approved": bool(human_approved),
        },
        "tags": tags,
        "extensions": {
            "rig": None,
            "animations": [],
            "lods": [],
            "sockets": [],
        },
    }

    _validate_manifest_basic(manifest)
    schema_path = repo_root / "_shared" / "schemas" / "asset-manifest.schema.json"
    if schema_path.is_file():
        try:
            import jsonschema

            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            jsonschema.validate(instance=manifest, schema=schema)
        except ImportError:
            pass

    manifest_path = export_dir / "manifest.json"
    manifest_text = json.dumps(manifest, indent=2) + "\n"
    if not manifest_path.is_file() or manifest_path.read_text(encoding="utf-8") != manifest_text:
        manifest_path.write_text(manifest_text, encoding="utf-8")

    print(f"Exported {asset_id} -> {export_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
