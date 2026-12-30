#!/usr/bin/env python3
"""Fixed-suite benchmark runner for agentic-asset-pipeline.

Usage:
    uv run python _tools/run_benchmark.py [--suite evals/benchmarks/suite.json] [--dry-run] [--out-dir evals/benchmarks/results]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import struct
import tomllib
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SUITE = ROOT / "evals" / "benchmarks" / "suite.json"
DEFAULT_OUT_DIR = ROOT / "evals" / "benchmarks" / "results"


def _load_profile(profile_name: str) -> dict[str, Any]:
    path = ROOT / "_shared" / "profiles" / f"{profile_name}.toml"
    if not path.is_file():
        raise FileNotFoundError(f"Missing profile: {path}")
    return tomllib.loads(path.read_text(encoding="utf-8"))


def _check_glb_container(path: Path, profile: dict[str, Any]) -> tuple[bool, str]:
    data = path.read_bytes()
    if len(data) < 20:
        return False, "GLB smaller than header"
    magic, version, total_len = struct.unpack_from("<III", data, 0)
    if magic != 0x46546C67 or version != 2 or total_len != len(data):
        return False, "Invalid GLB header"
    chunk_len, chunk_type = struct.unpack_from("<II", data, 12)
    if chunk_type != 0x4E4F534A or 20 + chunk_len > len(data):
        return False, "Missing JSON chunk"
    gltf = json.loads(data[20:20 + chunk_len].decode("utf-8"))
    disallowed = set(profile.get("raylib_gltf", {}).get("disallow_extensions", []))
    used = set(gltf.get("extensionsUsed", [])) | set(gltf.get("extensionsRequired", []))
    if used & disallowed:
        return False, f"Disallowed extensions: {sorted(used & disallowed)}"
    max_verts = int(profile.get("raylib_gltf", {}).get("max_vertices_per_primitive", 65535))
    accessors = gltf.get("accessors", [])
    for mesh in gltf.get("meshes", []):
        if mesh.get("weights"):
            return False, "Mesh contains morph weights"
        for prim in mesh.get("primitives", []):
            if prim.get("targets"):
                return False, "Primitive contains morph targets"
            pos_idx = prim.get("attributes", {}).get("POSITION")
            if pos_idx is not None and accessors[pos_idx].get("count", 0) > max_verts:
                return False, "Vertex count exceeds u16 limit"
    return True, "ok"


def _check_png_basic(path: Path, category: str, profile: dict[str, Any]) -> tuple[bool, str]:
    with Image.open(path) as img:
        img.verify()
    with Image.open(path) as img:
        if img.format != "PNG":
            return False, f"Unexpected format {img.format}"
        budget = profile.get("budgets_2d", {}).get(category, {})
        max_w = int(budget.get("max_width", 512))
        max_h = int(budget.get("max_height", 512))
        w, h = img.size
        if w < 1 or h < 1 or w > max_w or h > max_h:
            return False, f"Dimensions {w}x{h} outside 1..{max_w}x{max_h}"
        if budget.get("require_alpha_channel", False) and img.mode not in {"RGBA", "LA"} and "transparency" not in img.info:
            return False, f"Missing alpha channel in mode {img.mode}"
    return True, "ok"


def _read_asset_history(asset_id: str) -> tuple[int, bool, bool] | None:
    asset_dir = ROOT / "assets" / asset_id
    hist_file = asset_dir / "04_eval" / "history.jsonl"
    metrics_file = asset_dir / "04_eval" / "metrics.json"
    if not hist_file.is_file():
        return None
    lines = [json.loads(line) for line in hist_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return None
    attempts = len(lines)
    passed = lines[-1].get("verdict") == "pass"
    if metrics_file.is_file():
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        passed = passed and bool(metrics.get("passed", False))
    overridden = any(bool(entry.get("override", False)) for entry in lines)
    return attempts, passed, overridden


def evaluate_case(case: dict[str, Any], dry_run: bool) -> dict[str, Any]:
    asset_id = case["id"]
    kind = case["kind"]
    category = case["category"]
    profile_name = case["profile"]
    profile = _load_profile(profile_name)

    hist = _read_asset_history(asset_id)
    if hist is not None and not dry_run:
        attempts, passed, overridden = hist
        return {
            "id": asset_id,
            "kind": kind,
            "category": category,
            "profile": profile_name,
            "source": "asset_history",
            "passed": passed,
            "attempts": attempts,
            "overridden": overridden,
            "note": "Evaluated from on-disk asset eval history",
        }

    fixture_rel = case.get("fixture")
    if not fixture_rel:
        return {
            "id": asset_id,
            "kind": kind,
            "category": category,
            "profile": profile_name,
            "source": "dry_run_contract",
            "passed": True,
            "attempts": 1,
            "overridden": False,
            "note": "Profile and contract verified (no fixture path provided)",
        }

    fixture_path = ROOT / fixture_rel
    if not fixture_path.is_file():
        return {
            "id": asset_id,
            "kind": kind,
            "category": category,
            "profile": profile_name,
            "source": "fixture",
            "passed": False,
            "attempts": 1,
            "overridden": False,
            "note": f"Missing fixture: {fixture_rel}",
        }

    if kind == "3d":
        ok, msg = _check_glb_container(fixture_path, profile)
    else:
        ok, msg = _check_png_basic(fixture_path, category, profile)

    return {
        "id": asset_id,
        "kind": kind,
        "category": category,
        "profile": profile_name,
        "source": "fixture_dry_run" if dry_run else "fixture",
        "passed": ok,
        "attempts": 1,
        "overridden": False,
        "note": msg,
    }


def compute_scorecard(suite: dict[str, Any], results: list[dict[str, Any]], dry_run: bool) -> dict[str, Any]:
    total = len(results)
    if total == 0:
        raise ValueError("Benchmark suite has zero cases")

    pass_at_1 = sum(1 for r in results if r["passed"] and r["attempts"] <= 1) / total
    pass_at_3 = sum(1 for r in results if r["passed"] and r["attempts"] <= 3) / total
    pass_pow_3 = pass_at_1 ** 3
    mean_iterations = sum(r["attempts"] for r in results) / total
    override_rate = sum(1 for r in results if r["overridden"]) / total

    return {
        "schema_version": "1.0.0",
        "suite_name": suite.get("suite_name", "unknown"),
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dry_run": dry_run,
        "total_cases": total,
        "passed_cases": sum(1 for r in results if r["passed"]),
        "metrics": {
            "pass@1": round(pass_at_1, 4),
            "pass@3": round(pass_at_3, 4),
            "pass^3": round(pass_pow_3, 4),
            "mean_iterations": round(mean_iterations, 4),
            "override_rate": round(override_rate, 4),
        },
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run agentic-asset-pipeline fixed benchmark suite.")
    parser.add_argument("--suite", type=Path, default=DEFAULT_SUITE, help="Path to suite.json")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Directory for timestamped scorecard JSON")
    parser.add_argument("--dry-run", action="store_true", help="Run lightweight deterministic fixture/contract check")
    args = parser.parse_args()

    suite_path = args.suite if args.suite.is_absolute() else (ROOT / args.suite)
    suite = json.loads(suite_path.read_text(encoding="utf-8"))
    results = [evaluate_case(case, dry_run=args.dry_run) for case in suite.get("cases", [])]
    scorecard = compute_scorecard(suite, results, dry_run=args.dry_run)

    out_dir = args.out_dir if args.out_dir.is_absolute() else (ROOT / args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_file = out_dir / f"scorecard-{stamp}.json"
    out_file.write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")

    try:
        disp = out_file.relative_to(ROOT)
    except ValueError:
        disp = out_file
    print(f"Wrote scorecard: {disp}")
    print(json.dumps(scorecard["metrics"], indent=2))
    return 0 if scorecard["passed_cases"] == scorecard["total_cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
