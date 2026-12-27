#!/usr/bin/env python3
"""Pure-Python glTF 2.0 / GLB validator for Raylib compatibility."""

from __future__ import annotations

import argparse
import json
import struct
import sys
import tomllib
from pathlib import Path
from typing import Any

GLB_MAGIC = 0x46546C67  # "glTF"
CHUNK_JSON = 0x4E4F534A  # "JSON"
ALLOWED_IMAGE_MIMES = {"image/png", "image/jpeg"}


def find_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "_shared" / "profiles").is_dir():
            return parent
    return here.parent.parent


def load_profile(profile_name: str, repo_root: Path | None = None) -> dict[str, Any]:
    root = repo_root or find_repo_root()
    profile_path = root / "_shared" / "profiles" / f"{profile_name}.toml"
    if not profile_path.is_file():
        raise FileNotFoundError(f"Profile not found: {profile_path}")
    with profile_path.open("rb") as f:
        return tomllib.load(f)


def _make_check(
    rule_id: str,
    passed: bool,
    message: str,
    actual: Any = None,
    limit: Any = None,
) -> dict[str, Any]:
    return {
        "rule_id": rule_id,
        "passed": bool(passed),
        "message": message,
        "actual": actual,
        "limit": limit,
    }


def run_gltf_checks(
    glb_path: Path,
    profile: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any] | None]:
    """Run all 5 GLTF_* checks on a GLB file.

    Returns (checks, gltf_stats, parsed_json_or_none).
    """
    checks: list[dict[str, Any]] = []
    raylib_cfg = profile.get("raylib_gltf", {})
    disallow_ext = set(raylib_cfg.get("disallow_extensions", []))
    max_verts_limit = int(raylib_cfg.get("max_vertices_per_primitive", 65535))
    disallow_morphs = bool(raylib_cfg.get("disallow_morph_targets", True))
    require_embedded = bool(raylib_cfg.get("require_embedded_textures", True))

    if not glb_path.is_file():
        checks.append(
            _make_check("GLTF_VALID_BINARY", False, f"File does not exist: {glb_path}")
        )
        for rule_id in (
            "GLTF_RAYLIB_EXTENSIONS",
            "GLTF_U16_VERTEX_LIMIT",
            "GLTF_NO_MORPH_TARGETS",
            "GLTF_EMBEDDED_RESOURCES",
        ):
            checks.append(
                _make_check(rule_id, False, "Skipped due to missing GLB file")
            )
        stats = {
            "meshes": 0,
            "primitives": 0,
            "materials": 0,
            "images": 0,
            "max_vertices_per_primitive": 0,
            "file_bytes": 0,
        }
        return checks, stats, None

    data = glb_path.read_bytes()
    file_bytes = len(data)
    gltf_json: dict[str, Any] | None = None
    binary_err: str | None = None

    if file_bytes < 20:
        binary_err = f"GLB too small ({file_bytes} bytes < 20)"
    else:
        magic, version, declared_len = struct.unpack("<III", data[:12])
        if magic != GLB_MAGIC:
            binary_err = f"Invalid GLB magic 0x{magic:08X} (expected 0x{GLB_MAGIC:08X})"
        elif version != 2:
            binary_err = f"Unsupported glTF version {version} (expected 2)"
        elif declared_len != file_bytes:
            binary_err = (
                f"GLB header length {declared_len} != actual file size {file_bytes}"
            )
        else:
            chunk0_len, chunk0_type = struct.unpack("<II", data[12:20])
            if chunk0_type != CHUNK_JSON:
                binary_err = f"First chunk type 0x{chunk0_type:08X} != JSON (0x{CHUNK_JSON:08X})"
            elif 20 + chunk0_len > file_bytes:
                binary_err = f"JSON chunk truncated (needs {20 + chunk0_len}, file is {file_bytes})"
            else:
                try:
                    parsed = json.loads(data[20 : 20 + chunk0_len].decode("utf-8"))
                    if not isinstance(parsed, dict):
                        binary_err = "JSON chunk top-level value is not an object"
                    else:
                        gltf_json = parsed
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    binary_err = f"Invalid UTF-8 JSON chunk: {exc}"

    if binary_err is not None or gltf_json is None:
        checks.append(
            _make_check(
                "GLTF_VALID_BINARY",
                False,
                binary_err or "Invalid GLB",
                actual=file_bytes,
                limit=None,
            )
        )
        for rule_id in (
            "GLTF_RAYLIB_EXTENSIONS",
            "GLTF_U16_VERTEX_LIMIT",
            "GLTF_NO_MORPH_TARGETS",
            "GLTF_EMBEDDED_RESOURCES",
        ):
            checks.append(
                _make_check(rule_id, False, "Skipped due to invalid GLB binary")
            )
        stats = {
            "meshes": 0,
            "primitives": 0,
            "materials": 0,
            "images": 0,
            "max_vertices_per_primitive": 0,
            "file_bytes": file_bytes,
        }
        return checks, stats, None

    checks.append(
        _make_check(
            "GLTF_VALID_BINARY",
            True,
            "Valid glTF 2.0 GLB header and JSON chunk",
            actual=file_bytes,
            limit=None,
        )
    )

    # GLTF_RAYLIB_EXTENSIONS
    used_ext = set(gltf_json.get("extensionsUsed") or [])
    req_ext = set(gltf_json.get("extensionsRequired") or [])
    bad_ext = sorted((used_ext | req_ext) & disallow_ext)
    checks.append(
        _make_check(
            "GLTF_RAYLIB_EXTENSIONS",
            len(bad_ext) == 0,
            "No disallowed glTF extensions used"
            if not bad_ext
            else f"Disallowed extensions present: {', '.join(bad_ext)}",
            actual=bad_ext,
            limit=sorted(disallow_ext),
        )
    )

    # GLTF_U16_VERTEX_LIMIT & GLTF_NO_MORPH_TARGETS
    meshes = gltf_json.get("meshes") or []
    accessors = gltf_json.get("accessors") or []
    prim_count = 0
    max_verts_found = 0
    u16_ok = True
    u16_msg = ""
    morph_found: list[str] = []

    for m_idx, mesh in enumerate(meshes):
        if mesh.get("weights"):
            morph_found.append(f"mesh[{m_idx}].weights")
        for p_idx, prim in enumerate(mesh.get("primitives") or []):
            prim_count += 1
            if prim.get("targets"):
                morph_found.append(f"mesh[{m_idx}].primitives[{p_idx}].targets")
            pos_acc_idx = (prim.get("attributes") or {}).get("POSITION")
            if pos_acc_idx is not None:
                if isinstance(pos_acc_idx, int) and 0 <= pos_acc_idx < len(accessors):
                    cnt = int(accessors[pos_acc_idx].get("count", 0))
                    if cnt > max_verts_found:
                        max_verts_found = cnt
                    if cnt > max_verts_limit:
                        u16_ok = False
                        u16_msg = f"mesh[{m_idx}].primitives[{p_idx}] POSITION count {cnt} > {max_verts_limit}"
                else:
                    u16_ok = False
                    u16_msg = f"mesh[{m_idx}].primitives[{p_idx}] invalid POSITION accessor {pos_acc_idx}"

    checks.append(
        _make_check(
            "GLTF_U16_VERTEX_LIMIT",
            u16_ok,
            f"Max primitive vertex count {max_verts_found} <= {max_verts_limit}"
            if u16_ok
            else u16_msg,
            actual=max_verts_found,
            limit=max_verts_limit,
        )
    )

    morph_ok = (not disallow_morphs) or (len(morph_found) == 0)
    checks.append(
        _make_check(
            "GLTF_NO_MORPH_TARGETS",
            morph_ok,
            "No morph targets or weights present"
            if morph_ok
            else f"Morph targets/weights present: {', '.join(morph_found)}",
            actual=morph_found,
            limit=[] if disallow_morphs else None,
        )
    )

    # GLTF_EMBEDDED_RESOURCES
    res_errors: list[str] = []
    buffers = gltf_json.get("buffers") or []
    images = gltf_json.get("images") or []
    materials = gltf_json.get("materials") or []

    if require_embedded:
        for b_idx, buf in enumerate(buffers):
            uri = buf.get("uri")
            if uri is not None and not str(uri).startswith("data:"):
                res_errors.append(f"buffer[{b_idx}] has external uri '{uri}'")
        for i_idx, img in enumerate(images):
            uri = img.get("uri")
            bv = img.get("bufferView")
            mime = img.get("mimeType")
            if uri is not None:
                uri_str = str(uri)
                if not uri_str.startswith("data:"):
                    res_errors.append(f"image[{i_idx}] has external uri '{uri_str}'")
                else:
                    header_mime = uri_str[5:].split(";", 1)[0].split(",", 1)[0].lower()
                    if header_mime not in ALLOWED_IMAGE_MIMES:
                        res_errors.append(
                            f"image[{i_idx}] unsupported data URI mime '{header_mime}'"
                        )
            elif bv is None:
                res_errors.append(f"image[{i_idx}] missing both bufferView and data URI")
            else:
                if mime not in ALLOWED_IMAGE_MIMES:
                    res_errors.append(
                        f"image[{i_idx}] mimeType '{mime}' not in {sorted(ALLOWED_IMAGE_MIMES)}"
                    )

    checks.append(
        _make_check(
            "GLTF_EMBEDDED_RESOURCES",
            len(res_errors) == 0,
            "All buffers and PNG/JPEG images are embedded"
            if not res_errors
            else "; ".join(res_errors),
            actual=res_errors,
            limit=[],
        )
    )

    stats = {
        "meshes": len(meshes),
        "primitives": prim_count,
        "materials": len(materials),
        "images": len(images),
        "max_vertices_per_primitive": max_verts_found,
        "file_bytes": file_bytes,
    }
    return checks, stats, gltf_json


def validate_glb(
    glb_path: Path,
    profile_name: str = "default-lowpoly",
    asset_id: str = "",
    category: str = "prop",
    target_file: str | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    profile = load_profile(profile_name, repo_root=repo_root)
    checks, stats, _ = run_gltf_checks(glb_path, profile)
    passed = all(c["passed"] for c in checks)
    return {
        "schema_version": "1.0.0",
        "asset_id": asset_id or glb_path.stem,
        "kind": "gltf",
        "category": category,
        "profile": profile_name,
        "target_file": target_file or str(glb_path),
        "passed": passed,
        "checks": checks,
        "stats": stats,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a glTF 2.0 (.glb) file against Raylib container rules."
    )
    parser.add_argument("glb", type=Path, help="Path to .glb file")
    parser.add_argument(
        "--profile",
        default="default-lowpoly",
        help="Profile name under _shared/profiles/ (default: default-lowpoly)",
    )
    parser.add_argument("--asset-id", default="", help="Asset ID for metrics output")
    parser.add_argument("--category", default="prop", help="Asset category")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write eval-metrics JSON to this path (default: print to stdout)",
    )
    args = parser.parse_args(argv)

    result = validate_glb(
        args.glb,
        profile_name=args.profile,
        asset_id=args.asset_id,
        category=args.category,
    )
    payload = json.dumps(result, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
