#!/usr/bin/env python3
"""Inspect raw 3D generation output (raw.glb) before normalization."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kit  # noqa: E402


def _write_check(out_check: Path | None, line: str) -> None:
    if out_check is not None:
        out_check.parent.mkdir(parents=True, exist_ok=True)
        out_check.write_text(line + "\n", encoding="utf-8")
    print(line)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect raw.glb to confirm valid non-empty mesh geometry."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input raw.glb path")
    parser.add_argument(
        "--out-check",
        type=Path,
        default=None,
        help="Output check.md path (first line: pass or fail: <reason>)",
    )
    args = parser.parse_args(kit.parse_blender_argv(argv))

    if not args.input.is_file():
        _write_check(args.out_check, f"fail: missing input file {args.input}")
        return 1

    kit.clear_scene()
    try:
        kit.import_glb(args.input)
    except Exception as exc:
        _write_check(args.out_check, f"fail: glTF import error ({exc})")
        return 1

    meshes = kit.get_mesh_objects()
    if not meshes:
        _write_check(args.out_check, "fail: no mesh objects found in raw.glb")
        return 1

    total_verts = sum(len(o.data.vertices) for o in meshes if o.data is not None)
    total_faces = sum(len(o.data.polygons) for o in meshes if o.data is not None)
    if total_verts == 0 or total_faces == 0:
        _write_check(
            args.out_check,
            f"fail: empty geometry (verts={total_verts}, faces={total_faces})",
        )
        return 1

    armatures = kit.get_armature_objects()
    total_bones = sum(len(a.data.bones) for a in armatures if a.data is not None)
    has_vertex_color = any(
        bool(o.data is not None and len(o.data.color_attributes) > 0) for o in meshes
    )
    sockets = kit.get_socket_objects()

    _write_check(
        args.out_check,
        (
            f"pass\n\nInspected `{args.input.name}`: {len(meshes)} mesh(es), "
            f"{total_verts} vertices, {total_faces} faces, "
            f"{len(armatures)} armature(s) ({total_bones} bones), "
            f"vertex_color={has_vertex_color}, {len(sockets)} socket(s)."
        ),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
