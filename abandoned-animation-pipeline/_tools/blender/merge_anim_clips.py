#!/usr/bin/env python3
"""Pure-Python deterministic GLB animation clip merger for Asset Factory."""

from __future__ import annotations

import argparse
import base64
import copy
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

GLB_MAGIC = 0x46546C67  # "glTF"
CHUNK_JSON = 0x4E4F534A  # "JSON"
CHUNK_BIN = 0x004E4942  # "BIN\0"

_COMP_INFO: dict[int, tuple[str, int]] = {
    5120: ("b", 1),  # BYTE
    5121: ("B", 1),  # UNSIGNED_BYTE
    5122: ("h", 2),  # SHORT
    5123: ("H", 2),  # UNSIGNED_SHORT
    5125: ("I", 4),  # UNSIGNED_INT
    5126: ("f", 4),  # FLOAT
}

_TYPE_COUNTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def _parse_argv(argv: list[str] | None = None) -> list[str]:
    raw = sys.argv[1:] if argv is None else list(argv)
    if "--" in raw:
        return raw[raw.index("--") + 1 :]
    return raw


def _read_glb(glb_path: Path) -> tuple[dict[str, Any], bytes]:
    if not glb_path.is_file():
        raise FileNotFoundError(f"GLB file not found: {glb_path}")
    data = glb_path.read_bytes()
    if len(data) < 20:
        raise ValueError(f"GLB too small ({len(data)} bytes): {glb_path}")
    magic, version, declared_len = struct.unpack("<III", data[:12])
    if magic != GLB_MAGIC or version != 2 or declared_len != len(data):
        raise ValueError(f"Invalid GLB header in {glb_path}")

    c0_len, c0_type = struct.unpack("<II", data[12:20])
    if c0_type != CHUNK_JSON or 20 + c0_len > len(data):
        raise ValueError(f"Invalid JSON chunk in {glb_path}")
    gltf_json = json.loads(data[20 : 20 + c0_len].decode("utf-8"))
    if not isinstance(gltf_json, dict):
        raise ValueError(f"Top-level glTF JSON is not an object in {glb_path}")

    bin_blob = b""
    offset = 20 + c0_len
    while offset + 8 <= len(data):
        c_len, c_type = struct.unpack("<II", data[offset : offset + 8])
        c_end = offset + 8 + c_len
        if c_end > len(data):
            raise ValueError(f"Truncated chunk in {glb_path}")
        if c_type == CHUNK_BIN:
            bin_blob = data[offset + 8 : c_end]
            break
        offset = c_end

    return gltf_json, bin_blob


def _write_glb(glb_path: Path, gltf_json: dict[str, Any], bin_bytes: bytes) -> None:
    glb_path.parent.mkdir(parents=True, exist_ok=True)
    json_bytes = json.dumps(gltf_json, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    json_pad = (-len(json_bytes)) % 4
    json_padded = json_bytes + (b" " * json_pad)

    chunks = struct.pack("<II", len(json_padded), CHUNK_JSON) + json_padded
    if bin_bytes:
        bin_pad = (-len(bin_bytes)) % 4
        bin_padded = bin_bytes + (b"\x00" * bin_pad)
        chunks += struct.pack("<II", len(bin_padded), CHUNK_BIN) + bin_padded

    total_len = 12 + len(chunks)
    glb_path.write_bytes(struct.pack("<III", GLB_MAGIC, 2, total_len) + chunks)


def _decode_data_uri(uri: str) -> bytes:
    if "," not in uri:
        raise ValueError("Invalid data URI")
    header, b64_part = uri.split(",", 1)
    if ";base64" in header.lower():
        return base64.b64decode(b64_part)
    return b64_part.encode("utf-8")


def _get_buffer_bytes(gltf_json: dict[str, Any], bin_blob: bytes, buffer_idx: int) -> bytes:
    buffers = gltf_json.get("buffers") or []
    if not (0 <= buffer_idx < len(buffers)):
        raise ValueError(f"Invalid buffer index {buffer_idx}")
    buf_obj = buffers[buffer_idx]
    uri = buf_obj.get("uri")
    if uri is not None:
        uri_str = str(uri)
        if uri_str.startswith("data:"):
            return _decode_data_uri(uri_str)
        raise ValueError(f"Unsupported external buffer URI: {uri_str}")
    if buffer_idx == 0:
        return bin_blob
    raise ValueError(f"Missing BIN chunk for buffer[{buffer_idx}]")


def _repack_accessor(
    src_gltf: dict[str, Any],
    src_bin: bytes,
    acc_idx: int,
) -> tuple[dict[str, Any], bytes, list[float] | None]:
    """Decode an accessor respecting byteOffset + byteStride and repack tightly."""
    accessors = src_gltf.get("accessors") or []
    buffer_views = src_gltf.get("bufferViews") or []
    if not (0 <= acc_idx < len(accessors)):
        raise ValueError(f"Invalid accessor index {acc_idx}")
    acc = accessors[acc_idx]
    if "sparse" in acc:
        raise ValueError(f"Sparse accessor {acc_idx} is not supported")

    comp_type = int(acc.get("componentType", 0))
    acc_type = str(acc.get("type", ""))
    count = int(acc.get("count", 0))
    if comp_type not in _COMP_INFO:
        raise ValueError(f"Unsupported accessor componentType {comp_type}")
    if acc_type not in _TYPE_COUNTS:
        raise ValueError(f"Unsupported accessor type '{acc_type}'")

    bv_idx = acc.get("bufferView")
    if not isinstance(bv_idx, int) or not (0 <= bv_idx < len(buffer_views)):
        raise ValueError(f"Accessor {acc_idx} missing valid bufferView")
    bv = buffer_views[bv_idx]

    fmt, comp_size = _COMP_INFO[comp_type]
    num_comps = _TYPE_COUNTS[acc_type]
    elem_size = comp_size * num_comps

    buf_data = _get_buffer_bytes(src_gltf, src_bin, int(bv.get("buffer", 0)))
    bv_offset = int(bv.get("byteOffset", 0))
    acc_offset = int(acc.get("byteOffset", 0))
    base_offset = bv_offset + acc_offset
    stride = int(bv.get("byteStride") or elem_size)
    if stride < elem_size:
        raise ValueError(f"Accessor {acc_idx} byteStride {stride} < elem_size {elem_size}")
    if count > 0 and base_offset + (count - 1) * stride + elem_size > len(buf_data):
        raise ValueError(f"Accessor {acc_idx} out of bounds")

    elem_fmt = f"<{num_comps}{fmt}"
    packed = bytearray(count * elem_size)
    scalar_vals: list[float] | None = [] if (acc_type == "SCALAR" and comp_type == 5126) else None

    for i in range(count):
        vals = struct.unpack_from(elem_fmt, buf_data, base_offset + i * stride)
        struct.pack_into(elem_fmt, packed, i * elem_size, *vals)
        if scalar_vals is not None:
            scalar_vals.append(float(vals[0]))

    new_acc: dict[str, Any] = {
        "componentType": comp_type,
        "count": count,
        "type": acc_type,
    }
    if acc.get("normalized"):
        new_acc["normalized"] = True
    if "min" in acc:
        new_acc["min"] = [float(v) if isinstance(v, float) else v for v in acc["min"]]
    elif scalar_vals:
        new_acc["min"] = [min(scalar_vals)]
    if "max" in acc:
        new_acc["max"] = [float(v) if isinstance(v, float) else v for v in acc["max"]]
    elif scalar_vals:
        new_acc["max"] = [max(scalar_vals)]

    return new_acc, bytes(packed), scalar_vals


def _first_line(path: Path) -> str:
    if not path.is_file():
        return ""
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            return s
    return ""


def _parse_asset_id(asset_dir: Path) -> str:
    ctx = asset_dir / "CONTEXT.md"
    if ctx.is_file():
        lines = ctx.read_text(encoding="utf-8").splitlines()
        if lines and lines[0].strip() == "---":
            for ln in lines[1:]:
                if ln.strip() == "---":
                    break
                if ln.startswith("id:"):
                    val = ln.split(":", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
    return asset_dir.name


def _discover_passed_clips(asset_dir: Path) -> list[tuple[Path, Path | None, str]]:
    clips_root = asset_dir / "06_animate" / "clips"
    if not clips_root.is_dir():
        return []
    discovered: list[tuple[Path, Path | None, str]] = []
    for cdir in sorted(clips_root.iterdir(), key=lambda p: p.name):
        if not cdir.is_dir():
            continue
        check_line = _first_line(cdir / "check.md").lower()
        if not check_line.startswith("pass"):
            continue
        clip_glb = cdir / "clip.glb"
        if not clip_glb.is_file():
            raise FileNotFoundError(
                f"Clip '{cdir.name}' passed check.md but is missing {clip_glb}"
            )
        meta_file = cdir / "clip_meta.json"
        discovered.append((clip_glb, meta_file if meta_file.is_file() else None, cdir.name))
    return discovered


def _normalize_events(raw_events: Any, duration_sec: float) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not isinstance(raw_events, list):
        return out
    for ev in raw_events:
        if not isinstance(ev, dict):
            continue
        name = str(ev.get("name") or "").strip()
        if not name:
            continue
        if "t_norm" in ev and ev["t_norm"] is not None:
            t_norm = float(ev["t_norm"])
            t_sec = float(ev["t_sec"]) if ev.get("t_sec") is not None else round(t_norm * duration_sec, 6)
        elif "t" in ev and ev["t"] is not None:
            t_norm = float(ev["t"])
            t_sec = float(ev["t_sec"]) if ev.get("t_sec") is not None else round(t_norm * duration_sec, 6)
        elif "t_sec" in ev and ev["t_sec"] is not None:
            t_sec = float(ev["t_sec"])
            t_norm = round(t_sec / duration_sec, 6) if duration_sec > 0 else 0.0
        else:
            t_norm = 0.0
            t_sec = 0.0
        t_norm = max(0.0, min(1.0, t_norm))
        out.append(
            {
                "name": name,
                "t_norm": round(t_norm, 6),
                "t_sec": round(t_sec, 6),
                "socket": ev.get("socket", None),
                "payload": ev.get("payload", None),
            }
        )
    return out


def _resolve_clip_meta(
    explicit_meta: dict[str, Any] | None,
    src_anim: dict[str, Any],
    fallback_name: str,
    sampler_duration: float,
) -> dict[str, Any]:
    extras = src_anim.get("extras") if isinstance(src_anim.get("extras"), dict) else {}
    src = explicit_meta or {}

    name = str(src.get("name") or src_anim.get("name") or fallback_name).strip()
    duration_sec = float(src.get("duration_sec") or sampler_duration or 1.0)
    fps_raw = src.get("fps", extras.get("fps", 30))
    fps: int | float = int(fps_raw) if float(fps_raw).is_integer() else float(fps_raw)

    frame_count_raw = src.get("frame_count", extras.get("frame_count"))
    if frame_count_raw is not None:
        frame_count = int(frame_count_raw)
    else:
        frame_count = max(2, int(round(duration_sec * float(fps))) + 1)

    loop = bool(src.get("loop", extras.get("loop", False)))
    root_motion = bool(src.get("root_motion", extras.get("root_motion", False)))
    root_motion_bone = src.get("root_motion_bone", extras.get("root_motion_bone", None))
    if root_motion_bone is not None:
        root_motion_bone = str(root_motion_bone)
    rm_delta = src.get("root_motion_delta", extras.get("root_motion_delta", None))
    if rm_delta is not None:
        rm_delta = [float(rm_delta[0]), float(rm_delta[1]), float(rm_delta[2])]

    raw_events = src.get("events", extras.get("events", []))
    events = _normalize_events(raw_events, duration_sec)

    return {
        "schema_version": "1.0.0",
        "name": name,
        "duration_sec": round(duration_sec, 6),
        "fps": fps,
        "frame_count": frame_count,
        "loop": loop,
        "root_motion": root_motion,
        "root_motion_bone": root_motion_bone,
        "root_motion_delta": rm_delta,
        "events": events,
    }


def merge_clips(
    base_glb: Path,
    clip_entries: list[tuple[Path, Path | None, str]],
    out_glb: Path,
    meta_out: Path | None = None,
    asset_id: str | None = None,
) -> dict[str, Any]:
    """Merge animations from clip GLBs onto base_glb deterministically and idempotently."""
    if not clip_entries:
        raise ValueError("No animation clips provided or discovered to merge")

    base_json, base_bin = _read_glb(base_glb)
    base_nodes: list[dict[str, Any]] = base_json.get("nodes") or []
    base_skins: list[dict[str, Any]] = base_json.get("skins") or []

    joint_name_to_idx: dict[str, int] = {}
    if base_skins:
        for j_idx in base_skins[0].get("joints") or []:
            ji = int(j_idx)
            if 0 <= ji < len(base_nodes):
                jname = base_nodes[ji].get("name")
                if isinstance(jname, str) and jname and jname not in joint_name_to_idx:
                    joint_name_to_idx[jname] = ji

    all_name_to_idx: dict[str, int] = {}
    for n_idx, node in enumerate(base_nodes):
        nname = node.get("name")
        if isinstance(nname, str) and nname and nname not in all_name_to_idx:
            all_name_to_idx[nname] = n_idx

    merged_json = copy.deepcopy(base_json)
    merged_bin = bytearray(base_bin)
    if merged_bin:
        pad = (-len(merged_bin)) % 4
        if pad:
            merged_bin.extend(b"\x00" * pad)

    merged_accessors: list[dict[str, Any]] = list(merged_json.get("accessors") or [])
    merged_buffer_views: list[dict[str, Any]] = list(merged_json.get("bufferViews") or [])
    merged_animations: list[dict[str, Any]] = []
    clips_meta_list: list[dict[str, Any]] = []
    seen_clip_names: set[str] = set()

    for clip_idx, (clip_path, meta_path, fallback_name) in enumerate(clip_entries):
        clip_json, clip_bin = _read_glb(clip_path)
        clip_nodes = clip_json.get("nodes") or []
        clip_anims = clip_json.get("animations") or []
        if not clip_anims:
            raise ValueError(f"Clip GLB contains no animations: {clip_path}")

        explicit_meta: dict[str, Any] | None = None
        if meta_path is not None:
            if not meta_path.is_file():
                raise FileNotFoundError(f"Clip metadata not found: {meta_path}")
            explicit_meta = json.loads(meta_path.read_text(encoding="utf-8"))

        acc_cache: dict[tuple[int, int], int] = {}

        def _append_accessor(src_acc_idx: int) -> tuple[int, list[float] | None]:
            key = (clip_idx, src_acc_idx)
            if key in acc_cache:
                return acc_cache[key], None

            new_acc, packed_bytes, scalar_vals = _repack_accessor(clip_json, clip_bin, src_acc_idx)
            pad_len = (-len(merged_bin)) % 4
            if pad_len:
                merged_bin.extend(b"\x00" * pad_len)
            bv_offset = len(merged_bin)
            merged_bin.extend(packed_bytes)

            new_bv_idx = len(merged_buffer_views)
            merged_buffer_views.append(
                {
                    "buffer": 0,
                    "byteOffset": bv_offset,
                    "byteLength": len(packed_bytes),
                }
            )
            new_acc["bufferView"] = new_bv_idx
            new_acc_idx = len(merged_accessors)
            merged_accessors.append(new_acc)
            acc_cache[key] = new_acc_idx
            return new_acc_idx, scalar_vals

        for src_anim in clip_anims:
            src_samplers = src_anim.get("samplers") or []
            src_channels = src_anim.get("channels") or []
            if not src_samplers or not src_channels:
                raise ValueError(f"Clip animation in {clip_path} has empty samplers/channels")

            new_samplers: list[dict[str, Any]] = []
            max_duration = 0.0
            for s_obj in src_samplers:
                in_idx = int(s_obj["input"])
                out_idx = int(s_obj["output"])
                new_in_idx, _ = _append_accessor(in_idx)
                new_out_idx, _ = _append_accessor(out_idx)
                in_acc = merged_accessors[new_in_idx]
                if "max" in in_acc and in_acc["max"]:
                    max_duration = max(max_duration, float(in_acc["max"][0]))
                new_sampler: dict[str, Any] = {
                    "input": new_in_idx,
                    "output": new_out_idx,
                }
                if "interpolation" in s_obj:
                    new_sampler["interpolation"] = str(s_obj["interpolation"])
                new_samplers.append(new_sampler)

            new_channels: list[dict[str, Any]] = []
            for ch in src_channels:
                target = ch.get("target") or {}
                if "node" not in target:
                    raise ValueError(f"Channel in {clip_path} missing target.node")
                src_node_idx = int(target["node"])
                if not (0 <= src_node_idx < len(clip_nodes)):
                    raise ValueError(f"Invalid target.node {src_node_idx} in {clip_path}")
                src_node_name = clip_nodes[src_node_idx].get("name")
                if not isinstance(src_node_name, str) or not src_node_name:
                    raise ValueError(
                        f"Target node {src_node_idx} in {clip_path} has no name for base mapping"
                    )
                if src_node_name in joint_name_to_idx:
                    base_node_idx = joint_name_to_idx[src_node_name]
                elif src_node_name in all_name_to_idx:
                    base_node_idx = all_name_to_idx[src_node_name]
                else:
                    raise ValueError(
                        f"Target node '{src_node_name}' from {clip_path} not found in base GLB {base_glb}"
                    )

                sampler_idx = int(ch["sampler"])
                if not (0 <= sampler_idx < len(new_samplers)):
                    raise ValueError(f"Invalid sampler index {sampler_idx} in {clip_path}")

                new_channels.append(
                    {
                        "sampler": sampler_idx,
                        "target": {
                            "node": base_node_idx,
                            "path": str(target["path"]),
                        },
                    }
                )

            resolved_meta = _resolve_clip_meta(
                explicit_meta if len(clip_anims) == 1 else None,
                src_anim,
                fallback_name,
                max_duration,
            )
            clip_name = resolved_meta["name"]
            if clip_name in seen_clip_names:
                raise ValueError(f"Duplicate clip name '{clip_name}' during merge")
            seen_clip_names.add(clip_name)

            anim_extras = {
                "fps": resolved_meta["fps"],
                "frame_count": resolved_meta["frame_count"],
                "loop": resolved_meta["loop"],
                "root_motion": resolved_meta["root_motion"],
                "root_motion_bone": resolved_meta["root_motion_bone"],
                "root_motion_delta": resolved_meta["root_motion_delta"],
                "events": resolved_meta["events"],
            }

            anim_index = len(merged_animations)
            merged_animations.append(
                {
                    "name": clip_name,
                    "channels": new_channels,
                    "samplers": new_samplers,
                    "extras": anim_extras,
                }
            )

            clip_entry_meta = dict(resolved_meta)
            clip_entry_meta["index"] = anim_index
            clips_meta_list.append(clip_entry_meta)

    if merged_bin:
        pad = (-len(merged_bin)) % 4
        if pad:
            merged_bin.extend(b"\x00" * pad)

    merged_json["accessors"] = merged_accessors
    merged_json["bufferViews"] = merged_buffer_views
    merged_json["animations"] = merged_animations
    buffers = list(merged_json.get("buffers") or [])
    if buffers:
        buffers[0] = dict(buffers[0])
        buffers[0]["byteLength"] = len(merged_bin)
        merged_json["buffers"] = buffers
    elif merged_bin:
        merged_json["buffers"] = [{"byteLength": len(merged_bin)}]

    _write_glb(out_glb, merged_json, bytes(merged_bin))

    resolved_asset_id = asset_id
    if not resolved_asset_id:
        if base_glb.parent.name == "03_normalize":
            resolved_asset_id = base_glb.parent.parent.name
        else:
            resolved_asset_id = base_glb.stem

    clips_meta_payload = {
        "schema_version": "1.0.0",
        "asset_id": resolved_asset_id,
        "clips": clips_meta_list,
    }
    target_meta_out = meta_out if meta_out is not None else (out_glb.parent / "clips_meta.json")
    target_meta_out.parent.mkdir(parents=True, exist_ok=True)
    target_meta_out.write_text(json.dumps(clips_meta_payload, indent=2) + "\n", encoding="utf-8")

    return clips_meta_payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Merge animated clip GLBs onto a normalized base GLB deterministically."
    )
    parser.add_argument("--base", type=Path, required=True, help="Path to base normalized.glb")
    parser.add_argument("--clips", type=Path, nargs="*", default=None, help="Explicit clip GLB files")
    parser.add_argument("--metas", type=Path, nargs="*", default=None, help="Optional clip_meta.json files matching --clips")
    parser.add_argument("--asset-dir", type=Path, default=None, help="Asset directory to auto-discover passed clips under 06_animate/clips/*/")
    parser.add_argument("--out", type=Path, required=True, help="Output merged animated.glb path")
    parser.add_argument("--meta-out", type=Path, default=None, help="Output clips_meta.json path")
    parser.add_argument("--asset-id", default=None, help="Optional asset_id override for clips_meta.json")
    args = parser.parse_args(_parse_argv(argv))

    clip_entries: list[tuple[Path, Path | None, str]] = []
    asset_id = args.asset_id

    if args.clips:
        if args.metas and len(args.metas) != len(args.clips):
            print(
                f"error: --metas count ({len(args.metas)}) must match --clips count ({len(args.clips)})",
                file=sys.stderr,
            )
            return 1
        for idx, cpath in enumerate(args.clips):
            mpath: Path | None = args.metas[idx] if args.metas else None
            if mpath is None:
                cand = cpath.parent / "clip_meta.json"
                if cand.is_file():
                    mpath = cand
            fallback = cpath.parent.name if cpath.name == "clip.glb" else cpath.stem
            clip_entries.append((cpath, mpath, fallback))
        if not asset_id and args.asset_dir is not None:
            asset_id = _parse_asset_id(args.asset_dir)
    elif args.asset_dir is not None:
        clip_entries = _discover_passed_clips(args.asset_dir)
        if not asset_id:
            asset_id = _parse_asset_id(args.asset_dir)
    else:
        print("error: provide --clips or --asset-dir", file=sys.stderr)
        return 1

    try:
        payload = merge_clips(
            args.base,
            clip_entries,
            args.out,
            meta_out=args.meta_out,
            asset_id=asset_id,
        )
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"Merged {len(payload['clips'])} clip(s) -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
