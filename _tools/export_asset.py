#!/usr/bin/env python3
"""Export a validated 3D or 2D asset and generate its Raylib manifest.json."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import shutil
import struct
import sys
import tomllib
from pathlib import Path
from typing import Any

GLB_MAGIC = 0x46546C67
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942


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


def _load_profile(profile_name: str, repo_root: Path) -> dict[str, Any]:
    profile_path = repo_root / "_shared" / "profiles" / f"{profile_name}.toml"
    if not profile_path.is_file():
        return {}
    return tomllib.loads(profile_path.read_text(encoding="utf-8"))


def _strip_socket_nodes_from_glb(glb_path: Path) -> bool:
    """Strip socket_* Empty nodes from a GLB in place, remapping all node indices cleanly."""
    data = glb_path.read_bytes()
    if len(data) < 20:
        return False
    magic, version, declared_len = struct.unpack("<III", data[:12])
    if magic != GLB_MAGIC or version != 2 or declared_len != len(data):
        return False

    chunk0_len, chunk0_type = struct.unpack("<II", data[12:20])
    if chunk0_type != CHUNK_JSON or 20 + chunk0_len > len(data):
        return False
    gltf_json = json.loads(data[20 : 20 + chunk0_len].decode("utf-8"))

    bin_chunk_bytes = b""
    bin_offset = 20 + chunk0_len
    if bin_offset + 8 <= len(data):
        bin_len, bin_type = struct.unpack("<II", data[bin_offset : bin_offset + 8])
        if bin_type == CHUNK_BIN and bin_offset + 8 + bin_len <= len(data):
            bin_chunk_bytes = data[bin_offset + 8 : bin_offset + 8 + bin_len]

    nodes: list[dict[str, Any]] = gltf_json.get("nodes") or []
    if not nodes:
        return False

    joint_nodes: set[int] = set()
    for skin in gltf_json.get("skins") or []:
        for j in skin.get("joints") or []:
            joint_nodes.add(int(j))
        if skin.get("skeleton") is not None:
            joint_nodes.add(int(skin["skeleton"]))

    strip_indices = {
        idx
        for idx, node in enumerate(nodes)
        if str(node.get("name", "")).startswith("socket_")
        and idx not in joint_nodes
        and "mesh" not in node
        and "skin" not in node
    }
    if not strip_indices:
        return False

    # Build parent lookup so any kept children of stripped nodes are promoted cleanly
    parent_of: dict[int, int] = {}
    for p_idx, node in enumerate(nodes):
        for c_idx in node.get("children") or []:
            parent_of[int(c_idx)] = p_idx

    promoted_to_parent: dict[int, list[int]] = {}
    promoted_to_scene: list[int] = []
    for idx in range(len(nodes)):
        if idx in strip_indices:
            continue
        p = parent_of.get(idx)
        if p is not None and p in strip_indices:
            anc = parent_of.get(p)
            while anc is not None and anc in strip_indices:
                anc = parent_of.get(anc)
            if anc is not None:
                promoted_to_parent.setdefault(anc, []).append(idx)
            else:
                promoted_to_scene.append(idx)

    old_to_new: dict[int, int] = {}
    kept_nodes: list[dict[str, Any]] = []
    for old_idx, node in enumerate(nodes):
        if old_idx in strip_indices:
            continue
        old_to_new[old_idx] = len(kept_nodes)
        kept_nodes.append(copy.deepcopy(node))

    for old_idx, new_idx in old_to_new.items():
        node = kept_nodes[new_idx]
        orig_children = [int(c) for c in (node.get("children") or []) if int(c) in old_to_new]
        extra_children = [old_to_new[c] for c in promoted_to_parent.get(old_idx, []) if c in old_to_new]
        new_children = [old_to_new[c] for c in orig_children] + extra_children
        if new_children:
            node["children"] = new_children
        elif "children" in node:
            del node["children"]

    gltf_json["nodes"] = kept_nodes

    for scene in gltf_json.get("scenes") or []:
        new_scene_nodes = [old_to_new[int(n)] for n in (scene.get("nodes") or []) if int(n) in old_to_new]
        for extra_n in promoted_to_scene:
            mapped = old_to_new[extra_n]
            if mapped not in new_scene_nodes:
                new_scene_nodes.append(mapped)
        scene["nodes"] = new_scene_nodes

    for skin in gltf_json.get("skins") or []:
        if "joints" in skin:
            skin["joints"] = [old_to_new[int(j)] for j in skin["joints"] if int(j) in old_to_new]
        if skin.get("skeleton") is not None:
            skel = int(skin["skeleton"])
            if skel in old_to_new:
                skin["skeleton"] = old_to_new[skel]
            else:
                del skin["skeleton"]

    for anim in gltf_json.get("animations") or []:
        kept_channels = []
        for ch in anim.get("channels") or []:
            target = ch.get("target") or {}
            if "node" in target:
                tnode = int(target["node"])
                if tnode not in old_to_new:
                    continue
                target["node"] = old_to_new[tnode]
            kept_channels.append(ch)
        anim["channels"] = kept_channels

    json_bytes = json.dumps(gltf_json, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    json_pad = (-len(json_bytes)) % 4
    json_padded = json_bytes + (b" " * json_pad)

    chunks = struct.pack("<II", len(json_padded), CHUNK_JSON) + json_padded
    if bin_chunk_bytes:
        bin_pad = (-len(bin_chunk_bytes)) % 4
        bin_padded = bin_chunk_bytes + (b"\x00" * bin_pad)
        chunks += struct.pack("<II", len(bin_padded), CHUNK_BIN) + bin_padded

    total_len = 12 + len(chunks)
    glb_path.write_bytes(struct.pack("<III", GLB_MAGIC, 2, total_len) + chunks)
    return True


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


def _build_anim_manifest_entries(
    asset_dir: Path,
    export_dir: Path,
) -> list[dict[str, Any]]:
    """Load merged animation clip metadata, copy preview GIF/MP4s, and format manifest entries."""
    merged_dir = asset_dir / "06_animate" / "merged"
    clips_meta_path = merged_dir / "clips_meta.json"
    raw_clips: list[dict[str, Any]] = []

    if clips_meta_path.is_file():
        payload = json.loads(clips_meta_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("clips"), list):
            raw_clips = payload["clips"]
        elif isinstance(payload, list):
            raw_clips = payload
    else:
        merged_metrics_path = merged_dir / "metrics.json"
        if merged_metrics_path.is_file():
            m_data = json.loads(merged_metrics_path.read_text(encoding="utf-8"))
            ext_prev = m_data.get("extensions_preview")
            if isinstance(ext_prev, dict) and isinstance(ext_prev.get("animations"), list):
                raw_clips = ext_prev["animations"]

    if not raw_clips:
        raise ValueError(
            f"No clip metadata found in {clips_meta_path} or {merged_dir / 'metrics.json'}"
        )

    entries: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_clips):
        if not isinstance(raw, dict):
            continue
        clip_name = str(raw.get("name") or "").strip()
        if not clip_name:
            raise ValueError(f"Clip entry at index {idx} is missing 'name'")

        clip_index = int(raw.get("index", idx))
        duration_sec = float(raw["duration_sec"])
        fps_raw = raw.get("fps", 30)
        fps: int | float = int(fps_raw) if float(fps_raw).is_integer() else float(fps_raw)
        frame_count = int(raw.get("frame_count") or max(2, int(round(duration_sec * float(fps))) + 1))
        loop = bool(raw.get("loop", False))
        root_motion = bool(raw.get("root_motion", False))
        root_motion_bone = raw.get("root_motion_bone", None)
        if root_motion_bone is not None:
            root_motion_bone = str(root_motion_bone)
        rm_delta = raw.get("root_motion_delta", None)
        if rm_delta is not None:
            rm_delta = [float(rm_delta[0]), float(rm_delta[1]), float(rm_delta[2])]

        clip_dir = asset_dir / "06_animate" / "clips" / clip_name
        gif_src = clip_dir / f"anim_{clip_name}.gif"
        mp4_src = clip_dir / f"anim_{clip_name}.mp4"
        preview_name: str | None = None
        if gif_src.is_file():
            preview_name = f"anim_{clip_name}.gif"
            shutil.copy2(gif_src, export_dir / preview_name)
        if mp4_src.is_file():
            shutil.copy2(mp4_src, export_dir / f"anim_{clip_name}.mp4")

        norm_events: list[dict[str, Any]] = []
        for ev in raw.get("events") or []:
            if not isinstance(ev, dict):
                continue
            ev_name = str(ev.get("name") or "").strip()
            if not ev_name:
                continue
            if "t_norm" in ev and ev["t_norm"] is not None:
                t_norm = float(ev["t_norm"])
            elif "t" in ev and ev["t"] is not None:
                t_norm = float(ev["t"])
            elif "t_sec" in ev and ev["t_sec"] is not None and duration_sec > 0:
                t_norm = float(ev["t_sec"]) / duration_sec
            else:
                t_norm = 0.0
            t_norm = max(0.0, min(1.0, t_norm))
            ev_entry: dict[str, Any] = {
                "name": ev_name,
                "t_norm": round(t_norm, 6),
                "socket": ev.get("socket", None),
                "payload": ev.get("payload", None),
            }
            if ev.get("t_sec") is not None:
                ev_entry["t_sec"] = round(float(ev["t_sec"]), 6)
            else:
                ev_entry["t_sec"] = round(t_norm * duration_sec, 6)
            norm_events.append(ev_entry)

        entries.append(
            {
                "name": clip_name,
                "index": clip_index,
                "duration_sec": duration_sec,
                "fps": fps,
                "frame_count": frame_count,
                "loop": loop,
                "root_motion": root_motion,
                "root_motion_bone": root_motion_bone,
                "root_motion_delta": rm_delta,
                "preview": preview_name,
                "events": norm_events,
            }
        )

    return entries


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
    anim_grp = parser.add_mutually_exclusive_group()
    anim_grp.add_argument(
        "--with-animations",
        action="store_true",
        help="Export merged animations from 06_animate/merged/animated.glb",
    )
    anim_grp.add_argument(
        "--no-animations",
        action="store_true",
        help="Force static/non-animated export even if 06_animate/ has passed",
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

    if args.with_animations and kind != "3d":
        print("error: --with-animations is only supported for 3d assets", file=sys.stderr)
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

    anim_check = _first_line(asset_dir / "06_animate" / "check.md")
    merged_glb = asset_dir / "06_animate" / "merged" / "animated.glb"
    export_anims = False
    if kind == "3d":
        if args.with_animations:
            if not args.force and not anim_check.lower().startswith("pass"):
                print(
                    f"error: 06_animate/check.md is '{anim_check or 'missing'}' "
                    "(must start with 'pass' when --with-animations is set without --force)",
                    file=sys.stderr,
                )
                return 1
            export_anims = True
        elif not args.no_animations:
            if anim_check.lower().startswith("pass") and merged_glb.is_file():
                export_anims = True

    if kind == "3d":
        src_artifact = merged_glb if export_anims else (asset_dir / "03_normalize" / "normalized.glb")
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

    ext_preview = metrics.get("extensions_preview")
    if not isinstance(ext_preview, dict):
        ext_preview = {}
    rig_ext = copy.deepcopy(ext_preview.get("rig", None))
    raw_sockets_ext = ext_preview.get("sockets", [])
    sockets_ext: list[dict[str, Any]] = (
        copy.deepcopy(raw_sockets_ext) if isinstance(raw_sockets_ext, list) else []
    )

    profile_data = _load_profile(profile, repo_root)
    socket_storage = str(
        profile_data.get("sockets_3d", {}).get("socket_storage", "manifest_and_gltf_empty")
    )
    if kind == "3d" and socket_storage == "manifest_only" and sockets_ext:
        _strip_socket_nodes_from_glb(dst_artifact)
        for sock in sockets_ext:
            if isinstance(sock, dict):
                sock["gltf_node"] = None

    animations_ext: list[dict[str, Any]] = []
    if export_anims:
        try:
            animations_ext = _build_anim_manifest_entries(asset_dir, export_dir)
        except Exception as exc:
            print(f"error: failed to build animation manifest entries: {exc}", file=sys.stderr)
            return 1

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
            "rig": rig_ext,
            "animations": animations_ext,
            "lods": [],
            "sockets": sockets_ext,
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

    if export_anims:
        tools_dir = str(Path(__file__).resolve().parent)
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import validate_gltf

        check_fn = getattr(validate_gltf, "check_anim_manifest_sync", None)
        if check_fn is None:
            print(
                "error: validate_gltf.check_anim_manifest_sync is not available "
                "(required for animated export sync validation)",
                file=sys.stderr,
            )
            return 1
        sync_res = check_fn(dst_artifact, manifest, profile_data, export_dir=export_dir)
        if not bool(sync_res.get("passed", False)):
            print(
                f"error: ANIM_MANIFEST_SYNC failed: {sync_res.get('message', sync_res)}",
                file=sys.stderr,
            )
            return 1

    manifest_path = export_dir / "manifest.json"
    manifest_text = json.dumps(manifest, indent=2) + "\n"
    if not manifest_path.is_file() or manifest_path.read_text(encoding="utf-8") != manifest_text:
        manifest_path.write_text(manifest_text, encoding="utf-8")

    print(f"Exported {asset_id} -> {export_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
