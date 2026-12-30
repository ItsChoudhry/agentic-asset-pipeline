#!/usr/bin/env python3
"""Scaffold a new 3D animation clip directory under assets/<id>/06_animate/clips/<clip>/.

Usage:
    python3 -I _tools/new_animation.py <asset-id> --clip <name>
        [--ref <path>] [--loop] [--fps 30] [--duration 1.0] [--preset <preset>] [--force]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shutil
import sys
import tomllib
from pathlib import Path

ASSET_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
CLIP_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")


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


def load_profile(root: Path, profile: str) -> dict:
    profile_path = root / "_shared" / "profiles" / f"{profile}.toml"
    if not profile_path.is_file():
        return {}
    with profile_path.open("rb") as fh:
        return tomllib.load(fh)


def load_motion_presets(root: Path):
    presets_path = root / "_tools" / "motion_presets.py"
    if not presets_path.is_file():
        raise FileNotFoundError(f"Missing motion preset generator: {presets_path}")
    spec = importlib.util.spec_from_file_location("motion_presets", presets_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {presets_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Scaffold a 3D animation clip under assets/<id>/06_animate/clips/<clip>/."
    )
    parser.add_argument("asset_id", help="Existing 3D asset ID under assets/")
    parser.add_argument(
        "--clip",
        required=True,
        help="Clip name in ASCII snake_case (1..31 bytes, ^[a-z0-9][a-z0-9_]*$)",
    )
    parser.add_argument(
        "--ref",
        default="",
        help="Optional reference GIF/video/pose-sheet path to copy into ref/",
    )
    parser.add_argument("--loop", action="store_true", help="Mark clip as looping")
    parser.add_argument("--fps", type=int, default=30, help="Clip FPS (default: 30)")
    parser.add_argument(
        "--duration", type=float, default=1.0, help="Clip duration in seconds (default: 1.0)"
    )
    parser.add_argument(
        "--preset",
        default="",
        help="Optional preset name from _tools/motion_presets.py to seed motion_plan.json",
    )
    parser.add_argument(
        "--force", action="store_true", help="Overwrite existing clip directory if present"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = repo_root()

    if not ASSET_ID_RE.match(args.asset_id):
        print(
            f"error: invalid asset-id '{args.asset_id}': must match {ASSET_ID_RE.pattern}",
            file=sys.stderr,
        )
        return 1

    asset_dir = root / "assets" / args.asset_id
    ctx_path = asset_dir / "CONTEXT.md"
    if not ctx_path.is_file():
        print(f"error: missing asset CONTEXT.md: {ctx_path}", file=sys.stderr)
        return 1

    front, _ = split_frontmatter(ctx_path.read_text(encoding="utf-8-sig", errors="replace"))
    kind = fm_field(front, "kind")
    if kind != "3d":
        print(
            f"error: asset '{args.asset_id}' has kind='{kind}', expected '3d'",
            file=sys.stderr,
        )
        return 1

    profile = fm_field(front, "profile") or "default-lowpoly"
    rig_archetype = fm_field(front, "rig_archetype") or "none"
    profile_data = load_profile(root, profile)
    anim_cfg = profile_data.get("animations_3d", {})
    max_clip_len = int(anim_cfg.get("max_clip_name_len", 31))

    clip = args.clip.strip()
    if not CLIP_NAME_RE.match(clip):
        print(
            f"error: invalid clip name '{clip}': must match {CLIP_NAME_RE.pattern}",
            file=sys.stderr,
        )
        return 1
    try:
        clip_bytes = clip.encode("ascii")
    except UnicodeEncodeError:
        print(f"error: clip name '{clip}' must be ASCII", file=sys.stderr)
        return 1
    if not (1 <= len(clip_bytes) <= max_clip_len):
        print(
            f"error: clip name '{clip}' length {len(clip_bytes)} exceeds 1..{max_clip_len} bytes",
            file=sys.stderr,
        )
        return 1

    if args.fps <= 0:
        print(f"error: --fps must be > 0 (got {args.fps})", file=sys.stderr)
        return 1
    allowed_fps = anim_cfg.get("allowed_fps")
    if allowed_fps and args.fps not in [int(x) for x in allowed_fps]:
        print(
            f"error: --fps {args.fps} not in profile '{profile}' allowed_fps {allowed_fps}",
            file=sys.stderr,
        )
        return 1

    min_dur = float(anim_cfg.get("min_duration_sec", 0.05))
    max_dur = float(anim_cfg.get("max_duration_sec", 30.0))
    if not (min_dur <= args.duration <= max_dur):
        print(
            f"error: --duration {args.duration} out of profile '{profile}' range [{min_dur}, {max_dur}]",
            file=sys.stderr,
        )
        return 1

    ref_src: Path | None = None
    if args.ref:
        cand = Path(args.ref)
        if not cand.is_absolute():
            cand = (Path.cwd() / cand) if (Path.cwd() / cand).is_file() else (root / cand)
        if not cand.is_file():
            print(f"error: reference file not found: {args.ref}", file=sys.stderr)
            return 1
        ref_src = cand.resolve()

    preset_plan: dict | None = None
    if args.preset:
        try:
            presets_mod = load_motion_presets(root)
            preset_plan = presets_mod.generate_motion_plan(
                preset_name=args.preset,
                clip_name=clip,
                duration_sec=float(args.duration),
                fps=int(args.fps),
                loop=True if args.loop else None,
            )
        except Exception as exc:
            print(f"error: failed to generate preset '{args.preset}': {exc}", file=sys.stderr)
            return 1

    anim_root = asset_dir / "06_animate"
    clip_dir = anim_root / "clips" / clip
    if clip_dir.exists():
        if not args.force:
            print(
                f"error: clip directory already exists: {clip_dir} (use --force to overwrite)",
                file=sys.stderr,
            )
            return 1
        shutil.rmtree(clip_dir)

    ref_dir = clip_dir / "ref"
    ref_dir.mkdir(parents=True, exist_ok=True)
    (anim_root / "merged").mkdir(parents=True, exist_ok=True)

    copied_ref_name = ""
    if ref_src is not None:
        dst_ref = ref_dir / ref_src.name
        shutil.copy2(ref_src, dst_ref)
        copied_ref_name = ref_src.name

    effective_loop = (
        bool(preset_plan.get("loop")) if preset_plan is not None and not args.loop else bool(args.loop)
    )

    if preset_plan is not None:
        (clip_dir / "motion_plan.json").write_text(
            json.dumps(preset_plan, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

    brief_lines = [
        "---",
        f"clip_name: {clip}",
        f"asset_id: {args.asset_id}",
        f"archetype: {rig_archetype}",
        f"duration_sec: {float(args.duration)}",
        f"fps: {int(args.fps)}",
        f"loop: {str(effective_loop).lower()}",
        "root_motion: false",
        f"preset: {json.dumps(args.preset)}",
        f"ref_file: {json.dumps(copied_ref_name)}",
        "---",
        "",
        f"# Animation Clip Brief: {args.asset_id} / {clip}",
        "",
        "## Intent & Timing",
        "",
        f"- Clip `{clip}` (`{float(args.duration)}s` @ `{int(args.fps)} fps`, `loop={str(effective_loop).lower()}`).",
        f"- Target rig archetype: `{rig_archetype}`.",
        "",
        "## Key Beats & Pose Notes",
        "",
        "- `t=0.00`: Initial contact / anticipation pose.",
        "- `t=0.50`: Primary apex / strike / midpoint pose.",
        "- `t=1.00`: Follow-through / loop closure pose.",
        "",
        "## Events & Secondary Motion",
        "",
        "- Events (`events[]`): none specified yet.",
        "- Secondary chains: preserve rest length and periodic loop closure when `loop=true`.",
        "",
        "## Reference Notes",
        "",
        f"- Reference file in `ref/`: `{copied_ref_name or 'none'}`",
        "",
    ]
    (clip_dir / "brief.md").write_text("\n".join(brief_lines), encoding="utf-8", newline="\n")
    (clip_dir / "check.md").write_text(
        "pending: brief scaffolded; awaiting 03_anim_eval\n", encoding="utf-8", newline="\n"
    )

    rel_clip = clip_dir.relative_to(root).as_posix()
    print(f"created {rel_clip} (fps={args.fps}, duration={args.duration}s, loop={effective_loop})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
