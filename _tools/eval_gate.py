#!/usr/bin/env python3
"""Evaluate Tier 1 (metrics.json) + Tier 2 (visual_eval.md) gate and write check.md.

Usage:
    python3 -I _tools/eval_gate.py <asset-dir-or-id> [--attempt N] [--override-pass]
    python3 -I _tools/eval_gate.py <asset-dir-or-id> --clip <name> [--attempt N] [--override-pass]
    python3 -I _tools/eval_gate.py <asset-dir-or-id> --merged [--force]
    python3 -I _tools/eval_gate.py --scene <scene-id-or-dir> [--attempt N] [--override-pass]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path


GEN_OWNED_RULES = {
    "MESH_NON_EMPTY",
    "MESH_LIMB_SEPARATION",
    "MESH_OPEN_BOUNDARY_SEAMS",
    "MESH_CLIPPING_INTERPENETRATION",
    "MESH_GEOMETRIC_DISTORTION_MANIFOLD",
    "MESH_FEATURE_PROMINENCE",
    "VISUAL_LIKENESS_MATCH",
    "RIG_SINGLE_SKIN",
    "RIG_BONE_BUDGET",
    "RIG_BONE_NAMES_RAYLIB",
    "RIG_ALL_PRIMITIVES_SKINNED",
    "RIG_HIERARCHY_VALID",
    "RIG_BONE_CONTAINMENT",
    "RIG_VOLUMETRIC_COVERAGE",
    "RIG_BILATERAL_BLEED",
    "RIG_STRESS_DEFORMATION",
    "RIG_HEAD_BONE_SPAN",
    "RIG_STRESS_CLIPPING",
    "SOCKET_SPEC_COMPLETE",
    "SOCKET_PARENT_EXISTS",
    "SOCKET_BOUNDS_SANITY",
}

BRIEF_OWNED_RULES: set[str] = set()

ANIM_AUTHOR_RULES = {
    "ANIM_CLIPS_VALID",
    "ANIM_TARGETS_VALID",
    "ANIM_SAMPLERS_CLEAN",
    "ANIM_BONE_SCALE_CLEAN",
    "ANIM_LOOP_CONTINUITY",
    "ANIM_FLOOR_CONTACT_SANITY",
    "ANIM_FOOT_SKATING",
    "ANIM_GROUND_PENETRATION",
    "ANIM_JERK_SMOOTHNESS",
    "ANIM_JOINT_LIMITS",
    "ANIM_GRIP_LOCK",
    "RIG_SINGLE_SKIN",
    "RIG_BONE_BUDGET",
    "RIG_BONE_NAMES_RAYLIB",
    "RIG_ALL_PRIMITIVES_SKINNED",
    "RIG_WEIGHT_LIMIT_4",
    "RIG_WEIGHT_NORMALIZED",
    "RIG_IBM_FINITE_AND_MATCH",
    "RIG_HIERARCHY_VALID",
    "RIG_BONE_SCALE_CLEAN",
    "SOCKET_SPEC_COMPLETE",
    "SOCKET_PARENT_EXISTS",
    "SOCKET_TRANSFORM_VALID",
    "SOCKET_BOUNDS_SANITY",
}


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def resolve_asset_dir(root: Path, target: str) -> Path | None:
    cand_assets = (root / "assets" / target).resolve()
    if cand_assets.is_dir() and ((cand_assets / "CONTEXT.md").is_file() or (cand_assets / "04_eval").is_dir()):
        return cand_assets
    cand_direct = Path(target).resolve()
    if cand_direct.is_dir() and ((cand_direct / "CONTEXT.md").is_file() or (cand_direct / "04_eval").is_dir()):
        return cand_direct
    return None


def resolve_scene_dir(root: Path, target: str) -> Path | None:
    cand_scenes = (root / "scenes" / target).resolve()
    if cand_scenes.is_dir() and (
        (cand_scenes / "CONTEXT.md").is_file()
        or (cand_scenes / "03_eval").is_dir()
        or (cand_scenes / "02_choreo").is_dir()
    ):
        return cand_scenes
    cand_direct = Path(target).resolve()
    if cand_direct.is_dir() and (
        (cand_direct / "CONTEXT.md").is_file()
        or (cand_direct / "03_eval").is_dir()
        or (cand_direct / "02_choreo").is_dir()
    ):
        return cand_direct
    return None


def _first_line(path: Path) -> str:
    if not path.is_file():
        return ""
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if s:
            return s
    return ""


def unquote(val: str) -> str:
    v = val.strip()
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


def parse_frontmatter(text: str) -> dict:
    if not text.startswith("---"):
        return {}
    end = text.find("\n---", 3)
    if end == -1:
        return {}
    raw = text[3:end].splitlines()
    data: dict = {}
    current_map: dict | None = None
    for line in raw:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if line.startswith((" ", "\t")) and current_map is not None:
            m = re.match(r"^\s+([A-Za-z0-9_.-]+)\s*:\s*(.*)$", line)
            if m:
                current_map[m.group(1)] = unquote(m.group(2))
            continue
        current_map = None
        m = re.match(r"^([A-Za-z0-9_.-]+)\s*:\s*(.*)$", line)
        if not m:
            continue
        key, val = m.group(1), m.group(2).strip()
        if val == "" or val.startswith("#"):
            nested: dict = {}
            data[key] = nested
            current_map = nested
        else:
            data[key] = unquote(val)
    return data


def load_max_iterations(root: Path, profile: str) -> int:
    profile_path = root / "_shared" / "profiles" / f"{profile}.toml"
    if profile_path.is_file():
        with profile_path.open("rb") as fh:
            data = tomllib.load(fh)
        return int(data.get("eval_thresholds", {}).get("max_iterations", 3))
    return 3


def _run_merged_gate(
    asset_dir: Path,
    asset_id: str,
    profile: str,
) -> int:
    anim_root = asset_dir / "06_animate"
    merged_dir = anim_root / "merged"
    metrics_path = merged_dir / "metrics.json"
    clips_meta_path = merged_dir / "clips_meta.json"
    check_path = anim_root / "check.md"

    failures: list[str] = []
    if not metrics_path.is_file():
        failures.append(f"missing {metrics_path.relative_to(asset_dir).as_posix()}")
    else:
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            failures.append(f"invalid JSON in merged/metrics.json ({exc})")
            metrics = {}
        if metrics and metrics.get("passed") is not True:
            failed_rules = [
                str(c.get("rule_id"))
                for c in metrics.get("checks", [])
                if isinstance(c, dict) and not c.get("passed")
            ]
            failures.append(
                f"merged deterministic failed ({', '.join(failed_rules) or 'unknown'})"
            )

    checked_clips: list[str] = []
    if not clips_meta_path.is_file():
        failures.append(f"missing {clips_meta_path.relative_to(asset_dir).as_posix()}")
    else:
        try:
            clips_meta = json.loads(clips_meta_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            failures.append(f"invalid JSON in merged/clips_meta.json ({exc})")
            clips_meta = {}
        raw_clips = clips_meta.get("clips") if isinstance(clips_meta, dict) else None
        if not isinstance(raw_clips, list) or len(raw_clips) == 0:
            failures.append("merged/clips_meta.json has no clips")
        else:
            unpassed: list[str] = []
            for entry in raw_clips:
                cname = str(entry.get("name") or "").strip() if isinstance(entry, dict) else ""
                if not cname:
                    unpassed.append("<unnamed>")
                    continue
                checked_clips.append(cname)
                c_check = anim_root / "clips" / cname / "check.md"
                first = _first_line(c_check).lower()
                if not first.startswith("pass"):
                    unpassed.append(f"{cname} ({first or 'missing'})")
            if unpassed:
                failures.append(f"unpassed clips: {', '.join(unpassed)}")

    passed = len(failures) == 0
    if passed:
        first_line = "pass"
        route_on_fail = "none"
    else:
        first_line = f"fail: 04_anim_export - {'; '.join(failures)}"
        route_on_fail = "04_anim_export"

    anim_root.mkdir(parents=True, exist_ok=True)
    check_body = [
        first_line,
        "",
        f"- asset: {asset_id}",
        f"- profile: {profile}",
        f"- mode: merged",
        f"- clips: {', '.join(checked_clips) if checked_clips else 'none'}",
        f"- route_on_fail: {route_on_fail}",
    ]
    check_path.write_text("\n".join(check_body) + "\n", encoding="utf-8", newline="\n")
    print(first_line)
    return 0 if passed else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run deterministic + visual evaluation gate for an asset, clip, merged export, or scene."
    )
    parser.add_argument(
        "asset",
        nargs="?",
        default=None,
        help="Asset directory path or asset ID under assets/ (required unless --scene is given)",
    )
    parser.add_argument("--clip", default=None, help="Clip name under assets/<id>/06_animate/clips/<clip>/")
    parser.add_argument(
        "--merged",
        action="store_true",
        help="Validate merged animation deliverables under assets/<id>/06_animate/merged/",
    )
    parser.add_argument("--scene", default=None, help="Scene ID or directory under scenes/<scene-id>/")
    parser.add_argument("--attempt", type=int, default=None, help="Explicit attempt number")
    parser.add_argument(
        "--override-pass",
        action="store_true",
        help="Override Tier 2 visual failure when Tier 1 deterministic checks pass",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Accepted for --merged compatibility",
    )
    args = parser.parse_args(argv)

    root = repo_root()

    if args.scene is not None and (args.clip is not None or args.merged):
        print("error: --scene cannot be combined with --clip or --merged", file=sys.stderr)
        return 1
    if args.clip is not None and args.merged:
        print("error: --clip and --merged are mutually exclusive", file=sys.stderr)
        return 1
    if args.scene is None and args.asset is None:
        print("error: provide an asset ID/path or --scene <scene-id>", file=sys.stderr)
        return 1

    if args.scene is not None:
        scene_dir = resolve_scene_dir(root, args.scene)
        if scene_dir is None:
            print(f"error: scene directory not found for '{args.scene}'", file=sys.stderr)
            return 1
        ctx_path = scene_dir / "CONTEXT.md"
        ctx_fm = parse_frontmatter(ctx_path.read_text(encoding="utf-8-sig")) if ctx_path.is_file() else {}
        target_id = str(ctx_fm.get("scene_id") or ctx_fm.get("id") or scene_dir.name)
        profile = str(ctx_fm.get("profile") or "default-lowpoly")
        max_iterations = load_max_iterations(root, profile)
        eval_dir = scene_dir / "03_eval"
        mode = "scene"
    else:
        asset_dir = resolve_asset_dir(root, str(args.asset))
        if asset_dir is None:
            print(f"error: asset directory not found for '{args.asset}'", file=sys.stderr)
            return 1
        ctx_path = asset_dir / "CONTEXT.md"
        ctx_fm = parse_frontmatter(ctx_path.read_text(encoding="utf-8-sig")) if ctx_path.is_file() else {}
        target_id = str(ctx_fm.get("id") or asset_dir.name)
        kind = str(ctx_fm.get("kind") or ("3d" if (asset_dir / "03_normalize").is_dir() else "2d"))
        profile = str(ctx_fm.get("profile") or "default-lowpoly")
        max_iterations = load_max_iterations(root, profile)

        if args.merged:
            return _run_merged_gate(asset_dir, target_id, profile)
        if args.clip is not None:
            eval_dir = asset_dir / "06_animate" / "clips" / args.clip
            mode = "clip"
        else:
            eval_dir = asset_dir / "04_eval"
            mode = "asset"

    metrics_path = eval_dir / "metrics.json"
    visual_path = eval_dir / "visual_eval.md"
    history_path = eval_dir / "history.jsonl"
    check_path = eval_dir / "check.md"

    if mode != "scene" and not metrics_path.is_file():
        print(f"error: missing {metrics_path}", file=sys.stderr)
        return 1
    if not visual_path.is_file():
        print(f"error: missing {visual_path}", file=sys.stderr)
        return 1

    deterministic_pass = True
    failed_rules: list[str] = []
    if metrics_path.is_file():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            print(f"error: invalid JSON in {metrics_path}: {exc}", file=sys.stderr)
            return 1
        deterministic_pass = metrics.get("passed") is True
        failed_rules = [
            str(c.get("rule_id"))
            for c in metrics.get("checks", [])
            if isinstance(c, dict) and not c.get("passed")
        ]
    elif mode == "scene":
        sm_path = scene_dir / "02_choreo" / "scene_manifest.json"
        if sm_path.is_file():
            try:
                sm_data = json.loads(sm_path.read_text(encoding="utf-8"))
                schema_path = root / "_shared" / "schemas" / "scene-manifest.schema.json"
                if schema_path.is_file():
                    try:
                        import jsonschema

                        schema = json.loads(schema_path.read_text(encoding="utf-8"))
                        jsonschema.validate(instance=sm_data, schema=schema)
                    except ImportError:
                        pass
            except Exception as exc:
                deterministic_pass = False
                failed_rules = [f"SCENE_MANIFEST_VALID ({exc})"]

    existing_attempts = 0
    if history_path.is_file():
        existing_attempts = sum(
            1
            for line in history_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.strip()
        )
    attempt = args.attempt if args.attempt is not None else existing_attempts + 1

    visual_fm = parse_frontmatter(visual_path.read_text(encoding="utf-8-sig"))
    visual_verdict = str(visual_fm.get("verdict", "")).strip().lower()
    visual_route = str(visual_fm.get("route_on_fail", "")).strip()
    criteria = visual_fm.get("criteria") if isinstance(visual_fm.get("criteria"), dict) else {}
    failed_criteria = [
        str(k) for k, v in criteria.items() if str(v).strip().lower() != "pass"
    ]
    visual_pass = (
        visual_verdict == "pass"
        and visual_route == "none"
        and bool(criteria)
        and len(failed_criteria) == 0
    )

    override = False
    if args.override_pass and deterministic_pass and not visual_pass:
        override = True
    elif args.override_pass and not deterministic_pass:
        print(
            "warning: --override-pass ignored because deterministic checks failed",
            file=sys.stderr,
        )

    final_pass = deterministic_pass and (visual_pass or override)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if final_pass:
        verdict = "pass"
        route_on_fail = "none"
        first_line = "pass"
    else:
        verdict = "fail"
        if not deterministic_pass:
            if mode == "clip":
                if any(rule in ANIM_AUTHOR_RULES for rule in failed_rules):
                    route_on_fail = "02_author"
                elif "ANIM_MANIFEST_SYNC" in failed_rules:
                    route_on_fail = "04_anim_export"
                else:
                    route_on_fail = "02_author"
            elif mode == "scene":
                if any("MANIFEST" in rule for rule in failed_rules):
                    route_on_fail = "04_anim_export"
                else:
                    route_on_fail = "02_choreo"
            else:
                if any(rule in BRIEF_OWNED_RULES for rule in failed_rules):
                    route_on_fail = "01_brief"
                elif any(rule in GEN_OWNED_RULES for rule in failed_rules):
                    route_on_fail = "02_generate"
                else:
                    route_on_fail = "03_normalize" if kind == "3d" else "03_process"
            summary = f"deterministic failed ({', '.join(failed_rules) or 'unknown'})"
        else:
            if mode == "clip":
                valid_routes = {"01_anim_brief", "02_author", "02_generate"}
                default_route = "02_author"
            elif mode == "scene":
                valid_routes = {"01_anim_brief", "02_choreo", "04_anim_export"}
                default_route = "02_choreo"
            else:
                valid_routes = {"01_brief", "02_generate", "03_normalize", "03_process"}
                default_route = "02_generate"
            route_on_fail = visual_route if visual_route in valid_routes else default_route
            reason_list = ", ".join(failed_criteria) or (visual_verdict or "invalid visual_eval.md")
            summary = f"visual failed ({reason_list})"

        if attempt >= max_iterations:
            first_line = f"fail: escalate - max iterations ({max_iterations}) reached"
        else:
            first_line = f"fail: {route_on_fail} - {summary}"

    history_entry = {
        "attempt": attempt,
        "timestamp": timestamp,
        "deterministic_pass": deterministic_pass,
        "visual_pass": visual_pass,
        "override": override,
        "verdict": verdict,
        "route_on_fail": route_on_fail,
    }
    eval_dir.mkdir(parents=True, exist_ok=True)
    with history_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(history_entry) + "\n")

    if override:
        cal_log = root / "evals" / "calibration_log.jsonl"
        cal_log.parent.mkdir(parents=True, exist_ok=True)
        cal_entry = {
            "timestamp": timestamp,
            "asset_id": target_id,
            "profile": profile,
            "attempt": attempt,
            "override": True,
            "failed_criteria": failed_criteria,
            "visual_route_on_fail": visual_route,
        }
        with cal_log.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(cal_entry) + "\n")

    id_label = "scene" if mode == "scene" else "asset"
    feedback_rel = None
    ticket_rel = None
    routing_rationale = None
    if mode == "asset":
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import eval_feedback  # noqa: E402

            asset_category = str(ctx_fm.get("category") or (metrics.get("category") if isinstance(metrics, dict) else "object"))
            fb_path, ticket_path, fb_payload = eval_feedback.emit_from_asset_dir(
                asset_dir,
                asset_id=target_id,
                category=asset_category,
                profile=profile,
                attempt=attempt,
                passed=final_pass,
                route_on_fail=route_on_fail,
                kind=kind,
                discovered_at_stage="04_eval",
                metrics=metrics if isinstance(metrics, dict) else None,
                failed_visual_criteria=failed_criteria,
                visual_route_hint=visual_route if (not final_pass and not visual_pass) else None,
                root=root,
                dispatch_ticket=True,
            )
            feedback_rel = fb_path.relative_to(asset_dir).as_posix()
            if ticket_path is not None:
                ticket_rel = ticket_path.relative_to(asset_dir).as_posix()
            # Keep eval_gate's route_on_fail & check.md 100% unified with the Root-Cause Decision Engine!
            if not final_pass and fb_payload.get("route_on_fail") in ("01_brief", "02_generate", "03_normalize", "03_process"):
                route_on_fail = str(fb_payload["route_on_fail"])
                if attempt < max_iterations:
                    first_line = f"fail: {route_on_fail} - {summary}"
                rd = fb_payload.get("routing_decision") or {}
                if rd.get("escalated_upstream"):
                    routing_rationale = str(rd.get("rationale") or "")
        except Exception as exc:
            print(f"warning: failed to emit feedback_loop.json: {exc}", file=sys.stderr)

    check_body = [
        first_line,
        "",
        f"- {id_label}: {target_id}",
        f"- attempt: {attempt}/{max_iterations}",
        f"- deterministic_pass: {str(deterministic_pass).lower()}",
        f"- visual_pass: {str(visual_pass).lower()}",
        f"- override: {str(override).lower()}",
        f"- route_on_fail: {route_on_fail}",
    ]
    if feedback_rel:
        check_body.append(f"- feedback_json: {feedback_rel}")
    if ticket_rel:
        check_body.append(f"- kitchen_ticket: {ticket_rel}")
    if routing_rationale:
        check_body.append(f"- routing_decision: {routing_rationale}")
    if mode == "clip":
        check_body.insert(3, f"- clip: {args.clip}")
    check_path.write_text("\n".join(check_body) + "\n", encoding="utf-8", newline="\n")
    print(first_line)
    return 0 if final_pass else 1


if __name__ == "__main__":
    sys.exit(main())
