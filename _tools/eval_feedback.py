#!/usr/bin/env python3
"""Structured JSON evaluation feedback loop & programmatic prompt-modifier engine.

Emits structured JSON feedback (`04_eval/feedback_loop.json`) whenever deterministic
or visual evals run, and programmatically consumes prior failure logs to build
modified prompts, negative constraints, and generation parameter overrides for the
subsequent static 3D generation / sculpting / rigging pass.

Usage:
    # Emit 04_eval/feedback_loop.json from an asset's metrics.json + visual_eval.md
    python3 -I _tools/eval_feedback.py emit <asset-id-or-dir> [--attempt N]

    # Programmatically apply feedback_loop.json to a base prompt for next generation pass
    python3 -I _tools/eval_feedback.py apply --feedback assets/<id>/04_eval/feedback_loop.json \
        --prompt "Hero samurai character in A-pose" [--out assets/<id>/02_generate/applied_feedback.json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# Deterministic mapping from rule IDs / visual criteria -> prompt & repair modifiers
RULE_FEEDBACK_MAP: dict[str, dict[str, Any]] = {
    "MESH_CLIPPING_INTERPENETRATION": {
        "positive": "clean non-intersecting sub-meshes with clear clearance between hair strands, face, accessories, and limbs",
        "negative": "hair clipping into face, intersecting sub-meshes, self-intersecting polygons, limbs penetrating torso",
        "actions": ["carve_clipping_clearance", "separate_hair_and_head_volumes"],
        "overrides": {"carve_clipping_clearance": True},
    },
    "MESH_GEOMETRIC_DISTORTION_MANIFOLD": {
        "positive": "watertight closed manifold topology with uniform quad-dominant density, zero non-manifold edges, zero open collar/neck seams, and zero stretched sliver triangles",
        "negative": "non-manifold edges, open holes, unclosed neck seam, stretched sliver triangles, geometric distortion",
        "actions": ["remesh_watertight", "weld_open_seams", "relax_sliver_triangles"],
        "overrides": {"remesh_watertight": True, "octree_resolution": 384},
    },
    "MESH_ORIENTATION_ALIGNMENT": {
        "positive": "strictly upright +Y up, front-facing +Z forward, centered bottom-center pivot at y=0, and clean bilateral X symmetry",
        "negative": "sideways rotated model, backwards facing -Z, lying flat Z-up, tilted off-axis orientation",
        "actions": ["reorient_plus_z", "center_bottom_pivot"],
        "overrides": {"yaw_deg": 0},
    },
    "MESH_FEATURE_PROMINENCE": {
        "positive": "crisp sculpted silhouette and prominent surface detail: sharply defined facial anatomy (brow ridge, nose bridge, lips, jawline), distinct separated hair clumps, and clean hard-surface bevels",
        "negative": "melted featureless surface, blobby primitive silhouette, smooth helmet hair, flat washed-out face",
        "actions": ["boost_face_detail_pass", "increase_sculpt_resolution"],
        "overrides": {"boost_face_detail_pass": True, "octree_resolution": 416},
    },
    "MESH_LIMB_SEPARATION": {
        "positive": "wide clean neutral A-pose with clear daylight gap between inner thighs, arms angled 35-45 degrees clear of torso, and distinct separated fingers",
        "negative": "fused inner thighs, crotch webbing, arms fused to torso, mitten hands",
        "actions": ["carve_thigh_gap", "enforce_a_pose_clearance"],
        "overrides": {"carve_clipping_clearance": True},
    },
    "MESH_OPEN_BOUNDARY_SEAMS": {
        "positive": "fully stitched closed surface across neck, shoulders, wrists, and hems with zero open boundary holes",
        "negative": "open neck hole, disconnected head collar, torn boundary edges",
        "actions": ["remesh_watertight", "weld_open_seams"],
        "overrides": {"remesh_watertight": True},
    },
    "MESH_HYGIENE_DEGENERATE": {
        "positive": "clean well-formed triangles with zero degenerate zero-area faces and zero loose floating vertices",
        "negative": "degenerate triangles, floating disconnected vertices, mesh artifacts",
        "actions": ["cleanup_degenerate_faces"],
        "overrides": {"remesh_watertight": True},
    },
    "MESH_HYGIENE_NORMALS": {
        "positive": "consistent outward-facing surface normals with zero inverted backfaces",
        "negative": "inverted normals, inside-out faces, flipped winding",
        "actions": ["recalculate_outward_normals"],
        "overrides": {},
    },
    "TEX_FACE_TEXEL_RATIO": {
        "positive": "high-resolution dedicated head/face UV island allocation (>= 2.5x texel density vs body) with crisp eyes, brows, and facial details",
        "negative": "blurry low-res face texture, smeared facial features",
        "actions": ["boost_face_detail_pass", "repack_face_uv_priority"],
        "overrides": {"boost_face_detail_pass": True},
    },
    "TEX_SKIN_TONE_COHESION": {
        "positive": "consistent matching skin tone across face, neck, shoulders, and hands with smooth tonal transitions",
        "negative": "mismatched head vs body skin color, harsh neck color seam",
        "actions": ["match_head_body_skin_tone"],
        "overrides": {},
    },
    "TEX_ALBEDO_DELIGHT": {
        "positive": "evenly lit delighted PBR albedo texture without harsh baked directional shadows or clipped specular highlights",
        "negative": "baked harsh shadows, blown-out highlights, blotchy shaded albedo",
        "actions": ["delight_albedo_texture"],
        "overrides": {},
    },
    "RIG_BONE_CONTAINMENT": {
        "positive": "canonical anatomical limb placement so skeleton joints stay fully centered inside torso, neck, arms, hands, and legs",
        "negative": "protruding joints, misaligned limb proportions, floating skeleton",
        "actions": ["refit_skeleton_landmarks", "rerun_skin_weights"],
        "overrides": {"rerun_skin_weights": True},
    },
    "RIG_VOLUMETRIC_COVERAGE": {
        "positive": "balanced full-body limb and extremity proportions covered cleanly by the target rig archetype",
        "negative": "unrigged dangling geometry, extreme disproportion",
        "actions": ["refit_skeleton_landmarks", "rerun_skin_weights"],
        "overrides": {"rerun_skin_weights": True},
    },
    "RIG_BILATERAL_BLEED": {
        "positive": "cleanly separated left and right legs and arms so bilateral skin weights stay isolated per limb",
        "negative": "cross-leg skinning bleed, fused trousers, asymmetric limbs",
        "actions": ["carve_clipping_clearance", "rerun_skin_weights"],
        "overrides": {"carve_clipping_clearance": True, "rerun_skin_weights": True},
    },
    "RIG_STRESS_DEFORMATION": {
        "positive": "even edge-loop topology around shoulders, elbows, hips, and knees for clean deformation under rigging",
        "negative": "pinched joint loops, spiky weight tearing, collapsed limb volume",
        "actions": ["retopo_joint_loops", "rerun_skin_weights"],
        "overrides": {"rerun_skin_weights": True},
    },
    "SILHOUETTE_MATCH": {
        "positive": "faithful primary and secondary silhouette matching the approved brief and reference turnarounds from front, side, back, and 3/4 views",
        "negative": "generic silhouette, blob proportions, off-model shape language",
        "actions": ["regenerate_silhouette_from_ref"],
        "overrides": {"octree_resolution": 384},
    },
    "PROPORTIONS_AND_SCALE": {
        "positive": "accurate anatomical and physical part proportions matching target meters and head-to-body ratios",
        "negative": "skewed proportions, oversized head, stubby limbs, wrong scale",
        "actions": ["enforce_target_proportions"],
        "overrides": {},
    },
    "STYLE_AND_INSPO_MATCH": {
        "positive": "high-fidelity likeness to supplied reference images including crisp facial geometry, hair silhouette, and material detail",
        "negative": "off-model face, mismatched style, smooth generic sculpt",
        "actions": ["boost_face_detail_pass"],
        "overrides": {"boost_face_detail_pass": True},
    },
    "MATERIAL_READABILITY": {
        "positive": "distinct PBR roughness and metallic separation across skin, hair, cloth, leather, wood, and metal with crisp seam-free textures",
        "negative": "uniform plastic sheen, smeared UV seams, splotchy shoulder textures",
        "actions": ["repaint_clean_pbr_materials"],
        "overrides": {},
    },
    "ZERO_VISUAL_DEFECTS": {
        "positive": "clean artifact-free sculpted surface with smooth shading, zero poking under-meshes, zero clipping, and zero floating fragments",
        "negative": "mesh clipping, poking inner mesh, floating fragments, shading blotches",
        "actions": ["carve_clipping_clearance", "remesh_watertight"],
        "overrides": {"carve_clipping_clearance": True, "remesh_watertight": True},
    },
    "RIG_ALIGNMENT": {
        "positive": "canonical rest pose alignment with joints centered inside limbs and head/neck aligned upright along +Y",
        "negative": "twisted neck bone, offset shoulder joints, backward folded head",
        "actions": ["refit_skeleton_landmarks", "rerun_skin_weights"],
        "overrides": {"rerun_skin_weights": True},
    },
    "DEFORMATION_CLEANLINESS": {
        "positive": "smooth skin weights across shoulders, elbows, hips, knees, and neck with zero pinching or tearing",
        "negative": "candy-wrapper twisting, armpit webbing, torn neck seam",
        "actions": ["rerun_skin_weights"],
        "overrides": {"rerun_skin_weights": True},
    },
    "SOCKET_PLACEMENT_AND_ORIENTATION": {
        "positive": "clean contact surfaces for grip, mount, and snap sockets aligned to +Y up / +Z forward",
        "negative": "misaligned socket surface, obstructed grip area",
        "actions": ["realign_socket_transforms"],
        "overrides": {},
    },
}


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_profile_generation_config(
    root: Path,
    profile_name: str,
    category: str,
) -> dict[str, Any]:
    """Load [generation_profiles.<category>] from _shared/profiles/<profile>.toml."""
    profile_path = root / "_shared" / "profiles" / f"{profile_name}.toml"
    if not profile_path.is_file():
        return {}
    with profile_path.open("rb") as fh:
        data = tomllib.load(fh)
    gen_profiles = data.get("generation_profiles", {})
    cat_key = "object" if category == "prop" else category
    return dict(gen_profiles.get(cat_key) or gen_profiles.get(category) or {})


def _dedupe_preserve(items: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        s = item.strip()
        if s and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out


def _extract_brief_prompt_body(prompt_path: Path) -> str:
    if not prompt_path.is_file():
        return ""
    text = prompt_path.read_text(encoding="utf-8-sig", errors="replace").strip()
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            text = text[end + 4 :].strip()
    # Keep concise single-paragraph prompt text (strip markdown heading markers)
    lines = [re.sub(r"^#+\s*", "", ln).strip() for ln in text.splitlines() if ln.strip()]
    return " ".join(lines[:6])


def build_feedback_payload(
    *,
    asset_id: str,
    category: str,
    profile: str,
    attempt: int,
    passed: bool,
    route_on_fail: str,
    metrics: dict[str, Any] | None = None,
    failed_visual_criteria: list[str] | None = None,
    visual_notes: str = "",
    base_prompt: str = "",
    root: Path | None = None,
) -> dict[str, Any]:
    """Build schema-valid structured JSON feedback payload from eval results."""
    r_root = root or repo_root()
    gen_cfg = load_profile_generation_config(r_root, profile, category)

    failed_rules: list[dict[str, Any]] = []
    positive_additions: list[str] = []
    negative_additions: list[str] = []
    repair_actions: list[str] = []
    overrides: dict[str, Any] = {
        "octree_resolution": gen_cfg.get("sculpt_resolution"),
        "face_count": gen_cfg.get("target_faces"),
        "yaw_deg": None,
        "remesh_watertight": False,
        "carve_clipping_clearance": False,
        "boost_face_detail_pass": False,
        "rerun_skin_weights": False,
    }

    # Include baseline profile-level constraints when failing so retries preserve profile fidelity
    if not passed:
        for pm in gen_cfg.get("prompt_modifiers") or []:
            positive_additions.append(str(pm))
        for nm in gen_cfg.get("negative_modifiers") or []:
            negative_additions.append(str(nm))

    # 1. Deterministic failures from metrics.json
    if isinstance(metrics, dict):
        for chk in metrics.get("checks") or []:
            if not isinstance(chk, dict) or chk.get("passed") is True:
                continue
            rid = str(chk.get("rule_id") or "UNKNOWN_RULE")
            failed_rules.append(
                {
                    "rule_id": rid,
                    "source": "deterministic",
                    "severity": "hard",
                    "message": str(chk.get("message") or ""),
                    "actual": chk.get("actual"),
                    "limit": chk.get("limit"),
                }
            )
            spec = RULE_FEEDBACK_MAP.get(rid)
            if spec:
                positive_additions.append(spec["positive"])
                negative_additions.append(spec["negative"])
                repair_actions.extend(spec.get("actions") or [])
                for k, v in (spec.get("overrides") or {}).items():
                    if isinstance(v, bool):
                        overrides[k] = bool(overrides.get(k, False) or v)
                    elif k == "octree_resolution" and v is not None:
                        cur = overrides.get("octree_resolution")
                        overrides[k] = max(int(cur or 0), int(v))
                    elif v is not None:
                        overrides[k] = v
            else:
                positive_additions.append(f"strictly satisfy deterministic gate {rid}: {chk.get('message', '')}")
                repair_actions.append(f"fix_{rid.lower()}")

    # 2. Visual judge failures from visual_eval.md
    for crit in failed_visual_criteria or []:
        cid = str(crit).strip()
        if not cid:
            continue
        failed_rules.append(
            {
                "rule_id": cid,
                "source": "visual",
                "severity": "hard",
                "message": visual_notes.strip() or f"Vision Judge marked {cid} as fail",
                "actual": "fail",
                "limit": "pass",
            }
        )
        spec = RULE_FEEDBACK_MAP.get(cid)
        if spec:
            positive_additions.append(spec["positive"])
            negative_additions.append(spec["negative"])
            repair_actions.extend(spec.get("actions") or [])
            for k, v in (spec.get("overrides") or {}).items():
                if isinstance(v, bool):
                    overrides[k] = bool(overrides.get(k, False) or v)
                elif k == "octree_resolution" and v is not None:
                    cur = overrides.get("octree_resolution")
                    overrides[k] = max(int(cur or 0), int(v))
                elif v is not None:
                    overrides[k] = v
        else:
            positive_additions.append(f"resolve visual defect for {cid}")
            repair_actions.append(f"fix_{cid.lower()}")

    positive_additions = _dedupe_preserve(positive_additions)
    negative_additions = _dedupe_preserve(negative_additions)
    repair_actions = _dedupe_preserve(repair_actions)

    compiled_parts: list[str] = []
    if base_prompt.strip():
        compiled_parts.append(base_prompt.strip())
    if positive_additions:
        compiled_parts.append("REQUIRED FIXES: " + "; ".join(positive_additions) + ".")
    if negative_additions:
        compiled_parts.append("AVOID: " + "; ".join(negative_additions) + ".")
    compiled_prompt = " ".join(compiled_parts).strip()

    return {
        "schema_version": "1.0.0",
        "asset_id": asset_id,
        "category": category,
        "profile": profile,
        "attempt": int(max(1, attempt)),
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "passed": bool(passed),
        "route_on_fail": str(route_on_fail),
        "failed_rules": failed_rules,
        "prompt_modifiers": {
            "positive_additions": positive_additions,
            "negative_additions": negative_additions,
            "geometry_repair_actions": repair_actions,
            "compiled_prompt": compiled_prompt,
        },
        "generation_overrides": overrides,
    }


def write_feedback_json(
    eval_dir: Path,
    payload: dict[str, Any],
    *,
    filename: str = "feedback_loop.json",
) -> Path:
    """Persist structured feedback_loop.json and append compact audit line to feedback_history.jsonl."""
    eval_dir.mkdir(parents=True, exist_ok=True)
    out_path = eval_dir / filename
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")

    hist_path = eval_dir / "feedback_history.jsonl"
    summary = {
        "attempt": payload.get("attempt"),
        "timestamp": payload.get("timestamp"),
        "passed": payload.get("passed"),
        "route_on_fail": payload.get("route_on_fail"),
        "failed_rule_ids": [r.get("rule_id") for r in payload.get("failed_rules") or []],
        "geometry_repair_actions": (payload.get("prompt_modifiers") or {}).get("geometry_repair_actions") or [],
    }
    with hist_path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(summary) + "\n")
    return out_path


def consume_feedback_for_prompt(
    base_prompt: str,
    feedback_path: Path,
    *,
    profile_name: str | None = None,
    category: str | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Programmatically consume feedback_loop.json and merge modifiers into a generation prompt."""
    fb = json.loads(feedback_path.read_text(encoding="utf-8"))
    r_root = root or repo_root()
    eff_profile = str(profile_name or fb.get("profile") or "default-lowpoly")
    eff_category = str(category or fb.get("category") or "object")
    gen_cfg = load_profile_generation_config(r_root, eff_profile, eff_category)

    pm = fb.get("prompt_modifiers") or {}
    pos = _dedupe_preserve(
        [str(x) for x in (gen_cfg.get("prompt_modifiers") or [])]
        + [str(x) for x in (pm.get("positive_additions") or [])]
    )
    neg = _dedupe_preserve(
        [str(x) for x in (gen_cfg.get("negative_modifiers") or [])]
        + [str(x) for x in (pm.get("negative_additions") or [])]
    )
    actions = _dedupe_preserve([str(x) for x in (pm.get("geometry_repair_actions") or [])])
    overrides = dict(fb.get("generation_overrides") or {})

    parts: list[str] = []
    if base_prompt.strip():
        parts.append(base_prompt.strip())
    if pos:
        parts.append("GENERATION CONSTRAINTS: " + "; ".join(pos) + ".")
    if neg:
        parts.append("NEGATIVE CONSTRAINTS: " + "; ".join(neg) + ".")

    return {
        "schema_version": "1.0.0",
        "source_feedback_file": str(feedback_path),
        "asset_id": fb.get("asset_id"),
        "profile": eff_profile,
        "category": eff_category,
        "prior_attempt": fb.get("attempt"),
        "prior_passed": fb.get("passed"),
        "applied_rule_ids": [r.get("rule_id") for r in fb.get("failed_rules") or []],
        "positive_additions": pos,
        "negative_additions": neg,
        "geometry_repair_actions": actions,
        "generation_overrides": overrides,
        "compiled_prompt": " ".join(parts).strip(),
        "negative_prompt": ", ".join(neg),
    }


def emit_from_asset_dir(
    asset_dir: Path,
    *,
    asset_id: str,
    category: str,
    profile: str,
    attempt: int,
    passed: bool,
    route_on_fail: str,
    metrics: dict[str, Any] | None = None,
    failed_visual_criteria: list[str] | None = None,
    visual_notes: str = "",
    root: Path | None = None,
) -> Path:
    """Convenience helper invoked by eval_gate.py and training/generation loops."""
    base_prompt = _extract_brief_prompt_body(asset_dir / "01_brief" / "prompt.md")
    payload = build_feedback_payload(
        asset_id=asset_id,
        category=category,
        profile=profile,
        attempt=attempt,
        passed=passed,
        route_on_fail=route_on_fail,
        metrics=metrics,
        failed_visual_criteria=failed_visual_criteria,
        visual_notes=visual_notes,
        base_prompt=base_prompt,
        root=root,
    )
    return write_feedback_json(asset_dir / "04_eval", payload)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Emit or consume structured JSON eval feedback prompt modifiers."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_emit = sub.add_parser("emit", help="Emit 04_eval/feedback_loop.json from an asset directory")
    p_emit.add_argument("asset", help="Asset ID under assets/ or asset directory path")
    p_emit.add_argument("--attempt", type=int, default=1)
    p_emit.add_argument("--profile", default=None)
    p_emit.add_argument("--category", default=None)
    p_emit.add_argument("--route-on-fail", default="02_generate")

    p_apply = sub.add_parser("apply", help="Consume feedback_loop.json into prompt modifiers")
    p_apply.add_argument("--feedback", type=Path, required=True, help="Path to feedback_loop.json")
    p_apply.add_argument("--prompt", required=True, help="Base prompt text or path to prompt.md")
    p_apply.add_argument("--profile", default=None)
    p_apply.add_argument("--category", default=None)
    p_apply.add_argument("--out", type=Path, default=None, help="Optional output JSON path")

    args = parser.parse_args(argv)
    root = repo_root()

    if args.cmd == "emit":
        cand = root / "assets" / args.asset
        asset_dir = cand if cand.is_dir() else Path(args.asset).resolve()
        metrics_path = asset_dir / "04_eval" / "metrics.json"
        if not metrics_path.is_file():
            print(f"error: missing {metrics_path}", file=sys.stderr)
            return 1
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        asset_id = str(metrics.get("asset_id") or asset_dir.name)
        category = str(args.category or metrics.get("category") or "object")
        profile = str(args.profile or metrics.get("profile") or "default-lowpoly")
        passed = bool(metrics.get("passed"))
        out = emit_from_asset_dir(
            asset_dir,
            asset_id=asset_id,
            category=category,
            profile=profile,
            attempt=args.attempt,
            passed=passed,
            route_on_fail="none" if passed else args.route_on_fail,
            metrics=metrics,
            root=root,
        )
        print(out)
        return 0

    if args.cmd == "apply":
        if not args.feedback.is_file():
            print(f"error: feedback file not found: {args.feedback}", file=sys.stderr)
            return 1
        p_cand = Path(args.prompt)
        base_prompt = _extract_brief_prompt_body(p_cand) if p_cand.is_file() else args.prompt
        applied = consume_feedback_for_prompt(
            base_prompt,
            args.feedback,
            profile_name=args.profile,
            category=args.category,
            root=root,
        )
        payload = json.dumps(applied, indent=2) + "\n"
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(payload, encoding="utf-8", newline="\n")
        else:
            print(payload)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
