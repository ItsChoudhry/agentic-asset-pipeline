#!/usr/bin/env python3
"""Structured JSON evaluation feedback loop & Upstream Root-Cause Decision Engine.

Whenever a failure is discovered at `04_eval` (or mid-pipeline at `03_normalize`),
this module:
  1. Diagnoses the true **root-cause stage** (`01_brief`, `02_generate`, or `03_normalize`),
     including late-discovered upstream defects and automatic repeat-failure escalation
     (`03_normalize` repeat -> `02_generate`; `02_generate` repeat on silhouette/clipping/
     feature/likeness -> `01_brief`).
  2. Emits `04_eval/feedback_loop.json` with an explicit auditable `routing_decision`.
  3. Sends `(target_asset + kitchen_ticket.json)` directly back into that owning stage
     so the stage redoes its own step cleanly and flows back down the normal 5-stage line.

Usage:
    python3 -I _tools/eval_feedback.py emit <asset-id-or-dir> [--attempt N] [--discovered-at 04_eval]
    python3 -I _tools/eval_feedback.py apply --feedback assets/<id>/02_generate/kitchen_ticket.json \
        --prompt assets/<id>/01_brief/prompt.md [--out assets/<id>/02_generate/applied_feedback.json]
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


STAGE_PRIORITY = ("01_brief", "02_generate", "03_normalize", "03_process")

# Rules whose repeated failure in 02_generate indicates the upstream 01_brief concept/prompt is the true culprit
BRIEF_ESCALATABLE_RULES = {
    "MESH_CLIPPING_INTERPENETRATION",
    "MESH_LIMB_SEPARATION",
    "MESH_FEATURE_PROMINENCE",
    "SILHOUETTE_MATCH",
    "PROPORTIONS_AND_SCALE",
    "STYLE_AND_INSPO_MATCH",
    "VISUAL_LIKENESS_MATCH",
    "ZERO_VISUAL_DEFECTS",
    "RIG_BILATERAL_BLEED",
}

RULE_FEEDBACK_MAP: dict[str, dict[str, Any]] = {
    "MESH_CLIPPING_INTERPENETRATION": {
        "stage": "02_generate",
        "positive": "clean non-intersecting sub-meshes with clear clearance between hair, helmet, ears, face, accessories, and limbs",
        "negative": "hair or ears clipping into face/helmet, intersecting sub-meshes, self-intersecting polygons, limbs penetrating torso",
        "actions": ["carve_clipping_clearance", "separate_hair_and_head_volumes"],
        "overrides": {"carve_clipping_clearance": True},
    },
    "MESH_GEOMETRIC_DISTORTION_MANIFOLD": {
        "stage": "02_generate",
        "positive": "watertight closed manifold topology with uniform quad-dominant density, zero non-manifold edges, zero open collar/neck seams, and zero stretched sliver triangles",
        "negative": "non-manifold edges, open holes, unclosed neck seam, stretched sliver triangles, geometric distortion",
        "actions": ["remesh_watertight", "weld_open_seams", "relax_sliver_triangles"],
        "overrides": {"remesh_watertight": True, "octree_resolution": 384},
    },
    "MESH_ORIENTATION_ALIGNMENT": {
        "stage": "03_normalize",
        "positive": "strictly upright +Y up, front-facing +Z forward, centered bottom-center pivot at y=0, and clean bilateral X symmetry",
        "negative": "sideways rotated model, backwards facing -Z, lying flat Z-up, tilted off-axis orientation",
        "actions": ["reorient_plus_z", "center_bottom_pivot"],
        "overrides": {"reorient_plus_z": True, "center_bottom_pivot": True, "yaw_deg": 0},
    },
    "MESH_FEATURE_PROMINENCE": {
        "stage": "02_generate",
        "positive": "crisp beveled stylized silhouette and prominent surface detail: clearly sculpted brow/nose/headgear, distinct separated parts, and readable hard-surface chamfers",
        "negative": "melted featureless surface, blobby primitive silhouette, un-beveled flat boxes, washed-out face",
        "actions": ["boost_face_detail_pass", "increase_sculpt_resolution"],
        "overrides": {"boost_face_detail_pass": True, "octree_resolution": 416},
    },
    "VISUAL_LIKENESS_MATCH": {
        "stage": "02_generate",
        "positive": "tighter silhouette, proportions, and color-palette alignment to the target reference/concept art across front and 3/4 views",
        "negative": "off-model proportions, washed-out mismatched palette, drifting silhouette vs concept reference",
        "actions": ["refine_concept_or_silhouette_match"],
        "overrides": {"boost_face_detail_pass": True},
    },
    "MESH_NON_EMPTY": {
        "stage": "02_generate",
        "positive": "valid non-empty 3D geometry with finite vertices and >= 1 mesh object",
        "negative": "empty scene, degenerate 0-face mesh",
        "actions": ["regenerate_raw_geometry"],
        "overrides": {},
    },
    "MESH_POLY_BUDGET": {
        "stage": "03_normalize",
        "positive": "clean mid-poly/target triangle density strictly within profile max_triangles budget",
        "negative": "excessive dense tessellation exceeding triangle budget",
        "actions": ["reduce_poly_budget"],
        "overrides": {},
    },
    "MESH_LIMB_SEPARATION": {
        "stage": "02_generate",
        "positive": "wide clean neutral A-pose with clear daylight gap between inner thighs, arms angled 35-45 degrees clear of torso, and distinct extremities",
        "negative": "fused inner thighs, crotch webbing, arms fused to torso",
        "actions": ["carve_thigh_gap", "enforce_a_pose_clearance"],
        "overrides": {"carve_clipping_clearance": True},
    },
    "MESH_OPEN_BOUNDARY_SEAMS": {
        "stage": "02_generate",
        "positive": "fully stitched closed surface across neck, shoulders, wrists, and hems with zero open boundary holes",
        "negative": "open neck hole, disconnected head collar, torn boundary edges",
        "actions": ["remesh_watertight", "weld_open_seams"],
        "overrides": {"remesh_watertight": True},
    },
    "MESH_HYGIENE_DEGENERATE": {
        "stage": "03_normalize",
        "positive": "clean well-formed triangles with zero degenerate zero-area faces and zero loose floating vertices",
        "negative": "degenerate triangles, floating disconnected vertices, mesh artifacts",
        "actions": ["remesh_watertight"],
        "overrides": {"remesh_watertight": True},
    },
    "MESH_HYGIENE_NORMALS": {
        "stage": "03_normalize",
        "positive": "consistent outward-facing surface normals with zero inverted backfaces",
        "negative": "inverted normals, inside-out faces, flipped winding",
        "actions": ["recalculate_outward_normals"],
        "overrides": {"recalculate_outward_normals": True},
    },
    "MESH_PIVOT_ANCHOR": {
        "stage": "03_normalize",
        "positive": "exact bottom-center pivot grounded at y=0 with X and Z centered at 0",
        "negative": "floating off-ground pivot, off-center X/Z offset",
        "actions": ["center_bottom_pivot"],
        "overrides": {"center_bottom_pivot": True},
    },
    "MESH_SCALE_MATCH": {
        "stage": "03_normalize",
        "positive": "exact metric dimensions matching target_height_m or target_dimensions_m within profile tolerance",
        "negative": "oversized or undersized mesh scale",
        "actions": ["rescale_to_target_dimensions"],
        "overrides": {},
    },
    "MESH_TRANSFORMS_APPLIED": {
        "stage": "03_normalize",
        "positive": "all object and node transforms cleanly applied to identity",
        "negative": "unapplied object scale or rotation",
        "actions": ["apply_all_transforms"],
        "overrides": {},
    },
    "TEX_BUDGET_AND_POT": {
        "stage": "03_normalize",
        "positive": "power-of-two embedded textures within profile max_texture_size",
        "negative": "non-POT or oversized textures",
        "actions": ["resize_textures_pot"],
        "overrides": {},
    },
    "TEX_FACE_TEXEL_RATIO": {
        "stage": "03_normalize",
        "positive": "high-resolution dedicated head/face UV island allocation (>= 1.5x texel density vs body)",
        "negative": "blurry low-res face texture, smeared facial features",
        "actions": ["boost_face_detail_pass", "repack_face_uv_priority"],
        "overrides": {"boost_face_detail_pass": True},
    },
    "TEX_SKIN_TONE_COHESION": {
        "stage": "03_normalize",
        "positive": "consistent matching skin tone across face, ears, neck, and hands",
        "negative": "mismatched head vs body skin color, harsh neck color seam",
        "actions": ["match_head_body_skin_tone"],
        "overrides": {},
    },
    "TEX_ALBEDO_DELIGHT": {
        "stage": "03_normalize",
        "positive": "evenly lit delighted stylized PBR albedo without harsh baked black shadows or blown-out specular highlights",
        "negative": "baked harsh shadows, blown-out highlights, blotchy shaded albedo",
        "actions": ["delight_albedo_texture"],
        "overrides": {},
    },
    "RIG_SINGLE_SKIN": {
        "stage": "02_generate",
        "positive": "single canonical Armature skin for Raylib compatibility",
        "negative": "multiple armatures or split skins",
        "actions": ["merge_to_single_armature"],
        "overrides": {"rerun_skin_weights": True},
    },
    "RIG_BONE_BUDGET": {
        "stage": "02_generate",
        "positive": "skeleton bone count within profile max_bones budget",
        "negative": "excessive bone count exceeding Raylib/profile limit",
        "actions": ["refit_skeleton_landmarks"],
        "overrides": {},
    },
    "RIG_BONE_NAMES_RAYLIB": {
        "stage": "02_generate",
        "positive": "ASCII Raylib-compatible bone names <= 31 chars matching archetype spec",
        "negative": "invalid or overly long bone names",
        "actions": ["refit_skeleton_landmarks"],
        "overrides": {},
    },
    "RIG_ALL_PRIMITIVES_SKINNED": {
        "stage": "02_generate",
        "positive": "every mesh primitive cleanly skinned to the single Armature",
        "negative": "unskinned floating mesh primitives",
        "actions": ["rerun_skin_weights"],
        "overrides": {"rerun_skin_weights": True},
    },
    "RIG_HIERARCHY_VALID": {
        "stage": "02_generate",
        "positive": "acyclic single-root bone hierarchy with valid parent links",
        "negative": "broken or cyclic skeleton hierarchy",
        "actions": ["refit_skeleton_landmarks"],
        "overrides": {},
    },
    "SOCKET_SPEC_COMPLETE": {
        "stage": "02_generate",
        "positive": "all brief-declared sockets present in exported GLB",
        "negative": "missing declared attachment sockets",
        "actions": ["realign_socket_transforms"],
        "overrides": {},
    },
    "SOCKET_PARENT_EXISTS": {
        "stage": "02_generate",
        "positive": "every socket parented cleanly to an existing bone or root node",
        "negative": "orphaned socket referencing missing bone",
        "actions": ["realign_socket_transforms"],
        "overrides": {},
    },
    "SOCKET_BOUNDS_SANITY": {
        "stage": "02_generate",
        "positive": "sockets anchored on or within profile margin of mesh surface bounds",
        "negative": "floating out-of-bounds socket anchor",
        "actions": ["realign_socket_transforms"],
        "overrides": {},
    },
    "RIG_BONE_CONTAINMENT": {
        "stage": "02_generate",
        "positive": "canonical anatomical limb placement so skeleton joints stay fully centered inside torso, neck, arms, hands, and legs",
        "negative": "protruding joints, misaligned limb proportions, floating skeleton",
        "actions": ["refit_skeleton_landmarks", "canonicalize_rig_axes", "rerun_skin_weights"],
        "overrides": {"canonicalize_rig_axes": True, "rerun_skin_weights": True},
    },
    "RIG_VOLUMETRIC_COVERAGE": {
        "stage": "02_generate",
        "positive": "balanced full-body limb and extremity proportions covered cleanly by the target rig archetype",
        "negative": "unrigged dangling geometry, extreme disproportion",
        "actions": ["refit_skeleton_landmarks", "rerun_skin_weights"],
        "overrides": {"rerun_skin_weights": True},
    },
    "RIG_BILATERAL_BLEED": {
        "stage": "02_generate",
        "positive": "cleanly separated left and right legs and arms so bilateral skin weights stay isolated per limb",
        "negative": "cross-leg skinning bleed, fused legs, asymmetric limbs",
        "actions": ["carve_clipping_clearance", "rerun_skin_weights"],
        "overrides": {"carve_clipping_clearance": True, "rerun_skin_weights": True},
    },
    "RIG_STRESS_DEFORMATION": {
        "stage": "02_generate",
        "positive": "even edge-loop topology around shoulders, elbows, hips, and knees for clean deformation under rigging",
        "negative": "pinched joint loops, spiky weight tearing, collapsed limb volume",
        "actions": ["retopo_joint_loops", "rerun_skin_weights"],
        "overrides": {"rerun_skin_weights": True},
    },
    "RIG_HEAD_BONE_SPAN": {
        "stage": "02_generate",
        "positive": "full-height head bone spanning from neck/chin through cranium and helmet crown (>= 35% of crown height)",
        "negative": "stubby chin-only head bone leaving cranium and headgear uncovered",
        "actions": ["refit_skeleton_landmarks", "rerun_skin_weights"],
        "overrides": {"rerun_skin_weights": True},
    },
    "RIG_STRESS_CLIPPING": {
        "stage": "02_generate",
        "positive": "single-shell armor/torso with zero hidden overlapping inner tunic and split flared tabard panels clearing thighs during squat, stride, and torso twist",
        "negative": "inner tunic poking through breastplate during twist, thighs punching through closed skirt tube, pauldrons jamming into helmet",
        "actions": ["carve_clipping_clearance", "remove_hidden_inner_shells", "split_skirt_tabard", "rerun_skin_weights"],
        "overrides": {"carve_clipping_clearance": True, "rerun_skin_weights": True},
    },
    "SILHOUETTE_MATCH": {
        "stage": "02_generate",
        "positive": "faithful chunky primary and secondary silhouette matching the approved brief and references from front, side, back, and 3/4 views",
        "negative": "generic silhouette, blob proportions, off-model shape language",
        "actions": ["regenerate_silhouette_from_ref"],
        "overrides": {"octree_resolution": 384},
    },
    "PROPORTIONS_AND_SCALE": {
        "stage": "02_generate",
        "positive": "accurate stylized part proportions matching target meters and reference ratios",
        "negative": "skewed proportions, wrong scale",
        "actions": ["enforce_target_proportions"],
        "overrides": {},
    },
    "STYLE_AND_INSPO_MATCH": {
        "stage": "02_generate",
        "positive": "faithful stylized mid-poly shape language, bold color palette, and detail density matching supplied reference art",
        "negative": "off-model style, mismatched photorealistic noise, generic flat geometry",
        "actions": ["refine_concept_and_style_prompt"],
        "overrides": {"boost_face_detail_pass": True},
    },
    "MATERIAL_READABILITY": {
        "stage": "03_normalize",
        "positive": "distinct stylized PBR roughness and metallic contrast across matte stone/wood/cloth vs satin metallic iron/armor",
        "negative": "uniform plastic sheen, smeared UV seams, flat dull metal",
        "actions": ["repaint_clean_pbr_materials"],
        "overrides": {},
    },
    "ZERO_VISUAL_DEFECTS": {
        "stage": "02_generate",
        "positive": "clean artifact-free beveled surface with smooth shading, zero poking under-meshes, zero clipping, and zero floating fragments",
        "negative": "mesh clipping, poking inner mesh, floating fragments, shading blotches",
        "actions": ["carve_clipping_clearance", "remesh_watertight"],
        "overrides": {"carve_clipping_clearance": True, "remesh_watertight": True},
    },
    "RIG_ALIGNMENT": {
        "stage": "02_generate",
        "positive": "canonical rest pose alignment with joints centered inside limbs and head/neck aligned upright along +Y",
        "negative": "twisted neck bone, offset shoulder joints, backward folded head",
        "actions": ["canonicalize_rig_axes", "refit_skeleton_landmarks", "rerun_skin_weights"],
        "overrides": {"canonicalize_rig_axes": True, "rerun_skin_weights": True},
    },
    "DEFORMATION_CLEANLINESS": {
        "stage": "02_generate",
        "positive": "smooth skin weights across shoulders, elbows, hips, knees, and neck with zero pinching or tearing",
        "negative": "candy-wrapper twisting, armpit webbing, torn neck seam",
        "actions": ["rerun_skin_weights"],
        "overrides": {"rerun_skin_weights": True},
    },
    "SOCKET_PLACEMENT_AND_ORIENTATION": {
        "stage": "02_generate",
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
    lines = [re.sub(r"^#+\s*", "", ln).strip() for ln in text.splitlines() if ln.strip()]
    return " ".join(lines[:6])


def _load_prior_feedback_history(eval_dir: Path | None) -> list[dict[str, Any]]:
    if eval_dir is None:
        return []
    hist_path = eval_dir / "feedback_history.jsonl"
    if not hist_path.is_file():
        return []
    entries: list[dict[str, Any]] = []
    for line in hist_path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            entries.append(json.loads(s))
        except json.JSONDecodeError:
            continue
    return entries


def _stage_target_asset(stage: str, kind: str) -> str:
    if stage == "01_brief":
        return "01_brief/concept.png"
    if stage == "02_generate":
        return "02_generate/raw.glb" if kind == "3d" else "02_generate/raw.png"
    if stage == "03_normalize":
        return "03_normalize/normalized.glb"
    return "03_process/processed.png"


def _recommended_action_for_stage(stage: str, asset_id: str, kind: str) -> str:
    if stage == "01_brief":
        return (
            f"Feed assets/{asset_id}/01_brief/concept.png + 01_brief/kitchen_ticket.json back into 01_brief "
            f"to revise the brief/concept art, then re-run 02_generate -> 03_{'normalize' if kind == '3d' else 'process'} -> 04_eval."
        )
    if stage == "02_generate":
        ext = "glb" if kind == "3d" else "png"
        return (
            f"Feed assets/{asset_id}/02_generate/raw.{ext} + 02_generate/kitchen_ticket.json back into 02_generate "
            f"(apply prompt_modifiers via _tools/eval_feedback.py apply) to redo/fix raw.{ext}, "
            f"then re-run 03_{'normalize' if kind == '3d' else 'process'} -> 04_eval."
        )
    if stage == "03_normalize":
        return (
            f"Feed assets/{asset_id}/02_generate/raw.glb + 03_normalize/kitchen_ticket.json straight into "
            f"03_normalize (_tools/blender/normalize_3d.py auto-reads kitchen_ticket.json) to redo normalized.glb, "
            f"then re-run 04_eval."
        )
    return (
        f"Feed assets/{asset_id}/02_generate/raw.png + 03_process/kitchen_ticket.json straight into "
        f"03_process to redo processed.png, then re-run 04_eval."
    )


def _merge_override(overrides: dict[str, Any], k: str, v: Any) -> None:
    if isinstance(v, bool):
        overrides[k] = bool(overrides.get(k, False) or v)
    elif k == "octree_resolution" and v is not None:
        cur = overrides.get("octree_resolution")
        overrides[k] = max(int(cur or 0), int(v))
    elif v is not None:
        overrides[k] = v


def decide_root_cause_stage(
    *,
    failed_rules: list[dict[str, Any]],
    discovered_at_stage: str = "04_eval",
    kind: str = "3d",
    prior_history: list[dict[str, Any]] | None = None,
    visual_route_hint: str | None = None,
) -> dict[str, Any]:
    """Decide which pipeline stage truly owns the root cause (with upstream escalation).

    Rules (in order):
      1. Upstream-First Precedence: among all owning stages present in `failed_rules`
         (and valid `visual_route_hint`), pick the earliest stage (`01_brief` < `02_generate` < `03_normalize`).
      2. Cross-Stage Root-Cause Inference: if `MESH_LIMB_SEPARATION` or `RIG_BILATERAL_BLEED`
         co-occurs with `SILHOUETTE_MATCH` / `VISUAL_LIKENESS_MATCH`, the true root cause is
         upstream in `01_brief` (bad reference A-pose / proportions).
      3. Repeat-Failure Upstream Escalation (anti-spinning): if the immediately preceding failed
         attempt already routed to stage S and failed overlapping rule IDs again:
           - `03_normalize` / `03_process` repeat -> escalate upstream to `02_generate`.
           - `02_generate` repeat on a brief-escalatable rule (clipping, limb separation,
             feature prominence, silhouette, likeness) -> escalate upstream to `01_brief`.
    """
    if not failed_rules:
        return {
            "discovered_at_stage": discovered_at_stage,
            "root_cause_stage": "none",
            "escalated_upstream": False,
            "prior_failed_stage": None,
            "repeated_rule_ids": [],
            "rationale": "All checks passed; no send-back required.",
        }

    failed_ids = [str(r.get("rule_id") or "") for r in failed_rules]
    failed_set = set(failed_ids)
    owning_stages = {str(r.get("owning_stage") or "02_generate") for r in failed_rules}
    if visual_route_hint in STAGE_PRIORITY:
        owning_stages.add(visual_route_hint)

    # 1. Earliest upstream owning stage
    chosen = "02_generate"
    for st in STAGE_PRIORITY:
        if st in owning_stages:
            chosen = st
            break

    escalated = False
    rationale_parts: list[str] = [
        f"Discovered at {discovered_at_stage}; earliest owning stage among {sorted(owning_stages)} is {chosen}."
    ]

    # 2. Cross-stage root-cause inference (late symptom caused by upstream brief/pose)
    if (
        chosen == "02_generate"
        and ({"MESH_LIMB_SEPARATION", "RIG_BILATERAL_BLEED"} & failed_set)
        and ({"SILHOUETTE_MATCH", "VISUAL_LIKENESS_MATCH", "PROPORTIONS_AND_SCALE"} & failed_set)
    ):
        chosen = "01_brief"
        escalated = True
        rationale_parts.append(
            "Limb-separation/bilateral-bleed co-occurred with silhouette/likeness failure -> "
            "root cause traced upstream to 01_brief concept A-pose and proportions."
        )

    # 3. Repeat-failure upstream escalation based on prior feedback_history.jsonl
    prior_failed_stage: str | None = None
    repeated_ids: list[str] = []
    hist = [h for h in (prior_history or []) if isinstance(h, dict) and not h.get("passed", False)]
    if hist:
        last = hist[-1]
        prior_failed_stage = str(last.get("kitchen_station") or last.get("route_on_fail") or "") or None
        last_rules = set(str(x) for x in (last.get("failed_rule_ids") or []))
        repeated_ids = sorted(failed_set & last_rules)

        if repeated_ids and prior_failed_stage == chosen:
            if chosen in ("03_normalize", "03_process"):
                chosen = "02_generate"
                escalated = True
                rationale_parts.append(
                    f"Repeated {prior_failed_stage} failure on {repeated_ids} -> "
                    f"escalated upstream to 02_generate (source geometry/raw asset must be redone)."
                )
            elif chosen == "02_generate" and (set(repeated_ids) & BRIEF_ESCALATABLE_RULES):
                chosen = "01_brief"
                escalated = True
                rationale_parts.append(
                    f"Repeated 02_generate failure on {repeated_ids} -> "
                    f"escalated upstream to 01_brief (revise concept.png / prompt before regenerating)."
                )

    if chosen == "03_normalize" and kind == "2d":
        chosen = "03_process"

    return {
        "discovered_at_stage": discovered_at_stage,
        "root_cause_stage": chosen,
        "escalated_upstream": escalated,
        "prior_failed_stage": prior_failed_stage,
        "repeated_rule_ids": repeated_ids,
        "rationale": " ".join(rationale_parts),
    }


def build_feedback_payload(
    *,
    asset_id: str,
    category: str,
    profile: str,
    attempt: int,
    passed: bool,
    route_on_fail: str = "none",
    kind: str = "3d",
    discovered_at_stage: str = "04_eval",
    metrics: dict[str, Any] | None = None,
    failed_visual_criteria: list[str] | None = None,
    visual_notes: str = "",
    visual_route_hint: str | None = None,
    base_prompt: str = "",
    prior_history: list[dict[str, Any]] | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Build schema-valid feedback_loop.json with root-cause routing decision & per-stage tickets."""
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
        "reorient_plus_z": False,
        "recalculate_outward_normals": False,
        "center_bottom_pivot": False,
        "canonicalize_rig_axes": False,
    }

    stage_buckets: dict[str, dict[str, Any]] = {}

    def _add_to_stage(
        stage: str,
        rule_id: str,
        pos: str | None,
        neg: str | None,
        acts: list[str],
        ovs: dict[str, Any],
    ) -> None:
        if stage == "03_normalize" and kind == "2d":
            stage = "03_process"
        b = stage_buckets.setdefault(
            stage,
            {
                "stage": stage,
                "target_asset": _stage_target_asset(stage, kind),
                "failed_rule_ids": [],
                "repair_actions": [],
                "positive_additions": [],
                "negative_additions": [],
                "overrides": {},
            },
        )
        if rule_id not in b["failed_rule_ids"]:
            b["failed_rule_ids"].append(rule_id)
        if pos:
            b["positive_additions"].append(pos)
        if neg:
            b["negative_additions"].append(neg)
        b["repair_actions"].extend(acts)
        for ok, ov in ovs.items():
            _merge_override(b["overrides"], ok, ov)

    if not passed:
        for pm in gen_cfg.get("prompt_modifiers") or []:
            positive_additions.append(str(pm))
        for nm in gen_cfg.get("negative_modifiers") or []:
            negative_additions.append(str(nm))

    # 1. Deterministic & likeness failures from metrics.json
    if isinstance(metrics, dict):
        for chk in metrics.get("checks") or []:
            if not isinstance(chk, dict) or chk.get("passed") is True:
                continue
            rid = str(chk.get("rule_id") or "UNKNOWN_RULE")
            spec = RULE_FEEDBACK_MAP.get(rid)
            default_stage = "03_normalize" if kind == "3d" else "03_process"
            owning_stage = str(spec["stage"]) if spec else default_stage
            if owning_stage == "03_normalize" and kind == "2d":
                owning_stage = "03_process"
            src = "likeness" if rid == "VISUAL_LIKENESS_MATCH" else "deterministic"
            failed_rules.append(
                {
                    "rule_id": rid,
                    "source": src,
                    "owning_stage": owning_stage,
                    "severity": "hard",
                    "message": str(chk.get("message") or ""),
                    "actual": chk.get("actual"),
                    "limit": chk.get("limit"),
                }
            )
            if spec:
                positive_additions.append(spec["positive"])
                negative_additions.append(spec["negative"])
                acts = list(spec.get("actions") or [])
                ovs = dict(spec.get("overrides") or {})
                repair_actions.extend(acts)
                for k, v in ovs.items():
                    _merge_override(overrides, k, v)
                _add_to_stage(owning_stage, rid, spec["positive"], spec["negative"], acts, ovs)
            else:
                pos = f"strictly satisfy deterministic gate {rid}: {chk.get('message', '')}"
                act = f"fix_{rid.lower()}"
                positive_additions.append(pos)
                repair_actions.append(act)
                _add_to_stage(owning_stage, rid, pos, None, [act], {})

    # 2. Visual judge failures from visual_eval.md
    for crit in failed_visual_criteria or []:
        cid = str(crit).strip()
        if not cid:
            continue
        spec = RULE_FEEDBACK_MAP.get(cid)
        owning_stage = str(spec["stage"]) if spec else (
            visual_route_hint if visual_route_hint in STAGE_PRIORITY else "02_generate"
        )
        failed_rules.append(
            {
                "rule_id": cid,
                "source": "visual",
                "owning_stage": owning_stage,
                "severity": "hard",
                "message": visual_notes.strip() or f"Vision Judge marked {cid} as fail",
                "actual": "fail",
                "limit": "pass",
            }
        )
        if spec:
            positive_additions.append(spec["positive"])
            negative_additions.append(spec["negative"])
            acts = list(spec.get("actions") or [])
            ovs = dict(spec.get("overrides") or {})
            repair_actions.extend(acts)
            for k, v in ovs.items():
                _merge_override(overrides, k, v)
            _add_to_stage(owning_stage, cid, spec["positive"], spec["negative"], acts, ovs)
        else:
            pos = f"resolve visual defect for {cid}"
            act = f"fix_{cid.lower()}"
            positive_additions.append(pos)
            repair_actions.append(act)
            _add_to_stage(owning_stage, cid, pos, None, [act], {})

    positive_additions = _dedupe_preserve(positive_additions)
    negative_additions = _dedupe_preserve(negative_additions)
    repair_actions = _dedupe_preserve(repair_actions)

    # 3. Run the Root-Cause Stage Decision Engine (supports late-discovered upstream routing & escalation!)
    routing_decision = decide_root_cause_stage(
        failed_rules=[] if passed else failed_rules,
        discovered_at_stage=discovered_at_stage,
        kind=kind,
        prior_history=prior_history,
        visual_route_hint=visual_route_hint,
    )
    resolved_route = "none" if passed else str(routing_decision["root_cause_stage"])

    # If escalated upstream to a stage that didn't have its own bucket yet, create a consolidated upstream ticket!
    if not passed and resolved_route in STAGE_PRIORITY and resolved_route not in stage_buckets:
        stage_buckets[resolved_route] = {
            "stage": resolved_route,
            "target_asset": _stage_target_asset(resolved_route, kind),
            "failed_rule_ids": [r["rule_id"] for r in failed_rules],
            "repair_actions": list(repair_actions),
            "positive_additions": list(positive_additions),
            "negative_additions": list(negative_additions),
            "overrides": {k: v for k, v in overrides.items() if v not in (False, None)},
        }

    stage_tickets: dict[str, dict[str, Any]] = {}
    for st, b in stage_buckets.items():
        acts_clean = _dedupe_preserve(b["repair_actions"])
        stage_tickets[st] = {
            "stage": st,
            "target_asset": b["target_asset"],
            "failed_rule_ids": b["failed_rule_ids"],
            "repair_actions": acts_clean,
            "positive_additions": _dedupe_preserve(b["positive_additions"]),
            "negative_additions": _dedupe_preserve(b["negative_additions"]),
            "overrides": b["overrides"],
            "recommended_action": _recommended_action_for_stage(st, asset_id, kind),
        }

    active_ticket = None if passed else stage_tickets.get(resolved_route)

    compiled_parts: list[str] = []
    if base_prompt.strip():
        compiled_parts.append(base_prompt.strip())
    if positive_additions:
        compiled_parts.append("REQUIRED FIXES: " + "; ".join(positive_additions) + ".")
    if negative_additions:
        compiled_parts.append("AVOID: " + "; ".join(negative_additions) + ".")
    compiled_prompt = " ".join(compiled_parts).strip()

    return {
        "schema_version": "1.2.0",
        "asset_id": asset_id,
        "category": category,
        "profile": profile,
        "attempt": int(max(1, attempt)),
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "passed": bool(passed),
        "route_on_fail": resolved_route,
        "failed_rules": failed_rules,
        "prompt_modifiers": {
            "positive_additions": positive_additions,
            "negative_additions": negative_additions,
            "geometry_repair_actions": repair_actions,
            "compiled_prompt": compiled_prompt,
        },
        "generation_overrides": overrides,
        "routing_decision": routing_decision,
        "stage_tickets": stage_tickets,
        "active_kitchen_ticket": active_ticket,
    }


def dispatch_kitchen_ticket(
    asset_dir: Path,
    payload: dict[str, Any],
) -> Path | None:
    """Send kitchen_ticket.json directly into the root-cause stage (and clear stale tickets on pass)."""
    for st in STAGE_PRIORITY:
        stale = asset_dir / st / "kitchen_ticket.json"
        if stale.is_file():
            stale.unlink()

    active = payload.get("active_kitchen_ticket")
    if payload.get("passed") or not isinstance(active, dict):
        return None

    stage = str(active.get("stage") or "02_generate")
    ticket_dir = asset_dir / stage
    ticket_dir.mkdir(parents=True, exist_ok=True)
    ticket_path = ticket_dir / "kitchen_ticket.json"
    ticket_payload = {
        "schema_version": "1.2.0",
        "asset_id": payload.get("asset_id"),
        "category": payload.get("category"),
        "profile": payload.get("profile"),
        "attempt": payload.get("attempt"),
        "timestamp": payload.get("timestamp"),
        "source_feedback": "04_eval/feedback_loop.json",
        "routing_decision": payload.get("routing_decision"),
        **active,
        "compiled_prompt": (payload.get("prompt_modifiers") or {}).get("compiled_prompt", ""),
    }
    ticket_path.write_text(json.dumps(ticket_payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return ticket_path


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
    active = payload.get("active_kitchen_ticket") or {}
    rd = payload.get("routing_decision") or {}
    summary = {
        "attempt": payload.get("attempt"),
        "timestamp": payload.get("timestamp"),
        "passed": payload.get("passed"),
        "discovered_at_stage": rd.get("discovered_at_stage"),
        "route_on_fail": payload.get("route_on_fail"),
        "kitchen_station": active.get("stage") if isinstance(active, dict) else None,
        "escalated_upstream": bool(rd.get("escalated_upstream", False)),
        "target_asset": active.get("target_asset") if isinstance(active, dict) else None,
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
    """Programmatically consume feedback_loop.json or kitchen_ticket.json into prompt modifiers."""
    fb = json.loads(feedback_path.read_text(encoding="utf-8"))
    r_root = root or repo_root()
    eff_profile = str(profile_name or fb.get("profile") or "mid-poly")
    eff_category = str(category or fb.get("category") or "object")
    gen_cfg = load_profile_generation_config(r_root, eff_profile, eff_category)

    pm = fb.get("prompt_modifiers") or {}
    pos_src = pm.get("positive_additions") if pm else fb.get("positive_additions")
    neg_src = pm.get("negative_additions") if pm else fb.get("negative_additions")
    act_src = pm.get("geometry_repair_actions") if pm else fb.get("repair_actions")
    ov_src = fb.get("generation_overrides") if "generation_overrides" in fb else fb.get("overrides")
    rule_ids = (
        [r.get("rule_id") for r in fb.get("failed_rules") or []]
        if "failed_rules" in fb
        else list(fb.get("failed_rule_ids") or [])
    )

    pos = _dedupe_preserve(
        [str(x) for x in (gen_cfg.get("prompt_modifiers") or [])]
        + [str(x) for x in (pos_src or [])]
    )
    neg = _dedupe_preserve(
        [str(x) for x in (gen_cfg.get("negative_modifiers") or [])]
        + [str(x) for x in (neg_src or [])]
    )
    actions = _dedupe_preserve([str(x) for x in (act_src or [])])
    overrides = dict(ov_src or {})

    parts: list[str] = []
    if base_prompt.strip():
        parts.append(base_prompt.strip())
    if pos:
        parts.append("GENERATION CONSTRAINTS: " + "; ".join(pos) + ".")
    if neg:
        parts.append("NEGATIVE CONSTRAINTS: " + "; ".join(neg) + ".")

    return {
        "schema_version": "1.2.0",
        "source_feedback_file": str(feedback_path),
        "asset_id": fb.get("asset_id"),
        "profile": eff_profile,
        "category": eff_category,
        "target_stage": fb.get("stage") or (fb.get("active_kitchen_ticket") or {}).get("stage"),
        "target_asset": fb.get("target_asset") or (fb.get("active_kitchen_ticket") or {}).get("target_asset"),
        "routing_decision": fb.get("routing_decision"),
        "prior_attempt": fb.get("attempt"),
        "prior_passed": fb.get("passed", False),
        "applied_rule_ids": rule_ids,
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
    route_on_fail: str = "none",
    kind: str = "3d",
    discovered_at_stage: str = "04_eval",
    metrics: dict[str, Any] | None = None,
    failed_visual_criteria: list[str] | None = None,
    visual_notes: str = "",
    visual_route_hint: str | None = None,
    root: Path | None = None,
    dispatch_ticket: bool = True,
) -> tuple[Path, Path | None, dict[str, Any]]:
    """Emit 04_eval/feedback_loop.json and dispatch <root_cause_stage>/kitchen_ticket.json."""
    eval_dir = asset_dir / "04_eval"
    prior_history = _load_prior_feedback_history(eval_dir)
    base_prompt = _extract_brief_prompt_body(asset_dir / "01_brief" / "prompt.md")
    payload = build_feedback_payload(
        asset_id=asset_id,
        category=category,
        profile=profile,
        attempt=attempt,
        passed=passed,
        route_on_fail=route_on_fail,
        kind=kind,
        discovered_at_stage=discovered_at_stage,
        metrics=metrics,
        failed_visual_criteria=failed_visual_criteria,
        visual_notes=visual_notes,
        visual_route_hint=visual_route_hint,
        base_prompt=base_prompt,
        prior_history=prior_history,
        root=root,
    )
    fb_path = write_feedback_json(eval_dir, payload)
    ticket_path = dispatch_kitchen_ticket(asset_dir, payload) if dispatch_ticket else None
    return fb_path, ticket_path, payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Emit structured JSON eval feedback with root-cause stage routing, or consume prompt modifiers."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_emit = sub.add_parser("emit", help="Emit 04_eval/feedback_loop.json and dispatch stage kitchen_ticket.json")
    p_emit.add_argument("asset", help="Asset ID under assets/ or asset directory path")
    p_emit.add_argument("--attempt", type=int, default=1)
    p_emit.add_argument("--profile", default=None)
    p_emit.add_argument("--category", default=None)
    p_emit.add_argument("--discovered-at", default="04_eval")

    p_apply = sub.add_parser("apply", help="Consume feedback_loop.json or kitchen_ticket.json into prompt modifiers")
    p_apply.add_argument("--feedback", type=Path, required=True, help="Path to feedback_loop.json or kitchen_ticket.json")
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
        kind = str(metrics.get("kind") or ("3d" if (asset_dir / "03_normalize").is_dir() else "2d"))
        category = str(args.category or metrics.get("category") or "object")
        profile = str(args.profile or metrics.get("profile") or "mid-poly")
        passed = bool(metrics.get("passed"))
        fb_path, ticket_path, payload = emit_from_asset_dir(
            asset_dir,
            asset_id=asset_id,
            category=category,
            profile=profile,
            attempt=args.attempt,
            passed=passed,
            kind=kind,
            discovered_at_stage=args.discovered_at,
            metrics=metrics,
            root=root,
        )
        print(f"feedback={fb_path} root_cause_stage={payload['route_on_fail']}")
        if ticket_path is not None:
            print(f"kitchen_ticket={ticket_path}")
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
