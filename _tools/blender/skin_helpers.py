#!/usr/bin/env python3
"""3-tier hybrid skinning, modifier cleanup, and weight sanitization for Blender 5.3."""

from __future__ import annotations

import math
from typing import Any, Iterable

import bmesh
import bpy
from mathutils import Matrix, Vector


def _ensure_object_mode() -> None:
    active = bpy.context.active_object
    if active is not None and active.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")


def apply_non_armature_modifiers(mesh_obj: bpy.types.Object) -> list[str]:
    """Apply all constructive non-ARMATURE modifiers on mesh_obj before skinning/export."""
    if mesh_obj.type != "MESH":
        return []
    _ensure_object_mode()
    applied: list[str] = []
    bpy.ops.object.select_all(action="DESELECT")
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = mesh_obj

    for mod in list(mesh_obj.modifiers):
        if mod.type == "ARMATURE":
            continue
        mod_name = mod.name
        if not mod.show_viewport:
            mesh_obj.modifiers.remove(mod)
            continue
        try:
            bpy.ops.object.modifier_apply(modifier=mod_name)
            applied.append(mod_name)
        except RuntimeError:
            # Remove unapplicable/empty modifier so it doesn't linger
            if mod_name in mesh_obj.modifiers:
                mesh_obj.modifiers.remove(mesh_obj.modifiers[mod_name])
    return applied


def _ensure_armature_binding(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object) -> bpy.types.ArmatureModifier:
    _ensure_object_mode()
    mw = mesh_obj.matrix_world.copy()
    if mesh_obj.parent != arm_obj or mesh_obj.parent_type != "OBJECT":
        mesh_obj.parent = arm_obj
        mesh_obj.parent_type = "OBJECT"
        mesh_obj.matrix_parent_inverse = arm_obj.matrix_world.inverted()
        mesh_obj.matrix_world = mw

    arm_mod: bpy.types.ArmatureModifier | None = None
    for mod in mesh_obj.modifiers:
        if mod.type == "ARMATURE":
            arm_mod = mod
            break
    if arm_mod is None:
        arm_mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    arm_mod.object = arm_obj
    arm_mod.use_vertex_groups = True
    return arm_mod


def _point_segment_distance(p: Vector, a: Vector, b: Vector) -> tuple[float, float]:
    ab = b - a
    len_sq = ab.length_squared
    if len_sq < 1e-12:
        return (p - a).length, 0.0
    t = max(0.0, min(1.0, (p - a).dot(ab) / len_sq))
    proj = a + ab * t
    return (p - proj).length, t


def _get_deform_bones(arm_obj: bpy.types.Object) -> list[bpy.types.Bone]:
    deform = [b for b in arm_obj.data.bones if b.use_deform]
    if not deform:
        deform = list(arm_obj.data.bones)
    return deform


def unweighted_vertex_indices(
    mesh_obj: bpy.types.Object,
    arm_obj: bpy.types.Object | None = None,
    eps: float = 1e-4,
) -> list[int]:
    """Return sorted indices of vertices whose total deform weight is < eps."""
    if mesh_obj.type != "MESH" or mesh_obj.data is None:
        return []
    if arm_obj is not None:
        valid_names = {b.name for b in _get_deform_bones(arm_obj)}
        valid_vg_indices = {
            vg.index for vg in mesh_obj.vertex_groups if vg.name in valid_names
        }
    else:
        valid_vg_indices = {vg.index for vg in mesh_obj.vertex_groups}

    unweighted: list[int] = []
    for v in mesh_obj.data.vertices:
        total = 0.0
        for g in v.groups:
            if g.group in valid_vg_indices and math.isfinite(g.weight) and g.weight > 0.0:
                total += g.weight
        if total < eps:
            unweighted.append(v.index)
    return unweighted


def sanitize_weights(
    mesh_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    max_influences: int = 4,
    prune_eps: float = 1e-4,
) -> dict[str, int]:
    """Drop non-deform groups, prune < prune_eps, cap at max_influences, rescue orphans, normalize to 1.0."""
    if mesh_obj.type != "MESH" or mesh_obj.data is None:
        return {"total_verts": 0, "dropped_groups": 0, "rescued_verts": 0}
    max_inf = max(1, int(max_influences))
    deform_bones = _get_deform_bones(arm_obj)
    if not deform_bones:
        raise ValueError(f"Armature '{arm_obj.name}' has no deform bones")

    deform_names = {b.name for b in deform_bones}
    dropped_groups = 0
    for vg in list(mesh_obj.vertex_groups):
        if vg.name not in deform_names:
            mesh_obj.vertex_groups.remove(vg)
            dropped_groups += 1

    vg_by_idx: dict[int, bpy.types.VertexGroup] = {
        vg.index: vg for vg in mesh_obj.vertex_groups
    }
    vg_by_name: dict[str, bpy.types.VertexGroup] = {
        vg.name: vg for vg in mesh_obj.vertex_groups
    }

    mesh_mw = mesh_obj.matrix_world
    arm_mw = arm_obj.matrix_world
    # Prefer non-root bones for orphan rescue if available
    rescue_pool = [
        b for b in deform_bones
        if not (len(deform_bones) > 1 and b.name == "root" and len(b.children) > 0)
    ] or deform_bones
    bone_segs = [
        (b.name, arm_mw @ b.head_local, arm_mw @ b.tail_local) for b in rescue_pool
    ]

    rescued_verts = 0
    verts = mesh_obj.data.vertices
    # Collect per-group batch updates for speed and exactness
    clear_map: dict[int, list[int]] = {idx: [] for idx in vg_by_idx}
    assign_map: dict[str, list[tuple[int, float]]] = {}

    for v in verts:
        entries: list[tuple[int, str, float]] = []
        for g in v.groups:
            vg = vg_by_idx.get(g.group)
            if vg is None:
                continue
            w = float(g.weight)
            if math.isfinite(w) and w >= prune_eps:
                entries.append((g.group, vg.name, w))
            else:
                clear_map[g.group].append(v.index)

        entries.sort(key=lambda item: item[2], reverse=True)
        if len(entries) > max_inf:
            for dropped_idx, _, _ in entries[max_inf:]:
                clear_map[dropped_idx].append(v.index)
            entries = entries[:max_inf]

        total = sum(w for _, _, w in entries)
        if not entries or total <= 0.0:
            p_w = mesh_mw @ v.co
            best_name = min(
                bone_segs,
                key=lambda seg: _point_segment_distance(p_w, seg[1], seg[2])[0],
            )[0]
            assign_map.setdefault(best_name, []).append((v.index, 1.0))
            rescued_verts += 1
        else:
            inv_total = 1.0 / total
            for _, bname, w in entries:
                assign_map.setdefault(bname, []).append((v.index, w * inv_total))

    for vg_idx, v_indices in clear_map.items():
        if v_indices:
            vg_by_idx[vg_idx].remove(v_indices)

    for bname, pairs in assign_map.items():
        vg = vg_by_name.get(bname)
        if vg is None:
            vg = mesh_obj.vertex_groups.new(name=bname)
            vg_by_name[bname] = vg
        for vi, w in pairs:
            vg.add([vi], w, "REPLACE")

    mesh_obj.data.update()
    return {
        "total_verts": len(verts),
        "dropped_groups": dropped_groups,
        "rescued_verts": rescued_verts,
    }


def bind_rigid_part(
    mesh_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    bone_name: str,
    vert_indices: Iterable[int] | None = None,
) -> None:
    """Bind a mesh or vertex subset rigidly (weight 1.0) to a single deform bone."""
    if bone_name not in arm_obj.data.bones:
        raise ValueError(f"Bone '{bone_name}' not found in '{arm_obj.name}'")
    if not arm_obj.data.bones[bone_name].use_deform:
        raise ValueError(f"Bone '{bone_name}' has use_deform=False")

    _ensure_armature_binding(mesh_obj, arm_obj)
    vg = mesh_obj.vertex_groups.get(bone_name) or mesh_obj.vertex_groups.new(name=bone_name)
    targets = (
        list(range(len(mesh_obj.data.vertices)))
        if vert_indices is None
        else sorted({int(i) for i in vert_indices})
    )
    if not targets:
        return
    for other_vg in mesh_obj.vertex_groups:
        if other_vg.name != bone_name:
            other_vg.remove(targets)
    vg.add(targets, 1.0, "REPLACE")
    mesh_obj.data.update()


def _resolve_part_masks(
    deform_bones: list[bpy.types.Bone],
    part_masks: dict[str, Iterable[int]] | None,
) -> tuple[dict[int, set[str]], set[str]]:
    """Map vertex_index -> allowed bone names, and track mask-exclusive bone names."""
    vert_allowed: dict[int, set[str]] = {}
    masked_bones: set[str] = set()
    if not part_masks:
        return vert_allowed, masked_bones

    all_names = [b.name for b in deform_bones]
    for key, v_iter in part_masks.items():
        matched = {n for n in all_names if n == key or n.startswith(key)}
        if not matched:
            continue
        masked_bones.update(matched)
        for vi in v_iter:
            vert_allowed.setdefault(int(vi), set()).update(matched)
    return vert_allowed, masked_bones


def bind_organic_analytic(
    mesh_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    part_masks: dict[str, Iterable[int]] | None = None,
    side_lock: bool = True,
    smooth_iters: int = 3,
) -> None:
    """Bind organic mesh via capsule-segment softmax + side isolation + bmesh Laplacian smoothing."""
    _ensure_armature_binding(mesh_obj, arm_obj)
    deform_bones = _get_deform_bones(arm_obj)
    if not deform_bones:
        raise ValueError(f"Armature '{arm_obj.name}' has no deform bones")

    mesh_mw = mesh_obj.matrix_world
    arm_mw = arm_obj.matrix_world
    arm_mw_inv = arm_mw.inverted()

    vert_allowed, masked_bones = _resolve_part_masks(deform_bones, part_masks)
    structural_bones = [
        b for b in deform_bones
        if not (len(deform_bones) > 1 and b.name == "root" and len(b.children) > 0)
    ] or deform_bones

    bone_info: list[tuple[str, Vector, Vector, str | None]] = []
    lengths: list[float] = []
    for b in structural_bones:
        h_w = arm_mw @ b.head_local
        t_w = arm_mw @ b.tail_local
        lengths.append(max((t_w - h_w).length, 1e-3))
        side = "l" if b.name.endswith("_l") else ("r" if b.name.endswith("_r") else None)
        bone_info.append((b.name, h_w, t_w, side))

    avg_len = sum(lengths) / max(len(lengths), 1)
    sigma = max(avg_len * 0.28, 0.045)
    inv_2sig2 = 1.0 / (2.0 * sigma * sigma)
    mid_tol = 0.008

    n_verts = len(mesh_obj.data.vertices)
    weights_per_vert: list[dict[str, float]] = [{} for _ in range(n_verts)]
    allowed_bones_per_vert: list[set[str]] = [set() for _ in range(n_verts)]

    for v in mesh_obj.data.vertices:
        vi = v.index
        p_w = mesh_mw @ v.co
        p_arm = arm_mw_inv @ p_w
        explicit_set = vert_allowed.get(vi)

        candidates: list[tuple[str, Vector, Vector]] = []
        for bname, h_w, t_w, side in bone_info:
            if explicit_set is not None:
                if bname not in explicit_set:
                    continue
            elif bname in masked_bones:
                continue

            if side_lock:
                if side == "l" and p_arm.x < -mid_tol:
                    continue
                if side == "r" and p_arm.x > mid_tol:
                    continue
            candidates.append((bname, h_w, t_w))

        if not candidates:
            # Fallback to any structural bone respecting explicit mask if present
            candidates = [
                (bname, h_w, t_w)
                for bname, h_w, t_w, _ in bone_info
                if explicit_set is None or bname in explicit_set
            ] or [(bname, h_w, t_w) for bname, h_w, t_w, _ in bone_info]

        allowed_bones_per_vert[vi] = {c[0] for c in candidates}
        scored: list[tuple[str, float]] = []
        min_d = float("inf")
        dists: list[tuple[str, float]] = []
        for bname, h_w, t_w in candidates:
            d, _ = _point_segment_distance(p_w, h_w, t_w)
            dists.append((bname, d))
            if d < min_d:
                min_d = d

        for bname, d in dists:
            # Shift by min_d for numerical stability in exp
            dd = d - min_d
            w = math.exp(-((dd * dd) * inv_2sig2) - (dd / max(sigma, 1e-3)))
            if w > 1e-5:
                scored.append((bname, w))

        scored.sort(key=lambda item: item[1], reverse=True)
        scored = scored[:4]
        tot = sum(w for _, w in scored)
        if tot > 0.0:
            weights_per_vert[vi] = {bname: w / tot for bname, w in scored}
        else:
            best_b = min(dists, key=lambda item: item[1])[0]
            weights_per_vert[vi] = {best_b: 1.0}

    # Pure-bmesh Laplacian weight smoothing
    if smooth_iters > 0 and n_verts > 0:
        bm = bmesh.new()
        bm.from_mesh(mesh_obj.data)
        bm.verts.ensure_lookup_table()
        neighbors: list[list[int]] = [
            [e.other_vert(bv).index for e in bv.link_edges] for bv in bm.verts
        ]
        bm.free()

        for _ in range(int(smooth_iters)):
            nxt: list[dict[str, float]] = []
            for vi in range(n_verts):
                nbrs = neighbors[vi]
                if not nbrs:
                    nxt.append(dict(weights_per_vert[vi]))
                    continue
                allowed = allowed_bones_per_vert[vi]
                accum: dict[str, float] = {}
                for bname, w in weights_per_vert[vi].items():
                    accum[bname] = accum.get(bname, 0.0) + 0.5 * w
                inv_n = 0.5 / len(nbrs)
                for ni in nbrs:
                    for bname, w in weights_per_vert[ni].items():
                        if bname in allowed:
                            accum[bname] = accum.get(bname, 0.0) + w * inv_n
                top4 = sorted(accum.items(), key=lambda kv: kv[1], reverse=True)[:4]
                s_tot = sum(w for _, w in top4)
                if s_tot > 0.0:
                    nxt.append({b: w / s_tot for b, w in top4})
                else:
                    nxt.append(dict(weights_per_vert[vi]))
            weights_per_vert = nxt

    for vg in list(mesh_obj.vertex_groups):
        mesh_obj.vertex_groups.remove(vg)
    vg_map: dict[str, bpy.types.VertexGroup] = {}
    for vi, wdict in enumerate(weights_per_vert):
        for bname, w in wdict.items():
            vg = vg_map.get(bname)
            if vg is None:
                vg = mesh_obj.vertex_groups.new(name=bname)
                vg_map[bname] = vg
            vg.add([vi], w, "REPLACE")

    sanitize_weights(mesh_obj, arm_obj, max_influences=4)


def bind_organic_heat_safe(
    mesh_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    part_masks: dict[str, Iterable[int]] | None = None,
) -> str:
    """Try 10x scaled Bone Heat; fall back automatically to bind_organic_analytic on any unweighted verts."""
    _ensure_object_mode()
    orig_arm_mw = arm_obj.matrix_world.copy()
    orig_mesh_mw = mesh_obj.matrix_world.copy()
    heat_ok = False

    # Detach parent before 10x scaling so mesh_obj doesn't inherit 10x * 10x = 100x scale
    # or retain a 0.1 matrix_parent_inverse from parent_set at 10x scale.
    mesh_obj.parent = None
    mesh_obj.matrix_parent_inverse = Matrix.Identity(4)
    mesh_obj.matrix_world = orig_mesh_mw
    for mod in list(mesh_obj.modifiers):
        if mod.type == "ARMATURE":
            mesh_obj.modifiers.remove(mod)
    bpy.context.view_layer.update()

    scale_10x = Matrix.Scale(10.0, 4)
    try:
        arm_obj.matrix_world = scale_10x @ orig_arm_mw
        mesh_obj.matrix_world = scale_10x @ orig_mesh_mw
        bpy.context.view_layer.update()

        bpy.ops.object.select_all(action="DESELECT")
        mesh_obj.select_set(True)
        arm_obj.select_set(True)
        bpy.context.view_layer.objects.active = arm_obj
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        heat_ok = True
    except RuntimeError:
        heat_ok = False
    finally:
        mesh_obj.parent = None
        mesh_obj.matrix_parent_inverse = Matrix.Identity(4)
        arm_obj.matrix_world = orig_arm_mw
        mesh_obj.matrix_world = orig_mesh_mw
        bpy.context.view_layer.update()
        # Keep at most one ARMATURE modifier and re-establish clean 1x binding
        arm_mods = [m for m in mesh_obj.modifiers if m.type == "ARMATURE"]
        for extra_mod in arm_mods[1:]:
            mesh_obj.modifiers.remove(extra_mod)
        _ensure_armature_binding(mesh_obj, arm_obj)

    # Enforce part_masks isolation if Bone Heat succeeded
    if heat_ok and part_masks:
        deform_bones = _get_deform_bones(arm_obj)
        vert_allowed, masked_bones = _resolve_part_masks(deform_bones, part_masks)
        vg_by_name = {vg.name: vg for vg in mesh_obj.vertex_groups}
        for bname in masked_bones:
            vg = vg_by_name.get(bname)
            if vg is None:
                continue
            disallowed = [
                v.index
                for v in mesh_obj.data.vertices
                if bname not in vert_allowed.get(v.index, set())
            ]
            if disallowed:
                vg.remove(disallowed)

    if not heat_ok or len(unweighted_vertex_indices(mesh_obj, arm_obj)) > 0:
        bind_organic_analytic(mesh_obj, arm_obj, part_masks=part_masks)
        return "analytic_fallback"

    sanitize_weights(mesh_obj, arm_obj, max_influences=4)
    return "bone_heat"


def bind_fk_chain_gradient(
    mesh_obj: bpy.types.Object,
    arm_obj: bpy.types.Object,
    chain_bones: list[str],
    vert_indices: Iterable[int] | None = None,
    axis_dir: Vector | tuple[float, float, float] | None = None,
) -> None:
    """Bind vertices with a smooth linear gradient along an ordered FK chain of deform bones."""
    if not chain_bones:
        raise ValueError("chain_bones must be non-empty")
    for bname in chain_bones:
        if bname not in arm_obj.data.bones:
            raise ValueError(f"Chain bone '{bname}' not found in '{arm_obj.name}'")

    _ensure_armature_binding(mesh_obj, arm_obj)
    mesh_mw = mesh_obj.matrix_world
    arm_mw = arm_obj.matrix_world
    targets = (
        list(range(len(mesh_obj.data.vertices)))
        if vert_indices is None
        else sorted({int(i) for i in vert_indices})
    )
    if not targets:
        return

    chain_pts = [arm_mw @ arm_obj.data.bones[b].head_local for b in chain_bones]
    chain_pts.append(arm_mw @ arm_obj.data.bones[chain_bones[-1]].tail_local)

    vg_map: dict[str, bpy.types.VertexGroup] = {}
    for bname in chain_bones:
        vg_map[bname] = mesh_obj.vertex_groups.get(bname) or mesh_obj.vertex_groups.new(name=bname)

    chain_set = set(chain_bones)
    for vg in mesh_obj.vertex_groups:
        if vg.name not in chain_set:
            vg.remove(targets)
        else:
            vg.remove(targets)

    if len(chain_bones) == 1:
        vg_map[chain_bones[0]].add(targets, 1.0, "REPLACE")
        mesh_obj.data.update()
        return

    if axis_dir is not None:
        ax = Vector(axis_dir).normalized()
        projs = [(mesh_mw @ mesh_obj.data.vertices[vi].co).dot(ax) for vi in targets]
        p_min, p_max = min(projs), max(projs)
        span = max(p_max - p_min, 1e-5)
        n_seg = len(chain_bones) - 1
        for vi, proj in zip(targets, projs):
            u = max(0.0, min(1.0, (proj - p_min) / span)) * n_seg
            idx = min(n_seg - 1, int(math.floor(u)))
            frac = u - idx
            if 1.0 - frac > 1e-4:
                vg_map[chain_bones[idx]].add([vi], 1.0 - frac, "REPLACE")
            if frac > 1e-4:
                vg_map[chain_bones[idx + 1]].add([vi], frac, "REPLACE")
    else:
        # Project each vertex onto piecewise chain bone segments
        cum_lens = [0.0]
        for i in range(len(chain_bones)):
            cum_lens.append(cum_lens[-1] + max((chain_pts[i + 1] - chain_pts[i]).length, 1e-5))
        total_len = max(cum_lens[-1], 1e-5)
        n_seg = len(chain_bones) - 1

        for vi in targets:
            p_w = mesh_mw @ mesh_obj.data.vertices[vi].co
            best_dist = float("inf")
            best_s = 0.0
            for i in range(len(chain_bones)):
                d, t = _point_segment_distance(p_w, chain_pts[i], chain_pts[i + 1])
                if d < best_dist:
                    best_dist = d
                    best_s = (cum_lens[i] + t * (cum_lens[i + 1] - cum_lens[i])) / total_len

            u = max(0.0, min(1.0, best_s)) * n_seg
            idx = min(n_seg - 1, int(math.floor(u)))
            frac = u - idx
            if 1.0 - frac > 1e-4:
                vg_map[chain_bones[idx]].add([vi], 1.0 - frac, "REPLACE")
            if frac > 1e-4:
                vg_map[chain_bones[idx + 1]].add([vi], frac, "REPLACE")

    if vert_indices is None:
        sanitize_weights(mesh_obj, arm_obj, max_influences=4)
    else:
        mesh_obj.data.update()
