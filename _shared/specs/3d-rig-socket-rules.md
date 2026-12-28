# 3D Rigging & Socketing Rules

Hard deterministic and structural rules for rigged, vertex-wind, and socketed Raylib `.glb` assets, configured via [default-lowpoly.toml](../profiles/default-lowpoly.toml) or [raylib-retro.toml](../profiles/raylib-retro.toml). Complements [3d-raylib-rules.md](3d-raylib-rules.md).

## Raylib 5.x/6.0 & Blender 5.3 Hard Constraints

- **Single skin**: Max `1` glTF `skin` per `.glb` (`rigging_3d.max_skins = 1`).
- **Bone budgets**: `1 <= joints <= min(budgets_3d.<cat>.max_bones, 255)` (`default-lowpoly`: 64 char / 32 prop & env; `raylib-retro`: 32 char / 16 prop & env). `255` is the Raylib `unsigned char` `Mesh.boneIds` hard cap.
- **Bone naming**: Every joint node name is unique, `1..31` ASCII bytes (`BoneInfo.name[32]`), `snake_case` (`^[a-z0-9][a-z0-9_]*$`), never `"neutral_bone"`, and never prefixed `mch_`, `org_`, or `ctrl_`.
- **Influences & skinning**: Strictly `<= 4` influences/vertex (`JOINTS_0` + `WEIGHTS_0` `VEC4`; zero `JOINTS_1+`/`WEIGHTS_1+`). Weights finite `>= 0.0`, sum `1.0 ± 1e-3`, zero unweighted vertices. All mesh primitives carry `skin: 0`, `JOINTS_0`, `WEIGHTS_0`, and `NORMAL`.
- **Rest pose & scale**: Joint rest scale `(1, 1, 1) ± 1e-3`, positive determinant, finite invertible `inverseBindMatrices`. All structural/root/chain bones set `eb.use_deform = True` so `export_def_bones=True` preserves the single-root hierarchy.
- **Blender 5.3 export flags**:
  - Rigged (`rigged=True`): `export_apply=False` (pre-apply all non-Armature constructive modifiers like `Mirror`/`Bevel`/`Solidify` before export), `export_skins=True`, `export_def_bones=True`, `export_all_influences=False`, `export_influence_nb=4`, `export_rest_position_armature=True`, `export_armature_object_remove=False`, `export_leaf_bone=False`, `export_extras=True`, `export_vertex_color="ACTIVE"`.
  - Static (`rigged=False`, including `foliage_vertex_wind` and static socketed props): `export_apply=True`, `export_skins=False`, `export_extras=True`, `export_vertex_color="ACTIVE"`.
- **Empty node & socket storage**: Sockets export as `socket_<name>` glTF Empty nodes (`manifest_and_gltf_empty`, default) carrying metadata in `extras`, and canonically in `manifest.json` (`extensions.sockets[]`). Profiles may set `socket_storage = "manifest_only"` (strips Empty nodes from exported `<id>.glb` and emits `gltf_node: null`) or opt into `bake_socket_bones = true` (bakes `use_deform=True` socket bones into the skin).

## Coordinate Basis & Socket Mating Math

- **Blender `Z`-up -> glTF `Y`-up**: Similarity transform $P = R_X(-\pi/2)$ maps $\mathbf{p}_{\text{yup}} = (x_b, z_b, -y_b)$, $M_{\text{yup}} = P\,M_{\text{bl}}\,P^{-1}$, and quaternion `(x, y, z, w)` as $(q_x, q_z, -q_y, q_w)$. Identity in Blender exports as identity in glTF (`+Y` up, `+Z` forward).
- **Blender bone-tail parenting compensation**: Bone-parented Empties evaluate relative to the bone's **tail**, not head:
  $$M_{\text{tail},w} = M_{\text{arm},w} \cdot \text{bone.matrix\_local} \cdot T(0,\; \text{bone.length},\; 0), \qquad \text{emp.matrix\_basis} = (M_{\text{tail},w})^{-1} \cdot M_{\text{socket},w}$$
- **Raylib world socket matrix**:
  - Static (`parent_bone == null`): $M_{\text{socket},w} = M_{\text{parent},w} \cdot M_{\text{model\_bind}}$
  - Rigged (`boneIndex >= 0`): $M_{\text{skin}} = M_{\text{framePose}}[\text{boneIndex}] \cdot (M_{\text{bindPose}}[\text{boneIndex}])^{-1}$; $M_{\text{socket},w} = M_{\text{parent},w} \cdot M_{\text{skin}} \cdot M_{\text{model\_bind}}$
- **Mating formulas** (column-vector convention):
  - `aligned` (`equip` ↔ `grip`, `mount`, `seat`, `fx`, `interact`, `camera`, `aim`): $M_{B,w} = M_{A,\text{socket},w} \cdot (M_{B,\text{socket\_model\_bind}})^{-1}$
  - `opposing` (`snap` ↔ `snap`, outward `+Z` normal, optional roll $\theta = k \cdot \text{snap\_roll\_step\_deg}$): $M_{B,w} = M_{A,\text{socket},w} \cdot R_Y(\pi) \cdot R_Z(\theta) \cdot (M_{B,\text{socket\_model\_bind}})^{-1}$

## Extensible Archetype Catalog (`ARCHETYPE_REGISTRY`)

- **Humanoid Core (`humanoid_core`, 22 bones)** — Canonical retargeting tree (`root` at `(0,0,0)` floor-projected, default `a_pose` 45° or `t_pose`):
  - Spine/Head: `root -> hips -> spine -> chest -> neck -> head`
  - Arms (`_l` / `_r`): `chest -> shoulder_{l,r} -> upper_arm_{l,r} -> lower_arm_{l,r} -> hand_{l,r}`
  - Legs (`_l` / `_r`): `hips -> thigh_{l,r} -> shin_{l,r} -> foot_{l,r} -> toe_{l,r}`
  - Retargeting: `hips` carries translation; all limb joints share Raylib/Mixamo hierarchical names for direct animation clip retargeting.
- **Character archetypes**: `humanoid_fingers` (30 simple / 52 full finger joints), `quadruped`, `winged_biped`, `multi_limbed`, `serpentine`, `floating_drone`, `mech` (rigid part binds), `squash_stretch`, `turret`.
- **Prop/Object archetypes**: `none` (static), `articulated_rigid` (hinges/doors/chests/levers, `1.0` rigid weights), `soft_chain` (FK chains), `vehicle` (chassis + wheel/turret bones).
- **Environment & Foliage archetypes**: `none` (static), `kinetic_structure` (windmill/waterwheel/drawbridge), `foliage_bones` (hero/choppable trunk+branch bones), and `foliage_vertex_wind` (default foliage mode):
  - **`foliage_vertex_wind` `COLOR_0` RGBA contract** (Crytek / GPU Gems 3): static mesh (`bone_count: 0`, `root_bone: null`, `bones: []`, `max_influences_per_vertex: 0`) carrying active RGBA vertex color attribute: `R` = primary trunk/branch sway phase, `G` = branch flutter phase, `B` = leaf/tip flutter amplitude, `A` = vertical bend stiffness/height gradient (`0` anchored at base, `1` at tips).
- **Additive secondary chains**: `cape_01..N`, `tail_01..N`, `hair_01..N`, `wing_*`, `skirt_*` attachable to any parent bone.

## Canonical Socket Taxonomy (`SOCKET_TYPE_REGISTRY`)

Every socket uses `+Y` up / `+Z` forward in `model_bind` space (`scale = [1,1,1]`) and is named `^[a-z0-9][a-z0-9_]*$` (`<= 63` chars). Unknown custom types default to `mate_mode = "aligned"`.

| Type | `mate_mode` | Purpose & Orientation Rule |
|---|---|---|
| `equip` | `aligned` | Character hand/body mount (`+Y` along blade/up, `+Z` forward aim) |
| `grip` | `aligned` | Handheld prop grip origin mating into `equip` |
| `mount` | `aligned` | Surface/prop mount (`+Y` normal up, `+Z` forward) |
| `snap` | `opposing` | Modular kit port (`+Z` points outward normal from port face, `+Y` up) |
| `fx` | `aligned` | Particle/VFX emitter anchor |
| `interact` | `aligned` | Player interaction/prompt target |
| `seat` | `aligned` | Character sit/ride anchor (`+Y` up, `+Z` facing) |
| `camera` | `aligned` | Camera framing/look anchor (`+Z` forward) |
| `aim` | `aligned` | Muzzle/aim direction (`+Z` forward) |

## Deterministic Rules (`RIG_*`, `SOCKET_*`, `MESH_TRANSFORMS_APPLIED`)

### GLB Rig Checks (`_tools/validate_gltf.py`)
Run automatically when `len(skins) > 0` or declared `rig_archetype` is bone-bearing (not `none` / `foliage_vertex_wind`). If bone-bearing and `len(skins) == 0`, `RIG_SINGLE_SKIN` fails and remaining `RIG_*` checks emit structured `passed=False` records.

| Rule ID | Pass Condition |
|---|---|
| `RIG_SINGLE_SKIN` | `len(skins) == 1` (fails if `> 1` or `== 0` for bone-bearing `rig_archetype`). |
| `RIG_BONE_BUDGET` | `1 <= len(skin.joints) <= min(budgets_3d.<cat>.max_bones, rigging_3d.hard_max_bones)`. |
| `RIG_BONE_NAMES_RAYLIB` | Joint names unique, `1..max_bone_name_len` (31) ASCII bytes, `^[a-z0-9][a-z0-9_]*$`, not `"neutral_bone"`, no `mch_`/`org_`/`ctrl_` prefix. |
| `RIG_ALL_PRIMITIVES_SKINNED` | Every mesh node has `skin == 0`; every primitive has `JOINTS_0`, `WEIGHTS_0`, and `NORMAL`. |
| `RIG_WEIGHT_LIMIT_4` | Zero `JOINTS_1+`/`WEIGHTS_1+`; `JOINTS_0` & `WEIGHTS_0` `VEC4` match `POSITION` count; decoded joint indices `0 <= j < len(skin.joints)` and `< 256`. |
| `RIG_WEIGHT_NORMALIZED` | Decoded `WEIGHTS_0` finite `>= 0.0` with `abs(sum(w) - 1.0) <= weight_sum_tolerance` (`1e-3`) per vertex; zero unweighted vertices. |
| `RIG_IBM_FINITE_AND_MATCH` | `inverseBindMatrices` is `MAT4` `FLOAT` (5126) with `count == len(skin.joints)`; all entries finite and invertible (`abs(det) > 1e-6`). |
| `RIG_HIERARCHY_VALID` | `skin.joints` form an acyclic DAG with a single root joint inside `skin.joints`. |
| `RIG_BONE_SCALE_CLEAN` | Every joint node has rest scale `(1, 1, 1) ± max_bone_scale_error` (`1e-3`) and positive determinant. |

### Blender Socket & Transform Checks (`_tools/blender/validate_3d.py`)
`SOCKET_*` checks run when any `socket_*` node exists or `CONTEXT.md` `sockets` is non-empty.

| Rule ID | Pass Condition |
|---|---|
| `SOCKET_SPEC_COMPLETE` | Every brief-declared socket exists as `socket_<name>`; every `socket_*` node has unique `snake_case` name (`<= max_socket_name_len`), valid `type`, and `mate_mode in {"aligned","opposing"}`. |
| `SOCKET_PARENT_EXISTS` | If `parent_bone != null`, `len(skins) == 1` and `parent_bone` is in `skin.joints` (and Blender Empty `parent_type=='BONE'`). If `len(skins) == 0`, `parent_bone` must be `null`. |
| `SOCKET_TRANSFORM_VALID` | `model_bind.position` finite, `rotation_quat` unit length (`abs(norm - 1.0) <= 1e-3`), `scale` `(1,1,1) ± 1e-3`; glTF node scale `(1,1,1) ± 1e-3`. |
| `SOCKET_BOUNDS_SANITY` | Every socket `model_bind.position[i]` lies within `[min_yup[i] - margin, max_yup[i] + margin]`, where `margin = max(max(size_yup), 0.25) * sockets_3d.socket_bounds_margin_ratio`. |
| `MESH_TRANSFORMS_APPLIED` | Blender `MESH` and `ARMATURE` objects (and glTF mesh/armature-root nodes) have identity TRS; `skin.joints` and `socket_*` Empty nodes are exempt from `(0,0,0)` loc/rot checks. |
