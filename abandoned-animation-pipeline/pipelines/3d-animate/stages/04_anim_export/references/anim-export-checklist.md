# Animation Export Checklist

Verify before finalizing `06_animate/check.md` and exporting under `exports/<profile>/`:

1. Every clip in `06_animate/merged/clips_meta.json` has `06_animate/clips/<clip>/check.md` starting with `pass`.
2. `06_animate/merged/metrics.json` has `"passed": true` (`ANIM_CLIPS_VALID`, `ANIM_TARGETS_VALID`, `ANIM_SAMPLERS_CLEAN`, `ANIM_BONE_SCALE_CLEAN`, `ANIM_LOOP_CONTINUITY`, `ANIM_FLOOR_CONTACT_SANITY`).
3. `export_asset.py --with-animations` copies `anim_<clip>.gif` previews, populates `manifest.json` `extensions.animations[]` matching GLB `animations[0..K-1]`, and passes `ANIM_MANIFEST_SYNC`.
4. For scenes, `exports/<profile>/scenes/<scene-id>/scene_manifest.json` passes `_shared/schemas/scene-manifest.schema.json` and `outputs.preview_gif` resolves on disk.
