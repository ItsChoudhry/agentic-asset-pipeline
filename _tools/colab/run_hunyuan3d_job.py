#!/usr/bin/env python3
"""Remote Google AI Ultra Colab worker script for Asset Factory (`Hunyuan3D-2.1`).

Executed directly on a Colab GPU VM via `google-colab-cli`:
  colab exec -s af-gen3d -f _tools/colab/run_hunyuan3d_job.py --timeout 0 \
      --env AF_JOB_MANIFEST=/content/af_jobs/manifest.json

Features:
- Idempotent one-time setup of Tencent-Hunyuan/Hunyuan3D-2.1 + native PBR rasterizer/renderer.
- Persistent in-kernel pipeline cache (`builtins._AF_HY3D_STATE`) so back-to-back calls
  in a warm `--keep-alive` session or multi-asset `--batch` manifest load weights ONCE.
- Automatic VRAM adaptation (A100 40/80GB full speed vs L4 24GB low-VRAM mode).
- Safe `.glb` verification & PBR OBJ->GLB conversion via `hy3dpaint.convert_utils`.
"""

from __future__ import annotations

import builtins
import gc
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_DIR = Path("/content/Hunyuan3D-2.1")
SETUP_MARKER = REPO_DIR / ".af_setup_done"
DEFAULT_MANIFEST = Path("/content/af_jobs/manifest.json")
GLB_MAGIC = b"glTF"


def _log(msg: str) -> None:
    print(f"[af-hy3d] {msg}", flush=True)


def _run(cmd: list[str], *, cwd: Path | None = None) -> None:
    _log(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def detect_gpu() -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU available on this Colab runtime. Provision with `--gpu A100` or `--gpu L4`."
        )
    name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    low_vram = vram_gb < 30.0
    info = {
        "gpu_name": name,
        "vram_gb": round(vram_gb, 2),
        "low_vram_mode": low_vram,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
    _log(
        f"GPU ready: {name} | VRAM={vram_gb:.1f} GB | low_vram={low_vram} | "
        f"torch={torch.__version__} (CUDA {torch.version.cuda})"
    )
    return info


def ensure_hunyuan3d_installed() -> None:
    """Idempotently clone Hunyuan3D-2.1, install deps, compile native PBR extensions, fetch ESRGAN."""
    if not REPO_DIR.exists():
        _run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git",
                str(REPO_DIR),
            ]
        )

    if not SETUP_MARKER.exists():
        t0 = time.time()
        _log("Installing Hunyuan3D-2.1 Python dependencies (one-time per VM)...")
        req_file = REPO_DIR / "requirements.txt"
        if req_file.is_file():
            # Keep Colab's preinstalled CUDA PyTorch intact while installing Hunyuan3D deps
            lines = []
            for raw in req_file.read_text(encoding="utf-8").splitlines():
                stripped = raw.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                low = stripped.lower()
                if low.startswith(("torch==", "torchvision==", "torchaudio==", "torch>", "torch<")):
                    continue
                lines.append(stripped)
            filtered_req = REPO_DIR / "requirements_colab_filtered.txt"
            filtered_req.write_text("\n".join(lines) + "\n", encoding="utf-8")
            _run([sys.executable, "-m", "pip", "install", "-q", "-r", str(filtered_req)], cwd=REPO_DIR)

        # Ensure pygltflib + trimesh + rembg helpers are present
        _run([sys.executable, "-m", "pip", "install", "-q", "pygltflib", "trimesh"], cwd=REPO_DIR)

        # Compile native custom rasterizer & differentiable renderer for PBR texture painting
        raster_dir = REPO_DIR / "hy3dpaint" / "custom_rasterizer"
        if raster_dir.is_dir():
            _run(
                [sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "-e", str(raster_dir)],
                cwd=REPO_DIR,
            )

        diff_dir = REPO_DIR / "hy3dpaint" / "DifferentiableRenderer"
        compile_sh = diff_dir / "compile_mesh_painter.sh"
        if compile_sh.is_file():
            _run(["bash", "compile_mesh_painter.sh"], cwd=diff_dir)

        # Fetch Real-ESRGAN checkpoint for PBR texture upscaling
        ckpt_dir = REPO_DIR / "hy3dpaint" / "ckpt"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        esrgan_dst = ckpt_dir / "RealESRGAN_x4plus.pth"
        if not esrgan_dst.exists():
            _run(
                [
                    "wget",
                    "-q",
                    "-O",
                    str(esrgan_dst),
                    "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
                ]
            )

        SETUP_MARKER.write_text(f"installed_at={time.time()}\n", encoding="utf-8")
        _log(f"Hunyuan3D-2.1 setup finished in {time.time() - t0:.1f}s")

    for sub in (REPO_DIR, REPO_DIR / "hy3dshape", REPO_DIR / "hy3dpaint"):
        s = str(sub)
        if s not in sys.path:
            sys.path.insert(0, s)


def _get_state() -> dict[str, Any]:
    state = getattr(builtins, "_AF_HY3D_STATE", None)
    if state is None:
        state = {}
        setattr(builtins, "_AF_HY3D_STATE", state)
    return state


def get_pipelines(*, need_texture: bool, max_num_view: int, paint_resolution: int, low_vram: bool) -> dict[str, Any]:
    """Load and cache Hunyuan3D-2.1 shape + PBR paint pipelines in kernel memory."""
    state = _get_state()
    os.chdir(REPO_DIR)

    try:
        from torchvision_fix import apply_fix  # type: ignore

        apply_fix()
    except Exception:
        pass

    if "rembg" not in state:
        from hy3dshape.rembg import BackgroundRemover  # type: ignore

        state["rembg"] = BackgroundRemover()

    if "shape" not in state:
        t0 = time.time()
        _log("Loading Hunyuan3D-2.1 shape DiT pipeline (tencent/Hunyuan3D-2.1)...")
        from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline  # type: ignore

        pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2.1")
        if low_vram and hasattr(pipe, "enable_model_cpu_offload"):
            pipe.enable_model_cpu_offload()
        state["shape"] = pipe
        _log(f"Shape pipeline loaded in {time.time() - t0:.1f}s")

    paint_key = f"paint_{max_num_view}_{paint_resolution}"
    if need_texture and paint_key not in state:
        t0 = time.time()
        _log(f"Loading Hunyuan3D-2.1 PBR paint pipeline (views={max_num_view}, res={paint_resolution})...")
        from textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline  # type: ignore

        conf = Hunyuan3DPaintConfig(max_num_view, paint_resolution)
        conf.realesrgan_ckpt_path = str(REPO_DIR / "hy3dpaint" / "ckpt" / "RealESRGAN_x4plus.pth")
        conf.multiview_cfg_path = str(REPO_DIR / "hy3dpaint" / "cfgs" / "hunyuan-paint-pbr.yaml")
        conf.custom_pipeline = str(REPO_DIR / "hy3dpaint" / "hunyuanpaintpbr")
        state[paint_key] = Hunyuan3DPaintPipeline(conf)
        _log(f"PBR paint pipeline loaded in {time.time() - t0:.1f}s")

    return state


def _reduce_mesh_faces(mesh: Any, target_faces: int) -> Any:
    """Optionally reduce raw marching-cubes mesh face count before PBR UV baking."""
    if target_faces <= 0:
        return mesh
    try:
        cur_faces = len(mesh.faces)
    except Exception:
        return mesh
    if cur_faces <= target_faces:
        return mesh

    try:
        from hy3dshape.postprocessors import FaceReducer  # type: ignore

        reducer = FaceReducer()
        reduced = reducer(mesh, max_facenum=target_faces)
        _log(f"FaceReducer: {cur_faces:,} -> {len(reduced.faces):,} faces")
        return reduced
    except Exception as exc:
        _log(f"FaceReducer unavailable ({exc}); trying trimesh simplify...")
        try:
            reduced = mesh.simplify_quadric_decimation(face_count=target_faces)
            _log(f"trimesh simplify: {cur_faces:,} -> {len(reduced.faces):,} faces")
            return reduced
        except Exception as exc2:
            _log(f"Mesh decimation skipped ({exc2}); local Blender autorig_3d.py will decimate.")
            return mesh


def _ensure_glb_output(produced_path: Path, final_glb: Path) -> Path:
    """Guarantee `final_glb` is a valid binary glTF 2.0 (.glb) with packed PBR textures."""
    final_glb.parent.mkdir(parents=True, exist_ok=True)
    tmp_glb = final_glb.with_suffix(".glb.tmp")

    # Case 1: paint pipeline already wrote a valid GLB
    if produced_path.is_file() and produced_path.read_bytes()[:4] == GLB_MAGIC:
        if produced_path.resolve() != final_glb.resolve():
            shutil.copy2(produced_path, tmp_glb)
            tmp_glb.replace(final_glb)
        return final_glb

    # Case 2: paint pipeline wrote an OBJ + PBR texture maps (.jpg/.png sidecars)
    obj_candidates = [produced_path] if produced_path.suffix.lower() == ".obj" else []
    if not obj_candidates:
        alt_obj = produced_path.with_suffix(".obj")
        if alt_obj.is_file():
            obj_candidates.append(alt_obj)

    if obj_candidates and obj_candidates[0].is_file():
        obj_path = obj_candidates[0]
        stem = str(obj_path.with_suffix(""))
        textures: dict[str, str] = {}
        for key, suffixes in (
            ("albedo", ("_albedo.jpg", "_albedo.png", ".jpg", ".png")),
            ("metallic", ("_metallic.jpg", "_metallic.png")),
            ("roughness", ("_roughness.jpg", "_roughness.png")),
        ):
            for sfx in suffixes:
                cand = Path(stem + sfx)
                if cand.is_file():
                    textures[key] = str(cand)
                    break

        if textures:
            try:
                from hy3dpaint.convert_utils import create_glb_with_pbr_materials  # type: ignore

                create_glb_with_pbr_materials(
                    obj_path=str(obj_path),
                    textures_dict=textures,
                    output_path=str(tmp_glb),
                )
                if tmp_glb.is_file() and tmp_glb.read_bytes()[:4] == GLB_MAGIC:
                    tmp_glb.replace(final_glb)
                    return final_glb
            except Exception as exc:
                _log(f"create_glb_with_pbr_materials fallback triggered: {exc}")

        import trimesh

        loaded = trimesh.load(str(obj_path))
        loaded.export(str(tmp_glb), file_type="glb")
        tmp_glb.replace(final_glb)
        return final_glb

    raise RuntimeError(f"Expected valid GLB or OBJ output, got: {produced_path}")


def run_single_job(job: dict[str, Any], gpu_info: dict[str, Any]) -> dict[str, Any]:
    import torch
    from PIL import Image

    job_id = str(job.get("id") or "asset")
    image_path = Path(job["image"])
    out_glb = Path(job["out"])
    texture = bool(job.get("texture", True))
    remove_bg = bool(job.get("remove_background", True))
    face_count = int(job.get("face_count", 32000))
    octree_resolution = int(job.get("octree_resolution", 384))
    steps = int(job.get("num_inference_steps", 30))
    guidance = float(job.get("guidance_scale", 5.5))
    seed = int(job.get("seed", 42))
    max_num_view = int(job.get("max_num_view", 6))
    paint_res = int(job.get("paint_resolution", 512))

    if not image_path.is_file():
        raise FileNotFoundError(f"Job '{job_id}': input image not found at {image_path}")

    t_start = time.time()
    _log(
        f"=== Job '{job_id}': steps={steps}, octree={octree_resolution}, "
        f"faces={face_count}, texture={texture}, seed={seed} ==="
    )

    state = get_pipelines(
        need_texture=texture,
        max_num_view=max_num_view,
        paint_resolution=paint_res,
        low_vram=bool(gpu_info["low_vram_mode"]),
    )

    img = Image.open(image_path).convert("RGBA")
    if remove_bg:
        # Run rembg if image is opaque (no existing alpha cutout)
        alpha_extrema = img.getchannel("A").getextrema()
        if alpha_extrema == (255, 255):
            _log(f"Running background removal on {image_path.name}...")
            img = state["rembg"](img.convert("RGB"))

    shape_pipe = state["shape"]
    call_sig = inspect.signature(shape_pipe.__call__)
    shape_kwargs: dict[str, Any] = {"image": img}
    optional_args = {
        "num_inference_steps": steps,
        "guidance_scale": guidance,
        "octree_resolution": octree_resolution,
        "generator": torch.Generator(device="cuda").manual_seed(seed),
    }
    for k, v in optional_args.items():
        if k in call_sig.parameters:
            shape_kwargs[k] = v

    t_shape = time.time()
    mesh = shape_pipe(**shape_kwargs)[0]
    shape_sec = time.time() - t_shape
    _log(f"Shape generated in {shape_sec:.1f}s (faces={len(mesh.faces):,})")

    mesh = _reduce_mesh_faces(mesh, face_count)

    work_dir = out_glb.parent / f"_work_{job_id}"
    work_dir.mkdir(parents=True, exist_ok=True)
    untextured_glb = work_dir / f"{job_id}_shape.glb"
    mesh.export(str(untextured_glb))

    paint_sec = 0.0
    if texture:
        t_paint = time.time()
        paint_key = f"paint_{max_num_view}_{paint_res}"
        paint_pipe = state[paint_key]
        painted_target = work_dir / f"{job_id}_painted.glb"
        # Save clean PNG for paint pipeline
        clean_img_path = work_dir / f"{job_id}_clean.png"
        img.save(clean_img_path, format="PNG")
        res_path = paint_pipe(
            mesh_path=str(untextured_glb),
            image_path=str(clean_img_path),
            output_mesh_path=str(painted_target),
        )
        paint_sec = time.time() - t_paint
        produced = Path(res_path) if res_path else painted_target
        _log(f"PBR texture painted in {paint_sec:.1f}s -> {produced.name}")
        _ensure_glb_output(produced, out_glb)
    else:
        _ensure_glb_output(untextured_glb, out_glb)

    glb_bytes = out_glb.read_bytes()
    if len(glb_bytes) < 20 or glb_bytes[:4] != GLB_MAGIC:
        raise RuntimeError(f"Job '{job_id}': output failed glTF binary magic check: {out_glb}")

    total_sec = time.time() - t_start
    result = {
        "id": job_id,
        "output_glb": str(out_glb),
        "output_bytes": len(glb_bytes),
        "output_sha256": hashlib.sha256(glb_bytes).hexdigest(),
        "shape_seconds": round(shape_sec, 2),
        "paint_seconds": round(paint_sec, 2),
        "total_seconds": round(total_sec, 2),
        "gpu": gpu_info,
    }
    _log(f"Job '{job_id}' DONE in {total_sec:.1f}s ({len(glb_bytes) / 1e6:.2f} MB)")

    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> int:
    manifest_path = Path(os.environ.get("AF_JOB_MANIFEST", str(DEFAULT_MANIFEST)))
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Job manifest not found on Colab VM: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    jobs = manifest.get("jobs") or []
    if not jobs:
        raise ValueError(f"Manifest {manifest_path} contains no jobs")

    gpu_info = detect_gpu()
    ensure_hunyuan3d_installed()

    results = []
    for job in jobs:
        results.append(run_single_job(job, gpu_info))

    results_path = manifest_path.parent / "results.json"
    results_path.write_text(
        json.dumps({"gpu": gpu_info, "results": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    _log(f"All {len(results)} job(s) completed -> {results_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
