#!/usr/bin/env python3
"""Remote Google AI Ultra Colab worker script for agentic-asset-pipeline (`Hunyuan3D-2.1`).

Executed directly on a Colab GPU VM via `google-colab-cli`:
  colab exec -s af-gen3d -f _tools/colab/run_hunyuan3d_job.py --timeout 0 \
      --env AF_JOB_MANIFEST=/content/af_jobs/manifest.json

Features:
- Automatically bootstraps an isolated Python 3.10 `uv` venv (`/content/hy3d_venv`)
  when Colab's default kernel is Python 3.12+ (e.g. 3.13), installing prebuilt wheels
  matching the VM's exact CUDA toolkit in ~45s (zero slow mirrors, zero `bpy`/`deepspeed` bloat).
- Idempotent one-time setup of Tencent-Hunyuan/Hunyuan3D-2.1 + native PBR rasterizer/renderer.
- Automatic VRAM adaptation:
  - A100/H100/G4 (>=30GB): keeps shape + PBR paint hot in VRAM across batch jobs.
  - T4 16GB / L4 24GB (<30GB): sequential shape -> offload/free VRAM -> PBR paint with
    expandable CUDA segments and automatic 6-view -> 4-view OOM fallback.
- Safe `.glb` verification & PBR OBJ->GLB conversion via `hy3dpaint.convert_utils`.
"""

from __future__ import annotations

import builtins
import gc
import hashlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_DIR = Path("/content/Hunyuan3D-2.1")
VENV_DIR = Path("/content/hy3d_venv")
VENV_PYTHON = VENV_DIR / "bin" / "python"
SETUP_MARKER = VENV_DIR / ".af_hy3d_ready_v2"
DEFAULT_MANIFEST = Path("/content/af_jobs/manifest.json")
REMOTE_SELF_PATH = Path("/content/af_jobs/run_hunyuan3d_job.py")
GLB_MAGIC = b"glTF"

# Curated Python 3.10 inference dependencies for Hunyuan3D-2.1 (no gradio/fastapi/deepspeed/bpy bloat)
HY3D_PY310_PACKAGES = [
    "setuptools<76",
    "wheel",
    "ninja==1.11.1.1",
    "pybind11==2.13.4",
    "transformers==4.46.0",
    "diffusers==0.30.0",
    "accelerate==1.1.1",
    "pytorch-lightning==1.9.5",
    "huggingface-hub==0.30.2",
    "safetensors==0.4.4",
    "numpy==1.24.4",
    "scipy==1.14.1",
    "einops==0.8.0",
    "opencv-python-headless==4.10.0.84",
    "imageio==2.36.0",
    "scikit-image==0.24.0",
    "rembg==2.0.65",
    "realesrgan==0.3.0",
    "basicsr==1.4.2",
    "trimesh==4.4.7",
    "pymeshlab==2022.2.post3",
    "pygltflib==1.16.3",
    "xatlas==0.0.9",
    "omegaconf==2.3.0",
    "pyyaml==6.0.2",
    "configargparse==1.7",
    "tqdm==4.66.5",
    "psutil==6.0.0",
    "onnxruntime==1.19.2",
    "torchmetrics==1.6.0",
    "pydantic==2.10.6",
    "timm",
    "torchdiffeq",
    "pillow",
    "kornia",
    "opencv-python==4.10.0.84",
]


def _log(msg: str) -> None:
    print(f"[af-hy3d] {msg}", flush=True)


def _run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    _log(f"$ {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def _detect_nvcc_cuda_tag() -> str:
    """Detect VM's CUDA toolkit version to match PyTorch wheels for CUDAExtension compilation."""
    try:
        out = subprocess.check_output(["nvcc", "--version"], text=True, stderr=subprocess.STDOUT)
        m = re.search(r"release\s+(\d+)\.(\d+)", out)
        if m:
            major, minor = int(m.group(1)), int(m.group(2))
            if major >= 13:
                return "cu130"
            if major == 12 and minor >= 8:
                return "cu128"
            if major == 12 and minor >= 6:
                return "cu126"
            return "cu124"
    except Exception:
        pass
    return "cu124"


def _detect_gpu_arch_list() -> str:
    """Return active GPU compute capability (e.g. '7.5', '8.0') for fast CUDA extension builds."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True,
        ).strip()
        caps = sorted({line.strip() for line in out.splitlines() if line.strip()})
        if caps:
            return ";".join(caps)
    except Exception:
        pass
    return "7.5;8.0;8.6;8.9;9.0"


def ensure_repo_and_venv() -> None:
    """Clone Hunyuan3D-2.1 and build isolated Python 3.10 uv venv + native PBR extensions once."""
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

    if SETUP_MARKER.exists() and VENV_PYTHON.is_file():
        return

    t0 = time.time()
    uv_bin = shutil.which("uv") or "/usr/local/bin/uv"
    if not Path(uv_bin).exists():
        _run([sys.executable, "-m", "pip", "install", "uv"])
        uv_bin = shutil.which("uv") or "/usr/local/bin/uv"

    if not VENV_PYTHON.is_file():
        _log("Creating isolated Python 3.10 venv via uv (/content/hy3d_venv)...")
        _run([uv_bin, "venv", str(VENV_DIR), "--python", "3.10"])

    cuda_tag = _detect_nvcc_cuda_tag()
    torch_index = f"https://download.pytorch.org/whl/{cuda_tag}"
    _log(f"Installing PyTorch ({cuda_tag}) into /content/hy3d_venv...")
    try:
        _run(
            [
                uv_bin,
                "pip",
                "install",
                "--python",
                str(VENV_PYTHON),
                "torch",
                "torchvision",
                "--index-url",
                torch_index,
            ]
        )
    except subprocess.CalledProcessError:
        _log(f"Fallback: installing PyTorch cu124 into /content/hy3d_venv...")
        _run(
            [
                uv_bin,
                "pip",
                "install",
                "--python",
                str(VENV_PYTHON),
                "torch==2.5.1",
                "torchvision==0.20.1",
                "--index-url",
                "https://download.pytorch.org/whl/cu124",
            ]
        )

    _log("Installing curated Hunyuan3D-2.1 Python 3.10 inference packages via uv...")
    _run([uv_bin, "pip", "install", "--python", str(VENV_PYTHON), *HY3D_PY310_PACKAGES])

    # Patch basicsr torchvision functional_tensor import if newer torchvision is installed
    patch_code = (
        "import pathlib, site\n"
        "for sp in site.getsitepackages():\n"
        "    f = pathlib.Path(sp) / 'basicsr' / 'data' / 'degradations.py'\n"
        "    if f.is_file():\n"
        "        txt = f.read_text()\n"
        "        old = 'from torchvision.transforms.functional_tensor import rgb_to_grayscale'\n"
        "        new = 'from torchvision.transforms.functional import rgb_to_grayscale'\n"
        "        if old in txt:\n"
        "            f.write_text(txt.replace(old, new))\n"
        "            print('Patched basicsr degradations.py')\n"
    )
    _run([str(VENV_PYTHON), "-c", patch_code])

    # Compile custom_rasterizer targeting active GPU architecture
    build_env = os.environ.copy()
    build_env["TORCH_CUDA_ARCH_LIST"] = _detect_gpu_arch_list()
    build_env["PATH"] = f"{VENV_DIR / 'bin'}:{build_env.get('PATH', '')}"
    raster_dir = REPO_DIR / "hy3dpaint" / "custom_rasterizer"
    if raster_dir.is_dir():
        _log(f"Compiling custom_rasterizer (arch={build_env['TORCH_CUDA_ARCH_LIST']})...")
        _run(
            [
                uv_bin,
                "pip",
                "install",
                "--python",
                str(VENV_PYTHON),
                "--no-build-isolation",
                "-e",
                str(raster_dir),
            ],
            cwd=REPO_DIR,
            env=build_env,
        )

    # Compile DifferentiableRenderer mesh_inpaint_processor for our Python 3.10 ABI
    diff_dir = REPO_DIR / "hy3dpaint" / "DifferentiableRenderer"
    compile_sh = diff_dir / "compile_mesh_painter.sh"
    if compile_sh.is_file():
        diff_env = build_env.copy()
        diff_env["PYTHON"] = str(VENV_PYTHON)
        _run(["bash", "compile_mesh_painter.sh"], cwd=diff_dir, env=diff_env)

    # Fetch Real-ESRGAN checkpoint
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

    SETUP_MARKER.write_text(f"ready_at={time.time()}\n", encoding="utf-8")
    _log(f"Hunyuan3D-2.1 Python 3.10 environment ready in {time.time() - t0:.1f}s")


def detect_gpu() -> dict[str, Any]:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU available on this Colab runtime. Provision with `--gpu A100`, `L4`, or `T4`."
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
        "python_version": sys.version.split()[0],
    }
    _log(
        f"GPU ready: {name} | VRAM={vram_gb:.1f} GB | low_vram={low_vram} | "
        f"py={info['python_version']} | torch={torch.__version__} (CUDA {torch.version.cuda})"
    )
    return info


def _get_state() -> dict[str, Any]:
    state = getattr(builtins, "_AF_HY3D_STATE", None)
    if state is None:
        state = {}
        setattr(builtins, "_AF_HY3D_STATE", state)
    return state


def get_pipelines(
    *,
    need_shape: bool = True,
    need_texture: bool,
    max_num_view: int,
    paint_resolution: int,
    low_vram: bool,
) -> dict[str, Any]:
    """Load and cache Hunyuan3D-2.1 shape + PBR paint pipelines."""
    state = _get_state()
    for sub in (REPO_DIR, REPO_DIR / "hy3dshape", REPO_DIR / "hy3dpaint"):
        s = str(sub)
        if s not in sys.path:
            sys.path.insert(0, s)
    os.chdir(REPO_DIR)

    try:
        from torchvision_fix import apply_fix  # type: ignore

        apply_fix()
    except Exception:
        pass

    if "rembg" not in state:
        from hy3dshape.rembg import BackgroundRemover  # type: ignore

        state["rembg"] = BackgroundRemover()

    if need_shape and "shape" not in state:
        t0 = time.time()
        _log("Loading Hunyuan3D-2.1 shape DiT pipeline (tencent/Hunyuan3D-2.1)...")
        from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline  # type: ignore

        pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2.1")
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
    final_glb.parent.mkdir(parents=True, exist_ok=True)
    tmp_glb = final_glb.with_suffix(".glb.tmp")

    if produced_path.is_file() and produced_path.read_bytes()[:4] == GLB_MAGIC:
        if produced_path.resolve() != final_glb.resolve():
            shutil.copy2(produced_path, tmp_glb)
            tmp_glb.replace(final_glb)
        return final_glb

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


def run_single_job(
    job: dict[str, Any],
    gpu_info: dict[str, Any],
    *,
    phase: str = "all",
) -> dict[str, Any]:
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
    low_vram = bool(gpu_info["low_vram_mode"])
    _log(
        f"=== Job '{job_id}' (phase={phase}): steps={steps}, octree={octree_resolution}, "
        f"faces={face_count}, texture={texture}, views={max_num_view}, seed={seed} ==="
    )

    work_dir = out_glb.parent / f"_work_{job_id}"
    work_dir.mkdir(parents=True, exist_ok=True)
    untextured_glb = work_dir / f"{job_id}_shape.glb"
    clean_img_path = work_dir / f"{job_id}_clean.png"
    shape_meta_path = work_dir / f"{job_id}_shape_meta.json"

    reuse_shape = bool(job.get("reuse_shape", False))
    shape_sec = 0.0

    # Phase 1: Shape generation (skipped if phase == 'paint' or reuse_shape hit)
    if phase in ("all", "shape"):
        if reuse_shape and untextured_glb.is_file() and clean_img_path.is_file():
            _log(f"Reusing existing sculpted shape mesh: {untextured_glb}")
        else:
            state = get_pipelines(
                need_shape=True,
                need_texture=False if low_vram else texture,
                max_num_view=max_num_view,
                paint_resolution=paint_res,
                low_vram=low_vram,
            )

            img = Image.open(image_path).convert("RGBA")
            if remove_bg:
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
            mesh.export(str(untextured_glb))
            img.save(clean_img_path, format="PNG")
            shape_meta_path.write_text(json.dumps({"shape_seconds": round(shape_sec, 2)}), encoding="utf-8")

        if phase == "shape":
            if not texture:
                _ensure_glb_output(untextured_glb, out_glb)
            return {"id": job_id, "shape_seconds": round(shape_sec, 2)}

    if phase == "paint" and shape_meta_path.is_file():
        try:
            shape_sec = float(json.loads(shape_meta_path.read_text(encoding="utf-8")).get("shape_seconds", 0.0))
        except Exception:
            pass

    paint_sec = 0.0
    if texture:
        painted_target = work_dir / f"{job_id}_painted.obj"

        view_attempts = [max_num_view]
        if low_vram and max_num_view > 4:
            view_attempts.append(4)

        produced: Path | None = None
        for views_try in view_attempts:
            try:
                state = get_pipelines(
                    need_shape=False,
                    need_texture=True,
                    max_num_view=views_try,
                    paint_resolution=paint_res,
                    low_vram=low_vram,
                )
                t_paint = time.time()
                paint_pipe = state[f"paint_{views_try}_{paint_res}"]
                paint_sig = inspect.signature(paint_pipe.__call__)
                paint_kwargs: dict[str, Any] = {
                    "mesh_path": str(untextured_glb),
                    "image_path": str(clean_img_path),
                    "output_mesh_path": str(painted_target),
                }
                if "save_glb" in paint_sig.parameters:
                    paint_kwargs["save_glb"] = False
                res_path = paint_pipe(**paint_kwargs)
                paint_sec = time.time() - t_paint
                produced = Path(res_path) if res_path else painted_target
                _log(f"PBR texture painted ({views_try} views) in {paint_sec:.1f}s -> {produced.name}")
                break
            except torch.cuda.OutOfMemoryError:
                _log(f"CUDA OOM during {views_try}-view PBR paint; clearing VRAM...")
                state.pop(f"paint_{views_try}_{paint_res}", None)
                gc.collect()
                torch.cuda.empty_cache()
                if views_try == view_attempts[-1]:
                    raise

        assert produced is not None
        _ensure_glb_output(produced, out_glb)
    else:
        _ensure_glb_output(untextured_glb, out_glb)

    glb_bytes = out_glb.read_bytes()
    if len(glb_bytes) < 20 or glb_bytes[:4] != GLB_MAGIC:
        raise RuntimeError(f"Job '{job_id}': output failed glTF binary magic check: {out_glb}")

    total_sec = shape_sec + paint_sec if phase == "paint" else (time.time() - t_start)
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

    ensure_repo_and_venv()

    phase = os.environ.get("AF_HY3D_PHASE", "all").strip().lower()

    # If executing in Colab's host Python 3.12+/3.13 kernel, hand off to our isolated Python 3.10 venv.
    # On <30GB GPUs (T4 16GB / L4 24GB), run shape and paint in separate subprocesses so OS guarantees
    # 100% CUDA memory release between the 3.3B DiT shape model and the 2B multi-view PBR painter.
    if Path(sys.executable).resolve() != VENV_PYTHON.resolve():
        script_path = REMOTE_SELF_PATH if REMOTE_SELF_PATH.is_file() else Path(__file__).resolve()
        env = os.environ.copy()
        env["AF_JOB_MANIFEST"] = str(manifest_path)
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["MPLBACKEND"] = "Agg"

        # Probe VRAM via nvidia-smi to decide whether to isolate shape & paint subprocesses
        isolate_phases = False
        try:
            mem_out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                text=True,
            ).strip()
            vram_mb = float(mem_out.splitlines()[0].strip())
            isolate_phases = vram_mb < 30000.0
        except Exception:
            isolate_phases = True

        if isolate_phases:
            _log(f"Low-VRAM GPU detected (<30GB): isolating shape & PBR paint subprocesses for 100% VRAM release")
            for sub_phase in ("shape", "paint"):
                sub_env = env.copy()
                sub_env["AF_HY3D_PHASE"] = sub_phase
                _log(f"--- Launching subprocess phase: {sub_phase} ---")
                _run([str(VENV_PYTHON), "-u", str(script_path)], env=sub_env)
        else:
            _log(f"High-VRAM GPU detected (>=30GB): running unified shape+paint worker")
            env["AF_HY3D_PHASE"] = "all"
            _run([str(VENV_PYTHON), "-u", str(script_path)], env=env)
        return 0

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    jobs = manifest.get("jobs") or []
    if not jobs:
        raise ValueError(f"Manifest {manifest_path} contains no jobs")

    gpu_info = detect_gpu()
    results = []
    for job in jobs:
        results.append(run_single_job(job, gpu_info, phase=phase))

    if phase in ("all", "paint"):
        results_path = manifest_path.parent / "results.json"
        results_path.write_text(
            json.dumps({"gpu": gpu_info, "results": results}, indent=2) + "\n",
            encoding="utf-8",
        )
        _log(f"All {len(results)} job(s) completed -> {results_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
