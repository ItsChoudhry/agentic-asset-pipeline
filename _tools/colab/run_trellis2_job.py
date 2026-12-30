#!/usr/bin/env python3
"""Remote Google AI Ultra Colab worker for Microsoft TRELLIS.2 (MIT, O-Voxel Native PBR).

Executed headlessly on Colab L4 (24GB) / A100 (40-80GB) / H100 via `google-colab-cli`:
  colab exec -s af-trellis2 -f _tools/colab/run_trellis2_job.py --timeout 0 \
      --env AF_JOB_MANIFEST=/content/af_jobs/manifest.json

Features:
- Isolates TRELLIS.2 in a dedicated Python 3.10 uv venv (`/content/trellis2_venv`)
  matching the VM's CUDA toolkit.
- Generates field-free O-Voxel meshes supporting open surfaces (thin capes, spiky hair)
  and native PBR maps (BaseColor, Roughness, Metallic, Opacity).
- Optional lightweight albedo pre-delighting (`--delight` / `"delight": true`) on
  reference art before 3D synthesis.
- Supports Best-of-N seed rollouts (`"seeds": [42, 108, 777]`) on one warm VM so
  agentic-asset-pipeline's local RLVR Oracle (`_tools/rlvr_rewards.py`) can rank & pick the best.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_DIR = Path("/content/TRELLIS.2")
VENV_DIR = Path("/content/trellis2_venv")
VENV_PYTHON = VENV_DIR / "bin" / "python"
SETUP_MARKER = VENV_DIR / ".af_trellis2_ready_v1"
DEFAULT_MANIFEST = Path("/content/af_jobs/manifest.json")
REMOTE_SELF_PATH = Path("/content/af_jobs/run_trellis2_job.py")
GLB_MAGIC = b"glTF"


def _log(msg: str) -> None:
    print(f"[af-trellis2] {msg}", flush=True)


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


def _detect_gpu_info() -> tuple[str, float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        if out:
            name, mem = out.splitlines()[0].split(",")
            return name.strip(), float(mem.strip()) / 1024.0
    except Exception:
        pass
    return "unknown", 0.0


def _delight_reference_image(src_path: Path, dst_path: Path) -> Path:
    """Gentle shadow-lift & highlight-declip delighting pass preserving anime hue/linework."""
    import numpy as np
    from PIL import Image

    with Image.open(src_path) as im:
        has_alpha = im.mode in ("RGBA", "LA")
        work = im.convert("RGBA" if has_alpha else "RGB")
        arr = np.asarray(work, dtype=np.float32) / 255.0

    rgb = arr[..., :3]
    alpha = arr[..., 3:4] if has_alpha else None
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    # Lift crushed directional shadows (<0.18) and tame blown speculars (>0.92) without muddying linework
    target_luma = np.where(luma < 0.18, 0.06 + 0.67 * luma, luma)
    target_luma = np.where(target_luma > 0.92, 0.92 + 0.40 * (target_luma - 0.92), target_luma)
    scale = target_luma / np.maximum(luma, 1e-4)
    scale = np.clip(scale, 0.85, 1.35)
    delit = np.clip(rgb * scale[..., None], 0.0, 1.0)
    out_arr = np.concatenate([delit, alpha], axis=-1) if alpha is not None else delit
    out_u8 = (out_arr * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(out_u8, mode="RGBA" if has_alpha else "RGB").save(dst_path, format="PNG")
    return dst_path


def ensure_repo_and_venv() -> None:
    gpu_name, vram_gb = _detect_gpu_info()
    _log(f"Detected GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)")
    if vram_gb > 0 and vram_gb < 20.0:
        raise RuntimeError(
            f"TRELLIS.2 requires >=24 GB VRAM (L4/A100/H100); detected {gpu_name} ({vram_gb:.1f} GB). "
            "Use run_hunyuan3d_job.py on T4 16GB."
        )

    if not REPO_DIR.exists():
        _run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--recursive",
                "https://github.com/microsoft/TRELLIS.2.git",
                str(REPO_DIR),
            ]
        )

    if SETUP_MARKER.exists() and VENV_PYTHON.is_file():
        return

    uv_bin = shutil.which("uv") or "/usr/local/bin/uv"
    if not Path(uv_bin).exists():
        _run([sys.executable, "-m", "pip", "install", "uv"])
        uv_bin = shutil.which("uv") or "/usr/local/bin/uv"

    if not VENV_PYTHON.is_file():
        _log("Creating isolated Python 3.10 venv (/content/trellis2_venv)...")
        _run([uv_bin, "venv", str(VENV_DIR), "--python", "3.10"])

    cuda_tag = _detect_nvcc_cuda_tag()
    torch_index = f"https://download.pytorch.org/whl/{cuda_tag}"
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

    setup_sh = REPO_DIR / "setup.sh"
    env = os.environ.copy()
    env["PATH"] = f"{VENV_DIR / 'bin'}:{env.get('PATH', '')}"
    env["VIRTUAL_ENV"] = str(VENV_DIR)
    if setup_sh.is_file():
        _run(
            ["bash", "setup.sh", "--basic", "--flash-attn", "--nvdiffrast", "--nvdiffrec", "--cumesh", "--o-voxel"],
            cwd=REPO_DIR,
            env=env,
        )
    else:
        req = REPO_DIR / "requirements.txt"
        if req.is_file():
            _run([uv_bin, "pip", "install", "--python", str(VENV_PYTHON), "-r", str(req)], cwd=REPO_DIR, env=env)

    SETUP_MARKER.write_text("ok\n", encoding="utf-8")


def run_worker_in_venv(manifest_path: Path) -> None:
    os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["MPLBACKEND"] = "Agg"
    sys.path.insert(0, str(REPO_DIR))

    import torch
    from PIL import Image
    import o_voxel
    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    jobs: list[dict[str, Any]] = manifest.get("jobs", [])
    results_path = Path(manifest.get("results_path") or (manifest_path.parent / "results.json"))

    _log("Loading microsoft/TRELLIS.2-4B pipeline...")
    pipe = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
    pipe.cuda()

    results: list[dict[str, Any]] = []
    for idx, job in enumerate(jobs, start=1):
        t0 = time.time()
        job_id = str(job.get("id") or f"job_{idx}")
        img_path = Path(job["image_path"])
        out_glb = Path(job["out_glb"])
        out_glb.parent.mkdir(parents=True, exist_ok=True)
        seed = int(job.get("seed", 42))
        decimation_target = int(job.get("face_count", 32000))
        texture_size = int(job.get("texture_size", 2048))
        delight = bool(job.get("delight", True))

        use_img = img_path
        if delight:
            delit_path = out_glb.parent / f"{job_id}_delit.png"
            use_img = _delight_reference_image(img_path, delit_path)

        _log(f"[{idx}/{len(jobs)}] TRELLIS.2 O-Voxel generating '{job_id}' (seed={seed}, tris={decimation_target}, tex={texture_size})...")
        torch.manual_seed(seed)
        image = Image.open(use_img)
        mesh = pipe.run(image, seed=seed)[0]
        mesh.simplify(16777216)
        glb = o_voxel.postprocess.to_glb(
            vertices=mesh.vertices,
            faces=mesh.faces,
            attr_volume=mesh.attrs,
            coords=mesh.coords,
            attr_layout=mesh.layout,
            voxel_size=mesh.voxel_size,
            aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
            decimation_target=decimation_target,
            texture_size=texture_size,
            remesh=True,
            remesh_band=1,
            remesh_project=0,
            verbose=True,
        )
        glb.export(str(out_glb), extension_webp=False)

        raw = out_glb.read_bytes()
        if raw[:4] != GLB_MAGIC:
            raise RuntimeError(f"Output {out_glb} is not a valid GLB")
        elapsed = round(time.time() - t0, 2)
        results.append(
            {
                "id": job_id,
                "out_glb": str(out_glb),
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "elapsed_sec": elapsed,
                "engine": "trellis2-4b",
                "seed": seed,
            }
        )
        _log(f"[{idx}/{len(jobs)}] Done '{job_id}' -> {len(raw):,} bytes in {elapsed}s")
        gc.collect()
        torch.cuda.empty_cache()

    results_path.write_text(json.dumps({"results": results}, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    manifest_path = Path(os.environ.get("AF_JOB_MANIFEST", str(DEFAULT_MANIFEST)))
    if not manifest_path.is_file():
        print(f"error: manifest not found: {manifest_path}", file=sys.stderr)
        return 1

    if os.environ.get("AF_IN_TRELLIS2_VENV") != "1":
        ensure_repo_and_venv()
        env = os.environ.copy()
        env["AF_IN_TRELLIS2_VENV"] = "1"
        env["MPLBACKEND"] = "Agg"
        env["AF_JOB_MANIFEST"] = str(manifest_path)
        script_path = Path(__file__).resolve()
        if not script_path.is_file():
            script_path = REMOTE_SELF_PATH
        _run([str(VENV_PYTHON), str(script_path)], env=env)
        return 0

    run_worker_in_venv(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
