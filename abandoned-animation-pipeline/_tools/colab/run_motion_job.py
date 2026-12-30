#!/usr/bin/env python3
"""Remote Google AI Ultra Colab worker for 3D Human Motion Extraction & Generation.

Supports three verified open-weights motion engines outputting Asset Factory's
standardized `motion_track.json` format (canonical +Y up, +Z forward, meters):
  - `gvhmr` (video-to-3D mocap, SIGGRAPH Asia 2024, arXiv:2409.06662, fits on T4 16GB):
    Extracts world-grounded gravity-aligned SMPL pose & root trajectory from MP4 video.
  - `hymotion` (text-to-motion, HY-Motion 1.0, arXiv:2512.23464, L4/A100 24GB+ or Lite):
    Generates SMPL-H combat/locomotion motions from natural language prompts.
  - `momask` (text-to-motion, MIT License, fits on T4 16GB):
    Generates smooth 22-joint HumanML3D/SMPL motions from text prompts with Best-of-N seeds.

Executed headlessly via `google-colab-cli`:
  colab exec -s af-motion -f _tools/colab/run_motion_job.py --timeout 0 \
      --env AF_MOTION_MANIFEST=/content/af_motion/manifest.json
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

DEFAULT_MANIFEST = Path("/content/af_motion/manifest.json")
WORK_BASE = Path("/content/af_motion_engines")

SMPL22_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
]


def _log(msg: str) -> None:
    print(f"[af-motion] {msg}", flush=True)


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


def _ensure_uv() -> str:
    uv_bin = shutil.which("uv") or "/usr/local/bin/uv"
    if not Path(uv_bin).exists():
        _run([sys.executable, "-m", "pip", "install", "uv"])
        uv_bin = shutil.which("uv") or "/usr/local/bin/uv"
    return uv_bin


def _setup_gvhmr() -> tuple[Path, Path]:
    repo_dir = WORK_BASE / "GVHMR"
    venv_dir = WORK_BASE / "gvhmr_venv"
    venv_py = venv_dir / "bin" / "python"
    marker = venv_dir / ".ready_v1"

    WORK_BASE.mkdir(parents=True, exist_ok=True)
    if not repo_dir.exists():
        _run(["git", "clone", "--depth", "1", "https://github.com/zju3dv/GVHMR.git", str(repo_dir)])
    if marker.exists() and venv_py.is_file():
        return repo_dir, venv_py

    uv_bin = _ensure_uv()
    if not venv_py.is_file():
        _run([uv_bin, "venv", str(venv_dir), "--python", "3.10"])
    cuda_tag = _detect_nvcc_cuda_tag()
    _run(
        [
            uv_bin, "pip", "install", "--python", str(venv_py),
            "torch", "torchvision", "--index-url", f"https://download.pytorch.org/whl/{cuda_tag}",
        ]
    )
    req = repo_dir / "requirements.txt"
    if req.is_file():
        _run([uv_bin, "pip", "install", "--python", str(venv_py), "-r", str(req)], cwd=repo_dir)
    _run([uv_bin, "pip", "install", "--python", str(venv_py), "-e", str(repo_dir), "--no-deps"])
    marker.write_text("ok\n", encoding="utf-8")
    return repo_dir, venv_py


def _setup_hymotion() -> tuple[Path, Path]:
    repo_dir = WORK_BASE / "HY-Motion-1.0"
    venv_dir = WORK_BASE / "hymotion_venv"
    venv_py = venv_dir / "bin" / "python"
    marker = venv_dir / ".ready_v1"

    WORK_BASE.mkdir(parents=True, exist_ok=True)
    if not repo_dir.exists():
        _run(["git", "clone", "--depth", "1", "https://github.com/Tencent-Hunyuan/HY-Motion-1.0.git", str(repo_dir)])
    if marker.exists() and venv_py.is_file():
        return repo_dir, venv_py

    uv_bin = _ensure_uv()
    if not venv_py.is_file():
        _run([uv_bin, "venv", str(venv_dir), "--python", "3.10"])
    cuda_tag = _detect_nvcc_cuda_tag()
    _run(
        [
            uv_bin, "pip", "install", "--python", str(venv_py),
            "torch", "torchvision", "--index-url", f"https://download.pytorch.org/whl/{cuda_tag}",
        ]
    )
    req = repo_dir / "requirements.txt"
    if req.is_file():
        _run([uv_bin, "pip", "install", "--python", str(venv_py), "-r", str(req)], cwd=repo_dir)
    _run([uv_bin, "pip", "install", "--python", str(venv_py), "huggingface_hub"])
    marker.write_text("ok\n", encoding="utf-8")
    return repo_dir, venv_py


def _setup_momask() -> tuple[Path, Path]:
    repo_dir = WORK_BASE / "momask-codes"
    venv_dir = WORK_BASE / "momask_venv"
    venv_py = venv_dir / "bin" / "python"
    marker = venv_dir / ".ready_v1"

    WORK_BASE.mkdir(parents=True, exist_ok=True)
    if not repo_dir.exists():
        _run(["git", "clone", "--depth", "1", "https://github.com/EricGuo5513/momask-codes.git", str(repo_dir)])
    if marker.exists() and venv_py.is_file():
        return repo_dir, venv_py

    uv_bin = _ensure_uv()
    if not venv_py.is_file():
        _run([uv_bin, "venv", str(venv_dir), "--python", "3.10"])
    cuda_tag = _detect_nvcc_cuda_tag()
    _run(
        [
            uv_bin, "pip", "install", "--python", str(venv_py),
            "torch", "torchvision", "--index-url", f"https://download.pytorch.org/whl/{cuda_tag}",
        ]
    )
    _run(
        [
            uv_bin, "pip", "install", "--python", str(venv_py),
            "numpy<2", "scipy", "matplotlib", "tqdm", "gdown", "einops", "ftfy", "regex", "imageio",
            "git+https://github.com/openai/CLIP.git",
        ]
    )
    # Patch obsolete numpy.core.umath_tests import with np.matmul shim on NumPy 1.26+
    anim_py = repo_dir / "visualization" / "Animation.py"
    if anim_py.is_file():
        txt = anim_py.read_text(encoding="utf-8")
        shim_line = "import types as _t; ut = _t.SimpleNamespace(matrix_multiply=np.matmul)"
        if "import numpy.core.umath_tests as ut" in txt:
            anim_py.write_text(txt.replace("import numpy.core.umath_tests as ut", shim_line), encoding="utf-8")
        elif "ut = None" in txt:
            anim_py.write_text(txt.replace("ut = None", shim_line), encoding="utf-8")
    # Download official pretrained checkpoints via repo helper script if present
    for dl_name in ("download_model.sh", "download_glove.sh", "download_evaluator.sh"):
        dl_sh = repo_dir / "prepare" / dl_name
        if dl_sh.is_file() and dl_name == "download_model.sh":
            env = os.environ.copy()
            env["PATH"] = f"{venv_dir / 'bin'}:{env.get('PATH', '')}"
            _run(["bash", str(dl_sh)], cwd=repo_dir, env=env)
    marker.write_text("ok\n", encoding="utf-8")
    return repo_dir, venv_py


def _convert_smpl_pt_to_motion_track(pt_path: Path, out_json: Path, fps: float = 30.0) -> Path:
    import numpy as np
    import torch

    pred = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    smpl_g = pred.get("smpl_params_global") or pred
    body_pose = smpl_g["body_pose"]  # (T, 63)
    global_orient = smpl_g["global_orient"]  # (T, 3)
    transl = smpl_g["transl"]  # (T, 3)

    if hasattr(body_pose, "numpy"):
        body_pose = body_pose.detach().cpu().numpy()
        global_orient = global_orient.detach().cpu().numpy()
        transl = transl.detach().cpu().numpy()

    T = int(global_orient.shape[0])
    body_aa = body_pose.reshape(T, -1, 3)
    rot_map: dict[str, list[list[float]]] = {"pelvis": np.round(global_orient, 6).tolist()}
    for j_i in range(min(body_aa.shape[1], len(SMPL22_NAMES) - 1)):
        rot_map[SMPL22_NAMES[j_i + 1]] = np.round(body_aa[:, j_i, :], 6).tolist()

    payload = {
        "schema_version": "1.0.0",
        "source_engine": "gvhmr",
        "skeleton": "smpl_22",
        "fps": float(fps),
        "frame_count": T,
        "root_translation": np.round(transl, 6).tolist(),
        "joint_rotations_aa": rot_map,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_json


def _run_gvhmr_job(repo_dir: Path, venv_py: Path, job: dict[str, Any]) -> Path:
    video_path = Path(job["video_path"])
    out_json = Path(job["out_motion"])
    work_dir = out_json.parent / "gvhmr_out"
    work_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"

    cmd = [
        str(venv_py),
        "tools/demo/demo.py",
        f"--video={video_path}",
        f"--output_root={work_dir}",
    ]
    if job.get("static_cam"):
        cmd.append("-s")
    _run(cmd, cwd=repo_dir, env=env)

    # Locate hmr4d_results.pt produced by GVHMR
    pt_files = list(work_dir.glob("**/hmr4d_results.pt"))
    if not pt_files:
        raise FileNotFoundError(f"GVHMR produced no hmr4d_results.pt under {work_dir}")

    # Convert inside venv so torch is available
    conv = (
        f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); "
        f"from pathlib import Path; import run_motion_job as m; "
        f"m._convert_smpl_pt_to_motion_track(Path({str(pt_files[0])!r}), Path({str(out_json)!r}), fps={float(job.get('fps', 30.0))})"
    )
    _run([str(venv_py), "-c", conv], cwd=repo_dir, env=env)
    return out_json


def _run_hymotion_job(repo_dir: Path, venv_py: Path, job: dict[str, Any]) -> Path:
    prompt = str(job["prompt"])
    out_json = Path(job["out_motion"])
    duration_sec = float(job.get("duration_sec", 4.0))
    seed = int(job.get("seed", 42))
    variant = str(job.get("variant") or "HY-Motion-1.0-Lite")
    work_dir = out_json.parent / f"hymotion_seed_{seed}"
    work_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    env["DISABLE_PROMPT_ENGINEERING"] = "True" if job.get("disable_prompt_rewriter", True) else "False"

    # Run official local_infer.py or inference entrypoint
    infer_py = repo_dir / "local_infer.py"
    if not infer_py.is_file():
        infer_py = next(repo_dir.glob("**/infer*.py"), repo_dir / "local_infer.py")

    _run(
        [
            str(venv_py),
            str(infer_py),
            "--model_path", f"tencent/HY-Motion-1.0/{variant}",
            "--prompt", prompt,
            "--duration", str(duration_sec),
            "--seed", str(seed),
            "--num_seeds", "1",
            "--output_dir", str(work_dir),
        ],
        cwd=repo_dir,
        env=env,
    )

    # Normalize exported NPZ/JSON/PT motion into standard motion_track.json
    npzs = list(work_dir.glob("**/*.npz"))
    jsons = [p for p in work_dir.glob("**/*.json") if p.name != out_json.name]
    if npzs:
        conv = (
            "import json, numpy as np\n"
            f"d = np.load({str(npzs[0])!r}, allow_pickle=True)\n"
            "out = {'schema_version': '1.0.0', 'source_engine': 'hymotion', 'skeleton': 'smpl_22', 'fps': 30.0}\n"
            "if 'transl' in d: out['root_translation'] = np.round(d['transl'], 6).tolist()\n"
            "if 'poses' in d:\n"
            "    p = d['poses'].reshape(d['poses'].shape[0], -1, 3)\n"
            f"    names = {SMPL22_NAMES!r}\n"
            "    out['frame_count'] = int(p.shape[0])\n"
            "    out['joint_rotations_aa'] = {names[i]: np.round(p[:, i, :], 6).tolist() for i in range(min(len(names), p.shape[1]))}\n"
            "if 'joints' in d:\n"
            "    j = d['joints']\n"
            f"    names = {SMPL22_NAMES!r}\n"
            "    out['frame_count'] = int(j.shape[0])\n"
            "    out['joint_positions_yup'] = {names[i]: np.round(j[:, i, :], 6).tolist() for i in range(min(len(names), j.shape[1]))}\n"
            f"open({str(out_json)!r}, 'w').write(json.dumps(out, indent=2))\n"
        )
        _run([str(venv_py), "-c", conv], cwd=repo_dir, env=env)
    elif jsons:
        shutil.copy2(jsons[0], out_json)
    else:
        raise FileNotFoundError(f"HY-Motion produced no .npz/.json motion file under {work_dir}")
    return out_json


def _run_momask_job(repo_dir: Path, venv_py: Path, job: dict[str, Any]) -> Path:
    prompt = str(job["prompt"])
    out_json = Path(job["out_motion"])
    duration_sec = float(job.get("duration_sec", 4.0))
    fps = 20.0
    motion_len = max(20, min(196, int(round(duration_sec * fps))))
    seed = int(job.get("seed", 42))
    work_dir = out_json.parent / f"momask_seed_{seed}"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Patch obsolete numpy.core.umath_tests import with np.matmul shim
    anim_py = repo_dir / "visualization" / "Animation.py"
    if anim_py.is_file():
        txt = anim_py.read_text(encoding="utf-8")
        shim_line = "import types as _t; ut = _t.SimpleNamespace(matrix_multiply=np.matmul)"
        if "import numpy.core.umath_tests as ut" in txt:
            anim_py.write_text(txt.replace("import numpy.core.umath_tests as ut", shim_line), encoding="utf-8")
        elif "ut = None" in txt:
            anim_py.write_text(txt.replace("ut = None", shim_line), encoding="utf-8")
    # Ensure MoMask HumanML3D (t2m) pretrained checkpoints exist
    if not (repo_dir / "checkpoints" / "t2m" / "t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns" / "opt.txt").is_file():
        t2m_dir = repo_dir / "checkpoints" / "t2m"
        t2m_dir.mkdir(parents=True, exist_ok=True)
        dl_env = os.environ.copy()
        dl_env["PATH"] = f"{venv_py.parent}:{dl_env.get('PATH', '')}"
        zip_path = t2m_dir / "humanml3d_models.zip"
        _run(
            [
                str(venv_py), "-m", "gdown",
                "1vXS7SHJBgWPt59wupQ5UUzhFObrnGkQ0",
                "-O", str(zip_path),
            ],
            cwd=t2m_dir,
            env=dl_env,
        )
        _run(["unzip", "-o", str(zip_path)], cwd=t2m_dir, env=dl_env)
        zip_path.unlink(missing_ok=True)

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"

    # Run gen_t2m.py with NumPy 1.26 legacy alias shim (outputs to repo_dir/generation/af_seed_<seed>/)
    ext_name = f"af_seed_{seed}"
    gen_dir = repo_dir / "generation" / ext_name
    if gen_dir.is_dir():
        shutil.rmtree(gen_dir, ignore_errors=True)
    shim = (
        "import sys, runpy, numpy as np\n"
        "for k, v in (('float', float), ('int', int), ('bool', bool), ('complex', complex)):\n"
        "    if not hasattr(np, k): setattr(np, k, v)\n"
        "sys.path.insert(0, '.')\n"
        "import utils.plot_script as _ups\n"
        "_ups.plot_3d_motion = lambda *a, **kw: None\n"
        f"sys.argv = ['gen_t2m.py', '--gpu_id', '0', '--ext', {ext_name!r}, "
        f"'--text_prompt', {prompt!r}, '--motion_length', {str(motion_len)!r}, "
        f"'--seed', {str(seed)!r}, '--repeat_times', '1']\n"
        "runpy.run_path('gen_t2m.py', run_name='__main__')\n"
    )
    _run([str(venv_py), "-c", shim], cwd=repo_dir, env=env)
    npys = sorted(list(gen_dir.glob("**/*.npy")), key=lambda p: p.stat().st_mtime, reverse=True)
    if not npys:
        raise FileNotFoundError(f"MoMask produced no .npy joint array under {gen_dir}")
    conv = (
        "import json, numpy as np\n"
        f"j = np.load({str(npys[0])!r})\n"
        "if j.ndim == 4: j = j[0]\n"
        f"names = {SMPL22_NAMES!r}\n"
        "out = {\n"
        "  'schema_version': '1.0.0', 'source_engine': 'momask', 'skeleton': 'smpl_22',\n"
        "  'fps': 20.0, 'frame_count': int(j.shape[0]),\n"
        "  'root_translation': np.round(j[:, 0, :], 6).tolist(),\n"
        "  'joint_positions_yup': {names[i]: np.round(j[:, i, :], 6).tolist() for i in range(min(len(names), j.shape[1]))},\n"
        "}\n"
        f"open({str(out_json)!r}, 'w').write(json.dumps(out, indent=2))\n"
    )
    _run([str(venv_py), "-c", conv], cwd=repo_dir, env=env)
    return out_json


def main() -> int:
    manifest_path = Path(os.environ.get("AF_MOTION_MANIFEST", str(DEFAULT_MANIFEST)))
    if not manifest_path.is_file():
        print(f"error: motion manifest not found: {manifest_path}", file=sys.stderr)
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    engine = str(manifest.get("engine") or "gvhmr").strip().lower()
    jobs: list[dict[str, Any]] = manifest.get("jobs", [])
    results_path = Path(manifest.get("results_path") or (manifest_path.parent / "results.json"))

    if engine == "gvhmr":
        repo_dir, venv_py = _setup_gvhmr()
        runner = _run_gvhmr_job
    elif engine == "hymotion":
        repo_dir, venv_py = _setup_hymotion()
        runner = _run_hymotion_job
    elif engine == "momask":
        repo_dir, venv_py = _setup_momask()
        runner = _run_momask_job
    else:
        raise ValueError(f"Unsupported motion engine '{engine}' (expected gvhmr|hymotion|momask)")

    results: list[dict[str, Any]] = []
    for idx, job in enumerate(jobs, start=1):
        t0 = time.time()
        jid = str(job.get("id") or f"motion_{idx}")
        _log(f"[{idx}/{len(jobs)}] Running {engine} for '{jid}'...")
        out_file = runner(repo_dir, venv_py, job)
        elapsed = round(time.time() - t0, 2)
        results.append({"id": jid, "out_motion": str(out_file), "engine": engine, "elapsed_sec": elapsed})
        _log(f"[{idx}/{len(jobs)}] Done '{jid}' in {elapsed}s -> {out_file}")

    results_path.write_text(json.dumps({"engine": engine, "results": results}, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
