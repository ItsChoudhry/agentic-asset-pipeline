#!/usr/bin/env python3
"""Remote Google AI Ultra Colab worker for Neural Auto-Rigging & Skinning.

Supports three verified 2025-2026 open-weights rigging backbones:
  - `mia` (DEFAULT for humanoids): Make-It-Animatable (CVPR 2025 Highlight, MIT)
    `jasongzy/Make-It-Animatable` — <1s humanoid skeleton + fingers + neural blend
    weights + canonical pose reset (fits easily on Colab T4 16GB).
  - `unirig` (general / creatures / secondary chains): UniRig (SIGGRAPH 2025, MIT)
    `VAST-AI-Research/UniRig` — autoregressive skeleton tree + Bone-Point Cross-Attention
    skinning (>=8GB VRAM, fits on T4).
  - `skintokens` (next-gen GRPO RL rigging): SkinTokens / TokenRig (arXiv:2602.04805)
    `VAST-AI-Research/SkinTokens` — Qwen3-0.6B + FSQ-CVAE + GRPO geometric rewards.

Executed headlessly via `google-colab-cli`:
  colab exec -s af-rig -f _tools/colab/run_rig_job.py --timeout 0 \
      --env AF_RIG_MANIFEST=/content/af_rig/manifest.json
"""

from __future__ import annotations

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

DEFAULT_MANIFEST = Path("/content/af_rig/manifest.json")
REMOTE_SELF_PATH = Path("/content/af_rig/run_rig_job.py")
WORK_BASE = Path("/content/af_rig_engines")


def _log(msg: str) -> None:
    print(f"[af-rig] {msg}", flush=True)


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


def _setup_mia() -> tuple[Path, Path]:
    repo_dir = WORK_BASE / "Make-It-Animatable"
    venv_dir = WORK_BASE / "mia_venv"
    venv_py = venv_dir / "bin" / "python"
    marker = venv_dir / ".ready_v1"

    WORK_BASE.mkdir(parents=True, exist_ok=True)
    if not repo_dir.exists():
        _run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--recursive",
                "https://github.com/jasongzy/Make-It-Animatable.git",
                str(repo_dir),
            ]
        )
    if marker.exists() and venv_py.is_file():
        return repo_dir, venv_py

    uv_bin = _ensure_uv()
    if not venv_py.is_file():
        _run([uv_bin, "venv", str(venv_dir), "--python", "3.11"])
    cuda_tag = _detect_nvcc_cuda_tag()
    _run(
        [
            uv_bin,
            "pip",
            "install",
            "--python",
            str(venv_py),
            "torch",
            "torchvision",
            "--index-url",
            f"https://download.pytorch.org/whl/{cuda_tag}",
        ]
    )
    req = repo_dir / "requirements.txt"
    if req.is_file():
        # Filter out heavy UI-only or problematic pins if needed while preserving core inference deps
        _run([uv_bin, "pip", "install", "--python", str(venv_py), "-r", str(req)], cwd=repo_dir)
    _run([uv_bin, "pip", "install", "--python", str(venv_py), "huggingface_hub", "trimesh", "pygltflib"])

    # Pre-download weights & ensure data/Mixamo/bones.fbx template exists (using bundled Mixamo FBX if HF dataset is gated)
    if not (repo_dir / "output").is_dir() or not any((repo_dir / "output").glob("best*")):
        dl_code = (
            "from huggingface_hub import snapshot_download; "
            f"snapshot_download('jasongzy/Make-It-Animatable', local_dir={str(repo_dir)!r})"
        )
        _run([str(venv_py), "-c", dl_code], cwd=repo_dir)
    bones_fbx = repo_dir / "data" / "Mixamo" / "bones.fbx"
    if not bones_fbx.is_file():
        bones_fbx.parent.mkdir(parents=True, exist_ok=True)
        bundled_mixamo = repo_dir / "data" / "Standard Run.fbx"
        if bundled_mixamo.is_file():
            shutil.copy2(bundled_mixamo, bones_fbx)
            _log(f"Populated {bones_fbx} from bundled Mixamo skeleton {bundled_mixamo.name}")
    marker.write_text("ok\n", encoding="utf-8")
    return repo_dir, venv_py


def _setup_unirig() -> tuple[Path, Path]:
    repo_dir = WORK_BASE / "UniRig"
    venv_dir = WORK_BASE / "unirig_venv"
    venv_py = venv_dir / "bin" / "python"
    marker = venv_dir / ".ready_v1"

    WORK_BASE.mkdir(parents=True, exist_ok=True)
    if not repo_dir.exists():
        _run(["git", "clone", "--depth", "1", "https://github.com/VAST-AI-Research/UniRig.git", str(repo_dir)])
    if marker.exists() and venv_py.is_file():
        return repo_dir, venv_py

    uv_bin = _ensure_uv()
    if not venv_py.is_file():
        _run([uv_bin, "venv", str(venv_dir), "--python", "3.11"])
    cuda_tag = _detect_nvcc_cuda_tag()
    _run(
        [
            uv_bin,
            "pip",
            "install",
            "--python",
            str(venv_py),
            "torch",
            "torchvision",
            "--index-url",
            f"https://download.pytorch.org/whl/{cuda_tag}",
        ]
    )
    req = repo_dir / "requirements.txt"
    if req.is_file():
        _run([uv_bin, "pip", "install", "--python", str(venv_py), "-r", str(req)], cwd=repo_dir)
    marker.write_text("ok\n", encoding="utf-8")
    return repo_dir, venv_py


def _setup_skintokens() -> tuple[Path, Path]:
    repo_dir = WORK_BASE / "SkinTokens"
    venv_dir = WORK_BASE / "skintokens_venv"
    venv_py = venv_dir / "bin" / "python"
    marker = venv_dir / ".ready_v1"

    WORK_BASE.mkdir(parents=True, exist_ok=True)
    if not repo_dir.exists():
        _run(
            ["git", "clone", "--depth", "1", "https://github.com/VAST-AI-Research/SkinTokens.git", str(repo_dir)]
        )
    if marker.exists() and venv_py.is_file():
        return repo_dir, venv_py

    uv_bin = _ensure_uv()
    if not venv_py.is_file():
        _run([uv_bin, "venv", str(venv_dir), "--python", "3.11"])
    cuda_tag = _detect_nvcc_cuda_tag()
    _run(
        [
            uv_bin,
            "pip",
            "install",
            "--python",
            str(venv_py),
            "torch",
            "torchvision",
            "--index-url",
            f"https://download.pytorch.org/whl/{cuda_tag}",
        ]
    )
    req = repo_dir / "requirements.txt"
    if req.is_file():
        _run([uv_bin, "pip", "install", "--python", str(venv_py), "-r", str(req)], cwd=repo_dir)
    marker.write_text("ok\n", encoding="utf-8")
    return repo_dir, venv_py


def _run_mia_job(repo_dir: Path, venv_py: Path, job: dict[str, Any]) -> Path:
    in_mesh = Path(job["in_mesh"])
    out_path = Path(job["out_rig"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"

    # Ensure Mixamo bones.fbx & bones_vroid.fbx templates exist using bundled public Mixamo armature
    bones_fbx = repo_dir / "data" / "Mixamo" / "bones.fbx"
    bones_vroid_fbx = repo_dir / "data" / "Mixamo" / "bones_vroid.fbx"
    if not bones_fbx.is_file():
        bones_fbx.parent.mkdir(parents=True, exist_ok=True)
        bundled_mixamo = repo_dir / "data" / "Standard Run.fbx"
        if bundled_mixamo.is_file():
            shutil.copy2(bundled_mixamo, bones_fbx)
            _log(f"Populated {bones_fbx} from bundled Mixamo skeleton {bundled_mixamo.name}")
    if bones_fbx.is_file() and (not bones_vroid_fbx.is_file() or True):
        synth = (
            "import bpy\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            f"bpy.ops.import_scene.fbx(filepath={str(bones_fbx)!r})\n"
            "arm = [o for o in bpy.data.objects if o.type == 'ARMATURE'][0]\n"
            "bpy.context.view_layer.objects.active = arm\n"
            "bpy.ops.object.mode_set(mode='EDIT')\n"
            "eb = arm.data.edit_bones\n"
            "for b in list(eb):\n"
            "    if b.name.endswith('_End') or b.name.endswith('_end'):\n"
            "        eb.remove(b)\n"
            "head = eb.get('mixamorig:Head') or eb[0]\n"
            "hips = eb.get('mixamorig:Hips') or eb[0]\n"
            "for en, dx in (('mixamorig:LRabbitEar2', 0.05), ('mixamorig:RRabbitEar2', -0.05)):\n"
            "    if en not in eb:\n"
            "        b = eb.new(en); b.parent = head; b.head = head.tail; b.tail = (head.tail.x + dx, head.tail.y, head.tail.z + 0.15)\n"
            "prev = hips\n"
            "for i in range(1, 6):\n"
            "    tn = f'mixamorig:FoxTail{i}'\n"
            "    if tn not in eb:\n"
            "        b = eb.new(tn); b.parent = prev; b.head = prev.tail if i > 1 else hips.head; b.tail = (b.head.x, b.head.y + 0.1, b.head.z - 0.05); prev = b\n"
            "bpy.ops.object.mode_set(mode='OBJECT')\n"
            f"bpy.ops.export_scene.fbx(filepath={str(bones_vroid_fbx)!r}, add_leaf_bones=False)\n"
        )
        _run([str(venv_py), "-c", synth], cwd=repo_dir, env=env)
        _log(f"Synthesized {bones_vroid_fbx} for unused ADDITIONAL_JOINTS import")

    driver = (
        "import sys, os, shutil\n"
        "from pathlib import Path\n"
        f"repo = Path({str(repo_dir)!r})\n"
        "sys.path.insert(0, str(repo))\n"
        "os.chdir(str(repo))\n"
        f"in_mesh = Path({str(in_mesh)!r})\n"
        f"out_path = Path({str(out_path)!r})\n"
        "import gradio as gr\n"
        "gr.Info = gr.Warning = gr.Success = lambda *a, **kw: print('[mia-gr]', *a, flush=True)\n"
        "import app\n"
        "app.gr.Info = app.gr.Warning = app.gr.Success = gr.Info\n"
        "app.init_models()\n"
        "app.init_blocks()\n"
        "db = app.DB()\n"
        "try:\n"
        "    for _ in app._pipeline(\n"
        "        str(in_mesh),\n"
        "        is_gs=False,\n"
        "        opacity_threshold=0.01,\n"
        "        no_fingers=False,\n"
        "        rest_pose_type='No',\n"
        "        ignore_pose_parts=['Head'],\n"
        "        input_normal=False,\n"
        "        bw_fix=True,\n"
        "        bw_vis_bone='Head',\n"
        "        reset_to_rest=False,\n"
        "        animation_file=None,\n"
        "        retarget=False,\n"
        "        inplace=True,\n"
        "        db=db,\n"
        "    ):\n"
        "        pass\n"
        "except AssertionError as exc:\n"
        "    if 'FBX2glTF' not in str(exc):\n"
        "        raise\n"
        "    print('[mia-gr] Skipping optional FBX2glTF Gradio preview (FBX already saved)', flush=True)\n"
        "search_dirs = [in_mesh.parent / in_mesh.stem, Path(db.output_dir) if getattr(db, 'output_dir', None) else repo]\n"
        "cands = []\n"
        "for sd in search_dirs:\n"
        "    if sd.is_dir():\n"
        "        cands.extend(list(sd.glob('**/*.fbx')) + list(sd.glob('**/*.glb')))\n"
        "cands = sorted(set(cands), key=lambda p: p.stat().st_mtime, reverse=True)\n"
        "print('MIA_OUTPUTS:', [str(p) for p in cands])\n"
        "preferred = [p for p in cands if p.suffix.lower() == '.fbx'] or cands\n"
        "if not preferred:\n"
        "    raise RuntimeError(f'MIA produced no rigged GLB/FBX in {search_dirs}')\n"
        "best = preferred[0]\n"
        "shutil.copy2(best, out_path)\n"
        "print(f'MIA_OUT={best} -> {out_path} ({out_path.stat().st_size} bytes)')\n"
        "os._exit(0)\n"
    )
    _run([str(venv_py), "-c", driver], cwd=repo_dir, env=env)
    return out_path


def _run_unirig_job(repo_dir: Path, venv_py: Path, job: dict[str, Any]) -> Path:
    in_mesh = Path(job["in_mesh"])
    out_path = Path(job["out_rig"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    work_dir = out_path.parent / "unirig_work"
    work_dir.mkdir(parents=True, exist_ok=True)
    skel_fbx = work_dir / "skeleton.fbx"
    skin_fbx = work_dir / "skin.fbx"

    env = os.environ.copy()
    env["PATH"] = f"{venv_py.parent}:{env.get('PATH', '')}"
    env["MPLBACKEND"] = "Agg"

    _run(
        ["bash", "launch/inference/generate_skeleton.sh", "--input", str(in_mesh), "--output", str(skel_fbx)],
        cwd=repo_dir,
        env=env,
    )
    _run(
        ["bash", "launch/inference/generate_skin.sh", "--input", str(skel_fbx), "--output", str(skin_fbx)],
        cwd=repo_dir,
        env=env,
    )
    _run(
        ["bash", "launch/inference/merge.sh", "--source", str(skin_fbx), "--target", str(in_mesh), "--output", str(out_path)],
        cwd=repo_dir,
        env=env,
    )
    return out_path


def _run_skintokens_job(repo_dir: Path, venv_py: Path, job: dict[str, Any]) -> Path:
    in_mesh = Path(job["in_mesh"])
    out_path = Path(job["out_rig"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PATH"] = f"{venv_py.parent}:{env.get('PATH', '')}"
    env["MPLBACKEND"] = "Agg"

    infer_py = repo_dir / "inference.py"
    if infer_py.is_file():
        _run([str(venv_py), str(infer_py), "--input", str(in_mesh), "--output", str(out_path)], cwd=repo_dir, env=env)
    else:
        infer_sh = next(repo_dir.glob("**/infer*.sh"), None)
        if infer_sh is None:
            raise RuntimeError("Could not locate SkinTokens inference script in repo")
        _run(["bash", str(infer_sh), "--input", str(in_mesh), "--output", str(out_path)], cwd=repo_dir, env=env)
    return out_path


def main() -> int:
    manifest_path = Path(os.environ.get("AF_RIG_MANIFEST", str(DEFAULT_MANIFEST)))
    if not manifest_path.is_file():
        print(f"error: rig manifest not found: {manifest_path}", file=sys.stderr)
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    engine = str(manifest.get("engine") or "mia").strip().lower()
    jobs: list[dict[str, Any]] = manifest.get("jobs", [])
    results_path = Path(manifest.get("results_path") or (manifest_path.parent / "results.json"))

    if engine == "mia":
        repo_dir, venv_py = _setup_mia()
        runner = _run_mia_job
    elif engine == "unirig":
        repo_dir, venv_py = _setup_unirig()
        runner = _run_unirig_job
    elif engine == "skintokens":
        repo_dir, venv_py = _setup_skintokens()
        runner = _run_skintokens_job
    else:
        raise ValueError(f"Unsupported rigging engine '{engine}' (expected mia|unirig|skintokens)")

    results: list[dict[str, Any]] = []
    for idx, job in enumerate(jobs, start=1):
        t0 = time.time()
        jid = str(job.get("id") or f"rig_{idx}")
        _log(f"[{idx}/{len(jobs)}] Neural rigging '{jid}' with engine={engine}...")
        out_file = runner(repo_dir, venv_py, job)
        raw = out_file.read_bytes()
        elapsed = round(time.time() - t0, 2)
        results.append(
            {
                "id": jid,
                "out_rig": str(out_file),
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "skin_method": f"neural_{engine}",
                "elapsed_sec": elapsed,
            }
        )
        _log(f"[{idx}/{len(jobs)}] Done '{jid}' -> {len(raw):,} bytes in {elapsed}s")

    results_path.write_text(json.dumps({"engine": engine, "results": results}, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
