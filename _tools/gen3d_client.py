#!/usr/bin/env python3
"""Local agentic-asset-pipeline orchestrator client for Google AI Ultra Colab Hunyuan3D-2.1 sculpting.

Supports TWO execution modes (zero paid third-party APIs — Google AI Ultra only):
  1. `colab` (DEFAULT, 100% prompt-and-go via `google-colab-cli`):
     Automatically provisions a Colab A100/L4 VM, uploads reference image(s),
     runs `_tools/colab/run_hunyuan3d_job.py` headlessly, downloads validated `.glb`
     outputs atomically, and tears down the VM automatically so zero compute units
     burn idle. Supports single-asset AND multi-asset `--batch` manifests on ONE warm GPU.
  2. `http` (optional interactive tunnel fallback using `_tools/colab/hunyuan3d_worker.ipynb`).

Usage:
  # Check Google AI Ultra Colab auth, active sessions, and compute-unit balance:
  uv run python _tools/gen3d_client.py --check

  # Prompt-and-go single asset sculpt on Colab A100 (auto-provisions & auto-tears down):
  uv run python _tools/gen3d_client.py \\
      --image assets/yami-sukehiro/01_brief/concept.png \\
      --out assets/yami-sukehiro/02_generate/raw_unrigged.glb \\
      --gpu A100 --face-count 32000 --octree-resolution 384

  # Prompt-and-go batch sculpt (multiple assets back-to-back on ONE warm A100):
  uv run python _tools/gen3d_client.py --batch batch_manifest.json --gpu A100

  # Stop any running Colab session explicitly:
  uv run python _tools/gen3d_client.py --teardown --session af-gen3d
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = REPO_ROOT / ".env.colab"
REMOTE_RUNNER_SCRIPT = REPO_ROOT / "_tools" / "colab" / "run_hunyuan3d_job.py"
REMOTE_WORK_ROOT = "/content/af_jobs"
GLB_MAGIC = b"glTF"


def load_colab_config(
    url_override: str | None = None,
    key_override: str | None = None,
    env_path: Path = ENV_FILE,
) -> tuple[str, str]:
    """Resolve HTTP tunnel (url, key) from CLI flags -> environment -> gitignored .env.colab."""
    file_vals: dict[str, str] = {}
    if env_path.is_file():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            file_vals[k.strip()] = v.strip().strip('"').strip("'")

    url = (url_override or os.environ.get("AF_GEN3D_URL") or file_vals.get("AF_GEN3D_URL") or "").strip().rstrip("/")
    key = (key_override or os.environ.get("AF_GEN3D_KEY") or file_vals.get("AF_GEN3D_KEY") or "").strip()
    return url, key


def save_colab_config(url: str, key: str, env_path: Path = ENV_FILE) -> Path:
    """Persist HTTP tunnel worker URL + Bearer key to gitignored .env.colab with 0600 permissions."""
    clean_url = url.strip().rstrip("/")
    clean_key = key.strip()
    if not clean_url.startswith(("http://", "https://")):
        raise ValueError(f"Worker URL must start with http:// or https://, got '{clean_url}'")
    if not clean_key:
        raise ValueError("Worker API key cannot be empty")
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text(
        f"# agentic-asset-pipeline Google AI Ultra Colab Worker (gitignored)\n"
        f"AF_GEN3D_URL={clean_url}\n"
        f"AF_GEN3D_KEY={clean_key}\n",
        encoding="utf-8",
    )
    try:
        os.chmod(env_path, 0o600)
    except OSError:
        pass
    return env_path


def find_colab_cli() -> str | None:
    """Return path to `colab` CLI binary (`google-colab-cli`) if installed."""
    found = shutil.which("colab")
    if found:
        return found
    candidate = Path.home() / ".local" / "bin" / "colab"
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return None


def resolve_mode(requested_mode: str, url: str) -> str:
    """Resolve effective backend mode: 'colab' (headless CLI) or 'http' (tunnel)."""
    if requested_mode in ("colab", "http"):
        return requested_mode
    if url:
        return "http"
    if find_colab_cli():
        return "colab"
    return "http"


def prepare_reference_image(
    image_path: Path,
    *,
    pad_square: bool = True,
    max_side: int = 1024,
    margin_ratio: float = 0.08,
) -> tuple[bytes, str]:
    """Load reference PNG/JPG and optionally pad onto a clean neutral square canvas.

    Returns (png_bytes, sha256_hex_of_source_file).
    """
    raw_src = image_path.read_bytes()
    src_sha = hashlib.sha256(raw_src).hexdigest()

    try:
        from PIL import Image
    except ImportError:
        return raw_src, src_sha

    with Image.open(io.BytesIO(raw_src)) as im:
        has_alpha = im.mode in ("RGBA", "LA") or ("transparency" in im.info)
        if not pad_square and max(im.size) <= max_side and image_path.suffix.lower() == ".png":
            return raw_src, src_sha

        work = im.convert("RGBA" if has_alpha else "RGB")
        w, h = work.size

        if pad_square:
            side = max(w, h)
            pad_side = int(round(side * (1.0 + 2.0 * max(0.0, margin_ratio))))
            if has_alpha:
                canvas = Image.new("RGBA", (pad_side, pad_side), (255, 255, 255, 0))
            else:
                corners = [
                    work.getpixel((0, 0)),
                    work.getpixel((w - 1, 0)),
                    work.getpixel((0, h - 1)),
                    work.getpixel((w - 1, h - 1)),
                ]
                bg = tuple(int(round(sum(c[i] for c in corners) / 4.0)) for i in range(3))
                canvas = Image.new("RGB", (pad_side, pad_side), bg)
            canvas.paste(work, ((pad_side - w) // 2, (pad_side - h) // 2), work if has_alpha else None)
            work = canvas

        if max(work.size) > max_side:
            work.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)

        buf = io.BytesIO()
        work.save(buf, format="PNG")
        return buf.getvalue(), src_sha


# ---------------------------------------------------------------------------
# Mode 1: Headless Prompt-and-Go via official `google-colab-cli`
# ---------------------------------------------------------------------------


def _colab_base_cmd(colab_bin: str, colab_config: Path | None = None) -> list[str]:
    cmd = [colab_bin]
    if colab_config is not None:
        cmd.extend(["--config", str(colab_config)])
    return cmd


def _run_colab(
    args: list[str],
    *,
    colab_bin: str,
    colab_config: Path | None = None,
    capture: bool = False,
    check: bool = True,
    stdin_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    cmd = _colab_base_cmd(colab_bin, colab_config) + args
    if capture:
        return subprocess.run(cmd, input=stdin_text, text=True, capture_output=True, check=check)
    return subprocess.run(cmd, input=stdin_text, text=True, check=check)


def check_colab_cli(colab_bin: str | None = None, colab_config: Path | None = None) -> tuple[bool, str]:
    """Verify `google-colab-cli` is installed and authenticated against Google AI Ultra."""
    bin_path = colab_bin or find_colab_cli()
    if not bin_path:
        return False, "google-colab-cli (`colab`) not found. Install with: uv tool install google-colab-cli"

    proc = _run_colab(["sessions"], colab_bin=bin_path, colab_config=colab_config, capture=True, check=False)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        return False, f"colab sessions failed (rc={proc.returncode}): {detail[:400]}"

    usage_proc = _run_colab(["usage"], colab_bin=bin_path, colab_config=colab_config, capture=True, check=False)
    usage_txt = (usage_proc.stdout or "").strip().splitlines()
    usage_summary = " | ".join(line.strip() for line in usage_txt if line.strip())[:240]
    sess_lines = [line.strip() for line in (proc.stdout or "").splitlines() if line.strip()]
    sess_summary = " ; ".join(sess_lines[:5]) if sess_lines else "no active sessions"
    msg = f"google-colab-cli ready ({bin_path}) | sessions: {sess_summary}"
    if usage_summary:
        msg += f" | usage: {usage_summary}"
    return True, msg


def teardown_colab_session(
    *,
    session: str = "af-gen3d",
    stop_all: bool = False,
    colab_bin: str | None = None,
    colab_config: Path | None = None,
) -> tuple[bool, str]:
    """Stop one or all remote Colab GPU sessions to prevent idle compute burn."""
    bin_path = colab_bin or find_colab_cli()
    if not bin_path:
        return False, "google-colab-cli (`colab`) not installed"
    args = ["stop", "--all"] if stop_all else ["stop", "-s", session]
    proc = _run_colab(args, colab_bin=bin_path, colab_config=colab_config, capture=True, check=False)
    out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    return proc.returncode == 0, out or f"stopped {'all sessions' if stop_all else session}"


def _session_exists(session: str, *, colab_bin: str, colab_config: Path | None = None) -> bool:
    proc = _run_colab(["status", "-s", session], colab_bin=colab_bin, colab_config=colab_config, capture=True, check=False)
    return proc.returncode == 0


def run_colab_batch(
    jobs: list[dict[str, Any]],
    *,
    gpu: str = "A100",
    high_mem: bool = True,
    session: str = "af-gen3d",
    keep_alive: bool = False,
    reuse_session: bool = True,
    colab_bin: str | None = None,
    colab_config: Path | None = None,
    runner_script: Path = REMOTE_RUNNER_SCRIPT,
) -> list[dict[str, Any]]:
    """Provision/reuse a Colab GPU VM, run Hunyuan3D-2.1 across all jobs, download GLBs, auto-teardown."""
    if not jobs:
        raise ValueError("Batch contains zero jobs")
    if not runner_script.is_file():
        raise FileNotFoundError(f"Remote Hunyuan3D runner script missing: {runner_script}")

    bin_path = colab_bin or find_colab_cli()
    if not bin_path:
        raise RuntimeError("google-colab-cli (`colab`) not found. Install with: uv tool install google-colab-cli")

    # Validate inputs locally BEFORE provisioning a billable GPU
    prepared_entries: list[dict[str, Any]] = []
    for idx, raw_job in enumerate(jobs):
        img_path = Path(raw_job["image"])
        out_glb = Path(raw_job["out"])
        if not img_path.is_file():
            raise FileNotFoundError(f"Reference image not found for job #{idx + 1}: {img_path}")
        job_id = str(raw_job.get("id") or out_glb.parent.parent.name or f"asset_{idx + 1}")
        safe_id = "".join(c if (c.isalnum() or c in "-_") else "_" for c in job_id)
        pad_square = bool(raw_job.get("pad_square", True))
        png_bytes, src_sha = prepare_reference_image(img_path, pad_square=pad_square)
        prepared_entries.append(
            {
                "id": safe_id,
                "image_path": img_path,
                "out_glb": out_glb,
                "png_bytes": png_bytes,
                "src_sha": src_sha,
                "params": {
                    "texture": bool(raw_job.get("texture", True)),
                    "remove_background": bool(raw_job.get("remove_background", True)),
                    "face_count": int(raw_job.get("face_count", 32000)),
                    "octree_resolution": int(raw_job.get("octree_resolution", 384)),
                    "num_inference_steps": int(raw_job.get("num_inference_steps", 30)),
                    "guidance_scale": float(raw_job.get("guidance_scale", 5.5)),
                    "seed": int(raw_job.get("seed", 42)),
                    "pad_square": pad_square,
                    "max_num_view": int(raw_job.get("max_num_view", 6)),
                    "paint_resolution": int(raw_job.get("paint_resolution", 512)),
                    "reuse_shape": bool(raw_job.get("reuse_shape", False)),
                },
            }
        )

    gpu_clean = gpu.strip().upper()
    if gpu_clean not in {"A100", "L4", "T4", "G4", "H100"}:
        raise ValueError(f"Unsupported Colab GPU '{gpu}'. Choose one of: A100, L4, T4, G4, H100")

    we_created_session = False
    already_alive = reuse_session and _session_exists(session, colab_bin=bin_path, colab_config=colab_config)
    if not already_alive:
        new_args = ["new", "-s", session, "--gpu", gpu_clean]
        if high_mem and gpu_clean in {"A100", "T4", "H100"}:
            new_args.append("--high-mem")
        print(f"[gen3d] Provisioning Google AI Ultra Colab session '{session}' ({gpu_clean})...", flush=True)
        _run_colab(new_args, colab_bin=bin_path, colab_config=colab_config)
        we_created_session = True
    else:
        print(f"[gen3d] Reusing warm Colab session '{session}'...", flush=True)

    metas: list[dict[str, Any]] = []
    try:
        # Ensure remote work directory exists before Jupyter Contents API uploads
        _run_colab(
            ["exec", "-s", session],
            colab_bin=bin_path,
            colab_config=colab_config,
            stdin_text=f"import pathlib; pathlib.Path({REMOTE_WORK_ROOT!r}).mkdir(parents=True, exist_ok=True)\n",
        )
        with tempfile.TemporaryDirectory(prefix="af_gen3d_") as tmp_str:
            tmp_dir = Path(tmp_str)
            remote_manifest_jobs: list[dict[str, Any]] = []

            # Upload each square-padded reference image to /content/af_jobs/
            for idx, entry in enumerate(prepared_entries):
                local_img = tmp_dir / f"{idx:02d}_{entry['id']}_input.png"
                local_img.write_bytes(entry["png_bytes"])
                remote_img = f"{REMOTE_WORK_ROOT}/{idx:02d}_{entry['id']}_input.png"
                remote_out = f"{REMOTE_WORK_ROOT}/{idx:02d}_{entry['id']}_out.glb"
                entry["remote_out"] = remote_out
                print(f"[gen3d] Uploading {entry['image_path']} -> {remote_img}", flush=True)
                _run_colab(
                    ["upload", "-s", session, str(local_img), remote_img],
                    colab_bin=bin_path,
                    colab_config=colab_config,
                )
                remote_manifest_jobs.append(
                    {
                        "id": entry["id"],
                        "image": remote_img,
                        "out": remote_out,
                        **entry["params"],
                    }
                )

            local_manifest = tmp_dir / "manifest.json"
            local_manifest.write_text(json.dumps({"jobs": remote_manifest_jobs}, indent=2) + "\n", encoding="utf-8")
            remote_manifest = f"{REMOTE_WORK_ROOT}/manifest.json"
            _run_colab(
                ["upload", "-s", session, str(local_manifest), remote_manifest],
                colab_bin=bin_path,
                colab_config=colab_config,
            )
            remote_runner = f"{REMOTE_WORK_ROOT}/run_hunyuan3d_job.py"
            _run_colab(
                ["upload", "-s", session, str(runner_script), remote_runner],
                colab_bin=bin_path,
                colab_config=colab_config,
            )

            print(
                f"[gen3d] Running Hunyuan3D-2.1 on Colab {gpu_clean} ({len(prepared_entries)} job(s))...",
                flush=True,
            )
            _run_colab(
                [
                    "exec",
                    "-s",
                    session,
                    "-f",
                    str(runner_script),
                    "--timeout",
                    "0",
                    "--env",
                    f"AF_JOB_MANIFEST={remote_manifest}",
                ],
                colab_bin=bin_path,
                colab_config=colab_config,
            )

            # Download remote results metadata if present
            remote_results_map: dict[str, dict[str, Any]] = {}
            local_results = tmp_dir / "results.json"
            dl_res = _run_colab(
                ["download", "-s", session, f"{REMOTE_WORK_ROOT}/results.json", str(local_results)],
                colab_bin=bin_path,
                colab_config=colab_config,
                capture=True,
                check=False,
            )
            if dl_res.returncode == 0 and local_results.is_file():
                try:
                    parsed = json.loads(local_results.read_text(encoding="utf-8"))
                    for r in parsed.get("results") or []:
                        remote_results_map[str(r.get("id"))] = r
                except Exception:
                    pass

            # Download and atomically validate every GLB
            for entry in prepared_entries:
                out_glb: Path = entry["out_glb"]
                out_glb.parent.mkdir(parents=True, exist_ok=True)
                tmp_glb = out_glb.with_suffix(".glb.tmp")
                print(f"[gen3d] Downloading {entry['remote_out']} -> {out_glb}", flush=True)
                _run_colab(
                    ["download", "-s", session, entry["remote_out"], str(tmp_glb)],
                    colab_bin=bin_path,
                    colab_config=colab_config,
                )
                glb_bytes = tmp_glb.read_bytes()
                if len(glb_bytes) < 20 or glb_bytes[:4] != GLB_MAGIC:
                    tmp_glb.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"Downloaded file for '{entry['id']}' is not a valid GLB binary (header={glb_bytes[:4]!r})"
                    )
                tmp_glb.replace(out_glb)

                remote_info = remote_results_map.get(entry["id"], {})
                meta = {
                    "schema_version": "1.1.0",
                    "lane": "colab-gen3d",
                    "transport": "google-colab-cli",
                    "backend": "Hunyuan3D-2.1",
                    "colab_gpu": gpu_clean,
                    "colab_session": session,
                    "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "source_image": str(entry["image_path"]),
                    "source_image_sha256": entry["src_sha"],
                    "output_glb": str(out_glb),
                    "output_sha256": hashlib.sha256(glb_bytes).hexdigest(),
                    "output_bytes": len(glb_bytes),
                    "params": entry["params"],
                }
                if remote_info:
                    meta["remote_metrics"] = {
                        "shape_seconds": remote_info.get("shape_seconds"),
                        "paint_seconds": remote_info.get("paint_seconds"),
                        "total_seconds": remote_info.get("total_seconds"),
                        "gpu": remote_info.get("gpu"),
                    }
                (out_glb.parent / "gen3d_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
                metas.append(meta)
    finally:
        if not keep_alive and (we_created_session or already_alive):
            print(f"[gen3d] Auto-tearing down Colab session '{session}' to save compute units...", flush=True)
            _run_colab(["stop", "-s", session], colab_bin=bin_path, colab_config=colab_config, check=False)

    return metas


# ---------------------------------------------------------------------------
# Mode 2: Optional HTTP Tunnel Fallback (`_tools/colab/hunyuan3d_worker.ipynb`)
# ---------------------------------------------------------------------------


def check_worker(url: str, key: str, timeout: float = 15.0) -> tuple[bool, str]:
    """Check whether the Hunyuan3D-2.1 Colab FastAPI tunnel worker is reachable."""
    headers = {"User-Agent": "agentic-asset-pipeline-gen3d/1.1"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    for path in ("/health", "/docs"):
        req = urllib.request.Request(f"{url}{path}", headers=headers, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if 200 <= resp.status < 300:
                    return True, f"reachable ({url}{path} -> HTTP {resp.status})"
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and path == "/health":
                continue
            return False, f"HTTP {exc.code} from {url}{path}: {exc.reason}"
        except Exception as exc:
            return False, f"unreachable ({url}{path}): {exc}"
    return False, f"no health/docs endpoint responded at {url}"


def generate_glb(
    *,
    url: str,
    key: str,
    image_path: Path,
    out_glb: Path,
    texture: bool = True,
    remove_background: bool = True,
    face_count: int = 32000,
    octree_resolution: int = 384,
    num_inference_steps: int = 30,
    guidance_scale: float = 5.5,
    seed: int = 42,
    pad_square: bool = True,
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Submit image-to-3D job over HTTP tunnel to Colab Hunyuan3D-2.1 worker and save validated .glb."""
    if not image_path.is_file():
        raise FileNotFoundError(f"Reference image not found: {image_path}")
    if not url:
        raise RuntimeError(
            "No Colab worker URL configured. Either install & authenticate `google-colab-cli` "
            "(recommended prompt-and-go mode), or run `_tools/colab/hunyuan3d_worker.ipynb` and save its URL."
        )

    png_bytes, src_sha = prepare_reference_image(image_path, pad_square=pad_square)
    img_b64 = base64.b64encode(png_bytes).decode("ascii")

    payload = {
        "image": f"data:image/png;base64,{img_b64}",
        "remove_background": bool(remove_background),
        "texture": bool(texture),
        "seed": int(seed),
        "octree_resolution": int(octree_resolution),
        "num_inference_steps": int(num_inference_steps),
        "guidance_scale": float(guidance_scale),
        "face_count": int(face_count),
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "agentic-asset-pipeline-gen3d/1.1",
    }
    if key:
        headers["Authorization"] = f"Bearer {key}"

    req = urllib.request.Request(f"{url}/generate", data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                raise RuntimeError(f"Worker returned HTTP {resp.status}")
            glb_bytes = resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")[:500]
        raise RuntimeError(f"Worker HTTP {exc.code}: {detail}") from exc

    if len(glb_bytes) < 20 or glb_bytes[:4] != GLB_MAGIC:
        preview = glb_bytes[:200].decode("utf-8", errors="replace")
        raise RuntimeError(f"Worker did not return a valid GLB binary (header={glb_bytes[:4]!r}): {preview}")

    out_glb.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_glb.with_suffix(".glb.tmp")
    tmp_path.write_bytes(glb_bytes)
    tmp_path.replace(out_glb)

    meta = {
        "schema_version": "1.1.0",
        "lane": "colab-gen3d",
        "transport": "http-tunnel",
        "backend": "Hunyuan3D-2.1",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_image": str(image_path),
        "source_image_sha256": src_sha,
        "output_glb": str(out_glb),
        "output_sha256": hashlib.sha256(glb_bytes).hexdigest(),
        "output_bytes": len(glb_bytes),
        "params": {
            "texture": bool(texture),
            "remove_background": bool(remove_background),
            "face_count": int(face_count),
            "octree_resolution": int(octree_resolution),
            "num_inference_steps": int(num_inference_steps),
            "guidance_scale": float(guidance_scale),
            "seed": int(seed),
            "pad_square": bool(pad_square),
        },
    }
    meta_path = out_glb.parent / "gen3d_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def load_batch_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    """Load a local JSON batch manifest (list of job dicts or {'jobs': [...]})."""
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data, dict) and isinstance(data.get("jobs"), list):
        return data["jobs"]
    raise ValueError(f"Batch manifest {manifest_path} must be a JSON list or {{\"jobs\": [...]}}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="agentic-asset-pipeline Google AI Ultra Colab Hunyuan3D-2.1 client.")
    parser.add_argument(
        "--mode",
        choices=("auto", "colab", "http"),
        default="auto",
        help="Execution transport: 'colab' (headless google-colab-cli), 'http' (tunnel), or 'auto' (default)",
    )
    parser.add_argument("--save-config", nargs=2, metavar=("URL", "KEY"), help="Save HTTP tunnel URL + key to .env.colab")
    parser.add_argument("--check", action="store_true", help="Verify Colab auth/quota (colab mode) or ping HTTP worker")
    parser.add_argument("--teardown", action="store_true", help="Stop the Colab GPU session immediately")
    parser.add_argument("--all", action="store_true", dest="stop_all", help="With --teardown, stop all active Colab sessions")

    # Headless google-colab-cli options
    parser.add_argument("--gpu", type=str, default="A100", help="Colab GPU type: A100 (default), L4, T4, H100")
    parser.add_argument("--no-high-mem", action="store_true", help="Disable --high-mem machine shape on A100/T4/H100")
    parser.add_argument("--session", type=str, default="af-gen3d", help="Named Colab session (default: af-gen3d)")
    parser.add_argument("--keep-alive", action="store_true", help="Keep Colab GPU VM warm after job(s) finish")
    parser.add_argument("--fresh-session", action="store_true", help="Do not reuse an existing session of the same name")
    parser.add_argument("--colab-config", type=Path, default=None, help="Optional isolated colab-cli session state JSON")

    # HTTP tunnel fallback options
    parser.add_argument("--url", type=str, default=None, help="Override AF_GEN3D_URL (forces http mode if set)")
    parser.add_argument("--key", type=str, default=None, help="Override AF_GEN3D_KEY")

    # Job inputs
    parser.add_argument("--batch", type=Path, default=None, help="JSON batch manifest of multiple jobs on ONE warm GPU")
    parser.add_argument("--image", type=Path, default=None, help="Input clean neutral reference image (PNG/JPG)")
    parser.add_argument("--out", type=Path, default=None, help="Output .glb path (e.g. assets/<id>/02_generate/raw_unrigged.glb)")
    parser.add_argument("--no-texture", action="store_true", help="Disable PBR texture synthesis (shape only)")
    parser.add_argument("--keep-background", action="store_true", help="Skip worker background removal")
    parser.add_argument("--no-pad-square", action="store_true", help="Send input image without neutral square prepadding")
    parser.add_argument("--face-count", type=int, default=32000, help="Target max faces for PBR mesh (default: 32000)")
    parser.add_argument("--octree-resolution", type=int, default=384, help="Octree SDF resolution 64..512 (default: 384)")
    parser.add_argument("--steps", type=int, default=30, help="DiT inference steps (default: 30)")
    parser.add_argument("--guidance", type=float, default=5.5, help="Guidance scale (default: 5.5)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--paint-views", type=int, default=6, help="PBR multi-view count (default: 6)")
    parser.add_argument("--paint-resolution", type=int, default=512, help="PBR multi-view render resolution (default: 512)")
    parser.add_argument("--reuse-shape", action="store_true", help="Reuse existing remote sculpted shape mesh on warm VM")
    parser.add_argument("--feedback-json", type=Path, default=None, help="Optional 04_eval/feedback_loop.json consumed as prompt & generation modifiers")
    parser.add_argument("--profile", type=str, default=None, help="Optional profile name (e.g. high-poly, modular-prop) for feedback prompt modifiers")
    parser.add_argument("--category", type=str, default=None, help="Optional asset category (character, environment, object, prop)")
    parser.add_argument("--base-prompt", type=str, default="", help="Optional base prompt text combined with feedback_loop.json modifiers")
    parser.add_argument("--timeout", type=float, default=600.0, help="HTTP request timeout seconds (http mode, default: 600)")
    args = parser.parse_args(argv)

    if args.save_config:
        url_in, key_in = args.save_config
        path = save_colab_config(url_in, key_in)
        masked = key_in[:4] + "..." + key_in[-4:] if len(key_in) > 10 else "***"
        print(f"pass: saved Colab HTTP worker config -> {path} (url={url_in.rstrip('/')}, key={masked})")
        return 0

    if args.teardown:
        ok, msg = teardown_colab_session(
            session=args.session,
            stop_all=args.stop_all,
            colab_config=args.colab_config,
        )
        print(f"{'pass' if ok else 'fail'}: {msg}")
        return 0 if ok else 1

    url, key = load_colab_config(args.url, args.key)
    mode = resolve_mode(args.mode, url if args.url else (url if not find_colab_cli() else ""))

    if args.check:
        if mode == "colab":
            ok, msg = check_colab_cli(colab_config=args.colab_config)
        else:
            if not url:
                print(
                    "fail: neither google-colab-cli nor HTTP tunnel (.env.colab / AF_GEN3D_URL) configured",
                    file=sys.stderr,
                )
                return 1
            ok, msg = check_worker(url, key)
        print(f"{'pass' if ok else 'fail'}: {msg}")
        return 0 if ok else 1

    # Assemble jobs from --batch or single --image/--out
    if args.batch is not None:
        jobs = load_batch_manifest(args.batch)
    else:
        if args.image is None or args.out is None:
            parser.error("Provide --image and --out, or --batch <manifest.json> (or --check / --teardown / --save-config)")
        eff_face_count = args.face_count
        eff_octree_res = args.octree_resolution
        applied_feedback: dict[str, Any] | None = None
        fb_path = args.feedback_json
        if fb_path is None:
            auto_fb = args.out.parent.parent / "04_eval" / "feedback_loop.json"
            if auto_fb.is_file():
                fb_path = auto_fb
        if fb_path is not None and fb_path.is_file():
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import eval_feedback  # noqa: E402

            applied_feedback = eval_feedback.consume_feedback_for_prompt(
                args.base_prompt,
                fb_path,
                profile_name=args.profile,
                category=args.category,
                root=REPO_ROOT,
            )
            ov = applied_feedback.get("generation_overrides") or {}
            if ov.get("octree_resolution") is not None:
                eff_octree_res = max(int(eff_octree_res), int(ov["octree_resolution"]))
            if ov.get("face_count") is not None and args.face_count == 32000:
                eff_face_count = int(ov["face_count"])
            args.out.parent.mkdir(parents=True, exist_ok=True)
            (args.out.parent / "applied_feedback.json").write_text(
                json.dumps(applied_feedback, indent=2) + "\n", encoding="utf-8"
            )
        jobs = [
            {
                "id": args.out.parent.parent.name or "asset",
                "image": str(args.image),
                "out": str(args.out),
                "texture": not args.no_texture,
                "remove_background": not args.keep_background,
                "pad_square": not args.no_pad_square,
                "face_count": eff_face_count,
                "octree_resolution": eff_octree_res,
                "num_inference_steps": args.steps,
                "guidance_scale": args.guidance,
                "seed": args.seed,
                "max_num_view": args.paint_views,
                "paint_resolution": args.paint_resolution,
                "reuse_shape": args.reuse_shape,
                "applied_feedback": applied_feedback,
            }
        ]

    if mode == "colab":
        metas = run_colab_batch(
            jobs,
            gpu=args.gpu,
            high_mem=not args.no_high_mem,
            session=args.session,
            keep_alive=args.keep_alive,
            reuse_session=not args.fresh_session,
            colab_config=args.colab_config,
        )
        for meta in metas:
            print(
                f"pass: generated {meta['output_glb']} ({meta['output_bytes'] / 1e6:.2f} MB, "
                f"gpu={meta['colab_gpu']}, faces={meta['params']['face_count']}, "
                f"octree={meta['params']['octree_resolution']})"
            )
        return 0

    # HTTP tunnel fallback mode
    for job in jobs:
        meta = generate_glb(
            url=url,
            key=key,
            image_path=Path(job["image"]),
            out_glb=Path(job["out"]),
            texture=bool(job.get("texture", not args.no_texture)),
            remove_background=bool(job.get("remove_background", not args.keep_background)),
            face_count=int(job.get("face_count", args.face_count)),
            octree_resolution=int(job.get("octree_resolution", args.octree_resolution)),
            num_inference_steps=int(job.get("num_inference_steps", args.steps)),
            guidance_scale=float(job.get("guidance_scale", args.guidance)),
            seed=int(job.get("seed", args.seed)),
            pad_square=bool(job.get("pad_square", not args.no_pad_square)),
            timeout=args.timeout,
        )
        print(
            f"pass: generated {meta['output_glb']} ({meta['output_bytes'] / 1e6:.2f} MB, "
            f"face_count={meta['params']['face_count']}, octree={meta['params']['octree_resolution']})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
