#!/usr/bin/env python3
"""Local prompt-and-go Colab client for Neural Auto-Rigging (MIA / UniRig / SkinTokens).

Provisions a Google AI Ultra Colab GPU VM via `google-colab-cli`, uploads mesh(es),
runs `_tools/colab/run_rig_job.py`, downloads the neurally rigged FBX/GLB, and tears
down the VM automatically in a guaranteed `finally:` block.

Usage:
  uv run python _tools/rig_client.py \
      --input assets/yami-sukehiro/02_generate/assembled.glb \
      --out assets/yami-sukehiro/02_generate/neural_rigged.glb \
      --engine mia --gpu T4
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "_tools"))

import gen3d_client  # noqa: E402

REMOTE_RIG_SCRIPT = REPO_ROOT / "_tools" / "colab" / "run_rig_job.py"
REMOTE_WORK_ROOT = "/content/af_rig"


def run_colab_rig_job(
    *,
    input_mesh: Path,
    out_rig: Path,
    engine: str = "mia",
    gpu: str = "T4",
    high_mem: bool = True,
    session_name: str = "af-rig",
    keep_alive: bool = False,
    colab_bin: str | None = None,
) -> dict[str, Any]:
    bin_path = colab_bin or gen3d_client.find_colab_cli()
    if not bin_path:
        raise RuntimeError("`colab` CLI not found. Install google-colab-cli and run `colab auth login`.")
    if not input_mesh.is_file():
        raise FileNotFoundError(f"Input mesh not found: {input_mesh}")

    provisioned = False
    try:
        # Check if session already exists
        ls_proc = gen3d_client._run_colab(["list", "--json"], colab_bin=bin_path, capture=True, check=False)
        existing_sessions: list[str] = []
        if ls_proc.returncode == 0 and ls_proc.stdout.strip():
            try:
                parsed = json.loads(ls_proc.stdout)
                if isinstance(parsed, list):
                    existing_sessions = [str(s.get("name", "")) for s in parsed if isinstance(s, dict)]
            except json.JSONDecodeError:
                pass

        if session_name not in existing_sessions:
            new_args = ["new", "--name", session_name, "--gpu", gpu]
            if high_mem:
                new_args.append("--high-mem")
            gen3d_client._run_colab(new_args, colab_bin=bin_path, check=True)
            provisioned = True

        # Ensure remote dirs exist
        gen3d_client._run_colab(
            [
                "exec", "-s", session_name, "-c",
                f"import pathlib; pathlib.Path('{REMOTE_WORK_ROOT}/inputs').mkdir(parents=True, exist_ok=True); "
                f"pathlib.Path('{REMOTE_WORK_ROOT}/outputs').mkdir(parents=True, exist_ok=True)",
            ],
            colab_bin=bin_path,
            check=True,
        )

        remote_in = f"{REMOTE_WORK_ROOT}/inputs/{input_mesh.name}"
        remote_out = f"{REMOTE_WORK_ROOT}/outputs/{out_rig.name}"
        remote_manifest = f"{REMOTE_WORK_ROOT}/manifest.json"
        remote_results = f"{REMOTE_WORK_ROOT}/results.json"
        remote_script = f"{REMOTE_WORK_ROOT}/run_rig_job.py"

        gen3d_client._run_colab(
            ["upload", "-s", session_name, str(input_mesh), remote_in],
            colab_bin=bin_path,
            check=True,
        )
        gen3d_client._run_colab(
            ["upload", "-s", session_name, str(REMOTE_RIG_SCRIPT), remote_script],
            colab_bin=bin_path,
            check=True,
        )

        manifest_payload = {
            "engine": engine,
            "results_path": remote_results,
            "jobs": [{"id": input_mesh.stem, "in_mesh": remote_in, "out_rig": remote_out}],
        }
        with tempfile.TemporaryDirectory(prefix="af_rig_cli_") as tmp_str:
            tmp_manifest = Path(tmp_str) / "manifest.json"
            tmp_manifest.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")
            gen3d_client._run_colab(
                ["upload", "-s", session_name, str(tmp_manifest), remote_manifest],
                colab_bin=bin_path,
                check=True,
            )

            gen3d_client._run_colab(
                [
                    "exec", "-s", session_name,
                    "-f", str(REMOTE_RIG_SCRIPT),
                    "--timeout", "0",
                    "--env", f"AF_RIG_MANIFEST={remote_manifest}",
                ],
                colab_bin=bin_path,
                check=True,
            )

            out_rig.parent.mkdir(parents=True, exist_ok=True)
            tmp_out = out_rig.parent / f".{out_rig.name}.part"
            gen3d_client._run_colab(
                ["download", "-s", session_name, remote_out, str(tmp_out)],
                colab_bin=bin_path,
                check=True,
            )
            os.replace(tmp_out, out_rig)

            tmp_res = Path(tmp_str) / "results.json"
            gen3d_client._run_colab(
                ["download", "-s", session_name, remote_results, str(tmp_res)],
                colab_bin=bin_path,
                check=False,
            )
            res_data = json.loads(tmp_res.read_text(encoding="utf-8")) if tmp_res.is_file() else {}
            return res_data
    finally:
        if provisioned and not keep_alive:
            gen3d_client._run_colab(["rm", session_name], colab_bin=bin_path, check=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Colab neural auto-rigging client (MIA / UniRig / SkinTokens).")
    parser.add_argument("--input", type=Path, required=True, help="Input unrigged GLB/OBJ/FBX")
    parser.add_argument("--out", type=Path, required=True, help="Output rigged GLB/FBX")
    parser.add_argument("--engine", choices=("mia", "unirig", "skintokens"), default="mia")
    parser.add_argument("--gpu", default="T4", help="Colab GPU type (default: T4)")
    parser.add_argument("--no-high-mem", action="store_true")
    parser.add_argument("--session", default="af-rig")
    parser.add_argument("--keep-alive", action="store_true")
    args = parser.parse_args(argv)

    res = run_colab_rig_job(
        input_mesh=args.input,
        out_rig=args.out,
        engine=args.engine,
        gpu=args.gpu,
        high_mem=not args.no_high_mem,
        session_name=args.session,
        keep_alive=args.keep_alive,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
