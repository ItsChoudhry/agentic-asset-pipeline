#!/usr/bin/env python3
"""Local prompt-and-go Colab client for 3D Human Motion (GVHMR / HY-Motion 1.0 / MoMask).

Supports Best-of-N seed rollouts with automatic local RLVR ranking (`_tools/rlvr_rewards.py`)
and guaranteed `finally:` Colab VM auto-teardown.

Usage:
  # Video-to-3D Mocap (GVHMR on T4):
  uv run python _tools/motion_client.py --engine gvhmr \
      --video references/yami-black-clover/slash_ref.mp4 \
      --out assets/yami-sukehiro/06_animate/clips/slash/motion_track.json --gpu T4

  # Text-to-Motion with Best-of-3 RLVR Selection (MoMask MIT on T4 or HY-Motion on L4/A100):
  uv run python _tools/motion_client.py --engine momask \
      --prompt "A swordsman steps forward and performs a heavy two-handed overhead diagonal sword slash" \
      --duration 3.0 --seeds 42,108,777 \
      --out assets/yami-sukehiro/06_animate/clips/slash/motion_track.json --gpu T4
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "_tools"))

import gen3d_client  # noqa: E402
import rlvr_rewards  # noqa: E402

REMOTE_MOTION_SCRIPT = REPO_ROOT / "_tools" / "colab" / "run_motion_job.py"
REMOTE_WORK_ROOT = "/content/af_motion"


def score_motion_track_file(motion_json_path: Path) -> dict[str, Any]:
    """Score a `motion_track.json` rollout through Asset Factory's HY-Motion/GVHMR RLVR oracle."""
    data = json.loads(motion_json_path.read_text(encoding="utf-8"))
    fps = float(data.get("fps", 30.0))
    jpos = data.get("joint_positions_yup") or {}
    if not jpos and "root_translation" in data:
        jpos = {"pelvis": data["root_translation"]}
    tracks = {k: np.asarray(v, dtype=np.float64) for k, v in jpos.items()}
    mot_res = rlvr_rewards.evaluate_motion_rewards(tracks, fps=fps)
    hard_ok = all(c["passed"] for c in mot_res["checks"])
    pass_ratio = sum(1 for c in mot_res["checks"] if c["passed"]) / float(max(1, len(mot_res["checks"])))
    summary = rlvr_rewards.aggregate_hierarchical_reward(
        hard_checks_passed=hard_ok,
        deterministic_pass_ratio=pass_ratio,
        motion_reward=float(mot_res["rewards"]["motion_reward"]),
    )
    summary["details"] = mot_res["rewards"]
    return {"id": motion_json_path.stem, "path": str(motion_json_path), "rlvr_rewards": summary, "checks": mot_res["checks"]}


def run_colab_motion_job(
    *,
    engine: str,
    out_motion: Path,
    video_path: Path | None = None,
    prompt: str | None = None,
    duration_sec: float = 3.5,
    seeds: list[int] | None = None,
    gpu: str = "T4",
    high_mem: bool = True,
    session_name: str = "af-motion",
    keep_alive: bool = False,
    report_out: Path | None = None,
    save_candidates_dir: Path | None = None,
    colab_bin: str | None = None,
) -> dict[str, Any]:
    bin_path = colab_bin or gen3d_client.find_colab_cli()
    if not bin_path:
        raise RuntimeError("`colab` CLI not found.")
    if engine == "gvhmr" and (video_path is None or not video_path.is_file()):
        raise FileNotFoundError(f"GVHMR requires a valid --video file, got {video_path}")
    if engine in ("hymotion", "momask") and not (prompt and prompt.strip()):
        raise ValueError(f"{engine} requires a non-empty --prompt")

    use_seeds = seeds or [42]
    gpu_clean = gpu.strip().upper()
    provisioned = False
    try:
        already_alive = gen3d_client._session_exists(session_name, colab_bin=bin_path)
        if not already_alive:
            new_args = ["new", "-s", session_name, "--gpu", gpu_clean]
            if high_mem and gpu_clean in {"A100", "T4", "H100"}:
                new_args.append("--high-mem")
            gen3d_client._run_colab(new_args, colab_bin=bin_path, check=True)
            provisioned = True

        gen3d_client._run_colab(
            ["exec", "-s", session_name],
            colab_bin=bin_path,
            check=True,
            stdin_text=(
                f"import pathlib; pathlib.Path('{REMOTE_WORK_ROOT}/inputs').mkdir(parents=True, exist_ok=True); "
                f"pathlib.Path('{REMOTE_WORK_ROOT}/outputs').mkdir(parents=True, exist_ok=True)\n"
            ),
        )

        remote_script = f"{REMOTE_WORK_ROOT}/run_motion_job.py"
        remote_manifest = f"{REMOTE_WORK_ROOT}/manifest.json"
        remote_results = f"{REMOTE_WORK_ROOT}/results.json"
        gen3d_client._run_colab(["upload", "-s", session_name, str(REMOTE_MOTION_SCRIPT), remote_script], colab_bin=bin_path, check=True)

        jobs_list: list[dict[str, Any]] = []
        if engine == "gvhmr":
            assert video_path is not None
            remote_vid = f"{REMOTE_WORK_ROOT}/inputs/{video_path.name}"
            gen3d_client._run_colab(["upload", "-s", session_name, str(video_path), remote_vid], colab_bin=bin_path, check=True)
            jobs_list.append(
                {
                    "id": out_motion.stem,
                    "video_path": remote_vid,
                    "out_motion": f"{REMOTE_WORK_ROOT}/outputs/{out_motion.stem}.json",
                }
            )
        else:
            for s in use_seeds:
                jobs_list.append(
                    {
                        "id": f"{out_motion.stem}_s{s}",
                        "prompt": prompt,
                        "duration_sec": duration_sec,
                        "seed": s,
                        "out_motion": f"{REMOTE_WORK_ROOT}/outputs/{out_motion.stem}_s{s}.json",
                    }
                )

        with tempfile.TemporaryDirectory(prefix="af_mot_cli_") as tmp_str:
            tmp_dir = Path(tmp_str)
            tmp_manifest = tmp_dir / "manifest.json"
            tmp_manifest.write_text(
                json.dumps({"engine": engine, "results_path": remote_results, "jobs": jobs_list}, indent=2),
                encoding="utf-8",
            )
            gen3d_client._run_colab(["upload", "-s", session_name, str(tmp_manifest), remote_manifest], colab_bin=bin_path, check=True)
            gen3d_client._run_colab(
                [
                    "exec", "-s", session_name, "-f", str(REMOTE_MOTION_SCRIPT),
                    "--timeout", "0", "--env", f"AF_MOTION_MANIFEST={remote_manifest}",
                ],
                colab_bin=bin_path,
                check=True,
            )

            # Download all rollout candidates and rank via RLVR Best-of-N
            cand_records: list[dict[str, Any]] = []
            if save_candidates_dir is not None:
                save_candidates_dir.mkdir(parents=True, exist_ok=True)
            for j in jobs_list:
                local_c = (save_candidates_dir / f"{j['id']}.json") if save_candidates_dir is not None else (tmp_dir / f"{j['id']}.json")
                gen3d_client._run_colab(["download", "-s", session_name, j["out_motion"], str(local_c)], colab_bin=bin_path, check=True)
                cand_records.append(score_motion_track_file(local_c))

            ranked = rlvr_rewards.rank_candidates_best_of_n(cand_records)
            winner = ranked[0]
            out_motion.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(winner["path"], out_motion)
            report = {
                "engine": engine,
                "prompt": prompt,
                "duration_sec": duration_sec,
                "seeds": use_seeds,
                "winner": winner["id"],
                "out_motion": str(out_motion),
                "candidates_ranked": [
                    {
                        "id": r["id"],
                        "path": r["path"],
                        "rank": r["rank"],
                        "gated_reward": r["rlvr_rewards"]["gated_reward"],
                        "raw_composite_reward": r["rlvr_rewards"]["raw_composite_reward"],
                        "grpo_advantage": r["grpo_advantage"],
                        "details": r["rlvr_rewards"].get("details", {}),
                        "checks": r.get("checks", []),
                    }
                    for r in ranked
                ],
            }
            if report_out is not None:
                report_out.parent.mkdir(parents=True, exist_ok=True)
                report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            return report
    finally:
        if provisioned and not keep_alive:
            gen3d_client._run_colab(["stop", "-s", session_name], colab_bin=bin_path, check=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Colab 3D motion extraction/generation client with RLVR Best-of-N.")
    parser.add_argument("--engine", choices=("gvhmr", "hymotion", "momask"), required=True)
    parser.add_argument("--video", type=Path, default=None)
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--duration", type=float, default=3.5)
    parser.add_argument("--seeds", type=str, default="42", help="Comma-separated seeds for Best-of-N rollouts")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report-out", type=Path, default=None, help="Optional clean JSON path for full Best-of-N RLVR report")
    parser.add_argument("--save-candidates-dir", type=Path, default=None, help="Optional directory to archive all seed rollout JSONs")
    parser.add_argument("--gpu", default="T4")
    parser.add_argument("--no-high-mem", action="store_true")
    parser.add_argument("--session", default="af-motion")
    parser.add_argument("--keep-alive", action="store_true")
    args = parser.parse_args(argv)

    seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    res = run_colab_motion_job(
        engine=args.engine,
        out_motion=args.out,
        video_path=args.video,
        prompt=args.prompt,
        duration_sec=args.duration,
        seeds=seed_list,
        gpu=args.gpu,
        high_mem=not args.no_high_mem,
        session_name=args.session,
        keep_alive=args.keep_alive,
        report_out=args.report_out,
        save_candidates_dir=args.save_candidates_dir,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
