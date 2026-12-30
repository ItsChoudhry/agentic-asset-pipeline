#!/usr/bin/env python3
"""Local Colab orchestrator for the 4-Way GRPO+LoRA Ablation & 50-Prompt Benchmark Suite.

Guarantees automatic Colab VM teardown in `finally:` and downloads every log, 50-prompt eval JSON,
LoRA checkpoint, and held-out Yami trajectory locally for reproducible inspection.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "_tools"))

import gen3d_client  # noqa: E402

REMOTE_SCRIPT = REPO_ROOT / "_tools" / "colab" / "run_rlvr_ablation_suite.py"
LOCAL_RLVR = REPO_ROOT / "_tools" / "rlvr_rewards.py"
LOCAL_BENCH = REPO_ROOT / "evals" / "benchmarks" / "motion_rlvr_50.json"
REMOTE_ROOT = "/content/af_ablation"


def run_ablation_suite_colab(
    *,
    out_dir: Path,
    steps: int = 60,
    group_size: int = 8,
    lr: float = 2e-4,
    lora_rank: int = 8,
    gpu: str = "T4",
    session_name: str = "af-ablation",
) -> dict[str, Any]:
    bin_path = gen3d_client.find_colab_cli()
    if not bin_path:
        raise RuntimeError("`colab` CLI not found.")

    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_clean = gpu.strip().upper()
    provisioned = False
    try:
        if not gen3d_client._session_exists(session_name, colab_bin=bin_path):
            new_args = ["new", "-s", session_name, "--gpu", gpu_clean]
            if gpu_clean in {"T4", "A100", "H100"}:
                new_args.append("--high-mem")
            gen3d_client._run_colab(new_args, colab_bin=bin_path, check=True)
            provisioned = True

        gen3d_client._run_colab(
            ["exec", "-s", session_name],
            colab_bin=bin_path,
            check=True,
            stdin_text=f"import pathlib; pathlib.Path('{REMOTE_ROOT}/outputs').mkdir(parents=True, exist_ok=True)\n",
        )

        gen3d_client._run_colab(["upload", "-s", session_name, str(REMOTE_SCRIPT), f"{REMOTE_ROOT}/run_rlvr_ablation_suite.py"], colab_bin=bin_path, check=True)
        gen3d_client._run_colab(["upload", "-s", session_name, str(LOCAL_RLVR), f"{REMOTE_ROOT}/rlvr_rewards.py"], colab_bin=bin_path, check=True)
        gen3d_client._run_colab(["upload", "-s", session_name, str(LOCAL_BENCH), f"{REMOTE_ROOT}/motion_rlvr_50.json"], colab_bin=bin_path, check=True)

        cfg = {
            "out_dir": f"{REMOTE_ROOT}/outputs",
            "rlvr_module_dir": REMOTE_ROOT,
            "benchmark_path": f"{REMOTE_ROOT}/motion_rlvr_50.json",
            "script_path": f"{REMOTE_ROOT}/run_rlvr_ablation_suite.py",
            "steps": steps,
            "group_size": group_size,
            "lr": lr,
            "lora_rank": lora_rank,
            "lora_alpha": float(lora_rank * 2),
            "token_len": 17,
        }
        with tempfile.TemporaryDirectory(prefix="af_abl_") as tmp_s:
            cfg_p = Path(tmp_s) / "config.json"
            cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            gen3d_client._run_colab(["upload", "-s", session_name, str(cfg_p), f"{REMOTE_ROOT}/config.json"], colab_bin=bin_path, check=True)

        gen3d_client._run_colab(
            ["exec", "-s", session_name, "-f", str(REMOTE_SCRIPT), "--timeout", "0", "--env", f"AF_ABLATION_CONFIG={REMOTE_ROOT}/config.json"],
            colab_bin=bin_path,
            check=True,
        )

        # Download summary, all per-condition logs, 50-prompt evals, LoRA checkpoints, and Yami tracks
        files = [
            "ablation_summary.json",
            "eval50_base.json",
            "yami_base_s42.json",
            "yami_phys_only_kl002_s42.json",
            "yami_phys_sem_kl005_s42_s42.json",
            "yami_phys_sem_kl005_s42_s108.json",
            "yami_phys_sem_kl005_s42_s777.json",
            "yami_phys_sem_kl005_s2025_s42.json",
            "yami_phys_sem_kl020_s42_s42.json",
        ]
        for cname in ("phys_only_kl002", "phys_sem_kl005_s42", "phys_sem_kl005_s2025", "phys_sem_kl020_s42"):
            files.append(f"train_log_{cname}.jsonl")
            files.append(f"eval50_{cname}.json")
            files.append(f"lora_{cname}.pt")

        for fn in files:
            gen3d_client._run_colab(
                ["download", "-s", session_name, f"{REMOTE_ROOT}/outputs/{fn}", str(out_dir / fn)],
                colab_bin=bin_path,
                check=False,
            )

        sp = out_dir / "ablation_summary.json"
        return json.loads(sp.read_text(encoding="utf-8")) if sp.is_file() else {}
    finally:
        if provisioned:
            gen3d_client._run_colab(["stop", "-s", session_name], colab_bin=bin_path, check=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 4-Way GRPO+LoRA Ablation & 50-Prompt Benchmark on Colab.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--gpu", type=str, default="T4")
    parser.add_argument("--session", type=str, default="af-ablation")
    args = parser.parse_args()

    res = run_ablation_suite_colab(
        out_dir=args.out_dir,
        steps=args.steps,
        group_size=args.group_size,
        lr=args.lr,
        lora_rank=args.lora_rank,
        gpu=args.gpu,
        session_name=args.session,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "conditions"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
