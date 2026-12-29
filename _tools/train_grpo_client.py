#!/usr/bin/env python3
"""Local client to run Phase 2 PyTorch GRPO+LoRA post-training of MoMask on Google AI Ultra Colab.

Uploads `train_momask_grpo.py` AND Asset Factory's exact `rlvr_rewards.py` oracle, executes
GRPO+LoRA on Colab GPU, downloads the full training log, BEFORE/AFTER held-out eval JSON,
LoRA weights, and AFTER motion tracks, and guarantees automatic VM teardown in `finally:`.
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

REMOTE_SCRIPT = REPO_ROOT / "_tools" / "colab" / "train_momask_grpo.py"
LOCAL_RLVR_ORACLE = REPO_ROOT / "_tools" / "rlvr_rewards.py"
REMOTE_ROOT = "/content/af_grpo"


def run_grpo_training_colab(
    *,
    out_dir: Path,
    target_prompt: str,
    steps: int = 30,
    group_size: int = 8,
    lora_rank: int = 8,
    lr: float = 3e-4,
    kl_beta: float = 0.03,
    eval_seeds: list[int] | None = None,
    gpu: str = "T4",
    high_mem: bool = True,
    session_name: str = "af-grpo",
    keep_alive: bool = False,
) -> dict[str, Any]:
    bin_path = gen3d_client.find_colab_cli()
    if not bin_path:
        raise RuntimeError("`colab` CLI not found.")

    seeds = eval_seeds or [42, 108, 777]
    gpu_clean = gpu.strip().upper()
    out_dir.mkdir(parents=True, exist_ok=True)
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
            stdin_text=f"import pathlib; pathlib.Path('{REMOTE_ROOT}/outputs').mkdir(parents=True, exist_ok=True)\n",
        )

        remote_script = f"{REMOTE_ROOT}/train_momask_grpo.py"
        remote_rlvr = f"{REMOTE_ROOT}/rlvr_rewards.py"
        remote_cfg = f"{REMOTE_ROOT}/config.json"

        gen3d_client._run_colab(["upload", "-s", session_name, str(REMOTE_SCRIPT), remote_script], colab_bin=bin_path, check=True)
        gen3d_client._run_colab(["upload", "-s", session_name, str(LOCAL_RLVR_ORACLE), remote_rlvr], colab_bin=bin_path, check=True)

        cfg = {
            "out_dir": f"{REMOTE_ROOT}/outputs",
            "rlvr_module_dir": REMOTE_ROOT,
            "target_prompt": target_prompt,
            "eval_seeds": seeds,
            "steps": steps,
            "group_size": group_size,
            "lora_rank": lora_rank,
            "lora_alpha": float(lora_rank * 2),
            "lr": lr,
            "kl_beta": kl_beta,
            "token_len": 17,
        }
        with tempfile.TemporaryDirectory(prefix="af_grpo_cli_") as tmp_s:
            cfg_p = Path(tmp_s) / "config.json"
            cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            gen3d_client._run_colab(["upload", "-s", session_name, str(cfg_p), remote_cfg], colab_bin=bin_path, check=True)

        gen3d_client._run_colab(
            ["exec", "-s", session_name, "-f", str(REMOTE_SCRIPT), "--timeout", "0", "--env", f"AF_GRPO_CONFIG={remote_cfg}"],
            colab_bin=bin_path,
            check=True,
        )

        # Download training logs, summary, LoRA weights, and BEFORE/AFTER motion tracks
        to_download = [
            "grpo_training_log.jsonl",
            "grpo_eval_before_vs_after.json",
            "momask_grpo_lora_final.pt",
        ]
        for s in seeds:
            to_download.append(f"before_target_s{s}.json")
            to_download.append(f"after_target_final_s{s}.json")
            to_download.append(f"before_unseen_s{s}.json")
            to_download.append(f"after_unseen_final_s{s}.json")

        for fname in to_download:
            gen3d_client._run_colab(
                ["download", "-s", session_name, f"{REMOTE_ROOT}/outputs/{fname}", str(out_dir / fname)],
                colab_bin=bin_path,
                check=False,
            )

        summary_p = out_dir / "grpo_eval_before_vs_after.json"
        return json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.is_file() else {}
    finally:
        if provisioned and not keep_alive:
            gen3d_client._run_colab(["stop", "-s", session_name], colab_bin=bin_path, check=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PyTorch GRPO+LoRA RLVR training on Colab.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prompt", type=str, default="a person holds a sword with both hands, steps forward, and swings a powerful diagonal downward slash")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--kl-beta", type=float, default=0.03)
    parser.add_argument("--seeds", type=str, default="42,108,777")
    parser.add_argument("--gpu", type=str, default="T4")
    parser.add_argument("--session", type=str, default="af-grpo")
    parser.add_argument("--keep-alive", action="store_true")
    args = parser.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    res = run_grpo_training_colab(
        out_dir=args.out_dir,
        target_prompt=args.prompt,
        steps=args.steps,
        group_size=args.group_size,
        lora_rank=args.lora_rank,
        lr=args.lr,
        kl_beta=args.kl_beta,
        eval_seeds=seeds,
        gpu=args.gpu,
        session_name=args.session,
        keep_alive=args.keep_alive,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
