#!/usr/bin/env python3
"""Phase 2 RLVR Post-Training: PyTorch GRPO + LoRA on MoMask MaskTransformer (Colab T4/L4/A100).

Trains LoRA adapters (rank=8, alpha=16) inside MoMask's discrete masked generative transformer
using Group Relative Policy Optimization (GRPO, arXiv:2512.10949 / arXiv:2512.23464) driven
by Asset Factory's exact verifiable 3D motion physics oracle (`rlvr_rewards.py`):
  - R_foot_skating (v_slip <= 0.35 m/s)
  - R_jerk_smoothness (worst-joint p98 jerk <= 180 m/s^3)
  - R_ground_penetration (v_gpen <= 0.03 m)
  - R_joint_limits (v_lim <= 0.02)
  - Anti-collapse motion-energy guard (prevents static-pose reward hacking)
  - KL penalty against the frozen base MoMask policy (zero extra VRAM via toggleable LoRA scale)

Evaluates identical held-out seeds (default: 42, 108, 777) at step=0 (BEFORE) and step=final (AFTER),
logging every step to `grpo_training_log.jsonl` and exporting BEFORE/AFTER `motion_track.json` files.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

DEFAULT_CFG = Path("/content/af_grpo/config.json")
WORK_BASE = Path("/content/af_motion_engines")

SMPL22_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
]

TRAINING_PROMPTS = [
    "a person holds a sword with both hands, steps forward, and swings a powerful diagonal downward slash",
    "a warrior steps forward and swings a katana diagonally downward with both hands",
    "a swordsman raises a sword overhead and performs a heavy downward strike",
    "a person swings a sword horizontally from right to left while stepping forward",
    "a martial artist steps into a deep lunge and delivers a strong forward sword cut",
    "a person raises both arms overhead holding a weapon and slashes downward cleanly",
    "a swordsman shifts weight onto the front foot and swings a blade across their body",
    "a person stands in guard stance, steps forward, and executes a crisp sword slash",
]


def _log(msg: str) -> None:
    print(f"[af-grpo] {msg}", flush=True)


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


def _ensure_momask_env() -> tuple[Path, Path]:
    """Reuse or set up MoMask repo, venv, and HumanML3D checkpoints cleanly."""
    repo_dir = WORK_BASE / "momask-codes"
    venv_dir = WORK_BASE / "momask_venv"
    venv_py = venv_dir / "bin" / "python"
    marker = venv_dir / ".ready_v1"

    WORK_BASE.mkdir(parents=True, exist_ok=True)
    if not repo_dir.exists():
        _run(["git", "clone", "--depth", "1", "https://github.com/EricGuo5513/momask-codes.git", str(repo_dir)])

    if not (marker.exists() and venv_py.is_file()):
        uv_bin = shutil.which("uv") or "/usr/local/bin/uv"
        if not Path(uv_bin).exists():
            _run([sys.executable, "-m", "pip", "install", "uv"])
            uv_bin = shutil.which("uv") or "/usr/local/bin/uv"
        if not venv_py.is_file():
            _run([uv_bin, "venv", str(venv_dir), "--python", "3.10"])
        cuda_tag = "cu124"
        try:
            out = subprocess.check_output(["nvcc", "--version"], text=True, stderr=subprocess.STDOUT)
            import re
            m = re.search(r"release\s+(\d+)\.(\d+)", out)
            if m:
                maj, mino = int(m.group(1)), int(m.group(2))
                if maj >= 13:
                    cuda_tag = "cu130"
                elif maj == 12 and mino >= 8:
                    cuda_tag = "cu128"
                elif maj == 12 and mino >= 6:
                    cuda_tag = "cu126"
        except Exception:
            pass
        _run([
            uv_bin, "pip", "install", "--python", str(venv_py),
            "torch", "torchvision", "--index-url", f"https://download.pytorch.org/whl/{cuda_tag}",
        ])
        _run([
            uv_bin, "pip", "install", "--python", str(venv_py),
            "numpy<2", "scipy", "matplotlib", "tqdm", "gdown", "einops", "ftfy", "regex", "imageio",
            "git+https://github.com/openai/CLIP.git",
        ])
        marker.write_text("ok\n", encoding="utf-8")

    # Patch Animation.py numpy.core.umath_tests
    anim_py = repo_dir / "visualization" / "Animation.py"
    if anim_py.is_file():
        txt = anim_py.read_text(encoding="utf-8")
        shim_line = "import types as _t; ut = _t.SimpleNamespace(matrix_multiply=np.matmul)"
        if "import numpy.core.umath_tests as ut" in txt:
            anim_py.write_text(txt.replace("import numpy.core.umath_tests as ut", shim_line), encoding="utf-8")

    # Ensure HumanML3D checkpoints exist
    if not (repo_dir / "checkpoints" / "t2m" / "t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns" / "opt.txt").is_file():
        t2m_dir = repo_dir / "checkpoints" / "t2m"
        t2m_dir.mkdir(parents=True, exist_ok=True)
        zip_path = t2m_dir / "humanml3d_models.zip"
        _run([str(venv_py), "-m", "gdown", "1vXS7SHJBgWPt59wupQ5UUzhFObrnGkQ0", "-O", str(zip_path)], cwd=t2m_dir)
        _run(["unzip", "-o", str(zip_path)], cwd=t2m_dir)
        zip_path.unlink(missing_ok=True)

    return repo_dir, venv_py


# =====================================================================
# Inner worker executed inside momask_venv (has PyTorch + CLIP + MoMask)
# =====================================================================

def _run_training_inside_venv(cfg: dict[str, Any]) -> int:
    import numpy as np
    for k, v in (("float", float), ("int", int), ("bool", bool), ("complex", complex)):
        if not hasattr(np, k):
            setattr(np, k, v)

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    repo_dir = Path(cfg["repo_dir"])
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rlvr_dir = Path(cfg["rlvr_module_dir"])
    sys.path.insert(0, str(repo_dir))
    sys.path.insert(0, str(rlvr_dir))
    os.chdir(str(repo_dir))

    import rlvr_rewards  # noqa: E402
    from models.vq.model import RVQVAE  # noqa: E402
    from models.mask_transformer.transformer import MaskTransformer, ResidualTransformer  # noqa: E402
    from utils.get_opt import get_opt  # noqa: E402
    from utils.motion_process import recover_from_ric  # noqa: E402
    from utils.paramUtil import t2m_kinematic_chain  # noqa: E402

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    _log(f"Running PyTorch GRPO+LoRA on device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})")

    # 1. Load pretrained MoMask VQ-VAE, MaskTransformer, ResidualTransformer, and normalization stats
    t2m_opt_path = repo_dir / "checkpoints" / "t2m" / "t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns" / "opt.txt"
    t2m_opt = get_opt(str(t2m_opt_path), device)
    vq_opt_path = repo_dir / "checkpoints" / "t2m" / t2m_opt.vq_name / "opt.txt"
    vq_opt = get_opt(str(vq_opt_path), device)
    res_opt_path = repo_dir / "checkpoints" / "t2m" / "tres_nlayer8_ld384_ff1024_rvq6ns_cdp0.2_sw" / "opt.txt"
    res_opt = get_opt(str(res_opt_path), device)

    t2m_opt.num_tokens = vq_opt.nb_code
    t2m_opt.num_quantizers = vq_opt.num_quantizers
    res_opt.num_tokens = vq_opt.nb_code
    res_opt.num_quantizers = vq_opt.num_quantizers

    dim_pose = 263
    vq_model = RVQVAE(
        vq_opt,
        dim_pose,
        vq_opt.nb_code,
        vq_opt.code_dim,
        vq_opt.output_emb_width,
        vq_opt.down_t,
        vq_opt.stride_t,
        vq_opt.width,
        vq_opt.depth,
        vq_opt.dilation_growth_rate,
        vq_opt.vq_act,
        vq_opt.vq_norm,
    )
    def _pick_ckpt(model_dir: Path) -> Path:
        for name in ("net_best_fid.tar", "latest.tar", "finest.tar"):
            p = model_dir / name
            if p.is_file():
                return p
        tars = sorted(model_dir.glob("*.tar"))
        if not tars:
            raise FileNotFoundError(f"No .tar checkpoint in {model_dir}")
        return tars[0]

    def _extract_state_dict(ckpt: dict[str, Any], preferred_keys: tuple[str, ...]) -> dict[str, Any]:
        for k in preferred_keys:
            if k in ckpt and isinstance(ckpt[k], dict):
                return ckpt[k]
        # Fallback: first dict value that looks like a state_dict (contains tensors)
        for k, v in ckpt.items():
            if isinstance(v, dict) and any(isinstance(tv, torch.Tensor) for tv in v.values()):
                _log(f"Loaded state_dict from fallback key '{k}'")
                return v
        raise KeyError(f"Could not find state_dict in checkpoint keys: {list(ckpt.keys())}")

    vq_ckpt = torch.load(str(_pick_ckpt(repo_dir / "checkpoints" / "t2m" / t2m_opt.vq_name / "model")), map_location="cpu", weights_only=False)
    vq_model.load_state_dict(_extract_state_dict(vq_ckpt, ("vq_model", "net", "model")))
    vq_model.to(device).eval()
    for p in vq_model.parameters():
        p.requires_grad_(False)

    t2m_transformer = MaskTransformer(
        code_dim=vq_opt.code_dim,
        cond_mode="text",
        latent_dim=t2m_opt.latent_dim,
        ff_size=t2m_opt.ff_size,
        num_layers=t2m_opt.n_layers,
        num_heads=t2m_opt.n_heads,
        dropout=t2m_opt.dropout,
        clip_dim=512,
        cond_drop_prob=t2m_opt.cond_drop_prob,
        clip_version="ViT-B/32",
        opt=t2m_opt,
    )
    t2m_ckpt = torch.load(str(_pick_ckpt(repo_dir / "checkpoints" / "t2m" / t2m_opt.name / "model")), map_location="cpu", weights_only=False)
    t2m_transformer.load_state_dict(_extract_state_dict(t2m_ckpt, ("t2m_transformer", "net", "model")), strict=False)
    t2m_transformer.to(device)

    res_transformer = ResidualTransformer(
        code_dim=vq_opt.code_dim,
        cond_mode="text",
        latent_dim=res_opt.latent_dim,
        ff_size=res_opt.ff_size,
        num_layers=res_opt.n_layers,
        num_heads=res_opt.n_heads,
        dropout=res_opt.dropout,
        clip_dim=512,
        shared_codebook=vq_opt.shared_codebook,
        cond_drop_prob=res_opt.cond_drop_prob,
        share_weight=getattr(res_opt, "share_weight", True),
        clip_version="ViT-B/32",
        opt=res_opt,
    )
    res_ckpt = torch.load(str(_pick_ckpt(repo_dir / "checkpoints" / "t2m" / res_opt.name / "model")), map_location="cpu", weights_only=False)
    res_transformer.load_state_dict(_extract_state_dict(res_ckpt, ("res_transformer", "net", "model")), strict=False)
    res_transformer.to(device).eval()
    for p in res_transformer.parameters():
        p.requires_grad_(False)

    mean = np.load(str(repo_dir / "checkpoints" / "t2m" / t2m_opt.vq_name / "meta" / "mean.npy"))
    std = np.load(str(repo_dir / "checkpoints" / "t2m" / t2m_opt.vq_name / "meta" / "std.npy"))

    # 2. Freeze base MaskTransformer and inject LoRA (r=8, alpha=16) into seqTransEncoder + output head
    for p in t2m_transformer.parameters():
        p.requires_grad_(False)

    class LoRALinear(nn.Module):
        def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0) -> None:
            super().__init__()
            self.base = base
            self.r = r
            self.alpha = alpha
            self.scaling = alpha / float(r)
            self.enabled = True
            self.lora_a = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) * 0.02)
            self.lora_b = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))

        @property
        def weight(self) -> torch.Tensor:
            if self.enabled:
                return self.base.weight + (self.lora_b @ self.lora_a) * self.scaling
            return self.base.weight

        @property
        def bias(self) -> torch.Tensor | None:
            return self.base.bias

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.base(x)
            if self.enabled:
                out = out + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scaling
            return out

    lora_rank = int(cfg.get("lora_rank", 8))
    lora_alpha = float(cfg.get("lora_alpha", 16.0))
    lora_modules: list[LoRALinear] = []

    def _inject_lora(module: nn.Module, prefix: str = "") -> None:
        for name, child in list(module.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if "clip_model" in full_name:
                continue
            if isinstance(child, nn.Linear) and any(k in full_name for k in ("seqTransEncoder", "output_process", "input_process")):
                if child.in_features >= 64 and child.out_features >= 64:
                    wrapped = LoRALinear(child, r=lora_rank, alpha=lora_alpha)
                    setattr(module, name, wrapped)
                    lora_modules.append(wrapped)
            else:
                _inject_lora(child, full_name)

    _inject_lora(t2m_transformer)
    trainable_params = [p for p in t2m_transformer.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in t2m_transformer.parameters())
    n_trainable = sum(p.numel() for p in trainable_params)
    _log(f"Injected {len(lora_modules)} LoRA layers (r={lora_rank}, alpha={lora_alpha}): {n_trainable:,} / {total_params:,} trainable ({100.0*n_trainable/max(1,total_params):.2f}%)")

    @contextmanager
    def disable_lora():
        for m in lora_modules:
            m.enabled = False
        try:
            yield
        finally:
            for m in lora_modules:
                m.enabled = True

    def _decode_mids_to_joints(mids: torch.Tensor, prompts: list[str], token_lens: torch.Tensor) -> np.ndarray:
        """Decode discrete VQ token IDs (B, L) via frozen ResidualTransformer + VQ-VAE -> (B, T, 22, 3) meters."""
        with torch.no_grad():
            pred_ids = res_transformer.generate(mids, prompts, token_lens, temperature=1.0, topk_filter_thres=0.9, cond_scale=5)
            if hasattr(vq_model, "forward_decoder"):
                pred_motions = vq_model.forward_decoder(pred_ids).detach().cpu().numpy()
            else:
                pred_codes = vq_model.quantizer.get_codes_from_indices(pred_ids)
                pred_latents = pred_codes.sum(dim=0).permute(0, 2, 1)
                pred_motions = vq_model.decoder(pred_latents).permute(0, 2, 1).detach().cpu().numpy()
        motions_denorm = pred_motions * std + mean
        joints_list = []
        for b in range(motions_denorm.shape[0]):
            j_t = recover_from_ric(torch.from_numpy(motions_denorm[b]).float(), 22).numpy()
            joints_list.append(j_t)
        return np.stack(joints_list, axis=0)

    def _score_joints_rlvr(joints_t_22_3: np.ndarray) -> dict[str, Any]:
        """Score a single (T, 22, 3) trajectory via Asset Factory's exact `rlvr_rewards.py` oracle."""
        tracks = {SMPL22_NAMES[i]: joints_t_22_3[:, i, :].astype(np.float64) for i in range(min(22, joints_t_22_3.shape[1]))}
        res = rlvr_rewards.evaluate_motion_rewards(tracks, fps=20.0)
        rew = res["rewards"]
        checks_map = {c["rule_id"]: c for c in res["checks"]}
        v_slip = float(checks_map["ANIM_FOOT_SKATING"]["actual"]["mean_slip_mps"])
        p98_jerk = float(checks_map["ANIM_JERK_SMOOTHNESS"]["actual"]["worst_p98_jerk_mps3"])
        v_gpen = float(checks_map["ANIM_GROUND_PENETRATION"]["actual"]["max_penetration_m"])
        v_lim = float(checks_map["ANIM_JOINT_LIMITS"]["actual"]["violation_ratio"])
        hard_pass = all(c["passed"] for c in res["checks"])

        # Anti-collapse motion-energy guard: sword slash MUST actually move wrists significantly (>= 0.55m total span)
        rw = joints_t_22_3[:, SMPL22_NAMES.index("right_wrist"), :]
        lw = joints_t_22_3[:, SMPL22_NAMES.index("left_wrist"), :]
        hand_span = float(max(
            np.linalg.norm(rw.max(axis=0) - rw.min(axis=0)),
            np.linalg.norm(lw.max(axis=0) - lw.min(axis=0)),
        ))
        energy_factor = 1.0 if hand_span >= 0.55 else max(0.20, hand_span / 0.55)

        # Soft-curriculum RLVR reward (breaks binary zero-gradient plateau + rewards hard pass!)
        base_r = (
            0.42 * float(rew["R_foot_skating"])
            + 0.40 * float(rew["R_jerk_smoothness"])
            + 0.10 * float(rew["R_ground_penetration"])
            + 0.08 * float(rew["R_joint_limits"])
        )
        train_reward = (base_r + (0.25 if hard_pass else 0.0)) * energy_factor
        return {
            "train_reward": round(float(train_reward), 6),
            "motion_reward": float(rew["motion_reward"]),
            "R_foot_skating": float(rew["R_foot_skating"]),
            "R_jerk_smoothness": float(rew["R_jerk_smoothness"]),
            "R_ground_penetration": float(rew["R_ground_penetration"]),
            "R_joint_limits": float(rew["R_joint_limits"]),
            "v_slip_mps": round(v_slip, 4),
            "p98_jerk_mps3": round(p98_jerk, 2),
            "v_gpen_m": round(v_gpen, 4),
            "v_lim": round(v_lim, 4),
            "hand_span_m": round(hand_span, 3),
            "hard_pass": bool(hard_pass),
        }

    def _masked_token_logprobs(mids: torch.Tensor, prompts: list[str], token_lens: torch.Tensor, mask_bool: torch.Tensor) -> torch.Tensor:
        """Compute mean per-sample log-probability log p(mids[masked] | mids[~masked], prompt) under current MaskTransformer."""
        masked_ids = mids.clone()
        mask_id = int(getattr(t2m_transformer, "mask_id", vq_opt.nb_code))
        masked_ids[mask_bool] = mask_id
        # Encode CLIP text features and call MoMask's exact trans_forward (supports CFG cleanly!)
        with torch.no_grad():
            cond_vector = t2m_transformer.encode_text(prompts)
        padding_mask = torch.zeros_like(masked_ids, dtype=torch.bool, device=device)
        for bi in range(masked_ids.shape[0]):
            if int(token_lens[bi]) < masked_ids.shape[1]:
                padding_mask[bi, int(token_lens[bi]):] = True
        # MoMask trans_forward(motion_ids, cond, padding_mask, force_mask=False) returns (B, V, L)
        logits_cond = t2m_transformer.trans_forward(masked_ids, cond_vector, padding_mask, force_mask=False)
        logits_uncond = t2m_transformer.trans_forward(masked_ids, cond_vector, padding_mask, force_mask=True)
        logits = logits_uncond + 4.0 * (logits_cond - logits_uncond)
        if logits.shape[1] != mids.shape[1] and logits.shape[2] == mids.shape[1]:
            logits = logits.transpose(1, 2)
        log_probs = F.log_softmax(logits[:, :, : vq_opt.nb_code], dim=-1)
        tok_lp = log_probs.gather(-1, mids.clamp(0, vq_opt.nb_code - 1).unsqueeze(-1)).squeeze(-1)
        denom = mask_bool.float().sum(dim=1).clamp(min=1.0)
        return (tok_lp * mask_bool.float()).sum(dim=1) / denom

    def _save_motion_track(joints_t_22_3: np.ndarray, out_path: Path, tag: str) -> None:
        payload = {
            "schema_version": "1.0.0",
            "source_engine": tag,
            "skeleton": "smpl_22",
            "fps": 20.0,
            "frame_count": int(joints_t_22_3.shape[0]),
            "root_translation": np.round(joints_t_22_3[:, 0, :], 6).tolist(),
            "joint_positions_yup": {
                SMPL22_NAMES[i]: np.round(joints_t_22_3[:, i, :], 6).tolist()
                for i in range(min(22, joints_t_22_3.shape[1]))
            },
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def _eval_held_out(prompt: str, seeds: list[int], prefix: str, token_len: int = 17) -> dict[str, Any]:
        t2m_transformer.eval()
        rows = []
        for s in seeds:
            torch.manual_seed(s)
            np.random.seed(s)
            random.seed(s)
            m_lens = torch.tensor([token_len], dtype=torch.long, device=device)
            with torch.no_grad():
                mids = t2m_transformer.generate([prompt], m_lens, timesteps=18, cond_scale=4, temperature=1.0, topk_filter_thres=0.9, gsample=False, force_mask=False)
            joints = _decode_mids_to_joints(mids, [prompt], m_lens)[0]
            sc = _score_joints_rlvr(joints)
            sc["seed"] = s
            track_p = out_dir / f"{prefix}_s{s}.json"
            _save_motion_track(joints, track_p, tag=f"momask_{prefix}")
            sc["track_file"] = str(track_p.name)
            rows.append(sc)
        summary = {
            "prompt": prompt,
            "seeds": seeds,
            "mean_train_reward": round(float(np.mean([r["train_reward"] for r in rows])), 4),
            "mean_motion_reward": round(float(np.mean([r["motion_reward"] for r in rows])), 4),
            "mean_v_slip_mps": round(float(np.mean([r["v_slip_mps"] for r in rows])), 4),
            "mean_p98_jerk_mps3": round(float(np.mean([r["p98_jerk_mps3"] for r in rows])), 2),
            "mean_hand_span_m": round(float(np.mean([r["hand_span_m"] for r in rows])), 3),
            "pass_rate": round(float(np.mean([1.0 if r["hard_pass"] else 0.0 for r in rows])), 4),
            "per_seed": rows,
        }
        return summary

    target_prompt = str(cfg["target_prompt"])
    unseen_prompt = str(cfg.get("unseen_prompt", "a samurai draws a sword and slashes diagonally downward while stepping forward"))
    eval_seeds = [int(s) for s in cfg.get("eval_seeds", [42, 108, 777])]
    token_len = int(cfg.get("token_len", 17))  # 17 * 4 = 68 frames @ 20fps = 3.4s
    steps = int(cfg.get("steps", 30))
    group_size = int(cfg.get("group_size", 8))
    lr = float(cfg.get("lr", 3e-4))
    kl_beta = float(cfg.get("kl_beta", 0.03))
    clip_eps = float(cfg.get("clip_eps", 0.2))
    mask_passes = int(cfg.get("mask_passes", 3))

    # 3. STEP 0: Exact BEFORE evaluation (LoRA disabled / zero-initialized)
    _log("=== Step 0: Evaluating BEFORE (Base Pretrained MoMask) on held-out seeds ===")
    with disable_lora():
        before_target = _eval_held_out(target_prompt, eval_seeds, prefix="before_target", token_len=token_len)
        before_unseen = _eval_held_out(unseen_prompt, eval_seeds, prefix="before_unseen", token_len=token_len)
    _log(f"BEFORE target: reward={before_target['mean_train_reward']:.4f} | v_slip={before_target['mean_v_slip_mps']:.4f} m/s | jerk={before_target['mean_p98_jerk_mps3']:.1f} m/s^3 | pass_rate={before_target['pass_rate']:.2f}")
    _log(f"BEFORE unseen: reward={before_unseen['mean_train_reward']:.4f} | v_slip={before_unseen['mean_v_slip_mps']:.4f} m/s | jerk={before_unseen['mean_p98_jerk_mps3']:.1f} m/s^3 | pass_rate={before_unseen['pass_rate']:.2f}")

    # 4. GRPO + LoRA Training Loop
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    log_path = out_dir / "grpo_training_log.jsonl"
    log_lines: list[str] = []
    t_start = time.time()

    best_step_reward = -1.0
    best_lora_state: dict[str, torch.Tensor] | None = None

    for step in range(1, steps + 1):
        step_t0 = time.time()
        prompt = TRAINING_PROMPTS[(step - 1) % len(TRAINING_PROMPTS)]
        prompts_batch = [prompt] * group_size
        m_lens = torch.full((group_size,), token_len, dtype=torch.long, device=device)

        # (a) Sample group of G rollouts from current LoRA policy
        t2m_transformer.eval()
        torch.manual_seed(1000 + step * 37)
        with torch.no_grad():
            mids = t2m_transformer.generate(
                prompts_batch, m_lens,
                timesteps=18, cond_scale=4, temperature=1.05, topk_filter_thres=0.92, gsample=False, force_mask=False,
            )
        joints_batch = _decode_mids_to_joints(mids, prompts_batch, m_lens)

        # (b) Score all G rollouts with verifiable physics oracle (`rlvr_rewards.py`)
        scores = [_score_joints_rlvr(joints_batch[i]) for i in range(group_size)]
        rewards_np = np.array([s["train_reward"] for s in scores], dtype=np.float64)
        mu = float(rewards_np.mean())
        sd = float(rewards_np.std())
        adv_np = (rewards_np - mu) / (sd + 1e-6) if sd > 1e-6 else np.zeros_like(rewards_np)
        adv_t = torch.tensor(adv_np, dtype=torch.float32, device=device)

        # (c) Precompute random masks + frozen reference & old policy log-probs (zero grad)
        masks_list = []
        ref_lps = []
        old_lps = []
        for _ in range(mask_passes):
            ratio = random.uniform(0.20, 0.75)
            n_mask = max(2, int(round(token_len * ratio)))
            mb = torch.zeros((group_size, token_len), dtype=torch.bool, device=device)
            for bi in range(group_size):
                idx_m = torch.randperm(token_len, device=device)[:n_mask]
                mb[bi, idx_m] = True
            masks_list.append(mb)
            with torch.no_grad():
                old_lps.append(_masked_token_logprobs(mids, prompts_batch, m_lens, mb))
                with disable_lora():
                    ref_lps.append(_masked_token_logprobs(mids, prompts_batch, m_lens, mb))

        # (d) GRPO PPO-clipped gradient update (2 mini-epochs, dropout disabled so KL(pi_0 || pi_ref) == 0 exactly!)
        t2m_transformer.eval()
        last_loss = 0.0
        last_kl = 0.0
        for _ep in range(2):
            optimizer.zero_grad(set_to_none=True)
            total_loss = torch.tensor(0.0, device=device)
            total_kl = torch.tensor(0.0, device=device)
            for mb, old_lp, ref_lp in zip(masks_list, old_lps, ref_lps):
                cur_lp = _masked_token_logprobs(mids, prompts_batch, m_lens, mb)
                log_ratio = (cur_lp - old_lp).clamp(-5.0, 5.0)
                ratio_t = torch.exp(log_ratio)
                surr1 = ratio_t * adv_t
                surr2 = torch.clamp(ratio_t, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
                pg_loss = -torch.min(surr1, surr2).mean()
                # Approximate nonnegative KL(pi || pi_ref) = exp(ref - cur) - (ref - cur) - 1
                diff_kl = (ref_lp - cur_lp).clamp(-5.0, 5.0)
                kl_val = (torch.exp(diff_kl) - diff_kl - 1.0).mean()
                total_loss = total_loss + (pg_loss + kl_beta * kl_val) / float(mask_passes)
                total_kl = total_kl + kl_val / float(mask_passes)
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()
            last_loss = float(total_loss.detach().cpu())
            last_kl = float(total_kl.detach().cpu())

        mean_slip = float(np.mean([s["v_slip_mps"] for s in scores]))
        mean_jerk = float(np.mean([s["p98_jerk_mps3"] for s in scores]))
        mean_span = float(np.mean([s["hand_span_m"] for s in scores]))
        pass_rate = float(np.mean([1.0 if s["hard_pass"] else 0.0 for s in scores]))

        # Track best checkpoint by rolling reward (with healthy hand_span >= 0.65m)
        if mu > best_step_reward and mean_span >= 0.65:
            best_step_reward = mu
            best_lora_state = {k: v.detach().cpu().clone() for k, v in t2m_transformer.state_dict().items() if "lora_" in k}

        rec = {
            "step": step,
            "prompt_idx": (step - 1) % len(TRAINING_PROMPTS),
            "mean_reward": round(mu, 4),
            "max_reward": round(float(rewards_np.max()), 4),
            "std_reward": round(sd, 4),
            "mean_v_slip_mps": round(mean_slip, 4),
            "mean_p98_jerk_mps3": round(mean_jerk, 2),
            "mean_hand_span_m": round(mean_span, 3),
            "pass_rate": round(pass_rate, 4),
            "kl_div": round(last_kl, 5),
            "loss": round(last_loss, 5),
            "step_sec": round(time.time() - step_t0, 2),
        }
        log_lines.append(json.dumps(rec))
        log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        _log(
            f"[step {step:02d}/{steps}] R={mu:.4f} (max={rewards_np.max():.4f}) | "
            f"v_slip={mean_slip:.3f} m/s | jerk={mean_jerk:.1f} | span={mean_span:.2f}m | "
            f"pass={pass_rate*100:.0f}% | kl={last_kl:.4f} | {rec['step_sec']:.1f}s"
        )

    # Save final & best LoRA checkpoints
    final_lora_state = {k: v.detach().cpu().clone() for k, v in t2m_transformer.state_dict().items() if "lora_" in k}
    torch.save(final_lora_state, str(out_dir / "momask_grpo_lora_final.pt"))
    if best_lora_state is not None:
        torch.save(best_lora_state, str(out_dir / "momask_grpo_lora_best.pt"))

    # 5. STEP FINAL: Exact AFTER evaluation on identical held-out seeds (compare final vs best honestly!)
    _log("=== Step Final: Evaluating AFTER (GRPO+LoRA Final) on identical held-out seeds ===")
    after_target_final = _eval_held_out(target_prompt, eval_seeds, prefix="after_target_final", token_len=token_len)
    after_unseen_final = _eval_held_out(unseen_prompt, eval_seeds, prefix="after_unseen_final", token_len=token_len)
    _log(f"AFTER (final) target: reward={after_target_final['mean_train_reward']:.4f} | v_slip={after_target_final['mean_v_slip_mps']:.4f} m/s | jerk={after_target_final['mean_p98_jerk_mps3']:.1f} | pass={after_target_final['pass_rate']:.2f}")
    _log(f"AFTER (final) unseen: reward={after_unseen_final['mean_train_reward']:.4f} | v_slip={after_unseen_final['mean_v_slip_mps']:.4f} m/s | jerk={after_unseen_final['mean_p98_jerk_mps3']:.1f} | pass={after_unseen_final['pass_rate']:.2f}")

    summary_payload = {
        "schema_version": "1.0.0",
        "method": "GRPO + LoRA on MoMask MaskTransformer (discrete masked token RLVR)",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "hyperparams": {
            "steps": steps,
            "group_size": group_size,
            "total_rollouts": steps * group_size,
            "lora_rank": lora_rank,
            "lora_alpha": lora_alpha,
            "trainable_params": n_trainable,
            "total_params": total_params,
            "lr": lr,
            "kl_beta": kl_beta,
            "clip_eps": clip_eps,
            "mask_passes": mask_passes,
        },
        "elapsed_sec": round(time.time() - t_start, 2),
        "before_target": before_target,
        "after_target": after_target_final,
        "before_unseen": before_unseen,
        "after_unseen": after_unseen_final,
    }
    (out_dir / "grpo_eval_before_vs_after.json").write_text(json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8")
    _log(f"Done GRPO+LoRA training in {summary_payload['elapsed_sec']}s -> {out_dir / 'grpo_eval_before_vs_after.json'}")
    return 0


def main() -> int:
    if "--_inside-venv" in sys.argv:
        idx = sys.argv.index("--_inside-venv")
        cfg = json.loads(Path(sys.argv[idx + 1]).read_text(encoding="utf-8"))
        return _run_training_inside_venv(cfg)

    cfg_path = Path(os.environ.get("AF_GRPO_CONFIG", str(DEFAULT_CFG)))
    if not cfg_path.is_file():
        print(f"error: GRPO config not found: {cfg_path}", file=sys.stderr)
        return 1
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    repo_dir, venv_py = _ensure_momask_env()
    cfg["repo_dir"] = str(repo_dir)
    inner_cfg = Path(cfg["out_dir"]) / "resolved_config.json"
    inner_cfg.parent.mkdir(parents=True, exist_ok=True)
    inner_cfg.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    script_path = cfg.get("script_path", "/content/af_grpo/train_momask_grpo.py")
    _run([str(venv_py), str(script_path), "--_inside-venv", str(inner_cfg)], cwd=repo_dir, env=env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
