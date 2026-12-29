"""ICM structural integrity, context budget, template parity, and Colab lane safety tests."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)


def test_links_clean() -> None:
    res = _run(["python3", "-I", "_tools/links.py"])
    assert res.returncode == 0, f"links.py failed:\n{res.stdout}\n{res.stderr}"
    assert "0 broken" in res.stdout


def test_context_budgets_under_8k() -> None:
    res = _run(["python3", "-I", "_tools/check_context_budget.py", "--limit", "8000"])
    assert res.returncode == 0, f"check_context_budget.py failed:\n{res.stdout}\n{res.stderr}"


def test_index_and_status_cli() -> None:
    for folder in ("assets", "packs"):
        res = _run(["python3", "-I", "_tools/index.py", folder])
        assert res.returncode == 0, f"index.py {folder} failed:\n{res.stdout}\n{res.stderr}"
        assert (ROOT / folder / "_index.md").is_file()

    status_res = _run(["python3", "-I", "_tools/status.py"])
    assert status_res.returncode == 0, f"status.py failed:\n{status_res.stdout}\n{status_res.stderr}"

    status_json = _run(["python3", "-I", "_tools/status.py", "--json"])
    assert status_json.returncode == 0, f"status.py --json failed:\n{status_json.stdout}\n{status_json.stderr}"


def test_templates_present() -> None:
    tpl_root = ROOT / "_templates"
    assert (tpl_root / "pack" / "CONTEXT.md").is_file()

    for kind, stage3 in (("asset-3d", "03_normalize"), ("asset-2d", "03_process")):
        base = tpl_root / kind
        assert (base / "CONTEXT.md").is_file(), f"Missing {kind}/CONTEXT.md"
        assert (base / "01_brief" / "prompt.md").is_file()
        assert (base / "01_brief" / "inspos").is_dir()
        assert (base / "02_generate").is_dir()
        assert (base / stage3).is_dir()
        assert (base / "04_eval").is_dir()
        assert (base / "05_export").is_dir()


def test_colab_gen3d_lane_wired_and_secrets_gitignored() -> None:
    assert (ROOT / "_tools" / "gen3d_client.py").is_file()
    assert (ROOT / "_tools" / "colab" / "run_hunyuan3d_job.py").is_file()
    assert (ROOT / "_tools" / "colab" / "hunyuan3d_worker.ipynb").is_file()
    assert (ROOT / "_tools" / "blender" / "autorig_3d.py").is_file()
    assert (ROOT / "pipelines" / "3d-model" / "stages" / "02_generate" / "references" / "lane-colab-gen3d.md").is_file()
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env.colab" in gitignore
    assert sys.version_info >= (3, 12)
