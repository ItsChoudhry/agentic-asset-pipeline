"""ICM structural integrity, context budget, template parity, and no-Colab v1 boundary tests."""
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


def test_zero_colab_references_in_v1() -> None:
    scan_targets = [
        ROOT / "AGENTS.md",
        ROOT / "CONTEXT.md",
        ROOT / "_shared",
        ROOT / "studio",
        ROOT / "pipelines",
        ROOT / "_templates",
        ROOT / "_tools",
        ROOT / "evals" / "CONTEXT.md",
        ROOT / "evals" / "fixtures",
        ROOT / "evals" / "benchmarks",
    ]
    hits: list[str] = []
    for target in scan_targets:
        if not target.exists():
            continue
        files = [target] if target.is_file() else [p for p in target.rglob("*") if p.is_file()]
        for f in files:
            if "__pycache__" in f.parts or "generated" in f.parts:
                continue
            if f.suffix.lower() not in {".md", ".py", ".sh", ".toml", ".json", ".jsonl"}:
                continue
            text = f.read_text(encoding="utf-8", errors="ignore").lower()
            if "colab" in text:
                hits.append(f.relative_to(ROOT).as_posix())
    assert not hits, f"Unexpected Colab references in v1 files: {hits}"
    assert sys.version_info >= (3, 12)
