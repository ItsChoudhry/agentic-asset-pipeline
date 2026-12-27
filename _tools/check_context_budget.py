#!/usr/bin/env python3
"""Verify every stage contract's active token budget stays below --limit.

Token estimate: math.ceil(len(text) / 4) for AGENTS.md + stage CONTEXT.md +
all Reference (every run) files declared under ## Inputs.

Usage:
    python3 -I _tools/check_context_budget.py [--limit 8000]
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
TICK = re.compile(r"`([^`\s]+)`")


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


def lines_outside_fences(text: str):
    fence = None
    for line in text.splitlines():
        s = line.lstrip()
        if s.startswith("```") or s.startswith("~~~"):
            mark = s[:3]
            fence = None if fence == mark else (fence or mark)
            continue
        if fence is None:
            yield line


def looks_like_path(s: str) -> bool:
    if any(c in s for c in "{}<>*?|") or re.match(r"^[a-z]+:", s):
        return False
    return "/" in s or bool(re.search(r"\.\w{1,5}$", s))


def extract_reference_paths(contract_path: Path, root: Path) -> tuple[list[Path], list[str]]:
    text = contract_path.read_text(encoding="utf-8-sig", errors="replace")
    refs: list[Path] = []
    seen: set[Path] = set()
    missing: list[str] = []

    in_inputs = False
    for line in lines_outside_fences(text):
        h = HEADING.match(line)
        if h:
            in_inputs = h.group(2).strip().lower() == "inputs"
            continue
        if in_inputs and re.match(r"\s*[-*]\s", line) and "reference" in line.lower():
            for m in TICK.finditer(line):
                p = m.group(1)
                if not looks_like_path(p):
                    continue
                cand_rel = (contract_path.parent / p).resolve()
                cand_root = (root / p).resolve()
                resolved = cand_rel if cand_rel.is_file() else (cand_root if cand_root.is_file() else None)
                if resolved is None:
                    missing.append(p)
                elif resolved not in seen:
                    seen.add(resolved)
                    refs.append(resolved)
    return refs, missing


def discover_contracts(root: Path) -> list[Path]:
    contracts: list[Path] = []
    studio_ctx = root / "studio" / "CONTEXT.md"
    if studio_ctx.is_file():
        contracts.append(studio_ctx)
    contracts.extend(sorted(root.glob("pipelines/*/stages/*/CONTEXT.md")))
    return contracts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check active context token budgets for studio and stage contracts."
    )
    parser.add_argument("--limit", type=int, default=8000, help="Max allowed tokens per contract (default: 8000)")
    args = parser.parse_args(argv)

    root = repo_root()
    agents_path = root / "AGENTS.md"
    if not agents_path.is_file():
        print(f"error: missing {agents_path}", file=sys.stderr)
        return 1
    agents_tokens = estimate_tokens(agents_path.read_text(encoding="utf-8-sig"))

    contracts = discover_contracts(root)
    if not contracts:
        print("error: no studio or pipeline stage CONTEXT.md contracts found", file=sys.stderr)
        return 1

    failed = False
    for contract in contracts:
        rel = contract.relative_to(root).as_posix()
        contract_tokens = estimate_tokens(contract.read_text(encoding="utf-8-sig"))
        refs, missing = extract_reference_paths(contract, root)
        ref_tokens = sum(
            estimate_tokens(r.read_text(encoding="utf-8-sig", errors="replace")) for r in refs
        )
        total = agents_tokens + contract_tokens + ref_tokens
        over_budget = total >= args.limit
        status = "FAIL" if (missing or over_budget) else "OK  "
        print(
            f"{status} {rel}: {total} / {args.limit} tokens "
            f"(AGENTS={agents_tokens}, contract={contract_tokens}, refs={ref_tokens} [{len(refs)} files])"
        )
        if missing:
            failed = True
            for m in missing:
                print(f"     missing reference: {m}", file=sys.stderr)
        if over_budget:
            failed = True
            print(f"     exceeds token budget ({total} >= {args.limit})", file=sys.stderr)

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
