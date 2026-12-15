#!/usr/bin/env python3
"""Cluster status board & zero-conflict shard/polish merger across all GitHub worker branches."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from workers.qa_audit import approve_branch, run_inventory  # noqa: E402


def _git(*args: str, check: bool = True) -> str:
    res = subprocess.run(["git", *args], cwd=str(REPO_ROOT), text=True, capture_output=True, check=check)
    return res.stdout


def main():
    parser = argparse.ArgumentParser(description="Inspect 3-department inventory or merge completed branches.")
    parser.add_argument("--merge-completed", action="store_true", help="Approve & merge all completed results/shard-XX branches into main")
    args = parser.parse_args()

    report = run_inventory()

    if args.merge_completed:
        for row in report["shards"]:
            if row["status"] == "READY_FOR_QA":
                approve_branch(row["branch"])


if __name__ == "__main__":
    main()
