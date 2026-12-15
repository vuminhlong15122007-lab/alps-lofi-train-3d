#!/usr/bin/env python3
"""Cluster status board & zero-conflict shard merger across all 24 GitHub worker branches."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _git(*args: str, check: bool = True) -> str:
    res = subprocess.run(["git", *args], cwd=str(REPO_ROOT), text=True, capture_output=True, check=check)
    return res.stdout


def main():
    parser = argparse.ArgumentParser(description="Inspect or merge all 24 distributed VM shards.")
    parser.add_argument("--merge-completed", action="store_true", help="Merge all completed results/shard-XX branches into main")
    args = parser.parse_args()

    subprocess.run(["gh", "auth", "status"], cwd=str(REPO_ROOT), capture_output=True)
    heads = _git("ls-remote", "--heads", "origin")
    remote_refs = {
        line.split()[1][len("refs/heads/"):]
        for line in heads.splitlines()
        if len(line.split()) == 2 and line.split()[1].startswith("refs/heads/")
    }

    claimed_cnt = 0
    done_cnt = 0
    print("=" * 74)
    print(f"{'SHARD':<10} | {'SCENES':<23} | {'STATUS':<14} | {'BRANCH'}")
    print("-" * 74)
    for i in range(1, 25):
        s_start = (i - 1) * 50 + 1
        s_end = i * 50
        c_ref = f"claims/shard-{i:02d}"
        r_ref = f"results/shard-{i:02d}"
        if r_ref in remote_refs:
            status = "COMPLETED"
            branch = r_ref
            done_cnt += 1
        elif c_ref in remote_refs:
            status = "IN_PROGRESS"
            branch = c_ref
            claimed_cnt += 1
        else:
            status = "PENDING"
            branch = "-"
        print(f"shard_{i:02d}   | scene_{s_start:04d}..scene_{s_end:04d} | {status:<14} | {branch}")
    print("=" * 74)
    print(f"Summary: {done_cnt}/24 COMPLETED ({done_cnt * 50} scenes) | {claimed_cnt}/24 IN_PROGRESS | {24 - done_cnt - claimed_cnt}/24 PENDING")

    if args.merge_completed and done_cnt > 0:
        _git("fetch", "origin")
        _git("checkout", "main")
        _git("pull", "origin", "main")
        for i in range(1, 25):
            r_ref = f"results/shard-{i:02d}"
            if r_ref in remote_refs:
                print(f"[status_board] Merging origin/{r_ref} into main...")
                _git("merge", "--no-edit", f"origin/{r_ref}")
        _git("push", "origin", "main")
        print("[status_board] Merged all completed shard branches into origin/main!")


if __name__ == "__main__":
    main()
