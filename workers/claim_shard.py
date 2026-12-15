#!/usr/bin/env python3
"""Atomic Multi-VM Shard Claiming over GitHub (`refs/heads/claims/shard-XX`).

Allows 20-24+ independent Antigravity chat VMs to receive the exact same prompt
and self-assign unique shards without any race condition or central database.
GitHub's non-force `git push origin HEAD:refs/heads/claims/shard-XX` is atomic:
if two VMs race for shard-03, exactly one succeeds and the other seamlessly
advances to shard-04.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import socket
import subprocess
import time

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(REPO_ROOT), text=True, capture_output=True, check=check)


def ensure_git_ready():
    # Trigger Antigravity's GitHub plugin launcher so git credentials & user.name are active
    _run(["gh", "auth", "status"], check=False)
    name = _run(["git", "config", "user.name"], check=False).stdout.strip()
    if not name:
        _run(["git", "config", "user.name", "Alps3D-Worker"], check=False)
        _run(["git", "config", "user.email", "alps3d-worker@users.noreply.github.com"], check=False)


def list_remote_branches(prefix: str) -> set[str]:
    res = _run(["git", "ls-remote", "--heads", "origin", f"refs/heads/{prefix}*"], check=True)
    found = set()
    for line in res.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and parts[1].startswith("refs/heads/"):
            found.add(parts[1][len("refs/heads/"):])
    return found


def claim_next_shard(preferred_shard: int | None = None, total_shards: int = 24) -> dict | None:
    ensure_git_ready()
    local_claim_file = REPO_ROOT / ".claimed_shard.json"
    if local_claim_file.exists() and preferred_shard is None:
        return json.loads(local_claim_file.read_text(encoding="utf-8"))

    head_sha = _run(["git", "rev-parse", "HEAD"]).stdout.strip()
    candidates = [preferred_shard] if preferred_shard else list(range(1, total_shards + 1))

    for attempt_round in range(2):
        claimed = list_remote_branches("claims/shard-")
        completed = list_remote_branches("results/shard-")
        approved = list_remote_branches("approved/shard-")

        for shard_id in candidates:
            if shard_id is None:
                continue
            claim_ref = f"claims/shard-{shard_id:02d}"
            result_ref = f"results/shard-{shard_id:02d}"
            approved_ref = f"approved/shard-{shard_id:02d}"
            if claim_ref in claimed or result_ref in completed or approved_ref in approved:
                continue

            push = _run(
                ["git", "push", "origin", f"{head_sha}:refs/heads/{claim_ref}"],
                check=False,
            )
            if push.returncode == 0:
                shard_file = REPO_ROOT / "shards" / f"shard_{shard_id:02d}.json"
                shard_data = json.loads(shard_file.read_text(encoding="utf-8"))
                shard_data["claimed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                shard_data["worker_host"] = socket.gethostname()
                issue_path = REPO_ROOT / "qa_issues" / f"shard_{shard_id:02d}.md"
                if issue_path.exists():
                    shard_data["qa_rejection_notes"] = issue_path.read_text(encoding="utf-8")
                local_claim_file.write_text(json.dumps(shard_data, indent=2), encoding="utf-8")
                print(f"[claim_shard] SUCCESSFULLY CLAIMED Shard #{shard_id:02d} ({claim_ref}) on host {shard_data['worker_host']}")
                return shard_data
            else:
                print(f"[claim_shard] Race lost on {claim_ref}, advancing to next available shard...")

        time.sleep(0.4)

    print("[claim_shard] All 24 shards are already claimed or completed!")
    return None


def main():
    parser = argparse.ArgumentParser(description="Atomically claim an unclaimed shard via GitHub refs.")
    parser.add_argument("--shard", type=int, default=None, help="Specific shard number (1..24) to claim")
    args = parser.parse_args()
    claimed = claim_next_shard(preferred_shard=args.shard)
    if claimed is None:
        raise SystemExit(2)
    print(json.dumps(claimed, indent=2))


if __name__ == "__main__":
    main()
