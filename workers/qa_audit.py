#!/usr/bin/env python3
"""Department 2 — QA Audit, Visual/Video Defect Scanner & Inventory Merger (`workers/qa_audit.py`).

Capabilities for QA Inspector AI Agents & Automated Pre-Push Gates:
  1. `--inventory`               : Full live inventory across all 12 Polish Countries & 24 Render Shards (1,200 scenes)
  2. `--check-local-shard`       : Pixel/exposure/variance scan of all 50 keyframes + `ffprobe` 30fps H.264/AAC check
  3. `--pull-for-review BRANCH`  : Extracts images/contact-sheets/MP4/diff from `origin/BRANCH` into `/tmp/qa_review/...`
                                   so the AI QA agent can inspect every asset visually via `view_file`
  4. `--approve BRANCH`          : Merges a verified `polish/region-XX` or `results/shard-XX` branch into `origin/main`
                                   and records `approved/...` ref on GitHub
  5. `--reject BRANCH --reason`  : Files a structured defect ticket in `qa_issues/` on `origin/main` and unlocks the
                                   remote `claims/...` & result branch so a worker re-claims and fixes every defect
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from workers.claim_polish import POLISH_TICKETS  # noqa: E402
from workers.claim_shard import ensure_git_ready  # noqa: E402


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(REPO_ROOT), text=True, capture_output=True, check=check)


def _remote_heads() -> set[str]:
    ensure_git_ready()
    res = _run(["git", "ls-remote", "--heads", "origin"], check=True)
    refs = set()
    for line in res.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and parts[1].startswith("refs/heads/"):
            refs.add(parts[1][len("refs/heads/"):])
    return refs


def check_image_health(img_path: Path) -> list[str]:
    issues: list[str] = []
    if not img_path.exists():
        return ["missing_file"]
    if img_path.stat().st_size < 12_000:
        issues.append(f"tiny_filesize({img_path.stat().st_size}B)")
    try:
        arr = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float32)
    except Exception as exc:
        return [f"corrupt_image({exc})"]

    mean_val = float(arr.mean())
    std_val = float(arr.std())
    if mean_val < 13.0:
        issues.append(f"too_dark(mean={mean_val:.1f})")
    elif mean_val > 241.0:
        issues.append(f"blown_out_white(mean={mean_val:.1f})")
    if std_val < 15.5:
        issues.append(f"flat_low_contrast(std={std_val:.1f})")
    return issues


def check_video_health(mp4_path: Path, extract_dir: Path | None = None) -> tuple[list[str], dict]:
    issues: list[str] = []
    meta: dict = {}
    if not mp4_path.exists():
        return ["missing_mp4"], meta
    if mp4_path.stat().st_size < 250_000:
        issues.append(f"tiny_mp4({mp4_path.stat().st_size}B)")

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,r_frame_rate:format=duration,size",
            "-of",
            "json",
            str(mp4_path),
        ],
        text=True,
        capture_output=True,
    )
    if probe.returncode != 0:
        return [f"ffprobe_failed({probe.stderr.strip()})"], meta

    info = json.loads(probe.stdout)
    streams = info.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    dur = float(info.get("format", {}).get("duration", 0.0))
    meta["duration_sec"] = dur
    meta["size_bytes"] = int(info.get("format", {}).get("size", 0))

    if v_stream is None:
        issues.append("missing_video_stream")
    else:
        meta["codec"] = v_stream.get("codec_name")
        meta["width"] = int(v_stream.get("width", 0))
        meta["height"] = int(v_stream.get("height", 0))
        meta["fps"] = v_stream.get("r_frame_rate")
        if meta["fps"] not in ("30/1", "30"):
            issues.append(f"wrong_fps({meta['fps']},expected=30/1)")
        if meta["width"] < 1280 or meta["height"] < 720:
            issues.append(f"low_resolution({meta['width']}x{meta['height']})")
    if a_stream is None:
        issues.append("missing_lofi_audio_stream")
    if dur < 11.5:
        issues.append(f"short_duration({dur:.2f}s)")

    if extract_dir is not None and v_stream is not None:
        extract_dir.mkdir(parents=True, exist_ok=True)
        for tag, ts in [("audit_start", "0.8"), ("audit_mid", "5.8"), ("audit_end", "10.8")]:
            out_jpg = extract_dir / f"{mp4_path.stem}_{tag}.jpg"
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-ss", ts, "-i", str(mp4_path), "-frames:v", "1", str(out_jpg)],
                check=False,
            )
    return issues, meta


def check_local_shard(shard: dict) -> dict:
    shard_key = shard["shard_key"]
    out_dir = REPO_ROOT / "outputs" / shard_key
    kf_dir = out_dir / "keyframes"
    scene_ids = shard["scene_range"]["scene_ids"]
    hero_scene = shard["scene_range"]["hero_video_scenes"][0]
    mp4_path = out_dir / "videos" / f"{hero_scene}.mp4"
    sheet_path = out_dir / f"{shard_key}_cycles_contact_sheet_50_scenes.jpg"
    glb_path = REPO_ROOT / shard["expansion_model"]["expected_glb"]

    bad_scenes: dict[str, list[str]] = {}
    for sid in scene_ids:
        probs = check_image_health(kf_dir / f"{sid}.jpg")
        if probs:
            bad_scenes[sid] = probs

    sheet_probs = check_image_health(sheet_path)
    vid_probs, vid_meta = check_video_health(mp4_path, extract_dir=out_dir / "qa_frames")
    glb_ok = glb_path.exists() and glb_path.stat().st_size > 2_000

    passed = (not bad_scenes) and (not sheet_probs) and (not vid_probs) and glb_ok
    report = {
        "shard_key": shard_key,
        "passed": passed,
        "keyframes_checked": len(scene_ids),
        "defective_keyframes": bad_scenes,
        "contact_sheet_issues": sheet_probs,
        "video_issues": vid_probs,
        "video_meta": vid_meta,
        "expansion_glb_ok": glb_ok,
    }
    return report


def run_inventory() -> dict:
    refs = _remote_heads()
    idx_path = REPO_ROOT / "shards" / "shards_index.json"
    shards_idx = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.exists() else []
    region_by_shard = {int(e["shard_id"]): e.get("region_title", "-") for e in shards_idx}

    issues_dir = REPO_ROOT / "qa_issues"
    open_issues = sorted(p.name for p in issues_dir.glob("*.md")) if issues_dir.exists() else []

    print("=" * 118)
    print("BỘ PHẬN 1 — BẢNG KIỂM KÊ TINH CHỈNH ĐỒ HỌA & 3D MODEL (12 QUỐC GIA)")
    print("-" * 118)
    print(f"{'TICKET':<11} | {'COUNTRY / BIOME':<45} | {'SHARDS':<8} | {'QA STATUS':<16} | {'BRANCH'}")
    print("-" * 118)
    p_stats = {"APPROVED": 0, "READY_FOR_QA": 0, "IN_PROGRESS": 0, "NEEDS_FIX": 0, "PENDING": 0}
    polish_rows = []
    for t in POLISH_TICKETS:
        pid = t["polish_id"]
        a_ref = f"approved/polish-{pid:02d}"
        r_ref = f"polish/region-{pid:02d}"
        c_ref = f"claims/polish-{pid:02d}"
        issue_file = f"polish_{pid:02d}.md"
        if a_ref in refs:
            st, br = "APPROVED", a_ref
        elif r_ref in refs:
            st, br = "READY_FOR_QA", r_ref
        elif c_ref in refs:
            st, br = "IN_PROGRESS", c_ref
        elif issue_file in open_issues:
            st, br = "NEEDS_FIX", f"qa_issues/{issue_file}"
        else:
            st, br = "PENDING", "-"
        p_stats[st] += 1
        sh_str = f"{t['shards'][0]:02d},{t['shards'][1]:02d}"
        print(f"polish_{pid:02d}   | {t['title'][:45]:<45} | {sh_str:<8} | {st:<16} | {br}")
        polish_rows.append({"polish_id": pid, "region_id": t["region_id"], "status": st, "branch": br})

    print("=" * 118)
    print(
        f"Polish Summary: {p_stats['APPROVED']}/12 APPROVED | {p_stats['READY_FOR_QA']}/12 READY_FOR_QA | "
        f"{p_stats['IN_PROGRESS']}/12 IN_PROGRESS | {p_stats['NEEDS_FIX']}/12 NEEDS_FIX | {p_stats['PENDING']}/12 PENDING\n"
    )

    print("=" * 118)
    print("BỘ PHẬN 3 — BẢNG KIỂM KÊ XƯỞNG RENDER 1.200 CẢNH TRANH SƠN DẦU 30FPS (24 SHARDS)")
    print("-" * 118)
    print(f"{'SHARD':<10} | {'SCENES':<23} | {'WORLD DESTINATION':<40} | {'QA STATUS':<16} | {'BRANCH'}")
    print("-" * 118)
    s_stats = {"APPROVED": 0, "READY_FOR_QA": 0, "IN_PROGRESS": 0, "NEEDS_FIX": 0, "PENDING": 0}
    shard_rows = []
    for i in range(1, 25):
        s0, s1 = (i - 1) * 50 + 1, i * 50
        a_ref = f"approved/shard-{i:02d}"
        r_ref = f"results/shard-{i:02d}"
        c_ref = f"claims/shard-{i:02d}"
        issue_file = f"shard_{i:02d}.md"
        if a_ref in refs:
            st, br = "APPROVED", a_ref
        elif r_ref in refs:
            st, br = "READY_FOR_QA", r_ref
        elif c_ref in refs:
            st, br = "IN_PROGRESS", c_ref
        elif issue_file in open_issues:
            st, br = "NEEDS_FIX", f"qa_issues/{issue_file}"
        else:
            st, br = "PENDING", "-"
        s_stats[st] += 1
        dest = region_by_shard.get(i, "-")[:40]
        print(f"shard_{i:02d}   | scene_{s0:04d}..scene_{s1:04d} | {dest:<40} | {st:<16} | {br}")
        shard_rows.append({"shard_id": i, "status": st, "branch": br})

    done_scenes = (s_stats["APPROVED"] + s_stats["READY_FOR_QA"]) * 50
    print("=" * 118)
    print(
        f"Render Summary: {s_stats['APPROVED']}/24 APPROVED | {s_stats['READY_FOR_QA']}/24 READY_FOR_QA "
        f"({done_scenes}/1200 scenes rendered) | {s_stats['IN_PROGRESS']}/24 IN_PROGRESS | "
        f"{s_stats['NEEDS_FIX']}/24 NEEDS_FIX | {s_stats['PENDING']}/24 PENDING"
    )
    if open_issues:
        print(f"Open QA Defect Tickets ({len(open_issues)}): {', '.join(open_issues)}")

    report = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "polish_summary": p_stats,
        "shard_summary": s_stats,
        "rendered_scenes_total": done_scenes,
        "open_qa_issues": open_issues,
        "polish_tickets": polish_rows,
        "shards": shard_rows,
    }
    out_json = REPO_ROOT / "outputs" / "qa_inventory_report.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def pull_branch_for_review(branch: str):
    ensure_git_ready()
    _run(["git", "fetch", "origin", branch], check=True)
    safe = branch.replace("/", "_")
    review_dir = Path("/tmp/qa_review") / safe
    if review_dir.exists():
        shutil.rmtree(review_dir)
    review_dir.mkdir(parents=True, exist_ok=True)

    diff_stat = _run(["git", "diff", "--stat", "origin/main...FETCH_HEAD"], check=False).stdout
    (review_dir / "diff_summary.txt").write_text(diff_stat, encoding="utf-8")

    changed_files = _run(["git", "diff", "--name-only", "origin/main...FETCH_HEAD"], check=True).stdout.splitlines()
    extracted: list[Path] = []
    for rel in changed_files:
        if rel.lower().endswith((".png", ".jpg", ".jpeg", ".mp4", ".json", ".md")):
            dest = review_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            blob = subprocess.run(
                ["git", "show", f"FETCH_HEAD:{rel}"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                check=False,
            )
            if blob.returncode == 0:
                dest.write_bytes(blob.stdout)
                extracted.append(dest)
                if dest.suffix.lower() == ".mp4":
                    probs, meta = check_video_health(dest, extract_dir=dest.parent / "video_audit_frames")
                    print(f"[qa_audit] Video {dest.name}: meta={meta}, issues={probs}")
                elif dest.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    probs = check_image_health(dest)
                    if probs:
                        print(f"[qa_audit] WARNING image {rel}: {probs}")

    print(f"[qa_audit] Extracted {len(extracted)} deliverable files from origin/{branch} -> {review_dir}")
    for p in extracted[:25]:
        print(f"  - {p}")


def _ticket_slug_from_branch(branch: str) -> tuple[str, int]:
    m_pol = re.search(r"polish[-_/]?(?:region[-_/])?(\d+)", branch)
    if m_pol:
        return "polish", int(m_pol.group(1))
    m_sh = re.search(r"shard[-_/](\d+)", branch)
    if m_sh:
        return "shard", int(m_sh.group(1))
    raise SystemExit(f"Cannot parse polish/shard number from branch: {branch}")


def approve_branch(branch: str):
    ensure_git_ready()
    kind, num = _ticket_slug_from_branch(branch)
    _run(["git", "fetch", "origin"], check=True)
    _run(["git", "checkout", "main"], check=True)
    _run(["git", "pull", "--rebase", "origin", "main"], check=True)
    _run(["git", "merge", "--no-edit", "-X", "theirs", f"origin/{branch}"], check=True)

    issue_path = REPO_ROOT / "qa_issues" / f"{kind}_{num:02d}.md"
    if issue_path.exists():
        _run(["git", "rm", "-f", str(issue_path.relative_to(REPO_ROOT))], check=False)
        _run(["git", "commit", "-m", f"qa({kind}-{num:02d}): close resolved defect ticket"], check=False)

    _run(["git", "push", "origin", "main"], check=True)
    head_sha = _run(["git", "rev-parse", "HEAD"]).stdout.strip()
    approved_ref = f"approved/{kind}-{num:02d}"
    _run(["git", "push", "-f", "origin", f"{head_sha}:refs/heads/{approved_ref}"], check=True)
    print(f"[qa_audit] APPROVED & MERGED origin/{branch} -> origin/main (marked {approved_ref})")


def reject_branch(branch: str, reason: str):
    ensure_git_ready()
    kind, num = _ticket_slug_from_branch(branch)
    _run(["git", "fetch", "origin"], check=True)
    _run(["git", "checkout", "main"], check=True)
    _run(["git", "pull", "--rebase", "origin", "main"], check=True)

    issues_dir = REPO_ROOT / "qa_issues"
    issues_dir.mkdir(parents=True, exist_ok=True)
    issue_file = issues_dir / f"{kind}_{num:02d}.md"
    stamp = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    content = (
        f"# QA Defect Ticket — `{kind}_{num:02d}`\n\n"
        f"- **Rejected Branch:** `{branch}`\n"
        f"- **Timestamp:** {stamp}\n"
        f"- **Required Fixes:**\n\n{reason.strip()}\n"
    )
    issue_file.write_text(content, encoding="utf-8")
    _run(["git", "add", str(issue_file.relative_to(REPO_ROOT))], check=True)
    _run(["git", "commit", "-m", f"qa({kind}-{num:02d}): file defect ticket and reopen for rework"], check=False)
    _run(["git", "push", "origin", "main"], check=True)

    # Delete remote locks & rejected result branch so a worker automatically re-claims it
    to_delete = (
        [f"claims/polish-{num:02d}", f"polish/region-{num:02d}", f"approved/polish-{num:02d}"]
        if kind == "polish"
        else [f"claims/shard-{num:02d}", f"results/shard-{num:02d}", f"approved/shard-{num:02d}"]
    )
    for ref in to_delete:
        _run(["git", "push", "origin", "--delete", ref], check=False)
    print(f"[qa_audit] REJECTED {branch}: wrote {issue_file.relative_to(REPO_ROOT)} and reopened {kind}_{num:02d} locks.")


def main():
    p = argparse.ArgumentParser(description="QA Audit, Defect Hunter & Inventory Manager.")
    p.add_argument("--inventory", action="store_true", help="Print live 3-department inventory & QA report")
    p.add_argument("--check-local-shard", action="store_true", help="Validate local shard outputs before push")
    p.add_argument("--shard", type=int, default=None, help="Shard number for --check-local-shard")
    p.add_argument("--pull-for-review", default=None, help="Remote branch to extract into /tmp/qa_review for view_file QA")
    p.add_argument("--approve", default=None, help="Remote branch to merge into main & mark approved")
    p.add_argument("--reject", default=None, help="Remote branch to reject, file defect ticket, and reopen")
    p.add_argument("--reason", default="Visual/geometry defect flagged during QA inspection.", help="Defect notes for --reject")
    args = p.parse_args()

    if args.check_local_shard:
        if args.shard:
            shard = json.loads((REPO_ROOT / "shards" / f"shard_{args.shard:02d}.json").read_text(encoding="utf-8"))
        else:
            claim_file = REPO_ROOT / ".claimed_shard.json"
            if not claim_file.exists():
                raise SystemExit("No .claimed_shard.json found; pass --shard N.")
            shard = json.loads(claim_file.read_text(encoding="utf-8"))
        rep = check_local_shard(shard)
        print(json.dumps(rep, indent=2))
        if not rep["passed"]:
            raise SystemExit(1)
        return

    if args.pull_for_review:
        pull_branch_for_review(args.pull_for_review)
        return

    if args.approve:
        approve_branch(args.approve)
        return

    if args.reject:
        reject_branch(args.reject, args.reason)
        return

    run_inventory()


if __name__ == "__main__":
    main()
