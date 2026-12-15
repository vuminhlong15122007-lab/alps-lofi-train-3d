#!/usr/bin/env python3
"""Checkpoint-Phased Distributed VM Worker (`python3 workers/run_worker.py`).

Splits each VM's Blender 4.2 Cycles shard workload into fast, resumable phases
(< 6 minutes each, immune to 10-minute command timeouts):
  --phase claim-and-build : Atomically locks `claims/shard-XX`, runs `setup_vm.sh`, builds bespoke 3D `.glb`
  --phase stills-1        : Raytraces scenes 01..17 of this shard in Blender 4.2 Cycles + AgX + OIDN
  --phase stills-2        : Raytraces scenes 18..34 of this shard in Blender 4.2 Cycles + AgX + OIDN
  --phase stills-3        : Raytraces scenes 35..50 of this shard + builds 50-scene Cycles Contact Sheet
  --phase video-1         : Renders Chunk 1/2 (frames 0..180) of this shard's 30fps Cycles HD MP4
  --phase video-2         : Renders Chunk 2/2 (frames 180..360) & muxes 48kHz Cozy Lofi + Steam Foley MP4
  --phase push            : Writes shard manifest.json and pushes `results/shard-XX` to GitHub
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from workers.claim_shard import claim_next_shard, ensure_git_ready
from scripts.render_scene_video import find_blender


def _run_live(cmd: list[str]):
    print(f"[worker] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)


def _load_or_claim_shard(preferred_shard: int | None = None) -> dict:
    claim_file = REPO_ROOT / ".claimed_shard.json"
    if claim_file.exists() and preferred_shard is None:
        return json.loads(claim_file.read_text(encoding="utf-8"))
    shard = claim_next_shard(preferred_shard=preferred_shard)
    if shard is None:
        raise SystemExit("All 24 shards are already claimed or completed!")
    return shard


def _render_stills_slice(shard: dict, start_idx: int, end_idx: int, samples: int = 8):
    shard_key = shard["shard_key"]
    out_dir = REPO_ROOT / "outputs" / shard_key / "keyframes"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_ids = shard["scene_range"]["scene_ids"]
    todo = [sid for sid in all_ids[start_idx:end_idx] if not (out_dir / f"{sid}.jpg").exists()]
    if not todo:
        print(f"[worker] Scenes {start_idx}..{end_idx} already cached.", flush=True)
        return
    _run_live(
        [
            find_blender(),
            "-b",
            "-P",
            "blender_engine/cycles_world.py",
            "--",
            "--mode",
            "batch-stills",
            "--scenes",
            ",".join(todo),
            "--out",
            str(out_dir),
            "--width",
            "800",
            "--height",
            "450",
            "--samples",
            str(samples),
        ]
    )


def _build_contact_sheet(shard: dict) -> Path:
    shard_key = shard["shard_key"]
    out_dir = REPO_ROOT / "outputs" / shard_key / "keyframes"
    sheet_path = REPO_ROOT / "outputs" / shard_key / f"{shard_key}_cycles_contact_sheet_50_scenes.jpg"
    scene_ids = shard["scene_range"]["scene_ids"]

    cols = 5
    rows = (len(scene_ids) + cols - 1) // cols
    cw, ch = 400, 225
    sheet = Image.new("RGB", (cols * cw, rows * ch), (24, 28, 30))
    draw = ImageDraw.Draw(sheet)

    for i, sid in enumerate(scene_ids):
        p = out_dir / f"{sid}.jpg"
        if not p.exists():
            continue
        r, c = divmod(i, cols)
        x0, y0 = c * cw, r * ch
        im = Image.open(p).convert("RGB").resize((cw - 4, ch - 4), Image.Resampling.LANCZOS)
        sheet.paste(im, (x0 + 2, y0 + 2))
        draw.rectangle([x0 + 6, y0 + 6, x0 + 104, y0 + 24], fill=(20, 24, 26))
        draw.text((x0 + 10, y0 + 9), sid, fill=(238, 234, 222))

    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(sheet_path, quality=91)
    print(f"[worker] Built 50-scene Cycles contact sheet -> {sheet_path}", flush=True)
    return sheet_path


def _render_video_chunk(shard: dict, frame_start: int, frame_end: int):
    shard_key = shard["shard_key"]
    hero_scene = shard["scene_range"]["hero_video_scenes"][0]
    mp4_path = REPO_ROOT / "outputs" / shard_key / "videos" / f"{hero_scene}.mp4"
    if mp4_path.exists():
        print(f"[worker] Video {mp4_path} already rendered.", flush=True)
        return
    _run_live(
        [
            find_blender(),
            "-b",
            "-P",
            "blender_engine/cycles_world.py",
            "--",
            "--mode",
            "hybrid-video",
            "--scene",
            hero_scene,
            "--out",
            str(mp4_path),
            "--duration",
            "12.0",
            "--width",
            "1280",
            "--height",
            "720",
            "--fps",
            "30",
            "--samples",
            "16",
            "--fg-samples",
            "6",
            "--frame-start",
            str(frame_start),
            "--frame-end",
            str(frame_end),
        ]
    )


def main():
    p = argparse.ArgumentParser(description="Run phased Blender 4.2 Cycles distributed worker.")
    p.add_argument(
        "--phase",
        choices=["all", "claim-and-build", "stills-1", "stills-2", "stills-3", "video-1", "video-2", "push"],
        default="all",
    )
    p.add_argument("--shard", type=int, default=None)
    p.add_argument("--no-push", action="store_true")
    args = p.parse_args()

    shard = _load_or_claim_shard(args.shard)
    shard_id = int(shard["shard_id"])
    shard_key = shard["shard_key"]
    exp = shard["expansion_model"]

    if args.phase in ("all", "claim-and-build"):
        _run_live(["bash", "scripts/setup_vm.sh"])
        _run_live(
            [
                find_blender(),
                "-b",
                "--factory-startup",
                "-P",
                "models/shard_packs/build_shard_pack.py",
                "--",
                "--shard",
                str(shard_id),
            ]
        )

    if args.phase in ("all", "stills-1"):
        _render_stills_slice(shard, 0, 17)
    if args.phase in ("all", "stills-2"):
        _render_stills_slice(shard, 17, 34)
    if args.phase in ("all", "stills-3"):
        _render_stills_slice(shard, 34, 50)
        _build_contact_sheet(shard)

    if args.phase in ("all", "video-1"):
        _render_video_chunk(shard, 0, 180)
    if args.phase in ("all", "video-2"):
        _render_video_chunk(shard, 180, 360)

    if args.phase in ("all", "push"):
        from workers.qa_audit import check_local_shard
        import shutil

        out_shard_dir = REPO_ROOT / "outputs" / shard_key
        sheet = _build_contact_sheet(shard)
        qa_rep = check_local_shard(shard)
        print("[worker] Pre-Push QA Audit Report:", json.dumps(qa_rep, indent=2), flush=True)
        if not qa_rep["passed"]:
            raise SystemExit(f"[worker] QA GATE FAILED for {shard_key}: fix defective scenes/video before pushing!")

        # Remove transient video tmp/qa_frames folders before git staging
        for sub in out_shard_dir.glob("**/_cycles_tmp_*"):
            shutil.rmtree(sub, ignore_errors=True)
        shutil.rmtree(out_shard_dir / "qa_frames", ignore_errors=True)

        hero_scene = shard["scene_range"]["hero_video_scenes"][0]
        mp4_rel = f"outputs/{shard_key}/videos/{hero_scene}.mp4"
        jpgs = sorted((out_shard_dir / "keyframes").glob("*.jpg"))
        manifest = {
            "shard_id": shard_id,
            "shard_key": shard_key,
            "region_id": shard.get("region_id"),
            "region_title": shard.get("region_title"),
            "status": "completed",
            "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "worker_host": shard.get("worker_host"),
            "renderer": "Official Blender 4.2 LTS Cycles Oil-Painting (Anisotropic Kuwahara + Canvas Impasto + AgX + OIDN)",
            "expansion_model": exp,
            "scenes_raytraced": len(jpgs),
            "contact_sheet": str(sheet.relative_to(REPO_ROOT)),
            "hero_video_mp4": mp4_rel,
            "qa_report": qa_rep,
        }
        (out_shard_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        if not args.no_push:
            ensure_git_ready()
            result_branch = shard["result_branch"]
            _run_live(["git", "checkout", "-B", result_branch])
            _run_live(["git", "add", exp["expected_glb"], str(out_shard_dir.relative_to(REPO_ROOT))])
            msg = f"feat({shard_key}): raytrace 50 Oil-Painting World Tour scenes & 30fps MP4 ({shard.get('region_id', '')})"
            subprocess.run(["git", "commit", "-m", msg], cwd=str(REPO_ROOT), check=False)
            _run_live(["git", "push", "-f", "-u", "origin", result_branch])
            print(f"[worker] COMPLETED & PUSHED {shard_key} -> origin/{result_branch}", flush=True)


if __name__ == "__main__":
    main()
