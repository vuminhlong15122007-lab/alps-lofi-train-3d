#!/usr/bin/env python3
"""100% Pure Official Blender 4.2 LTS Cycles Path-Traced Video & Batch Keyframe Renderer.

Replaces WebGL completely: every frame and still is raytraced natively by Blender 4.2 LTS
Cycles (Nishita Physical Sky + AgX Color Management + Intel OpenImageDenoise + Cycles Mist Pass)
and paired with 48kHz Stereo Cozy Lofi & Synchronized Steam Train Foley Audio.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent


def find_blender() -> str:
    b42 = Path("/home/antigravity/tools/blender42/blender")
    if b42.is_file():
        return str(b42)
    return shutil.which("blender") or "blender"


def render_single_video(
    scene_id: str,
    out_mp4: Path,
    duration_sec: float = 12.0,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    samples: int = 16,
    fg_samples: int = 6,
) -> dict:
    out_mp4 = out_mp4.resolve()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    blender_bin = find_blender()
    cmd = [
        blender_bin,
        "-b",
        "-P",
        str(REPO_ROOT / "blender_engine" / "cycles_world.py"),
        "--",
        "--mode",
        "hybrid-video",
        "--scene",
        scene_id,
        "--out",
        str(out_mp4),
        "--duration",
        str(duration_sec),
        "--width",
        str(width),
        "--height",
        str(height),
        "--fps",
        str(fps),
        "--samples",
        str(samples),
        "--fg-samples",
        str(fg_samples),
    ]
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
    return {
        "scene_id": scene_id,
        "mp4": str(out_mp4),
        "size_bytes": out_mp4.stat().st_size,
        "duration_sec": duration_sec,
        "resolution": f"{width}x{height}",
        "fps": fps,
        "renderer": "Blender 4.2 LTS Cycles + AgX + OIDN",
    }


def render_batch_keyframes(
    scene_ids: list[str],
    out_dir: Path,
    contact_sheet_path: Path,
    thumb_w: int = 960,
    thumb_h: int = 540,
    samples: int = 8,
) -> list[dict]:
    """Render 100% Blender 4.2 Cycles + AgX + OIDN keyframes for a batch of scenes + contact sheet."""
    out_dir = out_dir.resolve()
    contact_sheet_path = contact_sheet_path.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    blender_bin = find_blender()
    cmd = [
        blender_bin,
        "-b",
        "-P",
        str(REPO_ROOT / "blender_engine" / "cycles_world.py"),
        "--",
        "--mode",
        "batch-stills",
        "--scenes",
        ",".join(scene_ids),
        "--out",
        str(out_dir),
        "--width",
        str(thumb_w),
        "--height",
        str(thumb_h),
        "--samples",
        str(samples),
    ]
    subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)

    catalog = json.loads((REPO_ROOT / "scenes" / "catalog_1200.json").read_text(encoding="utf-8"))
    title_map = {s["scene_id"]: s["title"] for s in catalog["scenes"]}

    thumbs: list[tuple[str, Image.Image]] = []
    results: list[dict] = []
    for sid in scene_ids:
        jpg_path = out_dir / f"{sid}.jpg"
        im = Image.open(jpg_path).convert("RGB")
        thumbs.append((sid, im))
        rel = str(jpg_path.relative_to(REPO_ROOT)) if jpg_path.is_relative_to(REPO_ROOT) else str(jpg_path)
        results.append({"scene_id": sid, "title": title_map.get(sid, sid), "preview_jpg": rel})

    cols = 5 if len(thumbs) >= 5 else len(thumbs)
    rows = (len(thumbs) + cols - 1) // cols
    cell_w, cell_h = 480, 270
    sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (24, 28, 30))
    draw = ImageDraw.Draw(sheet)
    for i, (sid, im) in enumerate(thumbs):
        r, c = divmod(i, cols)
        x0, y0 = c * cell_w, r * cell_h
        sheet.paste(im.resize((cell_w - 4, cell_h - 4), Image.Resampling.LANCZOS), (x0 + 2, y0 + 2))
        draw.rectangle([x0 + 8, y0 + 8, x0 + 108, y0 + 26], fill=(22, 26, 28))
        draw.text((x0 + 13, y0 + 11), sid, fill=(235, 232, 220))

    contact_sheet_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(contact_sheet_path, quality=91)
    print(f"[render_scene_video] Saved Cycles contact sheet -> {contact_sheet_path}")
    return results


def main():
    p = argparse.ArgumentParser(description="Render Pure Blender 4.2 Cycles Alpine Video.")
    p.add_argument("--scene", default="scene_0001")
    p.add_argument("--out", default="outputs/cycles_showcase/scene_0001_alps_cycles_1080p.mp4")
    p.add_argument("--duration", type=float, default=12.0)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--fg-samples", type=int, default=6)
    args = p.parse_args()

    render_single_video(
        scene_id=args.scene,
        out_mp4=(REPO_ROOT / args.out).resolve(),
        duration_sec=args.duration,
        width=args.width,
        height=args.height,
        fps=args.fps,
        samples=args.samples,
        fg_samples=args.fg_samples,
    )


if __name__ == "__main__":
    main()
