#!/usr/bin/env python3
"""Master runner executing all 5 core Blender 4.0 model builder suites and logging polygon counts."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time

REPO_ROOT = Path(__file__).resolve().parent.parent

BUILDERS = [
    "models/builders/locomotive_builder.py",
    "models/builders/coaches_builder.py",
    "models/builders/viaduct_track_builder.py",
    "models/builders/flora_rocks_builder.py",
    "models/builders/alpine_village_builder.py",
]


def main():
    t0 = time.time()
    for script in BUILDERS:
        print(f"[build_all_core_models] Running Blender 4.0 -> {script} ...")
        subprocess.run(
            ["blender", "-b", "--factory-startup", "-P", str(REPO_ROOT / script)],
            cwd=str(REPO_ROOT),
            check=True,
        )

    glbs = sorted((REPO_ROOT / "models" / "glb").glob("*.glb"))
    blends = sorted((REPO_ROOT / "models" / "blend").glob("*.blend"))
    summary = {
        "total_glb_models": len(glbs),
        "total_blend_files": len(blends),
        "elapsed_sec": round(time.time() - t0, 2),
        "assets": [
            {"name": p.stem, "glb_bytes": p.stat().st_size}
            for p in glbs
        ],
    }
    out_json = REPO_ROOT / "models" / "core_library_manifest.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[build_all_core_models] Built {len(glbs)} GLB models & {len(blends)} BLEND files in {summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
