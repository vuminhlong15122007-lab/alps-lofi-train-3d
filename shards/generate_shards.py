#!/usr/bin/env python3
"""Generate 24 balanced Multi-VM work shards covering all 1,200 scenes and 24 expansion 3D model packs."""
from __future__ import annotations

import json
from pathlib import Path

SHARD_MODEL_PACKS = [
    (1, "glacier_dome_coach", "Glacier Express Curved Glass Dome Coach"),
    (2, "crocodile_ce68_loco", "Swiss Heritage Ce 6/8 Crocodile Articulated Locomotive"),
    (3, "rotary_steam_snowplow", "Alpine Rotary Steam Snowplow Car"),
    (4, "gondola_cable_cabin", "Swiss Mountain Aerial Gondola Cable Cabin"),
    (5, "cableway_lattice_pylon", "Steel Lattice Mountain Cableway Support Pylon"),
    (6, "lakeside_boathouse_pier", "Timber Alpine Lakeside Boathouse & Wooden Pier"),
    (7, "alpine_wooden_sailboat", "Classic Lake Lucerne Wooden Gaff Sailboat"),
    (8, "snow_avalanche_gallery", "Reinforced Stone & Timber Avalanche Track Gallery"),
    (9, "stone_mountain_watchtower", "Medieval Graubunden Stone Valley Watchtower"),
    (10, "alpine_watermill_wheel", "Rustic Timber Creek Watermill with Overshot Wheel"),
    (11, "covered_timber_footbridge", "Traditional Swiss Covered Timber Gorge Footbridge"),
    (12, "flatbed_log_wagon", "Staked Railway Flatbed Wagon Loaded with Spruce Logs"),
    (13, "swiss_milk_tank_wagon", "Vintage Silver-Blue Swiss Alpine Dairy Tank Wagon"),
    (14, "grand_mountain_hotel", "Belle-Epoque Alpine Grand Palace Hotel"),
    (15, "timber_hay_barn", "Sun-Darkened Larch Log Mountain Hay Barn"),
    (16, "wayside_alpine_shrine", "Carved Timber Wayside Mountain Chapel Shrine"),
    (17, "roman_aqueduct_ruin", "Weathered Ancient Stone Valley Aqueduct Ruin"),
    (18, "trackside_signal_box", "Two-Story Half-Timbered Railway Interlocking Signal Box"),
    (19, "steam_water_crane", "Cast-Iron Swiveling Steam Locomotive Water Crane & Tank"),
    (20, "coal_coaling_stage", "Timber & Steel Depot Coaling Stage with Hoist Derrick"),
    (21, "lowpoly_red_deer_stag", "Artisanal Low-Poly Alpine Red Deer Stag with Antlers"),
    (22, "lowpoly_alpine_ibex", "Artisanal Low-Poly Swiss Ibex Perched on Granite Crag"),
    (23, "vintage_hot_air_balloon", "Striped Vintage Alpine Valley Hot-Air Balloon"),
    (24, "peak_observatory_dome", "High-Altitude Sphinx-Style Mountain Observatory Dome"),
]


def main():
    repo_root = Path(__file__).resolve().parent.parent
    catalog_path = repo_root / "scenes" / "catalog_1200.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    scenes = catalog["scenes"]

    shards_dir = Path(__file__).resolve().parent
    manifest = []

    for shard_num, slug, title in SHARD_MODEL_PACKS:
        shard_scenes = [s for s in scenes if s["shard_id"] == shard_num]
        hero_scene_ids = [shard_scenes[0]["scene_id"], shard_scenes[len(shard_scenes) // 2]["scene_id"]]
        region_id = shard_scenes[0]["region"]["id"]
        region_title = shard_scenes[0]["region"]["title"]
        shard_name = f"shard_{shard_num:02d}"
        data = {
            "shard_id": shard_num,
            "shard_key": shard_name,
            "region_id": region_id,
            "region_title": region_title,
            "claim_branch": f"claims/shard-{shard_num:02d}",
            "result_branch": f"results/shard-{shard_num:02d}",
            "expansion_model": {
                "shard_num": shard_num,
                "slug": slug,
                "title": title,
                "expected_glb": f"models/glb/shard_{shard_num:02d}_{slug}.glb",
                "expected_blend": f"models/blend/shard_{shard_num:02d}_{slug}.blend",
            },
            "scene_range": {
                "start_scene": shard_scenes[0]["scene_id"],
                "end_scene": shard_scenes[-1]["scene_id"],
                "count": len(shard_scenes),
                "hero_video_scenes": hero_scene_ids,
                "scene_ids": [s["scene_id"] for s in shard_scenes],
            },
        }
        (shards_dir / f"{shard_name}.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        manifest.append(
            {
                "shard_id": shard_num,
                "shard_key": shard_name,
                "region_id": region_id,
                "region_title": region_title,
                "expansion_glb": data["expansion_model"]["expected_glb"],
                "expansion_title": title,
                "start_scene": data["scene_range"]["start_scene"],
                "end_scene": data["scene_range"]["end_scene"],
                "scene_count": len(shard_scenes),
            }
        )

    (shards_dir / "shards_index.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[generate_shards] Created 24 World Tour distributed VM shard definitions in {shards_dir}")


if __name__ == "__main__":
    main()
