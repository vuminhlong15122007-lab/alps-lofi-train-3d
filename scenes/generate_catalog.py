#!/usr/bin/env python3
"""Procedural generator for 1,200 unique Alpine Lofi Steam Train 3D scenes.

Combines 12 Swiss/Austrian Alpine regions x 10 railway/viaduct topologies x
10 atmospheric lighting/weather moods and 10 cinematic camera choreographies.
Scene #0001 is engineered as the direct 10x Hero Remaster of the reference
7-arch Alpine gorge viaduct scene (with curved/carved limestone arches, waterfall,
snow peaks, 12+ flora species, Swiss chalets, billowing steam, kinematic wheels,
warm glowing coach windows, and subtle telephoto dolly/drift).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REGIONS = [
    {
        "id": "landwasser_gorge",
        "title": "Landwasser Limestone Gorge",
        "canyon_depth": 25.0,
        "ridge_height": 68.0,
        "snowline": 44.0,
        "larch_ratio": 0.25,
        "snow_trees": 0.05,
        "village_density": 0.45,
        "has_river": True,
        "has_lake": False,
        "has_waterfall": True,
    },
    {
        "id": "lauterbrunnen_waterfall_cliff",
        "title": "Lauterbrunnen Waterfall Valley",
        "canyon_depth": 26.0,
        "ridge_height": 76.0,
        "snowline": 48.0,
        "larch_ratio": 0.20,
        "snow_trees": 0.0,
        "village_density": 0.65,
        "has_river": True,
        "has_lake": False,
        "has_waterfall": True,
    },
    {
        "id": "engadin_golden_valley",
        "title": "Engadin Golden Larch Valley",
        "canyon_depth": 20.0,
        "ridge_height": 62.0,
        "snowline": 46.0,
        "larch_ratio": 0.62,
        "snow_trees": 0.0,
        "village_density": 0.55,
        "has_river": True,
        "has_lake": False,
        "has_waterfall": False,
    },
    {
        "id": "bernina_high_pass",
        "title": "Bernina Glacier High Pass",
        "canyon_depth": 22.0,
        "ridge_height": 82.0,
        "snowline": 30.0,
        "larch_ratio": 0.15,
        "snow_trees": 0.55,
        "village_density": 0.25,
        "has_river": True,
        "has_lake": True,
        "has_waterfall": True,
    },
    {
        "id": "albula_spiral_viaduct",
        "title": "Albula Spruce Viaduct Valley",
        "canyon_depth": 24.0,
        "ridge_height": 64.0,
        "snowline": 45.0,
        "larch_ratio": 0.30,
        "snow_trees": 0.08,
        "village_density": 0.50,
        "has_river": True,
        "has_lake": False,
        "has_waterfall": False,
    },
    {
        "id": "oberalp_emerald_lake",
        "title": "Oberalp Mirror Lake Shore",
        "canyon_depth": 14.0,
        "ridge_height": 66.0,
        "snowline": 40.0,
        "larch_ratio": 0.28,
        "snow_trees": 0.15,
        "village_density": 0.60,
        "has_river": False,
        "has_lake": True,
        "has_waterfall": True,
    },
    {
        "id": "zermatt_matterhorn_vista",
        "title": "Zermatt Horn Peak Panorama",
        "canyon_depth": 23.0,
        "ridge_height": 88.0,
        "snowline": 34.0,
        "larch_ratio": 0.22,
        "snow_trees": 0.35,
        "village_density": 0.70,
        "has_river": True,
        "has_lake": False,
        "has_waterfall": True,
    },
    {
        "id": "filisur_village_station",
        "title": "Filisur Alpine Hamlet & Halt",
        "canyon_depth": 18.0,
        "ridge_height": 58.0,
        "snowline": 47.0,
        "larch_ratio": 0.35,
        "snow_trees": 0.0,
        "village_density": 0.90,
        "has_river": True,
        "has_lake": False,
        "has_waterfall": False,
    },
    {
        "id": "st_moritz_winter_snow",
        "title": "St. Moritz Snowy Pine Gorge",
        "canyon_depth": 22.0,
        "ridge_height": 72.0,
        "snowline": 12.0,
        "larch_ratio": 0.10,
        "snow_trees": 0.92,
        "village_density": 0.55,
        "has_river": True,
        "has_lake": True,
        "has_waterfall": False,
    },
    {
        "id": "davos_timber_trestle",
        "title": "Davos Forest Meadow & Trestle",
        "canyon_depth": 21.0,
        "ridge_height": 60.0,
        "snowline": 46.0,
        "larch_ratio": 0.32,
        "snow_trees": 0.05,
        "village_density": 0.50,
        "has_river": True,
        "has_lake": False,
        "has_waterfall": False,
    },
    {
        "id": "gotthard_twin_tunnels",
        "title": "Gotthard Cliff Portals & Gorge",
        "canyon_depth": 27.0,
        "ridge_height": 78.0,
        "snowline": 42.0,
        "larch_ratio": 0.18,
        "snow_trees": 0.12,
        "village_density": 0.30,
        "has_river": True,
        "has_lake": False,
        "has_waterfall": True,
    },
    {
        "id": "interlaken_meadow_ridge",
        "title": "Interlaken Wildflower Terrace",
        "canyon_depth": 17.0,
        "ridge_height": 63.0,
        "snowline": 45.0,
        "larch_ratio": 0.26,
        "snow_trees": 0.0,
        "village_density": 0.75,
        "has_river": True,
        "has_lake": True,
        "has_waterfall": True,
    },
]

TOPOLOGIES = [
    {
        "id": "grand_gorge_viaduct_7arch",
        "bridge_type": "stone_viaduct",
        "arch_count": 7,
        "curve_radius": 0.0,
        "left_tunnel": True,
        "right_tunnel": True,
        "has_station": False,
    },
    {
        "id": "curved_cliff_viaduct_7arch",
        "bridge_type": "stone_viaduct",
        "arch_count": 7,
        "curve_radius": 165.0,
        "left_tunnel": False,
        "right_tunnel": True,
        "has_station": False,
    },
    {
        "id": "steel_truss_canyon_span",
        "bridge_type": "steel_truss_combo",
        "arch_count": 5,
        "curve_radius": 0.0,
        "left_tunnel": True,
        "right_tunnel": False,
        "has_station": False,
    },
    {
        "id": "covered_timber_bridge_crossing",
        "bridge_type": "covered_timber_combo",
        "arch_count": 5,
        "curve_radius": 0.0,
        "left_tunnel": False,
        "right_tunnel": False,
        "has_station": False,
    },
    {
        "id": "twin_tunnel_ledge_viaduct",
        "bridge_type": "stone_viaduct",
        "arch_count": 5,
        "curve_radius": 210.0,
        "left_tunnel": True,
        "right_tunnel": True,
        "has_station": False,
    },
    {
        "id": "s_curve_valley_embankment",
        "bridge_type": "stone_viaduct",
        "arch_count": 6,
        "curve_radius": -185.0,
        "left_tunnel": False,
        "right_tunnel": False,
        "has_station": False,
    },
    {
        "id": "alpine_station_passby",
        "bridge_type": "stone_viaduct",
        "arch_count": 6,
        "curve_radius": 240.0,
        "left_tunnel": False,
        "right_tunnel": True,
        "has_station": True,
    },
    {
        "id": "lakeside_stone_causeway",
        "bridge_type": "stone_viaduct",
        "arch_count": 8,
        "curve_radius": 195.0,
        "left_tunnel": False,
        "right_tunnel": False,
        "has_station": True,
    },
    {
        "id": "high_trestle_snow_ridge",
        "bridge_type": "steel_truss_combo",
        "arch_count": 7,
        "curve_radius": -175.0,
        "left_tunnel": True,
        "right_tunnel": True,
        "has_station": False,
    },
    {
        "id": "double_tier_viaduct_vista",
        "bridge_type": "stone_viaduct",
        "arch_count": 9,
        "curve_radius": 155.0,
        "left_tunnel": True,
        "right_tunnel": False,
        "has_station": True,
    },
]

MOODS = [
    {
        "id": "alpine_noon",
        "audio_mood": "alpine_noon",
        "sun_elevation_deg": 36.0,
        "sun_azimuth_deg": -36.0,
        "sky_top": "#4A86C5",
        "sky_horizon": "#CFE3F2",
        "fog_color": "#BBD3E6",
        "fog_density": 0.0021,
        "window_glow": 0.12,
        "snowfall": False,
        "mist_layers": 2,
    },
    {
        "id": "golden_hour",
        "audio_mood": "golden_hour",
        "sun_elevation_deg": 17.0,
        "sun_azimuth_deg": -52.0,
        "sky_top": "#4F7CAC",
        "sky_horizon": "#F3C68F",
        "fog_color": "#E8C59E",
        "fog_density": 0.0028,
        "window_glow": 0.35,
        "snowfall": False,
        "mist_layers": 3,
    },
    {
        "id": "misty_dawn",
        "audio_mood": "misty_dawn",
        "sun_elevation_deg": 12.0,
        "sun_azimuth_deg": 48.0,
        "sky_top": "#5D769E",
        "sky_horizon": "#EBC5C5",
        "fog_color": "#D9D6E2",
        "fog_density": 0.0038,
        "window_glow": 0.95,
        "snowfall": False,
        "mist_layers": 5,
    },
    {
        "id": "blue_hour",
        "audio_mood": "blue_hour",
        "sun_elevation_deg": 5.0,
        "sun_azimuth_deg": -65.0,
        "sky_top": "#1E3358",
        "sky_horizon": "#7B7FA6",
        "fog_color": "#4F6288",
        "fog_density": 0.0032,
        "window_glow": 1.65,
        "snowfall": False,
        "mist_layers": 4,
    },
    {
        "id": "autumn_valley",
        "audio_mood": "autumn_valley",
        "sun_elevation_deg": 21.0,
        "sun_azimuth_deg": 55.0,
        "sky_top": "#57759E",
        "sky_horizon": "#F2B885",
        "fog_color": "#E2B996",
        "fog_density": 0.0027,
        "window_glow": 0.80,
        "snowfall": False,
        "mist_layers": 3,
    },
    {
        "id": "rainy_cozy",
        "audio_mood": "rainy_cozy",
        "sun_elevation_deg": 24.0,
        "sun_azimuth_deg": -40.0,
        "sky_top": "#5B6E7D",
        "sky_horizon": "#A8B8C2",
        "fog_color": "#94A7B3",
        "fog_density": 0.0043,
        "window_glow": 1.30,
        "snowfall": False,
        "mist_layers": 6,
    },
    {
        "id": "snowy_dusk",
        "audio_mood": "snowy_dusk",
        "sun_elevation_deg": 9.0,
        "sun_azimuth_deg": 62.0,
        "sky_top": "#35496B",
        "sky_horizon": "#A6A3C2",
        "fog_color": "#8E99B8",
        "fog_density": 0.0039,
        "window_glow": 1.55,
        "snowfall": True,
        "mist_layers": 4,
    },
    {
        "id": "emerald_lake",
        "audio_mood": "emerald_lake",
        "sun_elevation_deg": 31.0,
        "sun_azimuth_deg": -45.0,
        "sky_top": "#4382B8",
        "sky_horizon": "#D4ECE8",
        "fog_color": "#BCE0DC",
        "fog_density": 0.0024,
        "window_glow": 0.45,
        "snowfall": False,
        "mist_layers": 3,
    },
    {
        "id": "starlight_night",
        "audio_mood": "starlight_night",
        "sun_elevation_deg": 18.0,
        "sun_azimuth_deg": 40.0,
        "sky_top": "#0E1A33",
        "sky_horizon": "#2A4166",
        "fog_color": "#1E3152",
        "fog_density": 0.0029,
        "window_glow": 2.0,
        "snowfall": False,
        "mist_layers": 3,
    },
    {
        "id": "spring_meadow",
        "audio_mood": "spring_meadow",
        "sun_elevation_deg": 36.0,
        "sun_azimuth_deg": 32.0,
        "sky_top": "#528ECA",
        "sky_horizon": "#E3EFE2",
        "fog_color": "#CBE0D8",
        "fog_density": 0.0022,
        "window_glow": 0.35,
        "snowfall": False,
        "mist_layers": 2,
    },
]

CAMERA_MODES = [
    "telephoto_viaduct_drift",
    "three_quarter_canyon_reveal",
    "cinematic_pan_follow",
    "gentle_dolly_push",
    "chalet_foreground_parallax",
    "river_gorge_hero_angle",
    "aerial_valley_glide",
    "curved_viaduct_orbit",
    "tunnel_emergence_track",
    "panoramic_ridge_vista",
]

COACH_POOL = [
    "coach_green_1st",
    "coach_ochre_2nd",
    "coach_terracotta_bistro",
    "coach_teal_panorama",
    "coach_red_baggage",
]


def _det_int(key: str, mod: int) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % mod


def generate_catalog() -> list[dict]:
    scenes: list[dict] = []
    idx = 0
    for r_idx, region in enumerate(REGIONS):
        for t_idx, topo in enumerate(TOPOLOGIES):
            for m_idx, mood in enumerate(MOODS):
                idx += 1
                scene_id = f"scene_{idx:04d}"
                seed = 10000 + idx * 37 + _det_int(scene_id, 31)
                cam_mode = CAMERA_MODES[(idx - 1 + r_idx + t_idx) % len(CAMERA_MODES)]
                coach_count = 4 + (_det_int(scene_id + ":coaches", 3) % 2)  # 4 or 5 coaches
                rot_shift = _det_int(scene_id + ":order", len(COACH_POOL))
                coaches = [
                    COACH_POOL[(rot_shift + c) % len(COACH_POOL)]
                    for c in range(coach_count)
                ]
                if idx == 1:
                    # Scene 0001: Flagship direct 10x Hero Remaster of the 7-arch Alpine Viaduct!
                    cam_mode = "telephoto_viaduct_drift"
                    coaches = [
                        "coach_green_1st",
                        "coach_ochre_2nd",
                        "coach_terracotta_bistro",
                        "coach_teal_panorama",
                    ]
                direction = "L2R" if (idx % 4 != 0) else "R2L"
                bpm = 70 + (_det_int(scene_id + ":bpm", 9))
                shard_id = ((idx - 1) // 50) + 1  # 24 shards x 50 scenes = 1,200 scenes

                scenes.append(
                    {
                        "scene_id": scene_id,
                        "index": idx,
                        "shard_id": shard_id,
                        "seed": seed,
                        "title": f"{region['title']} — {topo['id'].replace('_', ' ').title()} ({mood['id'].replace('_', ' ').title()})",
                        "region": region,
                        "topology": topo,
                        "mood": mood,
                        "camera": {
                            "mode": cam_mode,
                            "fov_deg": 35.0 if "telephoto" in cam_mode else 40.0,
                        },
                        "consist": {
                            "locomotive": "loco_steam_rhb",
                            "tender": "tender_coal_rhb",
                            "coaches": coaches,
                            "direction": direction,
                            "speed_mps": round(5.6 + (_det_int(scene_id + ":spd", 18) * 0.1), 2),
                        },
                        "audio": {
                            "mood": mood["audio_mood"],
                            "bpm": bpm,
                            "has_whistle": (idx % 3 != 2),
                            "has_waterfall": bool(region["has_waterfall"]),
                        },
                        "duration_sec": 24.0,
                    }
                )
    return scenes


def main():
    out_path = Path(__file__).resolve().parent / "catalog_1200.json"
    scenes = generate_catalog()
    out_path.write_text(
        json.dumps(
            {
                "studio": "Alps Lofi Train 3D Studio",
                "version": "2.0.0",
                "total_scenes": len(scenes),
                "total_shards": 24,
                "scenes_per_shard": 50,
                "scenes": scenes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[generate_catalog] Generated {len(scenes)} unique 3D Alpine scenes -> {out_path}")


if __name__ == "__main__":
    main()
