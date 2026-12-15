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
        "id": "swiss_alps_landwasser",
        "country": "Switzerland",
        "title": "Switzerland: Alps & Matterhorn",
        "hero_mood": "alpine_noon",
        "hero_layout": "grand_viaduct",
        "hero_camera": "telephoto_viaduct_drift",
        "train_livery": "swiss_crimson",
        "has_aurora": False,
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
        "id": "japan_fuji_sakura",
        "country": "Japan",
        "title": "Japan: Mt. Fuji & Kyoto Sakura",
        "hero_mood": "spring_meadow",
        "hero_layout": "ground_level_meadow_valley",
        "hero_camera": "three_quarter_hero_approach",
        "train_livery": "japan_emerald_sakura",
        "has_aurora": False,
        "canyon_depth": 21.0,
        "ridge_height": 66.0,
        "snowline": 40.0,
        "larch_ratio": 0.20,
        "snow_trees": 0.0,
        "village_density": 0.65,
        "has_river": True,
        "has_lake": True,
        "has_waterfall": True,
    },
    {
        "id": "vietnam_haivan_terrace",
        "country": "Vietnam",
        "title": "Vietnam: Hai Van Pass & Golden Terraces",
        "hero_mood": "golden_hour",
        "hero_layout": "coastal_cliff_causeway",
        "hero_camera": "aerial_birdseye_sweep",
        "train_livery": "vietnam_coastal_navy",
        "has_aurora": False,
        "canyon_depth": 22.0,
        "ridge_height": 62.0,
        "snowline": 95.0,
        "larch_ratio": 0.0,
        "snow_trees": 0.0,
        "village_density": 0.60,
        "has_river": True,
        "has_lake": True,
        "has_waterfall": True,
    },
    {
        "id": "scotland_glenfinnan",
        "country": "Scotland",
        "title": "Scotland: Glenfinnan Viaduct & Highlands",
        "hero_mood": "misty_dawn",
        "hero_layout": "sweeping_curved_viaduct",
        "hero_camera": "foreground_framed_parallax",
        "train_livery": "scotland_royal_scarlet",
        "has_aurora": False,
        "canyon_depth": 20.0,
        "ridge_height": 58.0,
        "snowline": 65.0,
        "larch_ratio": 0.15,
        "snow_trees": 0.0,
        "village_density": 0.45,
        "has_river": True,
        "has_lake": True,
        "has_waterfall": True,
    },
    {
        "id": "norway_flam_fjord",
        "country": "Norway",
        "title": "Norway: Flam Fjord & Aurora Waterfalls",
        "hero_mood": "blue_hour",
        "hero_layout": "mountain_tunnel_ledge",
        "hero_camera": "tunnel_emergence_dramatic",
        "train_livery": "nordic_polar_blue",
        "has_aurora": True,
        "canyon_depth": 26.0,
        "ridge_height": 76.0,
        "snowline": 36.0,
        "larch_ratio": 0.12,
        "snow_trees": 0.15,
        "village_density": 0.60,
        "has_river": True,
        "has_lake": True,
        "has_waterfall": True,
    },
    {
        "id": "usa_grand_canyon",
        "country": "USA",
        "title": "USA: Grand Canyon Red-Rock Gorge",
        "hero_mood": "golden_hour",
        "hero_layout": "canyon_steel_truss_bridge",
        "hero_camera": "low_angle_monumental_up",
        "train_livery": "western_iron_copper",
        "has_aurora": False,
        "canyon_depth": 27.0,
        "ridge_height": 64.0,
        "snowline": 120.0,
        "larch_ratio": 0.0,
        "snow_trees": 0.0,
        "village_density": 0.25,
        "has_river": True,
        "has_lake": False,
        "has_waterfall": False,
    },
    {
        "id": "italy_amalfi_tuscany",
        "country": "Italy",
        "title": "Italy: Amalfi Coast & Tuscany Hills",
        "hero_mood": "alpine_noon",
        "hero_layout": "coastal_cliff_causeway",
        "hero_camera": "coastal_water_reflection",
        "train_livery": "mediterranean_teal_cream",
        "has_aurora": False,
        "canyon_depth": 22.0,
        "ridge_height": 52.0,
        "snowline": 120.0,
        "larch_ratio": 0.10,
        "snow_trees": 0.0,
        "village_density": 0.85,
        "has_river": False,
        "has_lake": True,
        "has_waterfall": False,
    },
    {
        "id": "greece_santorini_aegean",
        "country": "Greece",
        "title": "Greece: Santorini Blue Domes & Aegean Sea",
        "hero_mood": "emerald_lake",
        "hero_layout": "village_station_crossing",
        "hero_camera": "village_harbor_street_view",
        "train_livery": "mediterranean_teal_cream",
        "has_aurora": False,
        "canyon_depth": 24.0,
        "ridge_height": 50.0,
        "snowline": 120.0,
        "larch_ratio": 0.0,
        "snow_trees": 0.0,
        "village_density": 0.90,
        "has_river": False,
        "has_lake": True,
        "has_waterfall": False,
    },
    {
        "id": "egypt_sahara_oasis",
        "country": "Egypt",
        "title": "Egypt: Sahara Dunes, Oasis & Pyramids",
        "hero_mood": "golden_hour",
        "hero_layout": "ground_level_meadow_valley",
        "hero_camera": "panoramic_wide_horizon",
        "train_livery": "desert_olive_brass",
        "has_aurora": False,
        "canyon_depth": 17.0,
        "ridge_height": 42.0,
        "snowline": 140.0,
        "larch_ratio": 0.0,
        "snow_trees": 0.0,
        "village_density": 0.45,
        "has_river": True,
        "has_lake": True,
        "has_waterfall": False,
    },
    {
        "id": "china_guilin_karst",
        "country": "China",
        "title": "China: Guilin Misty Karst & Jade River",
        "hero_mood": "misty_dawn",
        "hero_layout": "coastal_cliff_causeway",
        "hero_camera": "coastal_water_reflection",
        "train_livery": "desert_olive_brass",
        "has_aurora": False,
        "canyon_depth": 20.0,
        "ridge_height": 78.0,
        "snowline": 120.0,
        "larch_ratio": 0.0,
        "snow_trees": 0.0,
        "village_density": 0.55,
        "has_river": True,
        "has_lake": False,
        "has_waterfall": True,
    },
    {
        "id": "siberia_aurora_birch",
        "country": "Siberia",
        "title": "Siberia: Frozen Birch Forest & Aurora",
        "hero_mood": "snowy_dusk",
        "hero_layout": "ground_level_meadow_valley",
        "hero_camera": "rear_three_quarter_departure",
        "train_livery": "nordic_polar_blue",
        "has_aurora": True,
        "canyon_depth": 19.0,
        "ridge_height": 60.0,
        "snowline": 2.0,
        "larch_ratio": 0.05,
        "snow_trees": 0.95,
        "village_density": 0.35,
        "has_river": True,
        "has_lake": True,
        "has_waterfall": False,
    },
    {
        "id": "peru_andes_machupicchu",
        "country": "Peru",
        "title": "Peru: Andes Cloud Peaks & Inca Terraces",
        "hero_mood": "spring_meadow",
        "hero_layout": "canyon_steel_truss_bridge",
        "hero_camera": "aerial_birdseye_sweep",
        "train_livery": "western_iron_copper",
        "has_aurora": False,
        "canyon_depth": 26.0,
        "ridge_height": 82.0,
        "snowline": 58.0,
        "larch_ratio": 0.0,
        "snow_trees": 0.0,
        "village_density": 0.65,
        "has_river": True,
        "has_lake": False,
        "has_waterfall": True,
    },
]

TOPOLOGIES = [
    {
        "id": "grand_gorge_viaduct_7arch",
        "stage_layout": "grand_viaduct",
        "bridge_type": "stone_viaduct",
        "arch_count": 7,
        "curve_radius": 0.0,
        "left_tunnel": True,
        "right_tunnel": True,
        "has_station": False,
    },
    {
        "id": "curved_cliff_viaduct_7arch",
        "stage_layout": "sweeping_curved_viaduct",
        "bridge_type": "stone_viaduct",
        "arch_count": 7,
        "curve_radius": 165.0,
        "left_tunnel": False,
        "right_tunnel": True,
        "has_station": False,
    },
    {
        "id": "steel_truss_canyon_span",
        "stage_layout": "canyon_steel_truss_bridge",
        "bridge_type": "steel_truss_combo",
        "arch_count": 5,
        "curve_radius": 0.0,
        "left_tunnel": True,
        "right_tunnel": False,
        "has_station": False,
    },
    {
        "id": "ground_level_meadow_crossing",
        "stage_layout": "ground_level_meadow_valley",
        "bridge_type": "ground_embankment",
        "arch_count": 5,
        "curve_radius": 195.0,
        "left_tunnel": False,
        "right_tunnel": False,
        "has_station": False,
    },
    {
        "id": "coastal_cliff_seawall",
        "stage_layout": "coastal_cliff_causeway",
        "bridge_type": "coastal_seawall",
        "arch_count": 6,
        "curve_radius": 210.0,
        "left_tunnel": False,
        "right_tunnel": True,
        "has_station": False,
    },
    {
        "id": "s_curve_valley_embankment",
        "stage_layout": "ground_level_meadow_valley",
        "bridge_type": "ground_embankment",
        "arch_count": 6,
        "curve_radius": -185.0,
        "left_tunnel": False,
        "right_tunnel": False,
        "has_station": False,
    },
    {
        "id": "village_station_terrace",
        "stage_layout": "village_station_crossing",
        "bridge_type": "village_terrace",
        "arch_count": 6,
        "curve_radius": 240.0,
        "left_tunnel": False,
        "right_tunnel": True,
        "has_station": True,
    },
    {
        "id": "mountain_tunnel_waterfall_ledge",
        "stage_layout": "mountain_tunnel_ledge",
        "bridge_type": "stone_viaduct",
        "arch_count": 4,
        "curve_radius": 175.0,
        "left_tunnel": True,
        "right_tunnel": False,
        "has_station": False,
    },
    {
        "id": "covered_timber_canyon_bridge",
        "stage_layout": "canyon_steel_truss_bridge",
        "bridge_type": "covered_timber_combo",
        "arch_count": 5,
        "curve_radius": -175.0,
        "left_tunnel": True,
        "right_tunnel": True,
        "has_station": False,
    },
    {
        "id": "panoramic_bay_promenade",
        "stage_layout": "coastal_cliff_causeway",
        "bridge_type": "coastal_seawall",
        "arch_count": 7,
        "curve_radius": -210.0,
        "left_tunnel": False,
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
    "three_quarter_hero_approach",
    "low_angle_monumental_up",
    "aerial_birdseye_sweep",
    "rear_three_quarter_departure",
    "foreground_framed_parallax",
    "coastal_water_reflection",
    "tunnel_emergence_dramatic",
    "village_harbor_street_view",
    "panoramic_wide_horizon",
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
        hero_layout = region["hero_layout"]
        t_rot = next((i for i, t in enumerate(TOPOLOGIES) if t["stage_layout"] == hero_layout), 0)
        ordered_topos = TOPOLOGIES[t_rot:] + TOPOLOGIES[:t_rot]

        hero_mood = region["hero_mood"]
        m_rot = next((i for i, m in enumerate(MOODS) if m["id"] == hero_mood), 0)
        ordered_moods = MOODS[m_rot:] + MOODS[:m_rot]

        for t_idx, topo in enumerate(ordered_topos):
            for m_idx, mood in enumerate(ordered_moods):
                idx += 1
                scene_id = f"scene_{idx:04d}"
                seed = 10000 + idx * 37 + _det_int(scene_id, 31)
                cam_mode = CAMERA_MODES[(idx - 1 + r_idx * 3 + t_idx) % len(CAMERA_MODES)]
                coach_count = 4 + (_det_int(scene_id + ":coaches", 3) % 2)  # 4 or 5 coaches
                rot_shift = _det_int(scene_id + ":order", len(COACH_POOL))
                coaches = [
                    COACH_POOL[(rot_shift + c) % len(COACH_POOL)]
                    for c in range(coach_count)
                ]
                direction = "L2R" if (idx % 4 != 0) else "R2L"
                if (idx - 1) % 100 == 0:
                    cam_mode = region["hero_camera"]
                    direction = "L2R"
                if idx == 1:
                    coaches = [
                        "coach_green_1st",
                        "coach_ochre_2nd",
                        "coach_terracotta_bistro",
                        "coach_teal_panorama",
                    ]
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
                            "fov_deg": 35.0 if "telephoto" in cam_mode else 44.0,
                        },
                        "consist": {
                            "locomotive": "loco_steam_rhb",
                            "tender": "tender_coal_rhb",
                            "coaches": coaches,
                            "livery": region["train_livery"],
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
                "studio": "World Lofi Train 3D Oil-Painting Studio",
                "version": "3.0.0",
                "total_scenes": len(scenes),
                "total_shards": 24,
                "scenes_per_shard": 50,
                "scenes": scenes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[generate_catalog] Generated {len(scenes)} diverse World Tour scenes -> {out_path}")


if __name__ == "__main__":
    main()
