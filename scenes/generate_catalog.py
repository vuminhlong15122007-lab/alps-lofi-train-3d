#!/usr/bin/env python3
"""Procedural generator for 1,200 Authentic Global Railway Cinema 3D scenes (Core v5.0).

Uses 12 countries x 5 geographically authentic sub-locations (60 chapters) from
blender_engine/world_atlas.py, combined with climate-locked moods, layout-safe
cinematography, mirrored geography variation, multi-consist/livery variety,
and per-scene terrain geometry variation.
Scene #0001 preserves the signature 7-arch Swiss Landwasser Alps hero diorama.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from blender_engine.world_atlas import WORLD_ATLAS, get_allowed_cameras  # noqa: E402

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

COACH_POOL = [
    "coach_green_1st",
    "coach_ochre_2nd",
    "coach_terracotta_bistro",
    "coach_teal_panorama",
    "coach_red_baggage",
]

COACH_ARCHETYPES = [
    ["coach_green_1st", "coach_ochre_2nd", "coach_terracotta_bistro", "coach_teal_panorama"],
    ["coach_teal_panorama", "coach_green_1st", "coach_ochre_2nd", "coach_red_baggage"],
    ["coach_ochre_2nd", "coach_terracotta_bistro", "coach_teal_panorama", "coach_green_1st"],
    ["coach_red_baggage", "coach_ochre_2nd", "coach_green_1st", "coach_terracotta_bistro"],
    ["coach_green_1st", "coach_teal_panorama", "coach_terracotta_bistro", "coach_red_baggage"],
]

SUN_AZIMUTH_VARIATIONS = [-48.0, -36.0, -24.0, -12.0, -4.0, 8.0, 18.0, 30.0, 42.0, 52.0]
STILL_T_VARIATIONS = [0.22, 0.29, 0.36, 0.43, 0.50, 0.57, 0.64, 0.70]
CURVE_VARIATION_FACTORS = [1.0, 0.86, 1.18, 0.92, 1.28, 0.84, 1.12, 0.96, 1.24, 0.88]

REGION_EXPORT_KEYS = (
    "id",
    "country",
    "title",
    "hero_mood",
    "hero_layout",
    "hero_camera",
    "train_livery",
    "station_slug",
    "has_aurora",
    "canyon_depth",
    "ridge_height",
    "snowline",
    "larch_ratio",
    "snow_trees",
    "village_density",
    "has_river",
    "has_lake",
    "has_waterfall",
)


def _det_int(key: str, mod: int) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % mod


def generate_catalog() -> list[dict]:
    mood_by_id = {m["id"]: m for m in MOODS}
    scenes: list[dict] = []
    idx = 0

    for r_idx, region_profile in enumerate(WORLD_ATLAS):
        region_dict = {k: region_profile[k] for k in REGION_EXPORT_KEYS}
        sub_locs = region_profile["sub_locations"]
        hero_mood = region_profile["hero_mood"]
        allowed_mood_ids = [hero_mood] + [
            m_id for m_id in region_profile["allowed_moods"]
            if m_id != hero_mood and m_id in mood_by_id
        ]
        allowed_liveries = list(region_profile.get("allowed_liveries") or [region_profile["train_livery"]])
        occ_tracker: dict[tuple[int, int], int] = {}

        for local_idx in range(100):
            idx += 1
            scene_id = f"scene_{idx:04d}"
            seed = 10000 + idx * 37 + _det_int(scene_id, 31)

            # Distribute all 5 sub-locations evenly per 25-scene block, shifting mid-shard start so hero videos differ
            sub_idx = (local_idx + 2 * ((local_idx % 50) // 25)) % len(sub_locs)
            sub_loc = sub_locs[sub_idx]
            shard_half = local_idx // 50
            in_shard_idx = local_idx % 50
            occ = occ_tracker.get((shard_half, sub_idx), 0)
            occ_tracker[(shard_half, sub_idx)] = occ + 1

            # Climate-locked stratified mood selection across occurrences of the same sub-location
            if local_idx == 0:
                mood_id = hero_mood
            else:
                m_shift = (r_idx + sub_idx * 2 + shard_half * 3) % len(allowed_mood_ids)
                mood_id = allowed_mood_ids[(occ + m_shift) % len(allowed_mood_ids)]
            mood = mood_by_id[mood_id]

            # Layout-safe stratified camera cycling (covers every allowed shot before repeating)
            allowed_cams = get_allowed_cameras(sub_loc)
            other_cams = [c for c in allowed_cams if c != sub_loc["hero_camera"]]
            cam_rot = (r_idx + sub_idx + shard_half) % max(1, len(other_cams))
            cam_ring = [sub_loc["hero_camera"]] + (
                other_cams[cam_rot:] + other_cams[:cam_rot] if other_cams else []
            )
            if local_idx == 0:
                cam_mode = region_profile["hero_camera"]
                if cam_mode not in allowed_cams:
                    cam_mode = sub_loc["hero_camera"]
            else:
                cam_mode = cam_ring[occ % len(cam_ring)]

            # Balanced geographic flip, solar azimuth angle & still train progression
            if local_idx == 0 or in_shard_idx < 5:
                mirror_x = False
            elif 55 <= local_idx < 60:
                mirror_x = True
            else:
                mirror_x = bool((occ + shard_half + (1 if sub_idx % 2 == 0 else 0)) % 2)

            if local_idx == 0:
                sun_azimuth_offset_deg = 0.0
                still_t_norm = 0.45
                direction = "L2R"
            else:
                sun_azimuth_offset_deg = SUN_AZIMUTH_VARIATIONS[
                    (occ + sub_idx * 3 + shard_half * 2) % len(SUN_AZIMUTH_VARIATIONS)
                ]
                still_t_norm = STILL_T_VARIATIONS[
                    (occ * 3 + sub_idx + shard_half) % len(STILL_T_VARIATIONS)
                ]
                direction = "L2R" if ((occ + sub_idx + shard_half) % 2 == 0) else "R2L"

            # Swapping left/right tunnels & negating curve radius keeps mirrored terrain/rail geometry aligned
            left_tun = bool(sub_loc["right_tunnel"] if mirror_x else sub_loc["left_tunnel"])
            right_tun = bool(sub_loc["left_tunnel"] if mirror_x else sub_loc["right_tunnel"])

            base_curve = float(sub_loc["curve_radius"])
            if idx == 1:
                eff_curve = base_curve
            elif abs(base_curve) >= 1.0:
                c_scale = CURVE_VARIATION_FACTORS[(occ + sub_idx) % len(CURVE_VARIATION_FACTORS)]
                eff_curve = math.copysign(max(135.0, abs(base_curve) * c_scale), base_curve)
            elif sub_loc["stage_layout"] not in ("village_station_crossing", "coastal_cliff_causeway") and occ in (2, 5, 8):
                eff_curve = {2: 260.0, 5: -290.0, 8: 230.0}[occ]
            else:
                eff_curve = 0.0
            curve_r = round(-eff_curve if mirror_x else eff_curve, 1)

            # Varied consist roster (livery, locomotive type, coach count 3-6, panoramic dome coach)
            if local_idx == 0 or (shard_half == 0 and occ == 0):
                livery = region_profile["train_livery"]
            else:
                livery = allowed_liveries[(occ + shard_half + sub_idx) % len(allowed_liveries)]

            if idx == 1:
                locomotive_slug = "loco_steam_rhb"
                tender_slug = "tender_coal_rhb"
                coaches = [
                    "coach_green_1st",
                    "coach_ochre_2nd",
                    "coach_terracotta_bistro",
                    "coach_teal_panorama",
                ]
            else:
                if (
                    region_profile.get("allow_electric_loco", False)
                    and not left_tun
                    and not right_tun
                    and (occ % 4 == 2)
                ):
                    locomotive_slug = "shard_02_crocodile_ce68_loco"
                    tender_slug = None
                else:
                    locomotive_slug = "loco_steam_rhb"
                    tender_slug = "tender_coal_rhb"

                coach_count = [4, 5, 3, 6][(occ + sub_idx + r_idx) % 4]
                pat = list(COACH_ARCHETYPES[(occ + sub_idx + r_idx) % len(COACH_ARCHETYPES)])
                extra_pool = [c for c in COACH_POOL if c not in pat] or COACH_POOL
                coaches = (pat + extra_pool + pat)[:coach_count]
                if (occ + r_idx) % 3 == 1 and len(coaches) >= 2:
                    coaches[1] = "shard_01_glacier_dome_coach"

            if idx == 1:
                terrain_variation = {
                    "terrain_seed": seed,
                    "canyon_width_scale": 1.0,
                    "ridge_height_scale": 1.0,
                    "noise_shift_x": 0.0,
                    "noise_shift_y": 0.0,
                    "foreground_flora_cluster": 0,
                    "secondary_cluster_mode": 0,
                }
            else:
                terrain_variation = {
                    "terrain_seed": seed + occ * 193 + sub_idx * 47,
                    "canyon_width_scale": round(0.82 + 0.042 * ((occ * 3 + sub_idx) % 10), 3),
                    "ridge_height_scale": round(0.84 + 0.036 * ((occ * 7 + r_idx) % 10), 3),
                    "noise_shift_x": round(-26.0 + 5.8 * ((occ * 5 + sub_idx) % 10), 2),
                    "noise_shift_y": round(-22.0 + 4.9 * ((occ * 3 + r_idx) % 10), 2),
                    "foreground_flora_cluster": (occ + sub_idx) % 4,
                    "secondary_cluster_mode": (occ + shard_half) % 4,
                }

            topo_dict = {
                "id": sub_loc["id"],
                "name": sub_loc["title"],
                "stage_layout": sub_loc["stage_layout"],
                "bridge_type": sub_loc["bridge_type"],
                "arch_count": int(sub_loc["arch_count"]),
                "curve_radius": curve_r,
                "left_tunnel": left_tun,
                "right_tunnel": right_tun,
                "has_station": bool(sub_loc.get("has_station", False)),
                "has_crossing_gate": bool(sub_loc.get("has_crossing_gate", False)),
                "mirror_x": mirror_x,
            }

            sub_meta = {
                "id": sub_loc["id"],
                "title": sub_loc["title"],
                "stage_layout": sub_loc["stage_layout"],
                "bridge_type": sub_loc["bridge_type"],
                "has_station": bool(sub_loc.get("has_station", False)),
                "has_crossing_gate": bool(sub_loc.get("has_crossing_gate", False)),
                "has_oasis": bool(sub_loc.get("has_oasis", False)),
                "has_chalets": bool(sub_loc.get("has_chalets", region_profile["id"] in ("swiss_alps_landwasser", "scotland_glenfinnan"))),
                "flora_density": float(sub_loc.get("flora_density", 1.0)),
                "water_boats": int(sub_loc.get("water_boats", 0)),
            }

            bpm = 70 + _det_int(scene_id + ":bpm", 9)
            shard_id = ((idx - 1) // 50) + 1

            scenes.append(
                {
                    "scene_id": scene_id,
                    "index": idx,
                    "shard_id": shard_id,
                    "seed": seed,
                    "title": f"{region_dict['title']} — {sub_loc['title']} ({mood['id'].replace('_', ' ').title()})",
                    "mirror_x": mirror_x,
                    "sun_azimuth_offset_deg": sun_azimuth_offset_deg,
                    "terrain_variation": terrain_variation,
                    "region": region_dict,
                    "sub_location": sub_meta,
                    "topology": topo_dict,
                    "mood": mood,
                    "camera": {
                        "mode": cam_mode,
                        "fov_deg": 35.0 if "telephoto" in cam_mode else 44.0,
                    },
                    "consist": {
                        "locomotive": locomotive_slug,
                        "tender": tender_slug,
                        "coaches": coaches,
                        "livery": livery,
                        "direction": direction,
                        "speed_mps": round(5.6 + (_det_int(scene_id + ":spd", 18) * 0.1), 2),
                        "still_t_norm": still_t_norm,
                    },
                    "audio": {
                        "mood": mood["audio_mood"],
                        "bpm": bpm,
                        "has_whistle": (idx % 3 != 2),
                        "has_waterfall": bool(region_profile["has_waterfall"]),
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
                "version": "5.0.0",
                "total_scenes": len(scenes),
                "total_shards": 24,
                "scenes_per_shard": 50,
                "scenes": scenes,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[generate_catalog] Generated {len(scenes)} Authentic Global Railway Cinema (Core v5.0) scenes -> {out_path}")


if __name__ == "__main__":
    main()
