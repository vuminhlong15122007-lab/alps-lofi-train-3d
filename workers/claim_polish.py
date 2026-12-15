#!/usr/bin/env python3
"""Atomic Multi-VM Country 3D & Oil-Painting Polish Claimer (`refs/heads/claims/polish-XX`).

Coordinates Department 1 (Graphics & 3D Detail Polish Crew): up to 12 independent
Antigravity chat VMs receive the exact same prompt and atomically claim one of the
12 World Tour destinations to inspect, sculpt/refine 3D landmarks & shaders, fix
floating/clipping/low-poly defects, visually verify via `view_file`, and push
`polish/region-XX` for QA Audit review.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from workers.claim_shard import ensure_git_ready, list_remote_branches  # noqa: E402

POLISH_TICKETS = [
    {
        "polish_id": 1,
        "region_id": "swiss_alps_landwasser",
        "country": "Switzerland",
        "title": "Switzerland: Landwasser Viaduct & Matterhorn Alps",
        "shards": [1, 2],
        "audit_scenes": ["scene_0001", "scene_0014", "scene_0037", "scene_0068"],
        "landmarks_and_flora": [
            "viaduct_arch_span",
            "chalet_swiss_balcony",
            "chalet_alpine_cottage",
            "tree_spruce_tall",
            "tree_larch_golden",
        ],
        "focus_notes": "Check viaduct pier seating into V-gorge slopes, chalet placement on hillsides, snowline transition on Matterhorn peaks, and crisp warm-cool oil brushwork.",
    },
    {
        "polish_id": 2,
        "region_id": "japan_fuji_sakura",
        "country": "Japan",
        "title": "Japan: Mt. Fuji, Torii Lake & Kyoto Sakura",
        "shards": [3, 4],
        "audit_scenes": ["scene_0101", "scene_0115", "scene_0138", "scene_0172"],
        "landmarks_and_flora": [
            "landmark_torii_gate",
            "landmark_japanese_pagoda",
            "tree_sakura_blossom",
            "tree_bamboo_grove",
        ],
        "focus_notes": "Ensure Mount Fuji snow cone is framed cleanly across camera modes, Sakura blossoms look lush and painterly (never faceted), Torii sits naturally in lake reflection, and bamboo roots never hover on slopes.",
    },
    {
        "polish_id": 3,
        "region_id": "vietnam_haivan_terrace",
        "country": "Vietnam",
        "title": "Vietnam: Hai Van Pass & Golden Rice Terraces",
        "shards": [5, 6],
        "audit_scenes": ["scene_0201", "scene_0216", "scene_0242", "scene_0275"],
        "landmarks_and_flora": [
            "landmark_vietnam_stilt_house",
            "landmark_waterfall_cascade",
            "tree_tropical_palm",
            "tree_bamboo_grove",
        ],
        "focus_notes": "Check pitched roofs & stilts on hillside terraces, rice-paddy golden/emerald contour bands, turquoise bay shoreline lapping against coastal seawall arches, and right tunnel headland embedding.",
    },
    {
        "polish_id": 4,
        "region_id": "scotland_glenfinnan",
        "country": "Scotland",
        "title": "Scotland: Glenfinnan Curved Viaduct & Highland Castle",
        "shards": [7, 8],
        "audit_scenes": ["scene_0301", "scene_0318", "scene_0344", "scene_0379"],
        "landmarks_and_flora": [
            "landmark_scottish_castle",
            "landmark_waterfall_cascade",
            "viaduct_arch_span",
            "tree_pine_scots",
        ],
        "focus_notes": "Check sweeping curved viaduct arch alignment, Highland stone castle seating on moorland crag, misty loch reflections, and heather/moss palette harmony.",
    },
    {
        "polish_id": 5,
        "region_id": "norway_flam_fjord",
        "country": "Norway",
        "title": "Norway: Flam Fjord, Rorbu Cabins & Aurora Waterfalls",
        "shards": [9, 10],
        "audit_scenes": ["scene_0401", "scene_0419", "scene_0446", "scene_0482"],
        "landmarks_and_flora": [
            "landmark_norway_rorbu",
            "landmark_waterfall_cascade",
            "tunnel_portal_stone",
            "tree_birch_silver",
        ],
        "focus_notes": "Verify Rorbu fishing cabins sit flush at fjord water level on wooden stilts, Kjosfossen waterfall cascade connects cliff to fjord, tunnel emergence camera has clean clearance, and Aurora Borealis curtains glow naturally.",
    },
    {
        "polish_id": 6,
        "region_id": "usa_grand_canyon",
        "country": "USA",
        "title": "USA: Grand Canyon Red-Rock Gorge & Steel Truss",
        "shards": [11, 12],
        "audit_scenes": ["scene_0501", "scene_0517", "scene_0543", "scene_0576"],
        "landmarks_and_flora": [
            "landmark_butte_mesa",
            "bridge_truss_steel",
            "tree_saguaro_cactus",
        ],
        "focus_notes": "Ensure red sandstone butte mesas have craggy eroded silhouettes with zero floating bases on slopes, steel Warren truss joins flush with buff sandstone piers, and saguaro cacti sit cleanly on canyon benches.",
    },
    {
        "polish_id": 7,
        "region_id": "italy_amalfi_tuscany",
        "country": "Italy",
        "title": "Italy: Amalfi Pastel Cliff Villas & Cypress Coast",
        "shards": [13, 14],
        "audit_scenes": ["scene_0601", "scene_0615", "scene_0648", "scene_0681"],
        "landmarks_and_flora": [
            "landmark_amalfi_villa",
            "tree_mediterranean_cypress",
            "tree_tropical_palm",
        ],
        "focus_notes": "Check terraced pastel Amalfi villas (terracotta pitched roofs, warm windows, foundation skirts on steep coastal cliffs), cypress tree grouping, and deep Tyrrhenian turquoise sea reflections.",
    },
    {
        "polish_id": 8,
        "region_id": "greece_santorini_aegean",
        "country": "Greece",
        "title": "Greece: Santorini Blue Domes, Windmills & Aegean Harbor",
        "shards": [15, 16],
        "audit_scenes": ["scene_0701", "scene_0714", "scene_0745", "scene_0778"],
        "landmarks_and_flora": [
            "landmark_santorini_dome",
            "landmark_greek_windmill",
            "station_alpine_halt",
            "tree_mediterranean_cypress",
        ],
        "focus_notes": "Check Cycladic whitewashed churches & cobalt domes, windmill sails clear of trees/buildings, Aegean sea water meeting harbor masonry wall cleanly, and crisp Mediterranean sunlight.",
    },
    {
        "polish_id": 9,
        "region_id": "egypt_sahara_oasis",
        "country": "Egypt",
        "title": "Egypt: Great Pyramids of Giza, Desert Kasbah & Palm Oasis",
        "shards": [17, 18],
        "audit_scenes": ["scene_0801", "scene_0816", "scene_0849", "scene_0884"],
        "landmarks_and_flora": [
            "landmark_pyramid_giza",
            "landmark_desert_kasbah",
            "tree_tropical_palm",
        ],
        "focus_notes": "Verify all 3 Giza pyramids sit firmly in golden Sahara dunes with monumental atmospheric haze, foreground turquoise palm oasis transitions smoothly to desert sand, and kasbah towers look hand-painted.",
    },
    {
        "polish_id": 10,
        "region_id": "china_guilin_karst",
        "country": "China",
        "title": "China: Guilin Misty Karst Peaks, Jade River & Pavilions",
        "shards": [19, 20],
        "audit_scenes": ["scene_0901", "scene_0918", "scene_0947", "scene_0980"],
        "landmarks_and_flora": [
            "landmark_chinese_pavilion",
            "landmark_waterfall_cascade",
            "tree_bamboo_grove",
        ],
        "focus_notes": "Check dramatic vertical sugar-loaf Guilin karst silhouettes in mist, upturned eaves on double-tier Chinese pavilions, jade Li River reflections, and lush bamboo shoreline groves.",
    },
    {
        "polish_id": 11,
        "region_id": "siberia_aurora_birch",
        "country": "Siberia",
        "title": "Siberia: Frozen Silver-Birch Taiga & Polar Aurora",
        "shards": [21, 22],
        "audit_scenes": ["scene_1001", "scene_1015", "scene_1044", "scene_1077"],
        "landmarks_and_flora": [
            "tree_birch_silver",
            "tree_spruce_snowy",
            "landmark_norway_rorbu",
        ],
        "focus_notes": "Verify emerald-violet oil-painted Aurora Borealis ribbons in dusk/night skies, snow blanket shaders on taiga banks, warm glowing cabin & coach windows against cobalt snow shadows.",
    },
    {
        "polish_id": 12,
        "region_id": "peru_andes_machupicchu",
        "country": "Peru",
        "title": "Peru: Andes Cloud Peaks, Inca Terraces & Canyon Truss",
        "shards": [23, 24],
        "audit_scenes": ["scene_1101", "scene_1119", "scene_1146", "scene_1183"],
        "landmarks_and_flora": [
            "landmark_inca_terrace_ruin",
            "landmark_waterfall_cascade",
            "bridge_truss_steel",
        ],
        "focus_notes": "Check stepped stone Inca agricultural terraces & thatched citadel hut seating on steep Andean ridges, high cloud-forest mist layers, waterfall plunge pools, and aerial canyon framing.",
    },
]


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=str(REPO_ROOT), text=True, capture_output=True, check=check)


def claim_next_polish(preferred_id: int | None = None) -> dict | None:
    ensure_git_ready()
    local_file = REPO_ROOT / ".claimed_polish.json"
    if local_file.exists() and preferred_id is None:
        return json.loads(local_file.read_text(encoding="utf-8"))

    head_sha = _run(["git", "rev-parse", "HEAD"]).stdout.strip()
    candidates = (
        [t for t in POLISH_TICKETS if t["polish_id"] == preferred_id]
        if preferred_id
        else POLISH_TICKETS
    )

    for _ in range(2):
        claimed = list_remote_branches("claims/polish-")
        completed = list_remote_branches("polish/region-")
        approved = list_remote_branches("approved/polish-")

        for item in candidates:
            pid = item["polish_id"]
            claim_ref = f"claims/polish-{pid:02d}"
            result_ref = f"polish/region-{pid:02d}"
            approved_ref = f"approved/polish-{pid:02d}"
            if claim_ref in claimed or result_ref in completed or approved_ref in approved:
                continue

            push = _run(["git", "push", "origin", f"{head_sha}:refs/heads/{claim_ref}"], check=False)
            if push.returncode == 0:
                ticket = dict(item)
                ticket["claim_branch"] = claim_ref
                ticket["result_branch"] = result_ref
                ticket["claimed_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                ticket["worker_host"] = socket.gethostname()
                issue_path = REPO_ROOT / "qa_issues" / f"polish_{pid:02d}.md"
                if issue_path.exists():
                    ticket["qa_rejection_notes"] = issue_path.read_text(encoding="utf-8")
                local_file.write_text(json.dumps(ticket, indent=2), encoding="utf-8")
                print(f"[claim_polish] CLAIMED Polish Ticket #{pid:02d} ({ticket['title']}) -> {claim_ref}")
                return ticket
        time.sleep(0.35)

    print("[claim_polish] All 12 Country Polish tickets are currently claimed or completed!")
    return None


def main():
    p = argparse.ArgumentParser(description="Claim or list 12-Country 3D Graphics Polish tickets.")
    p.add_argument("--id", type=int, default=None, help="Specific polish ticket ID (1..12)")
    p.add_argument("--list", action="store_true", help="List live status of all 12 country polish tickets")
    args = p.parse_args()

    if args.list:
        ensure_git_ready()
        claimed = list_remote_branches("claims/polish-")
        completed = list_remote_branches("polish/region-")
        for item in POLISH_TICKETS:
            pid = item["polish_id"]
            c_ref = f"claims/polish-{pid:02d}"
            r_ref = f"polish/region-{pid:02d}"
            st = "READY_FOR_QA" if r_ref in completed else ("IN_PROGRESS" if c_ref in claimed else "PENDING")
            print(f"polish_{pid:02d} | {item['region_id']:<26} | {st:<14} | scenes: {','.join(item['audit_scenes'])}")
        return

    ticket = claim_next_polish(preferred_id=args.id)
    if ticket is None:
        raise SystemExit(2)
    print(json.dumps(ticket, indent=2))


if __name__ == "__main__":
    main()
