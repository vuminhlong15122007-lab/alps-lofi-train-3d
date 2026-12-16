#!/usr/bin/env python3
"""Bespoke Blender 4.2 CAD Builder for 19 World Tour Landmarks & Iconic Regional Flora.

Exports clean multi-material .glb assets resting at Z=0.0 into `models/glb/`
for the 12 Global Destinations in `catalog_1200.json`.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import bpy
import bmesh
from mathutils import Euler, Vector

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from models.bpy_core import (  # noqa: E402
    assign_material,
    create_empty,
    export_asset,
    make_box,
    make_cone,
    make_cylinder,
    make_icosphere,
    make_material,
    make_prism_roof,
    reset_scene,
    set_shading,
)

GLB_DIR = REPO_ROOT / "models" / "glb"


def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_col(hex_str: str) -> tuple[float, float, float]:
    h = hex_str.lstrip("#")
    return (
        srgb_to_linear(int(h[0:2], 16) / 255.0),
        srgb_to_linear(int(h[2:4], 16) / 255.0),
        srgb_to_linear(int(h[4:6], 16) / 255.0),
    )


def mat_hex(
    name: str,
    hex_str: str,
    roughness: float = 0.78,
    metallic: float = 0.0,
    emission_hex: str | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    em = hex_col(emission_hex) if emission_hex else None
    return make_material(
        name,
        hex_col(hex_str),
        roughness=roughness,
        metallic=metallic,
        emission_color=em,
        emission_strength=emission_strength,
    )


_SMOOTH_PREFIXES = (
    "Blossom",
    "Trunk",
    "Branch",
    "PalmSeg",
    "Coconut",
    "Culm",
    "BambooLeaf",
    "Post_",
    "Turret_",
    "Spire_",
    "CascadeRibbon",
    "SplashMist",
    "ArmVert",
    "ArmCap",
    "BaseRock",
    "TalusSkirt",
    "MidCliff",
    "CapMonolith",
    "SideSpire",
    "FlameTier",
    "DomeDrum",
    "CobaltDome",
    "CrossBase",
    "Tower",
    "ThatchRoof",
    "Axle",
    "Pillar_",
    "UpperDrum",
    "Finial",
)


def _export(root: bpy.types.Object, slug: str) -> dict:
    for obj in bpy.data.objects:
        if obj.type == "MESH" and any(obj.name.startswith(p) for p in _SMOOTH_PREFIXES):
            set_shading(obj, smooth=True)
    GLB_DIR.mkdir(parents=True, exist_ok=True)
    return export_asset(root, glb_path=GLB_DIR / f"{slug}.glb", blend_path=None)


# ---------------------------------------------------------------------------
# 1. Japan: Sakura Blossom Tree, Shinto Torii Gate, 5-Tier Pagoda
# ---------------------------------------------------------------------------


def build_tree_sakura_blossom():
    reset_scene()
    root = create_empty("tree_sakura_blossom")
    bark = mat_hex("CherryBark", "#4A3229", 0.88)
    p1 = mat_hex("SakuraPinkDeep", "#E389A7", 0.84)
    p2 = mat_hex("SakuraPinkMid", "#F6BCD0", 0.84)
    p3 = mat_hex("SakuraPinkPale", "#FDEAF0", 0.84)

    # Gnarled main trunk + 4 spreading branches
    make_cone("TrunkLow", 0.44, 0.28, 3.4, 12, (0, 0, 1.3), (0.04, -0.05, 0), bark, root, jitter=0.06, seed=1)
    make_cone("TrunkUp", 0.28, 0.16, 2.2, 10, (0.15, -0.1, 3.6), (-0.12, 0.18, 0.2), bark, root, jitter=0.05, seed=2)
    branches = [
        ((-0.9, 0.4, 4.4), (0.28, -0.58, 0.3), 2.4),
        ((1.1, -0.3, 4.5), (-0.22, 0.62, -0.4), 2.5),
        ((0.2, 1.0, 4.8), (0.55, 0.15, 0.8), 2.1),
        ((-0.3, -1.0, 4.6), (-0.58, -0.18, -0.5), 2.2),
    ]
    for idx, (loc, rot, ln) in enumerate(branches):
        make_cone(f"Branch_{idx}", 0.16, 0.06, ln, 9, loc, rot, bark, root)

    puffs = [
        ((0.0, 0.0, 6.8), (1.38, 1.28, 0.78), 2.10, p2, 11),
        ((-1.8, 0.7, 5.7), (1.24, 1.14, 0.68), 1.62, p1, 12),
        ((1.9, -0.5, 5.9), (1.30, 1.18, 0.72), 1.70, p2, 13),
        ((0.4, 1.6, 6.1), (1.18, 1.08, 0.70), 1.52, p3, 14),
        ((-0.5, -1.6, 5.8), (1.20, 1.10, 0.68), 1.58, p1, 15),
        ((-1.0, -0.4, 7.2), (1.14, 1.08, 0.64), 1.44, p3, 16),
        ((1.0, 0.7, 7.3), (1.10, 1.04, 0.64), 1.40, p3, 17),
        ((2.4, 0.3, 5.1), (0.98, 0.92, 0.58), 1.22, p1, 18),
        ((-2.3, -0.3, 4.9), (0.95, 0.90, 0.58), 1.18, p2, 19),
    ]
    for idx, (loc, sc, rad, mat, sd) in enumerate(puffs):
        make_icosphere(f"Blossom_{idx}", rad, 3, sc, loc, (0, 0, idx * 0.6), mat, root, jitter=0.10, seed=sd)
    return _export(root, "tree_sakura_blossom")


def build_landmark_torii_gate():
    reset_scene()
    root = create_empty("landmark_torii_gate")
    vermilion = mat_hex("ToriiVermilion", "#C93322", 0.56)
    basalt = mat_hex("ToriiBasalt", "#232528", 0.80)
    gold = mat_hex("ToriiGold", "#C99E3F", 0.38, metallic=0.65)

    for side in (-1.0, 1.0):
        px = side * 2.35
        make_cylinder(f"Nemaki_{side}", 0.44, 1.1, 14, (px, 0, 0.55), (0, 0, 0), basalt, root, 0.03)
        # Slight inward lean (korobi) typical of authentic Shinto Torii
        make_cylinder(
            f"Hashira_{side}",
            0.34,
            7.4,
            16,
            (px * 0.96, 0, 4.1),
            (0, side * math.radians(3.5), 0),
            vermilion,
            root,
            0.02,
            smooth=True,
        )
    # Lower tie-beam (nuki) + wedges
    make_box("NukiBeam", (7.1, 0.30, 0.42), (0, 0, 6.0), (0, 0, 0), vermilion, root, 0.02)
    # Upper curved lintel (shimaki + dark kasagi cap)
    make_box("ShimakiCenter", (6.6, 0.52, 0.42), (0, 0, 7.65), (0, 0, 0), vermilion, root, 0.02)
    make_box("KasagiCenter", (7.0, 0.64, 0.28), (0, 0, 7.98), (0, 0, 0), basalt, root, 0.02)
    for side in (-1.0, 1.0):
        make_box("ShimakiWing", (1.65, 0.50, 0.38), (side * 3.85, 0, 7.82), (0, -side * 0.16, 0), vermilion, root, 0.02)
        make_box("KasagiWing", (1.80, 0.62, 0.26), (side * 3.92, 0, 8.15), (0, -side * 0.16, 0), basalt, root, 0.02)
    # Center nameplate (gakuzuka)
    make_box("GakuzukaFrame", (0.85, 0.38, 1.30), (0, 0, 6.82), (0, 0, 0), basalt, root, 0.02)
    make_box("GakuzukaPlate", (0.62, 0.41, 1.02), (0, 0, 6.82), (0, 0, 0), gold, root, 0.01)
    return _export(root, "landmark_torii_gate")


def build_landmark_japanese_pagoda():
    reset_scene()
    root = create_empty("landmark_japanese_pagoda")
    stone = mat_hex("PagodaStone", "#6B6B68", 0.85)
    vermilion = mat_hex("PagodaVermilion", "#B93022", 0.60)
    plaster = mat_hex("PagodaPlaster", "#EAE5D8", 0.82)
    roof_slate = mat_hex("PagodaRoofSlate", "#27313B", 0.68)
    bronze = mat_hex("PagodaBronze", "#A68740", 0.36, metallic=0.75)
    lantern = mat_hex("PagodaLantern", "#FFCA72", 0.40, emission_hex="#FFCA72", emission_strength=1.4)

    make_box("BasePlinth", (7.4, 7.4, 1.4), (0, 0, 0.7), (0, 0, 0), stone, root, 0.04)
    make_box("StepDeck", (6.5, 6.5, 0.5), (0, 0, 1.65), (0, 0, 0), vermilion, root, 0.03)

    z = 1.9
    for tier in range(5):
        s = 1.0 - tier * 0.13
        w = 4.2 * s
        h = 2.25 * (0.94 if tier > 0 else 1.05)
        make_box(f"Core_{tier}", (w, w, h), (0, 0, z + h * 0.5), (0, 0, 0), plaster, root, 0.02)
        make_box(f"Trim_{tier}", (w + 0.25, w + 0.25, 0.28), (0, 0, z + 0.14), (0, 0, 0), vermilion, root, 0.01)
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                make_cylinder(f"Pillar_{tier}_{sx}_{sy}", 0.14 * s, h, 8, (sx * w * 0.52, sy * w * 0.52, z + h * 0.5), (0, 0, 0), vermilion, root, 0.01)
        if tier < 3:
            make_box(f"Lantern_{tier}_F", (w * 0.42, w + 0.08, h * 0.42), (0, 0, z + h * 0.46), (0, 0, 0), lantern, root, 0.01)
            make_box(f"Lantern_{tier}_S", (w + 0.08, w * 0.42, h * 0.42), (0, 0, z + h * 0.46), (0, 0, 0), lantern, root, 0.01)

        roof_w = w + 2.9 * s
        roof_z = z + h
        # Steep square pyramidal tiled roof + upturned flared eaves
        make_cone(f"Roof_{tier}", roof_w * 0.72, 0.85 * s, 1.05 * s, 4, (0, 0, roof_z + 0.48 * s), (0, 0, math.pi * 0.25), roof_slate, root)
        make_box(f"Eave_{tier}", (roof_w * 1.04, roof_w * 1.04, 0.16), (0, 0, roof_z + 0.05), (0, 0, 0), roof_slate, root, 0.02)
        z = roof_z + 0.58 * s

    # Bronze sorin spire
    make_cylinder("SorinSpire", 0.13, 3.4, 10, (0, 0, z + 1.6), (0, 0, 0), bronze, root, 0.01)
    for r_i in range(4):
        make_cylinder(f"SorinRing_{r_i}", 0.26, 0.10, 12, (0, 0, z + 0.9 + r_i * 0.35), (0, 0, 0), bronze, root, 0.01)
    return _export(root, "landmark_japanese_pagoda")


# ---------------------------------------------------------------------------
# 2. Vietnam & Tropical: Palm Tree, Bamboo Grove, Vietnamese Stilt House
# ---------------------------------------------------------------------------


def build_tree_tropical_palm():
    reset_scene()
    root = create_empty("tree_tropical_palm")
    bark = mat_hex("PalmBark", "#6E523A", 0.88)
    frond_dark = mat_hex("PalmFrondDark", "#2A572A", 0.80)
    frond_sun = mat_hex("PalmFrondSun", "#4D7C39", 0.80)
    coco = mat_hex("Coconut", "#4B3222", 0.76)

    # Buried root flare to z=-1.2m so palms never float on coastal/dune slopes
    root_cone = make_cone("PalmRoot", 0.56, 0.34, 1.35, 10, (0.0, 0.0, -0.58), (0.0, 0.0, 0.0), bark, root)
    set_shading(root_cone, smooth=True)

    cx, cy, cz = 0.0, 0.0, 0.0
    for seg in range(9):
        t = seg / 8.0
        r_b = 0.34 * (1.0 - t * 0.48)
        r_t = 0.34 * (1.0 - (t + 1.0 / 8.0) * 0.48)
        h = 1.02
        tilt = 0.04 + t * 0.08
        nx = cx + math.sin(tilt) * h * 0.5
        nz = cz + math.cos(tilt) * h * 0.5
        seg_obj = make_cone(f"PalmSeg_{seg}", r_b, max(0.11, r_t), h * 1.08, 10, (nx, cy, nz), (0, tilt, 0), bark, root)
        set_shading(seg_obj, smooth=True)
        cx += math.sin(tilt) * h
        cz += math.cos(tilt) * h

    for ci in range(4):
        ang = ci * math.tau * 0.25 + 0.35
        make_icosphere(
            f"Coconut_{ci}",
            0.22,
            1,
            (1, 1, 1.15),
            (cx + math.cos(ang) * 0.26, cy + math.sin(ang) * 0.26, cz - 0.22),
            (0, 0, 0),
            coco,
            root,
        )

    # 14 graceful 5-segment tapering arching palm fronds (continuous organic curve)
    for fi in range(14):
        yaw = fi * (math.tau / 14.0) + (0.14 if fi % 2 else -0.06)
        arch_lift = 0.34 if fi % 3 == 0 else (0.52 if fi % 3 == 1 else 0.16)
        mat = frond_sun if fi % 2 == 0 else frond_dark
        fx, fy, fz = cx, cy, cz + 0.16
        seg_l = 0.88
        for step in range(5):
            pitch = -arch_lift + step * 0.26
            dir_x = math.cos(pitch) * math.cos(yaw)
            dir_y = math.cos(pitch) * math.sin(yaw)
            dir_z = -math.sin(pitch)
            mid = (fx + dir_x * seg_l * 0.5, fy + dir_y * seg_l * 0.5, fz + dir_z * seg_l * 0.5)
            w = 0.58 - step * 0.105
            make_box(
                f"Frond_{fi}_{step}",
                (seg_l * 1.08, max(0.14, w), 0.055),
                mid,
                (0.0, pitch, yaw),
                mat,
                root,
                0.012,
            )
            fx += dir_x * seg_l
            fy += dir_y * seg_l
            fz += dir_z * seg_l
    return _export(root, "tree_tropical_palm")


def build_tree_bamboo_grove():
    reset_scene()
    root = create_empty("tree_bamboo_grove")
    culm = mat_hex("BambooCulm", "#58823E", 0.72)
    leaf_a = mat_hex("BambooLeafDark", "#2A562C", 0.82)
    leaf_b = mat_hex("BambooLeafLight", "#4C7D3D", 0.82)

    stalks = [
        (0.0, 0.0, 8.6, 0.03, -0.02),
        (-0.55, 0.42, 7.8, -0.05, 0.04),
        (0.60, 0.35, 8.2, 0.04, 0.06),
        (-0.45, -0.58, 7.2, 0.06, -0.05),
        (0.48, -0.52, 7.6, -0.03, -0.06),
        (-0.95, -0.08, 6.4, -0.07, -0.02),
        (0.95, 0.05, 6.8, 0.07, 0.03),
        (0.10, 0.90, 6.9, 0.02, 0.07),
        (-0.12, -0.92, 6.5, -0.02, -0.07),
    ]
    for i, (sx, sy, h, rx, ry) in enumerate(stalks):
        make_cylinder(f"Culm_{i}", 0.10, h + 0.7, 10, (sx, sy, h * 0.5 - 0.35), (rx, ry, 0), culm, root, 0.005)
        for lj in range(3):
            lz = h * (0.64 + lj * 0.16)
            lx = sx + math.sin(ry) * lz * 0.7
            ly = sy - math.sin(rx) * lz * 0.7
            make_icosphere(
                f"BambooLeaf_{i}_{lj}",
                0.78 - lj * 0.10,
                2,
                (1.45, 1.35, 0.52),
                (lx, ly, lz),
                (0, 0, i * 0.8 + lj),
                leaf_a if (i + lj) % 2 == 0 else leaf_b,
                root,
                jitter=0.11,
                seed=30 + i * 5 + lj,
            )
    return _export(root, "tree_bamboo_grove")


def build_landmark_vietnam_stilt_house():
    reset_scene()
    root = create_empty("landmark_vietnam_stilt_house")
    wood = mat_hex("TeakWood", "#583B28", 0.82)
    wall = mat_hex("BambooWall", "#9E8458", 0.85)
    thatch = mat_hex("TerracottaThatch", "#9E5132", 0.86)
    win = mat_hex("WarmWindow", "#FFD37A", 0.45, emission_hex="#FFD37A", emission_strength=1.5)

    for px in (-2.4, 0.0, 2.4):
        for py in (-1.7, 1.7):
            make_cylinder(f"Post_{px}_{py}", 0.14, 2.3, 8, (px, py, 1.15), (0, 0, 0), wood, root, 0.01)
    make_box("Deck", (5.8, 4.4, 0.22), (0, 0, 2.25), (0, 0, 0), wood, root, 0.02)
    make_box("CabinBody", (4.5, 3.0, 2.3), (0, 0.25, 3.5), (0, 0, 0), wall, root, 0.02)
    # Front veranda railing + ladder
    make_box("VerandaRail", (5.6, 0.12, 0.65), (0, -2.05, 2.7), (0, 0, 0), wood, root, 0.01)
    make_box("FrontDoor", (0.95, 0.14, 1.75), (0.8, -1.26, 3.25), (0, 0, 0), wood, root, 0.01)
    make_box("WinFront", (1.25, 0.12, 0.85), (-1.1, -1.27, 3.65), (0, 0, 0), win, root, 0.01)
    make_box("Ladder", (0.75, 0.15, 2.55), (0.8, -2.65, 1.15), (0.45, 0, 0), wood, root, 0.01)
    make_prism_roof("StiltRoof", 5.2, 4.5, 2.1, overhang=0.65, thickness=0.20, location=(0, 0.05, 4.65), material=thatch, parent=root)
    return _export(root, "landmark_vietnam_stilt_house")


# ---------------------------------------------------------------------------
# 3. Scotland, Norway & Waterfall
# ---------------------------------------------------------------------------


def build_landmark_scottish_castle():
    reset_scene()
    root = create_empty("landmark_scottish_castle")
    stone = mat_hex("HighlandGranite", "#747169", 0.88)
    dark_stone = mat_hex("GraniteTrim", "#52504A", 0.88)
    slate = mat_hex("CastleSlate", "#2F3944", 0.72)
    win = mat_hex("CastleWindow", "#FFB85C", 0.45, emission_hex="#FFB85C", emission_strength=1.6)

    make_box("MainKeep", (8.2, 6.2, 10.5), (0, 0, 5.25), (0, 0, 0), stone, root, 0.04)
    make_box("WingWall", (12.2, 4.4, 6.5), (0, 0.4, 3.25), (0, 0, 0), stone, root, 0.04)
    # Battlements
    for bx in (-3.6, -1.8, 0.0, 1.8, 3.6):
        make_box(f"MerlonF_{bx}", (1.0, 0.5, 0.8), (bx, -2.9, 10.9), (0, 0, 0), dark_stone, root, 0.02)
        make_box(f"MerlonB_{bx}", (1.0, 0.5, 0.8), (bx, 2.9, 10.9), (0, 0, 0), dark_stone, root, 0.02)

    # Twin corner cylindrical turrets + conical slate spires
    for tx, ty, th in [(-4.4, -2.4, 12.2), (4.4, -2.4, 12.8), (-5.8, 1.4, 9.8)]:
        make_cylinder(f"Turret_{tx}_{ty}", 1.55, th, 14, (tx, ty, th * 0.5), (0, 0, 0), stone, root, 0.03)
        make_cone(f"Spire_{tx}_{ty}", 1.85, 0.10, 3.6, 14, (tx, ty, th + 1.8), (0, 0, 0), slate, root)

    for wx, wz in [(-1.8, 6.8), (1.8, 6.8), (0, 8.8), (-4.4, 8.8), (4.4, 9.2)]:
        make_box(f"SlitWin_{wx}_{wz}", (0.45, 0.35, 1.05), (wx, -3.02 if abs(wx) < 3 else -2.35, wz), (0, 0, 0), win, root, 0.01)
    make_box("GateArch", (1.6, 0.4, 2.6), (0, -3.02, 1.3), (0, 0, 0), dark_stone, root, 0.02)
    return _export(root, "landmark_scottish_castle")


def build_landmark_norway_rorbu():
    reset_scene()
    root = create_empty("landmark_norway_rorbu")
    falu_red = mat_hex("RorbuRed", "#A62E28", 0.78)
    trim_white = mat_hex("RorbuWhite", "#EFECE4", 0.72)
    slate = mat_hex("NordicSlate", "#282D34", 0.78)
    timber = mat_hex("PierTimber", "#5A4434", 0.86)
    win = mat_hex("RorbuWarmWin", "#FFC866", 0.40, emission_hex="#FFC866", emission_strength=1.8)

    for px in (-2.6, 0.0, 2.6):
        for py in (-2.2, 0.0, 2.2):
            make_cylinder(f"PierPile_{px}_{py}", 0.14, 1.7, 8, (px, py, 0.85), (0, 0, 0), timber, root, 0.01)
    make_box("PierDeck", (6.2, 5.4, 0.22), (0, 0, 1.65), (0, 0, 0), timber, root, 0.02)
    make_box("CabinWalls", (4.8, 3.6, 2.8), (0, 0.4, 3.15), (0, 0, 0), falu_red, root, 0.02)
    for cx in (-2.38, 2.38):
        for cy in (-1.38, 2.18):
            make_box(f"TrimCorner_{cx}_{cy}", (0.16, 0.16, 2.82), (cx, cy, 3.15), (0, 0, 0), trim_white, root, 0.01)
    for wx in (-1.3, 1.3):
        make_box(f"WinFrame_{wx}", (1.02, 0.12, 1.08), (wx, -1.42, 3.25), (0, 0, 0), trim_white, root, 0.01)
        make_box(f"WinGlow_{wx}", (0.82, 0.15, 0.88), (wx, -1.43, 3.25), (0, 0, 0), win, root, 0.01)
    make_prism_roof("RorbuRoof", 4.9, 3.8, 2.15, overhang=0.35, thickness=0.18, location=(0, 0.4, 4.55), material=slate, parent=root)
    return _export(root, "landmark_norway_rorbu")


def build_landmark_waterfall_cascade():
    reset_scene()
    root = create_empty("landmark_waterfall_cascade")
    foam = mat_hex("WaterfallFoam", "#E4F2F6", 0.74)
    cyan = mat_hex("WaterfallStream", "#8DC8DA", 0.42)

    # Multi-ribbon stepped vertical waterfall curtain (~26m height)
    for i, (ox, oz, w, h, mat) in enumerate([
        (0.0, 13.0, 5.6, 25.5, foam),
        (-1.6, 11.5, 2.2, 22.0, cyan),
        (1.8, 12.0, 2.4, 23.0, cyan),
        (0.2, 15.0, 3.2, 21.0, foam),
    ]):
        mesh = bpy.data.meshes.new(f"CascadeRibbon_{i}")
        bm = bmesh.new()
        nx, nz = 6, 18
        grid = []
        for iz in range(nz + 1):
            tz = iz / nz
            z_cur = tz * h
            y_cur = -1.8 * math.sin(tz * math.pi * 0.5) - 0.35 * math.sin(tz * 12.0 + i)
            row = []
            for ix in range(nx + 1):
                tx = (ix / nx) - 0.5
                x_cur = ox + tx * w * (0.75 + 0.35 * (1.0 - tz))
                row.append(bm.verts.new((x_cur, y_cur, z_cur)))
            grid.append(row)
        for iz in range(nz):
            for ix in range(nx):
                bm.faces.new((grid[iz][ix], grid[iz][ix + 1], grid[iz + 1][ix + 1], grid[iz + 1][ix]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(f"CascadeRibbon_{i}", mesh)
        bpy.context.collection.objects.link(obj)
        obj.parent = root
        assign_material(obj, mat)
        set_shading(obj, smooth=True)

    # Frothy plunge-pool mist cluster at base Z=0
    for mi in range(7):
        ang = mi * (math.tau / 7.0)
        make_icosphere(
            f"SplashMist_{mi}",
            1.45,
            2,
            (1.4, 1.1, 0.55),
            (math.cos(ang) * 2.2, -1.6 + math.sin(ang) * 1.1, 0.65),
            (0, 0, ang),
            foam,
            root,
            jitter=0.22,
            seed=80 + mi,
        )
    return _export(root, "landmark_waterfall_cascade")


# ---------------------------------------------------------------------------
# 4. USA Grand Canyon: Saguaro Cactus & Red-Sandstone Butte Mesa
# ---------------------------------------------------------------------------


def build_tree_saguaro_cactus():
    reset_scene()
    root = create_empty("tree_saguaro_cactus")
    cactus = mat_hex("SaguaroGreen", "#4B6E43", 0.80)
    rock = mat_hex("DesertRock", "#A85634", 0.88)

    make_cylinder("Trunk", 0.42, 5.4, 12, (0, 0, 2.7), (0, 0, 0), cactus, root, 0.08)
    make_icosphere("TrunkCap", 0.42, 2, (1, 1, 0.9), (0, 0, 5.4), (0, 0, 0), cactus, root)
    for idx, (side, hz, arm_h, yaw) in enumerate([(-1.0, 2.3, 2.1, 0.1), (1.0, 3.0, 1.8, -0.25), (1.0, 2.0, 1.4, 1.2)]):
        bx = side * 0.65 * math.cos(yaw)
        by = side * 0.65 * math.sin(yaw)
        make_box(f"ArmHoriz_{idx}", (1.15, 0.46, 0.46), (bx, by, hz), (0, 0, yaw), cactus, root, 0.14)
        ax = side * 1.15 * math.cos(yaw)
        ay = side * 1.15 * math.sin(yaw)
        make_cylinder(f"ArmVert_{idx}", 0.25, arm_h, 10, (ax, ay, hz + arm_h * 0.5), (0, 0, 0), cactus, root, 0.06)
        make_icosphere(f"ArmCap_{idx}", 0.25, 1, (1, 1, 0.9), (ax, ay, hz + arm_h), (0, 0, 0), cactus, root)
    make_icosphere("BaseRock", 0.65, 1, (1.4, 1.2, 0.5), (0.35, -0.2, 0.2), (0, 0, 0.5), rock, root, jitter=0.22, seed=91)
    return _export(root, "tree_saguaro_cactus")


def build_landmark_butte_mesa():
    reset_scene()
    root = create_empty("landmark_butte_mesa")
    talus_sand = mat_hex("MesaTalus", "#7A4C38", 0.92)
    mid_sand = mat_hex("MesaShelf", "#A65E3F", 0.90)
    cliff_sand = mat_hex("MesaCliff", "#8E4A32", 0.90)
    cap_sand = mat_hex("MesaCap", "#C69265", 0.88)

    def _make_faceted_tier(
        name: str,
        rings: list[tuple[float, float]],
        n_sides: int,
        seed_val: int,
        mat: bpy.types.Material,
        xy_offset: tuple[float, float] = (0.0, 0.0),
        stretch: tuple[float, float] = (1.18, 0.86),
    ):
        bm = bmesh.new()
        ox, oy = xy_offset
        sx, sy = stretch
        ring_verts: list[list[bmesh.types.BMVert]] = []
        for rz, r_base in rings:
            verts_r: list[bmesh.types.BMVert] = []
            for i in range(n_sides):
                ang = (i / float(n_sides)) * math.tau
                flute = (
                    1.0
                    + 0.14 * math.sin(ang * 3.0 + seed_val * 0.7)
                    + 0.09 * math.cos(ang * 5.0 - seed_val * 1.1)
                    + 0.06 * math.sin(ang * 7.0 + rz * 0.12)
                )
                rr = r_base * flute
                verts_r.append(bm.verts.new((ox + math.cos(ang) * rr * sx, oy + math.sin(ang) * rr * sy, rz)))
            ring_verts.append(verts_r)
        for k in range(len(ring_verts) - 1):
            r0 = ring_verts[k]
            r1 = ring_verts[k + 1]
            for i in range(n_sides):
                ni = (i + 1) % n_sides
                f = bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
                f.smooth = False
        top_f = bm.faces.new(ring_verts[-1])
        top_f.smooth = False
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new(f"{name}_Mesh")
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        assign_material(obj, mat)
        obj.parent = root
        return obj

    # Deeply buried talus apron (z=-24m..+4.5m) + stepped angular sandstone ledges & flat caprock
    _make_faceted_tier("TalusFoundation", [(-24.0, 22.0), (-12.0, 17.5), (0.0, 14.0), (4.5, 12.2)], 18, 11, talus_sand)
    _make_faceted_tier("LowerSandstoneShelf", [(3.5, 12.5), (6.0, 10.6), (8.2, 9.4)], 16, 23, mid_sand)
    _make_faceted_tier("MainMesaCliff", [(7.6, 9.2), (12.0, 8.5), (16.4, 7.9)], 16, 37, cliff_sand)
    _make_faceted_tier("MesaCaprock", [(15.8, 8.3), (18.6, 7.5)], 16, 49, cap_sand, xy_offset=(-0.2, 0.2))
    # Asymmetric Monument Valley "Mitten" thumb spire rooted down to z=-16m
    _make_faceted_tier(
        "MittenThumbShaft",
        [(-16.0, 5.2), (-4.0, 4.1), (4.0, 3.2), (11.5, 2.5)],
        12,
        61,
        cliff_sand,
        xy_offset=(8.4, -2.6),
        stretch=(0.95, 0.90),
    )
    _make_faceted_tier(
        "MittenThumbCap",
        [(11.2, 2.7), (14.2, 2.1)],
        12,
        61,
        cap_sand,
        xy_offset=(8.4, -2.6),
        stretch=(0.95, 0.90),
    )
    return _export(root, "landmark_butte_mesa")


# ---------------------------------------------------------------------------
# 5. Italy & Greece: Cypress, Amalfi Villa, Santorini Blue Dome, Windmill
# ---------------------------------------------------------------------------


def build_tree_mediterranean_cypress():
    reset_scene()
    root = create_empty("tree_mediterranean_cypress")
    bark = mat_hex("CypressBark", "#4D3B2C", 0.86)
    f1 = mat_hex("CypressDark", "#203E26", 0.86)
    f2 = mat_hex("CypressMid", "#305532", 0.86)

    make_cylinder("Trunk", 0.24, 2.2, 8, (0, 0, 1.1), (0, 0, 0), bark, root, 0.02)
    for idx, (z, r1, r2, h, mat) in enumerate([
        (3.6, 1.05, 0.85, 3.8, f1),
        (6.4, 0.96, 0.65, 3.6, f2),
        (8.9, 0.72, 0.35, 3.2, f1),
        (10.8, 0.40, 0.04, 2.4, f2),
    ]):
        make_cone(f"FlameTier_{idx}", r1, r2, h, 18, (0, 0, z), (0, 0, idx * 0.5), mat, root, jitter=0.09, seed=50 + idx)
    return _export(root, "tree_mediterranean_cypress")


def build_landmark_amalfi_villa():
    reset_scene()
    root = create_empty("landmark_amalfi_villa")
    peach = mat_hex("AmalfiPeach", "#DF9B76", 0.82)
    lemon = mat_hex("AmalfiLemon", "#E5C272", 0.82)
    cream = mat_hex("AmalfiCream", "#EFE4CE", 0.82)
    plinth_stone = mat_hex("AmalfiStonePlinth", "#B8AC96", 0.88)
    coping_stone = mat_hex("AmalfiStoneCoping", "#D5CBB7", 0.84)
    tile = mat_hex("TerraRoof", "#A94832", 0.78)
    win = mat_hex("VillaWin", "#FFD47A", 0.42, emission_hex="#FFD47A", emission_strength=1.2)

    plinths = [
        ("MainPlinth", (0.0, 0.0, -3.70), (5.52, 4.52, 7.50)),
        ("UpperPlinth", (-1.5, 0.8, -3.70), (3.92, 3.72, 7.50)),
        ("TerrPlinth", (2.4, -0.8, -3.70), (3.52, 3.32, 7.50)),
    ]
    for pname, ploc, psz in plinths:
        make_box(pname, psz, ploc, (0, 0, 0), plinth_stone, root, 0.04)
        make_box(f"{pname}_Coping", (psz[0] + 0.16, psz[1] + 0.16, 0.22), (ploc[0], ploc[1], 0.04), (0, 0, 0), coping_stone, root, 0.03)

    blocks = [
        ("MainVilla", (0.0, 0.0, 2.4), (5.4, 4.4, 4.8), peach),
        ("UpperWing", (-1.5, 0.8, 3.55), (3.8, 3.6, 7.1), lemon),
        ("TerraceBlock", (2.4, -0.8, 1.8), (3.4, 3.2, 3.6), cream),
    ]
    for name, loc, sz, mat in blocks:
        make_box(name, sz, loc, (0, 0, 0), mat, root, 0.03)
    make_prism_roof("MainRoof", 5.5, 4.5, 1.25, 0.25, 0.14, (0, 0, 4.8), tile, root)
    make_prism_roof("UpperRoof", 3.9, 3.7, 1.10, 0.22, 0.14, (-1.5, 0.8, 7.1), tile, root)
    make_prism_roof("TerrRoof", 3.5, 3.3, 0.95, 0.20, 0.14, (2.4, -0.8, 3.6), tile, root)
    for wx, wy, wz in [(-1.2, -2.22, 3.0), (1.0, -2.22, 3.0), (-1.6, -1.02, 5.7), (2.4, -2.42, 2.3)]:
        make_box(f"VWin_{wx}_{wz}", (0.72, 0.12, 1.05), (wx, wy, wz), (0, 0, 0), win, root, 0.01)
    return _export(root, "landmark_amalfi_villa")


def build_landmark_santorini_dome():
    reset_scene()
    root = create_empty("landmark_santorini_dome")
    white = mat_hex("CycladicWhite", "#F4F3EE", 0.82)
    aegean_blue = mat_hex("AegeanCobalt", "#1F5FA8", 0.56)
    win = mat_hex("SantoriniWin", "#FFE099", 0.45, emission_hex="#FFE099", emission_strength=1.1)

    make_box("LowerBlock", (6.8, 5.6, 3.6), (0, 0, 1.8), (0, 0, 0), white, root, 0.04)
    make_box("UpperChurch", (4.8, 4.8, 3.2), (-0.4, 0.2, 5.2), (0, 0, 0), white, root, 0.04)
    make_cylinder("DomeDrum", 2.05, 1.25, 18, (-0.4, 0.2, 7.3), (0, 0, 0), white, root, 0.02, smooth=True)
    make_icosphere("CobaltDome", 2.08, 3, (1.0, 1.0, 0.88), (-0.4, 0.2, 7.85), (0, 0, 0), aegean_blue, root)
    make_cylinder("CrossBase", 0.12, 0.9, 8, (-0.4, 0.2, 9.85), (0, 0, 0), white, root, 0.01)
    make_box("BellWall", (2.2, 0.48, 2.2), (2.2, -1.8, 4.7), (0, 0, 0), white, root, 0.03)
    make_box("BlueDoor", (1.05, 0.18, 1.85), (-0.4, -2.82, 1.15), (0, 0, 0), aegean_blue, root, 0.01)
    make_box("BlueShutter", (0.85, 0.16, 1.10), (1.7, -2.82, 2.2), (0, 0, 0), aegean_blue, root, 0.01)
    make_box("WinWarm", (0.72, 0.16, 0.95), (-2.1, -2.82, 2.2), (0, 0, 0), win, root, 0.01)
    return _export(root, "landmark_santorini_dome")


def build_landmark_greek_windmill():
    reset_scene()
    root = create_empty("landmark_greek_windmill")
    white = mat_hex("WindmillWhite", "#F4F3EE", 0.82)
    thatch = mat_hex("WindmillThatch", "#B0854A", 0.88)
    wood = mat_hex("SailWood", "#6B4C35", 0.80)
    cloth = mat_hex("SailCloth", "#FAF4E4", 0.85)
    blue = mat_hex("DoorBlue", "#2263AA", 0.60)

    make_cone("Tower", 2.55, 2.05, 7.4, 16, (0, 0, 3.7), (0, 0, 0), white, root)
    make_cone("ThatchRoof", 2.25, 0.08, 2.6, 16, (0, 0, 8.7), (0, 0, 0), thatch, root)
    make_box("BlueDoor", (0.95, 0.4, 1.9), (0, -2.35, 0.95), (0, 0, 0), blue, root, 0.02)
    make_cylinder("Axle", 0.22, 1.6, 10, (0, -2.35, 6.8), (math.pi * 0.5, 0, 0), wood, root, 0.01)
    for si in range(8):
        ang = si * (math.tau / 8.0)
        sx = math.cos(ang) * 2.1
        sz = 6.8 + math.sin(ang) * 2.1
        make_box(f"Spoke_{si}", (4.2, 0.12, 0.14), (sx, -3.05, sz), (0, -ang, 0), wood, root, 0.01)
        make_box(f"Sail_{si}", (3.2, 0.05, 0.65), (math.cos(ang) * 2.35, -3.12, 6.8 + math.sin(ang) * 2.35), (0, -ang, 0), cloth, root, 0.005)
    return _export(root, "landmark_greek_windmill")


# ---------------------------------------------------------------------------
# 6. Egypt, China Guilin & Peru Inca
# ---------------------------------------------------------------------------


def build_landmark_pyramid_giza():
    reset_scene()
    root = create_empty("landmark_pyramid_giza")
    limestone = mat_hex("GizaLimestone", "#D7B57A", 0.90)
    strata = mat_hex("GizaStrata", "#BA9256", 0.92)
    capstone = mat_hex("GizaCapstone", "#EFE0B8", 0.76)

    # True 51.8-deg monumental Giza Pyramid (~52m base x ~33m tall) + subtle weathered limestone courses
    base_half = 26.0
    total_h = 33.0
    core_r1 = base_half * math.sqrt(2.0)  # 36.77m circumradius -> 52m side width
    core_r2 = 2.2
    make_cone("PyramidCore", core_r1, core_r2, total_h, 4, (0, 0, total_h * 0.5), (0, 0, math.pi * 0.25), limestone, root)

    # 12 subtle thin weathered limestone courses along slope for authentic painterly light/shadow bands
    for s_i in range(12):
        cz = (s_i + 0.5) * (total_h / 13.0)
        frac = 1.0 - (cz / total_h) * (1.0 - (core_r2 / core_r1))
        w = base_half * 2.0 * frac + 0.34
        make_box(f"Course_{s_i:02d}", (w, w, 0.38), (0, 0, cz), (0, 0, 0), strata, root, 0.04)

    # Deep buried sandstone plinth so pyramid anchors seamlessly on dunes or slopes
    make_box("BasePlinth", (58.0, 58.0, 14.0), (0, 0, -6.9), (0, 0, 0), strata, root, 0.08)
    make_cone("ApexCap", core_r2, 0.08, 2.5, 4, (0, 0, total_h + 1.2), (0, 0, math.pi * 0.25), capstone, root)
    return _export(root, "landmark_pyramid_giza")


def build_landmark_desert_kasbah():
    reset_scene()
    root = create_empty("landmark_desert_kasbah")
    ochre = mat_hex("KasbahClay", "#C58C56", 0.90)
    dark_clay = mat_hex("KasbahTrim", "#9B683D", 0.90)
    timber = mat_hex("KasbahTimber", "#5A3D28", 0.88)
    door_dark = mat_hex("KasbahDoor", "#2B1E16", 0.90)
    win = mat_hex("KasbahWin", "#FFB85E", 0.45, emission_hex="#FFB85E", emission_strength=1.35)

    make_box("FortCore", (8.8, 7.6, 7.2), (0, 0, 3.6), (0, 0, 0), ochre, root, 0.04)
    make_box("FortPlinth", (9.4, 8.2, 8.6), (0, 0, -4.2), (0, 0, 0), dark_clay, root, 0.04)
    make_box("RoofTerrace", (8.2, 7.0, 0.3), (0, 0, 7.25), (0, 0, 0), dark_clay, root, 0.02)

    for tx in (-4.4, 4.4):
        for ty in (-3.8, 3.8):
            make_cone(f"CornerTower_{tx}_{ty}", 1.55, 1.18, 11.2, 4, (tx, ty, 5.6), (0, 0, math.pi * 0.25), ochre, root)
            make_cone(f"TowerPlinth_{tx}_{ty}", 1.78, 1.55, 8.6, 4, (tx, ty, -4.2), (0, 0, math.pi * 0.25), dark_clay, root)
            make_box(f"TowerCrown_{tx}_{ty}", (2.15, 2.15, 0.72), (tx, ty, 11.4), (0, 0, 0), dark_clay, root, 0.02)

    # Crenelated parapet merlons along front & back roofline
    for mx in (-2.4, -0.8, 0.8, 2.4):
        for sy, mtag in ((-3.65, "F"), (3.65, "B")):
            make_box(f"Merlon_{mtag}_{mx}", (0.72, 0.42, 0.78), (mx, sy, 7.55), (0, 0, 0), ochre, root, 0.02)

    # Protruding Sahara timber roof joists along upper earthen wall
    for jx in (-2.8, -1.7, -0.6, 0.6, 1.7, 2.8):
        for sy, jtag in ((-3.88, "F"), (3.88, "B")):
            make_cylinder(f"Beam_{jtag}_{jx}", 0.11, 0.65, 6, (jx, sy, 6.2), (math.pi * 0.5, 0, 0), timber, root, 0.01)

    make_box("EntryArchFrame", (2.1, 0.50, 3.1), (0, -3.84, 1.55), (0, 0, 0), dark_clay, root, 0.03)
    make_box("EntryRecess", (1.45, 0.30, 2.55), (0, -3.96, 1.28), (0, 0, 0), door_dark, root, 0.02)
    for wx in (-2.1, 2.1):
        make_box(f"KWin_{wx}", (0.58, 0.22, 0.88), (wx, -3.82, 5.1), (0, 0, 0), win, root, 0.01)
    return _export(root, "landmark_desert_kasbah")


def build_landmark_chinese_pavilion():
    reset_scene()
    root = create_empty("landmark_chinese_pavilion")
    stone = mat_hex("PavilionStone", "#848279", 0.86)
    red_lacquer = mat_hex("PavilionRed", "#B52B23", 0.56)
    jade_tile = mat_hex("PavilionJadeTile", "#27473C", 0.68)
    gold = mat_hex("PavilionGold", "#D1A33C", 0.36, metallic=0.7)

    make_cylinder("StonePlatform", 4.1, 1.2, 6, (0, 0, 0.6), (0, 0, 0), stone, root, 0.03)
    for pi in range(6):
        ang = pi * (math.tau / 6.0)
        px = math.cos(ang) * 2.9
        py = math.sin(ang) * 2.9
        make_cylinder(f"Pillar_{pi}", 0.18, 3.8, 10, (px, py, 3.1), (0, 0, 0), red_lacquer, root, 0.01)
    make_cylinder("Balustrade", 3.1, 0.55, 6, (0, 0, 1.55), (0, 0, 0), red_lacquer, root, 0.02)
    make_cone("RoofLow", 5.2, 3.0, 1.4, 6, (0, 0, 5.5), (0, 0, 0), jade_tile, root)
    make_cylinder("UpperDrum", 2.3, 1.3, 6, (0, 0, 6.7), (0, 0, 0), red_lacquer, root, 0.02)
    make_cone("RoofHigh", 3.9, 0.2, 1.85, 6, (0, 0, 8.1), (0, 0, 0), jade_tile, root)
    make_icosphere("Finial", 0.34, 2, (0.85, 0.85, 1.45), (0, 0, 9.25), (0, 0, 0), gold, root)
    return _export(root, "landmark_chinese_pavilion")


def build_landmark_inca_terrace_ruin():
    reset_scene()
    root = create_empty("landmark_inca_terrace_ruin")
    ashlar = mat_hex("IncaAshlar", "#8A877B", 0.88)
    turf = mat_hex("AndesTurf", "#466E3A", 0.88)
    thatch = mat_hex("IncaThatch", "#9E824D", 0.88)
    door_dark = mat_hex("TrapDoor", "#262520", 0.90)

    for ti, (w, d, h, z) in enumerate([(13.0, 8.0, 1.6, 0.8), (10.5, 6.4, 1.5, 2.35), (8.0, 5.0, 1.4, 3.8)]):
        make_box(f"TerraceStone_{ti}", (w, d, h), (0, 0.5 * ti, z), (0, 0, 0), ashlar, root, 0.04)
        make_box(f"TerraceTurf_{ti}", (w - 0.3, d - 0.3, 0.24), (0, 0.5 * ti, z + h * 0.5 + 0.08), (0, 0, 0), turf, root, 0.02)

    make_box("TempleHut", (4.6, 3.2, 2.4), (0, 1.0, 5.8), (0, 0, 0), ashlar, root, 0.04)
    make_box("TempleDoor", (0.95, 0.20, 1.75), (0, -0.62, 5.48), (0, 0, 0), door_dark, root, 0.02)
    make_prism_roof("TempleRoof", 4.9, 3.5, 1.55, 0.32, 0.16, (0, 1.0, 7.0), thatch, root)
    return _export(root, "landmark_inca_terrace_ruin")


# ---------------------------------------------------------------------------
# 7. World Storytelling Props (Boats, Rail Crossing Gate, Desert Station)
# ---------------------------------------------------------------------------


def build_prop_felucca_sailboat():
    reset_scene()
    root = create_empty("prop_felucca_sailboat")
    hull_wood = mat_hex("FeluccaWood", "#4E3422", 0.84)
    deck_wood = mat_hex("FeluccaDeck", "#7D593A", 0.86)
    mast_wood = mat_hex("FeluccaMast", "#5D422A", 0.82)
    sail_cream = mat_hex("FeluccaSail", "#F3ECDC", 0.86)

    # Tapered Nile felucca wooden hull (~6.2m long x 1.9m beam, waterline at z=0.0)
    make_box("HullMid", (3.4, 1.85, 0.85), (0.0, 0.0, 0.12), (0, 0, 0), hull_wood, root, 0.08)
    make_cone("HullBow", 0.92, 0.10, 1.85, 6, (2.45, 0.0, 0.28), (0.0, math.pi * 0.5 - 0.14, 0.0), hull_wood, root)
    make_cone("HullStern", 0.90, 0.16, 1.55, 6, (-2.30, 0.0, 0.22), (0.0, -math.pi * 0.5 + 0.10, 0.0), hull_wood, root)
    make_box("Deck", (3.2, 1.55, 0.10), (0.0, 0.0, 0.52), (0, 0, 0), deck_wood, root, 0.02)
    for bx in (-0.8, 0.0, 0.8):
        make_box(f"Bench_{bx}", (0.36, 1.48, 0.12), (bx, 0.0, 0.62), (0, 0, 0), deck_wood, root, 0.02)

    # Vertical mast + sweeping diagonal lateen yard spar aligned along sail luff (A -> B)
    mast = make_cylinder("Mast", 0.085, 5.6, 10, (0.25, 0.0, 3.25), (0.0, -0.05, 0.0), mast_wood, root, 0.01, smooth=True)
    set_shading(mast, smooth=True)
    pt_tack = Vector((-2.40, 0.04, 1.95))
    pt_peak = Vector((2.25, 0.04, 6.85))
    pt_clew = Vector((1.85, 0.04, 1.08))
    spar_vec = pt_peak - pt_tack
    spar_mid = (pt_tack + pt_peak) * 0.5
    spar_pitch = math.atan2(spar_vec.x, spar_vec.z)
    yard = make_cylinder(
        "LateenYard",
        0.065,
        spar_vec.length + 0.35,
        10,
        (spar_mid.x, spar_mid.y, spar_mid.z),
        (0.0, spar_pitch, 0.0),
        mast_wood,
        root,
        0.01,
        smooth=True,
    )
    set_shading(yard, smooth=True)

    # Smooth wind-billowed triangular lateen sail mesh (tack -> luff peak / foot clew)
    bm = bmesh.new()
    nu, nv = 10, 8
    v_tack = bm.verts.new(pt_tack)
    cols: list[list[bmesh.types.BMVert]] = []
    for iu in range(1, nu + 1):
        u = iu / float(nu)
        col_verts: list[bmesh.types.BMVert] = []
        foot_pt = pt_tack.lerp(pt_clew, u)
        luff_pt = pt_tack.lerp(pt_peak, u)
        for iv in range(nv + 1):
            v = iv / float(nv)
            p = foot_pt.lerp(luff_pt, v)
            camber = 0.42 * math.sin(u * math.pi) * math.sin(v * math.pi)
            col_verts.append(bm.verts.new((p.x, p.y + camber, p.z)))
        cols.append(col_verts)

    for iv in range(nv):
        bm.faces.new((v_tack, cols[0][iv], cols[0][iv + 1]))
    for iu in range(len(cols) - 1):
        c0 = cols[iu]
        c1 = cols[iu + 1]
        for iv in range(nv):
            bm.faces.new((c0[iv], c1[iv], c1[iv + 1], c0[iv + 1]))

    bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=0.045)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        f.smooth = True

    sail_mesh = bpy.data.meshes.new("FeluccaLateenSailMesh")
    bm.to_mesh(sail_mesh)
    bm.free()
    sail_obj = bpy.data.objects.new("FeluccaLateenSail", sail_mesh)
    bpy.context.scene.collection.objects.link(sail_obj)
    assign_material(sail_obj, sail_cream)
    sail_obj.parent = root
    return _export(root, "prop_felucca_sailboat")


def build_prop_wooden_sampan_boat():
    reset_scene()
    root = create_empty("prop_wooden_sampan_boat")
    teak = mat_hex("SampanTeak", "#463020", 0.86)
    bamboo_canopy = mat_hex("SampanCanopy", "#9C7C4C", 0.88)
    lantern_glow = mat_hex("SampanLantern", "#FFB95A", 0.40, emission_hex="#FFB95A", emission_strength=2.1)

    # Upturned wooden river sampan (~5.4m long, waterline z=0.0)
    make_box("HullBody", (3.2, 1.48, 0.72), (0.0, 0.0, 0.10), (0, 0, 0), teak, root, 0.06)
    make_cone("SampanBow", 0.72, 0.08, 1.55, 6, (2.22, 0.0, 0.28), (0.0, math.pi * 0.5 - 0.20, 0.0), teak, root)
    make_cone("SampanStern", 0.70, 0.10, 1.40, 6, (-2.12, 0.0, 0.24), (0.0, -math.pi * 0.5 + 0.16, 0.0), teak, root)

    # Arched woven bamboo tunnel canopy over mid-deck
    canopy = make_cylinder("BambooCanopy", 0.82, 2.05, 14, (-0.15, 0.0, 0.62), (0.0, math.pi * 0.5, 0.0), bamboo_canopy, root, 0.02, smooth=True)
    set_shading(canopy, smooth=True)
    make_cylinder("CanopyRimF", 0.85, 0.12, 14, (0.88, 0.0, 0.62), (0.0, math.pi * 0.5, 0.0), teak, root, 0.01, smooth=True)
    make_cylinder("CanopyRimB", 0.85, 0.12, 14, (-1.18, 0.0, 0.62), (0.0, math.pi * 0.5, 0.0), teak, root, 0.01, smooth=True)

    # Steering oar + warm bow lantern
    make_cylinder("SteeringOar", 0.045, 3.2, 8, (-2.1, 0.55, 0.58), (0.28, 0.55, 0.18), teak, root, 0.005)
    make_cylinder("LanternHook", 0.03, 0.95, 6, (2.25, 0.0, 0.95), (0.0, 0.18, 0.0), teak, root, 0.005)
    make_icosphere("BowLantern", 0.16, 2, (0.85, 0.85, 1.25), (2.38, 0.0, 1.28), (0, 0, 0), lantern_glow, root)
    return _export(root, "prop_wooden_sampan_boat")


def build_prop_rail_crossing_gate():
    reset_scene()
    root = create_empty("prop_rail_crossing_gate")
    concrete = mat_hex("GateBase", "#8B877E", 0.90)
    post_white = mat_hex("GateWhite", "#EAE6DC", 0.72)
    stripe_red = mat_hex("GateRed", "#BA3228", 0.66)
    iron_dark = mat_hex("GateIron", "#2C2E30", 0.68, metallic=0.35)
    lamp_red = mat_hex("GateLampRed", "#FF3E2E", 0.35, emission_hex="#FF3E2E", emission_strength=2.4)

    # Concrete footing buried down to z=-0.6m
    make_box("BasePlinth", (0.72, 0.72, 0.95), (0.0, 0.0, -0.18), (0, 0, 0), concrete, root, 0.03)
    make_cylinder("MainPost", 0.095, 3.2, 12, (0.0, 0.0, 1.85), (0, 0, 0), iron_dark, root, 0.01, smooth=True)
    make_box("SwitchBox", (0.34, 0.28, 0.52), (0.0, 0.16, 1.15), (0, 0, 0), iron_dark, root, 0.02)

    # X-shaped railway crossbuck & twin red warning lamps
    make_box("CrossbuckA", (1.28, 0.06, 0.18), (0.0, -0.10, 3.05), (0, 0.62, 0), post_white, root, 0.01)
    make_box("CrossbuckB", (1.28, 0.06, 0.18), (0.0, -0.10, 3.05), (0, -0.62, 0), post_white, root, 0.01)
    make_box("LampCrossArm", (0.95, 0.08, 0.09), (0.0, -0.08, 2.38), (0, 0, 0), iron_dark, root, 0.01)
    for lx in (-0.38, 0.38):
        make_cylinder(f"LampHood_{lx}", 0.14, 0.16, 12, (lx, -0.12, 2.38), (math.pi * 0.5, 0, 0), iron_dark, root, 0.01)
        make_icosphere(f"LampLens_{lx}", 0.10, 1, (1.0, 0.6, 1.0), (lx, -0.20, 2.38), (0, 0, 0), lamp_red, root)

    # Red/white striped barrier arm raised gently at 22 degrees
    arm_tilt = -0.38
    for bi in range(6):
        dist = 0.45 + bi * 0.68
        ax = math.cos(arm_tilt) * dist
        az = 1.05 - math.sin(arm_tilt) * dist
        mat = stripe_red if bi % 2 == 0 else post_white
        make_box(f"BarrierSeg_{bi}", (0.68, 0.08, 0.12), (ax, -0.15, az), (0.0, arm_tilt, 0.0), mat, root, 0.008)
    make_box("Counterweight", (0.45, 0.16, 0.24), (-0.42, -0.15, 0.90), (0.0, arm_tilt, 0.0), iron_dark, root, 0.02)
    return _export(root, "prop_rail_crossing_gate")


def build_prop_desert_station_arch():
    reset_scene()
    root = create_empty("prop_desert_station_arch")
    sandstone = mat_hex("DesertStnWall", "#D8B47E", 0.88)
    ochre_trim = mat_hex("DesertStnTrim", "#B1834C", 0.90)
    dome_cream = mat_hex("DesertStnDome", "#E9D9B8", 0.84)
    arch_glow = mat_hex("DesertStnGlow", "#FFBD63", 0.45, emission_hex="#FFBD63", emission_strength=1.25)
    brass = mat_hex("DesertStnBrass", "#B68C3E", 0.42, metallic=0.65)

    # Main station pavilion + deep foundation plinth down to z=-4.8m
    make_box("StationPlinth", (13.4, 5.6, 4.8), (0.0, 0.0, -2.35), (0, 0, 0), ochre_trim, root, 0.04)
    make_box("StationMain", (12.8, 5.0, 4.4), (0.0, 0.0, 2.2), (0, 0, 0), sandstone, root, 0.05)
    make_box("UpperCornice", (13.3, 5.4, 0.42), (0.0, 0.0, 4.48), (0, 0, 0), ochre_trim, root, 0.03)
    make_box("CanopyRoof", (13.2, 6.2, 0.26), (0.0, -0.35, 3.82), (0, 0, 0), ochre_trim, root, 0.02)

    # 3 Arched trackside colonnade bays facing tracks (-Y)
    for px in (-5.6, -2.1, 2.1, 5.6):
        make_box(f"ArcadePier_{px}", (0.68, 0.72, 3.8), (px, -2.85, 1.9), (0, 0, 0), sandstone, root, 0.03)
    for bay_x in (-3.85, 0.0, 3.85):
        make_box(f"ArchGlow_{bay_x}", (2.4, 0.24, 2.7), (bay_x, -2.42, 1.45), (0, 0, 0), arch_glow, root, 0.02)
        make_box(f"ArchHeader_{bay_x}", (3.2, 0.52, 0.65), (bay_x, -2.82, 3.38), (0, 0, 0), ochre_trim, root, 0.02)

    # Central shallow ribbed dome + brass crescent finial
    dome = make_icosphere("CentralDome", 2.55, 3, (1.05, 0.95, 0.78), (0.0, 0.2, 4.55), (0, 0, 0), dome_cream, root)
    set_shading(dome, smooth=True)
    make_cylinder("DomeDrum", 2.65, 0.85, 16, (0.0, 0.2, 4.78), (0, 0, 0), sandstone, root, 0.02, smooth=True)
    make_cylinder("FinialSpire", 0.08, 1.15, 8, (0.0, 0.2, 6.85), (0, 0, 0), brass, root, 0.01, smooth=True)

    # Crenelated parapet merlons + twin hanging brass veranda lanterns
    for mx in (-5.4, -4.0, -2.6, 2.6, 4.0, 5.4):
        make_box(f"ParapetMerlon_{mx}", (0.72, 0.36, 0.68), (mx, -2.45, 4.92), (0, 0, 0), sandstone, root, 0.02)
    for lx in (-3.85, 3.85):
        make_icosphere(f"VerandaLantern_{lx}", 0.20, 1, (0.9, 0.9, 1.3), (lx, -3.02, 3.25), (0, 0, 0), arch_glow, root)
    return _export(root, "prop_desert_station_arch")


BUILDERS = [
    build_tree_sakura_blossom,
    build_landmark_torii_gate,
    build_landmark_japanese_pagoda,
    build_tree_tropical_palm,
    build_tree_bamboo_grove,
    build_landmark_vietnam_stilt_house,
    build_landmark_scottish_castle,
    build_landmark_norway_rorbu,
    build_landmark_waterfall_cascade,
    build_tree_saguaro_cactus,
    build_landmark_butte_mesa,
    build_tree_mediterranean_cypress,
    build_landmark_amalfi_villa,
    build_landmark_santorini_dome,
    build_landmark_greek_windmill,
    build_landmark_pyramid_giza,
    build_landmark_desert_kasbah,
    build_landmark_chinese_pavilion,
    build_landmark_inca_terrace_ruin,
    build_prop_felucca_sailboat,
    build_prop_wooden_sampan_boat,
    build_prop_rail_crossing_gate,
    build_prop_desert_station_arch,
]


def main():
    results = []
    for fn in BUILDERS:
        info = fn()
        results.append(info)
        print(f"[world_landmarks_builder] Built {info['glb']} ({info['polygons']} polys, {info['meshes']} meshes)")
    print(f"[world_landmarks_builder] SUCCESS: Exported all {len(results)} world landmark & flora GLBs.")


if __name__ == "__main__":
    main()
