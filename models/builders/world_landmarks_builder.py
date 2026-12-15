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
    bark = mat_hex("PalmBark", "#6E523A", 0.86)
    frond_dark = mat_hex("PalmFrondDark", "#2A572A", 0.78)
    frond_sun = mat_hex("PalmFrondSun", "#4D7C39", 0.78)
    coco = mat_hex("Coconut", "#4B3222", 0.72)

    cx, cy, cz = 0.0, 0.0, 0.0
    for seg in range(7):
        t = seg / 6.0
        r_b = 0.34 * (1.0 - t * 0.45)
        r_t = 0.34 * (1.0 - (t + 1.0 / 6.0) * 0.45)
        h = 1.22
        tilt = 0.06 + t * 0.06
        nx = cx + math.sin(tilt) * h * 0.5
        nz = cz + math.cos(tilt) * h * 0.5
        make_cone(f"PalmSeg_{seg}", r_b, max(0.12, r_t), h * 1.05, 9, (nx, cy, nz), (0, tilt, 0), bark, root)
        cx += math.sin(tilt) * h
        cz += math.cos(tilt) * h

    for ci in range(4):
        ang = ci * math.tau * 0.25
        make_icosphere(f"Coconut_{ci}", 0.24, 1, (1, 1, 1.15), (cx + math.cos(ang) * 0.28, cy + math.sin(ang) * 0.28, cz - 0.25), (0, 0, 0), coco, root)

    # 12 arching sculpted palm frond blades
    for fi in range(12):
        yaw = fi * (math.tau / 12.0) + (0.18 if fi % 2 else 0.0)
        pitch = 0.22 if fi % 3 == 0 else (0.48 if fi % 3 == 1 else -0.18)
        mat = frond_sun if fi % 2 == 0 else frond_dark
        for step in range(3):
            dist = 0.85 + step * 1.15
            droop = -step * 0.36 + pitch * step * 0.4
            fx = cx + math.cos(yaw) * dist
            fy = cy + math.sin(yaw) * dist
            fz = cz + 0.35 + droop
            make_box(
                f"Frond_{fi}_{step}",
                (1.25 - step * 0.18, 0.65 - step * 0.14, 0.08),
                (fx, fy, fz),
                (0, 0.25 * step - pitch * 0.35, yaw),
                mat,
                root,
                0.01,
            )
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
    base_sand = mat_hex("MesaBase", "#9C4A30", 0.90)
    mid_sand = mat_hex("MesaMid", "#BC653E", 0.90)
    top_cap = mat_hex("MesaCap", "#D28E58", 0.88)

    # Deeply rooted talus apron (z = -6.0 .. +6.5) so mesa never overhangs on canyon slopes
    skirt = make_cone("TalusSkirt", 14.5, 8.2, 12.5, 24, (0, 0, 0.25), (0, 0, 0.2), base_sand, root, jitter=0.18, seed=41)
    set_shading(skirt, smooth=True)
    mid = make_cone("MidCliff", 8.0, 5.8, 7.8, 24, (0.3, -0.2, 9.8), (0, 0, 0.5), mid_sand, root, jitter=0.15, seed=42)
    set_shading(mid, smooth=True)
    cap = make_cone("CapMonolith", 5.9, 4.9, 5.4, 22, (-0.2, 0.1, 15.8), (0, 0, 0.9), top_cap, root, jitter=0.12, seed=43)
    set_shading(cap, smooth=True)
    spire = make_cone("SideSpire", 4.6, 2.4, 10.5, 18, (5.4, -1.8, 5.0), (0, 0, 1.3), mid_sand, root, jitter=0.16, seed=44)
    set_shading(spire, smooth=True)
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
    plinth_stone = mat_hex("AmalfiStonePlinth", "#9A8F7C", 0.90)
    tile = mat_hex("TerraRoof", "#A94832", 0.78)
    win = mat_hex("VillaWin", "#FFD47A", 0.42, emission_hex="#FFD47A", emission_strength=1.2)

    plinths = [
        ("MainPlinth", (0.0, 0.0, -2.58), (5.55, 4.55, 5.65)),
        ("UpperPlinth", (-1.5, 0.8, -2.58), (3.95, 3.75, 5.65)),
        ("TerrPlinth", (2.4, -0.8, -2.58), (3.55, 3.35, 5.65)),
    ]
    for pname, ploc, psz in plinths:
        make_box(pname, psz, ploc, (0, 0, 0), plinth_stone, root, 0.04)

    blocks = [
        ("MainVilla", (0.0, 0.0, 2.4), (5.4, 4.4, 4.8), peach),
        ("UpperWing", (-1.5, 0.8, 5.2), (3.8, 3.6, 3.8), lemon),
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
    limestone = mat_hex("GizaLimestone", "#D7B57A", 0.88)
    strata = mat_hex("GizaStrata", "#BA9256", 0.90)
    capstone = mat_hex("GizaCapstone", "#EFE0B8", 0.72)

    # Stepped Giza Pyramid ~40m base x ~28m tall so silhouette reads monumentally on oil canvas
    tiers = 8
    base_half = 20.0
    total_h = 27.5
    tier_h = total_h / tiers
    for t in range(tiers):
        frac = 1.0 - (t / tiers)
        w = base_half * 2.0 * frac
        mat = limestone if t % 2 == 0 else strata
        make_box(f"Tier_{t}", (w, w, tier_h * 1.02), (0, 0, (t + 0.5) * tier_h), (0, 0, 0), mat, root, 0.08)
    make_cone("ApexCap", 3.5, 0.1, 3.8, 4, (0, 0, total_h + 1.1), (0, 0, math.pi * 0.25), capstone, root)
    return _export(root, "landmark_pyramid_giza")


def build_landmark_desert_kasbah():
    reset_scene()
    root = create_empty("landmark_desert_kasbah")
    ochre = mat_hex("KasbahClay", "#C58C56", 0.88)
    dark_clay = mat_hex("KasbahTrim", "#9B683D", 0.88)
    win = mat_hex("KasbahWin", "#FFB85E", 0.45, emission_hex="#FFB85E", emission_strength=1.2)

    make_box("FortCore", (8.8, 7.6, 7.2), (0, 0, 3.6), (0, 0, 0), ochre, root, 0.04)
    for tx in (-4.4, 4.4):
        for ty in (-3.8, 3.8):
            make_cone(f"CornerTower_{tx}_{ty}", 1.55, 1.18, 11.2, 4, (tx, ty, 5.6), (0, 0, math.pi * 0.25), ochre, root)
            make_box(f"TowerCrown_{tx}_{ty}", (2.1, 2.1, 0.7), (tx, ty, 11.4), (0, 0, 0), dark_clay, root, 0.02)
    make_box("EntryArch", (1.8, 0.45, 2.9), (0, -3.85, 1.45), (0, 0, 0), dark_clay, root, 0.02)
    for wx in (-2.0, 2.0):
        make_box(f"KWin_{wx}", (0.55, 0.2, 0.85), (wx, -3.82, 5.2), (0, 0, 0), win, root, 0.01)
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
