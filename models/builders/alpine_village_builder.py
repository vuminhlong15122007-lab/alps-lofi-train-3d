"""Artisanal Swiss Alpine Village 3D CAD Asset Builder (Blender 4.0 / bpy + bmesh).

Builds and exports 6 detailed storytelling Alpine buildings and trackside props
using `models/bpy_core.py`:
  1. chalet_swiss_balcony  (~9m x 7.5m, 2.5-story Swiss wooden chalet)
  2. chalet_alpine_cottage (~7m x 6m, 1.5-story cream-plaster & timber cottage)
  3. station_alpine_halt   (~12m x 5.5m, Swiss mountain railway halt)
  4. church_alpine_spire   (~11m x 6m, spire ~17m, whitewashed valley church)
  5. hut_shepherd_alm      (~5.5m x 4.5m, rustic stone & log high-pasture hut)
  6. fence_pasture_wood    (4.5m rustic crossed-rail alpine pasture fence, z=-0.3..1.1m)

Coordinate convention:
  - +Z is up.
  - z = 0.0 is main ground doorway / platform level.
  - All buildings (1..5) include a solid stone foundation plinth extending down
    to z = -1.4 m so hillside chalets never float on mountain slopes.

Usage:
  blender -b --factory-startup -P models/builders/alpine_village_builder.py [-- --out-dir models]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

# Ensure Blender's embedded Python can locate numpy (needed by io_scene_gltf2)
# even on fresh shard VMs where numpy is installed in pyenv or user site-packages.
def _ensure_python_deps() -> None:
    models_dir = str(Path(__file__).resolve().parents[1])
    if models_dir not in sys.path:
        sys.path.insert(0, models_dir)
    try:
        import numpy  # noqa: F401
    except ImportError:
        candidates = (
            glob.glob("/opt/pyenv/versions/3.12*/lib/python3.12/site-packages")
            + glob.glob(str(Path.home() / ".local/lib/python3.12/site-packages"))
            + ["/usr/lib/python3/dist-packages", "/usr/local/lib/python3.12/dist-packages"]
        )
        for p in candidates:
            if Path(p).is_dir() and p not in sys.path:
                sys.path.append(p)


_ensure_python_deps()

import bpy  # noqa: E402
import bmesh  # noqa: E402
from mathutils import Euler, Vector  # noqa: E402

import bpy_core as core  # noqa: E402


# ---------------------------------------------------------------------------
# Shared PBR Palette & Artisanal Geometry Helpers
# ---------------------------------------------------------------------------

def build_palette() -> dict[str, bpy.types.Material]:
    """Create cohesive Swiss Alpine lofi PBR material palette for the current scene."""
    return {
        "stone_dark": core.make_material("AlpineStoneDark", (0.20, 0.20, 0.22), roughness=0.88),
        "stone_mid": core.make_material("AlpineStoneMid", (0.30, 0.30, 0.31), roughness=0.84),
        "stone_light": core.make_material("AlpineStoneLight", (0.44, 0.43, 0.41), roughness=0.78),
        "larch_dark": core.make_material("WeatheredLarchDark", (0.12, 0.070, 0.040), roughness=0.78),
        "larch_mid": core.make_material("AgedLarchMid", (0.22, 0.130, 0.072), roughness=0.74),
        "spruce_warm": core.make_material("SpruceTimberWarm", (0.38, 0.240, 0.130), roughness=0.68),
        "wood_cut": core.make_material("FreshSplitFirewood", (0.58, 0.420, 0.240), roughness=0.72),
        "shingle_roof": core.make_material("WeatheredShingleRoof", (0.15, 0.115, 0.090), roughness=0.85),
        "slate_dark": core.make_material("DarkAlpineSlate", (0.085, 0.095, 0.115), roughness=0.62),
        "plaster_cream": core.make_material("CreamCottagePlaster", (0.76, 0.70, 0.59), roughness=0.76),
        "whitewash": core.make_material("ChurchWhitewash", (0.87, 0.85, 0.80), roughness=0.74),
        "shutter_green": core.make_material("AlpineShutterGreen", (0.075, 0.25, 0.135), roughness=0.62),
        "swiss_red": core.make_material("SwissSignRed", (0.64, 0.055, 0.055), roughness=0.46),
        "sign_white": core.make_material("SwissSignWhite", (0.90, 0.89, 0.86), roughness=0.45),
        "geranium_red": core.make_material("GeraniumRed", (0.74, 0.07, 0.08), roughness=0.58),
        "foliage_green": core.make_material("FlowerboxFoliage", (0.09, 0.29, 0.10), roughness=0.75),
        "iron_dark": core.make_material("WroughtIronDark", (0.08, 0.085, 0.095), roughness=0.44, metallic=0.82),
        "steel_brushed": core.make_material("BrushedSteel", (0.56, 0.58, 0.60), roughness=0.34, metallic=0.88),
        "zinc_canopy": core.make_material("ZincRoofSheet", (0.28, 0.31, 0.33), roughness=0.46, metallic=0.65),
        "gold_finial": core.make_material(
            "GildedGoldFinial",
            (0.88, 0.67, 0.18),
            roughness=0.24,
            metallic=0.94,
            emission_color=(0.85, 0.62, 0.15),
            emission_strength=0.25,
        ),
        "bronze_bell": core.make_material("CastBronzeBell", (0.52, 0.38, 0.16), roughness=0.34, metallic=0.88),
        "window_amber": core.make_material(
            "WarmAmberWindow2600K",
            (1.0, 0.60, 0.20),
            roughness=0.16,
            metallic=0.0,
            emission_color=(1.0, 0.58, 0.18),
            emission_strength=3.8,
        ),
        "lantern_glow": core.make_material(
            "WarmLanternCore2600K",
            (1.0, 0.66, 0.26),
            roughness=0.14,
            emission_color=(1.0, 0.62, 0.22),
            emission_strength=4.2,
        ),
        "clock_dial": core.make_material(
            "IlluminatedClockDial",
            (0.96, 0.93, 0.84),
            roughness=0.25,
            emission_color=(0.98, 0.91, 0.74),
            emission_strength=2.4,
        ),
    }


def box_z(
    name: str,
    sx: float,
    sy: float,
    z0: float,
    z1: float,
    x: float = 0.0,
    y: float = 0.0,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    material: bpy.types.Material | None = None,
    parent: bpy.types.Object | None = None,
    bevel: float = 0.015,
) -> bpy.types.Object:
    """Create a box defined explicitly by its bottom z0 and top z1 coordinates."""
    h = max(0.005, z1 - z0)
    return core.make_box(
        name=name,
        size=(sx, sy, h),
        location=(x, y, 0.5 * (z0 + z1)),
        rotation=rotation,
        material=material,
        parent=parent,
        bevel=bevel,
    )


def make_pitched_roof(
    name: str,
    width: float,
    length: float,
    height: float,
    eaves_z: float,
    overhang: float = 0.50,
    thickness: float = 0.14,
    x: float = 0.0,
    y: float = 0.0,
    yaw: float = 0.0,
    material: bpy.types.Material | None = None,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    """Wrap core.make_prism_roof oriented with ridge pointing UP (+Z) at z = eaves_z + height."""
    roof = core.make_prism_roof(
        name=name,
        width=width,
        length=length,
        height=height,
        overhang=overhang,
        thickness=thickness,
        location=(x, y, eaves_z + height),
        material=material,
        parent=parent,
    )
    roof.rotation_euler = Euler((math.pi, 0.0, yaw), "XYZ")
    return roof


def make_gable_prism(
    name: str,
    width: float,
    length: float,
    base_z: float,
    ridge_z: float,
    x: float = 0.0,
    y: float = 0.0,
    yaw: float = 0.0,
    material: bpy.types.Material | None = None,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    """Create a watertight triangular gable attic prism fitting snugly beneath make_pitched_roof."""
    hw = width * 0.5
    hl = length * 0.5
    h = max(0.05, ridge_z - base_z)
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm = bmesh.new()
    v0 = bm.verts.new((-hw, -hl, 0.0))
    v1 = bm.verts.new((hw, -hl, 0.0))
    v2 = bm.verts.new((0.0, -hl, h))
    v3 = bm.verts.new((-hw, hl, 0.0))
    v4 = bm.verts.new((hw, hl, 0.0))
    v5 = bm.verts.new((0.0, hl, h))
    bm.faces.new((v0, v2, v1))
    bm.faces.new((v3, v4, v5))
    bm.faces.new((v0, v1, v4, v3))
    bm.faces.new((v1, v2, v5, v4))
    bm.faces.new((v2, v0, v3, v5))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = (x, y, base_z)
    obj.rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")
    bpy.context.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    if material is not None:
        core.assign_material(obj, material)
    core.set_shading(obj, smooth=False)
    return obj


def add_roof_rafters(
    prefix: str,
    width: float,
    length: float,
    height: float,
    eaves_z: float,
    overhang: float,
    count: int,
    x: float = 0.0,
    y: float = 0.0,
    yaw: float = 0.0,
    material: bpy.types.Material | None = None,
    parent: bpy.types.Object | None = None,
) -> None:
    """Place exposed underside rafters & ridge beam matching make_pitched_roof."""
    hw = width * 0.5 + overhang
    hl = length * 0.5 + overhang * 0.85
    slope_len = math.hypot(hw, height)
    angle = math.atan2(height, hw)
    cos_z = math.cos(yaw)
    sin_z = math.sin(yaw)

    def _world_xy(lx: float, ly: float) -> tuple[float, float]:
        return (x + lx * cos_z - ly * sin_z, y + lx * sin_z + ly * cos_z)

    # Heavy ridge purlin projecting slightly past both gable eaves
    rx, ry = _world_xy(0.0, 0.0)
    core.make_box(
        f"{prefix}_RidgeBeam",
        size=(0.18, (length + overhang * 1.95), 0.20),
        location=(rx, ry, eaves_z + height - 0.11),
        rotation=(0.0, 0.0, yaw),
        material=material,
        parent=parent,
        bevel=0.01,
    )

    for idx in range(count):
        t = 0.0 if count == 1 else idx / (count - 1)
        ly = -hl + t * (2.0 * hl)
        for side, tag in ((-1.0, "L"), (1.0, "R")):
            lx = side * hw * 0.5
            wx, wy = _world_xy(lx, ly)
            # Rotate sloped rafter in local X-Z then yaw around Z
            eul = Euler((0.0, side * angle, 0.0), "XYZ").to_matrix()
            rot_m = Euler((0.0, 0.0, yaw), "XYZ").to_matrix() @ eul
            core.make_box(
                f"{prefix}_Rafter_{idx:02d}_{tag}",
                size=(slope_len, 0.09, 0.11),
                location=(wx, wy, eaves_z + height * 0.5 - 0.08),
                rotation=tuple(rot_m.to_euler("XYZ")),
                material=material,
                parent=parent,
                bevel=0.008,
            )


def add_glowing_window(
    prefix: str,
    x: float,
    y: float,
    z_center: float,
    w: float,
    h: float,
    facing: str,
    frame_mat: bpy.types.Material,
    glass_mat: bpy.types.Material,
    parent: bpy.types.Object,
    shutter_mat: bpy.types.Material | None = None,
    flower_mats: tuple[bpy.types.Material, bpy.types.Material, bpy.types.Material] | None = None,
    lancet_arch: bool = False,
) -> None:
    """Construct a detailed multi-pane 2600K glowing window with frame, sill, muntins, shutters & flowers."""
    face_map = {
        "-Y": (0.0, (0.0, -1.0)),
        "+Y": (math.pi, (0.0, 1.0)),
        "-X": (-math.pi * 0.5, (-1.0, 0.0)),
        "+X": (math.pi * 0.5, (1.0, 0.0)),
    }
    yaw, (nx, ny) = face_map[facing]
    tx, ty = -ny, nx  # tangent along wall rightwards

    def _pt(along: float, out: float, dz: float) -> tuple[float, float, float]:
        return (x + tx * along + nx * out, y + ty * along + ny * out, z_center + dz)

    # Outer timber/stone casing + projecting sill
    core.make_box(
        f"{prefix}_Frame",
        size=(w + 0.14, 0.10, h + 0.12),
        location=_pt(0.0, 0.02, 0.0),
        rotation=(0.0, 0.0, yaw),
        material=frame_mat,
        parent=parent,
        bevel=0.01,
    )
    core.make_box(
        f"{prefix}_Sill",
        size=(w + 0.24, 0.16, 0.07),
        location=_pt(0.0, 0.05, -h * 0.5 - 0.04),
        rotation=(0.0, 0.0, yaw),
        material=frame_mat,
        parent=parent,
        bevel=0.01,
    )
    # Warm 2600K glowing amber glass pane
    core.make_box(
        f"{prefix}_Glass2600K",
        size=(w - 0.04, 0.05, h - 0.04),
        location=_pt(0.0, 0.055, 0.0),
        rotation=(0.0, 0.0, yaw),
        material=glass_mat,
        parent=parent,
        bevel=0.004,
    )
    # Crisp muntin crossbars silhouetted in front of the amber glow
    core.make_box(
        f"{prefix}_MullionV",
        size=(0.04, 0.04, h - 0.02),
        location=_pt(0.0, 0.078, 0.0),
        rotation=(0.0, 0.0, yaw),
        material=frame_mat,
        parent=parent,
        bevel=0.003,
    )
    core.make_box(
        f"{prefix}_TransomH",
        size=(w - 0.02, 0.04, 0.04),
        location=_pt(0.0, 0.078, h * 0.06),
        rotation=(0.0, 0.0, yaw),
        material=frame_mat,
        parent=parent,
        bevel=0.003,
    )

    if lancet_arch:
        # Pointed gothic arch cap & glowing tympanum for church lancet windows
        arch_r = w * 0.5
        core.make_cylinder(
            f"{prefix}_ArchFrame",
            radius=arch_r + 0.06,
            depth=0.10,
            vertices=12,
            location=_pt(0.0, 0.02, h * 0.5),
            rotation=(math.pi * 0.5, 0.0, yaw),
            material=frame_mat,
            parent=parent,
            bevel=0.008,
        )
        core.make_cylinder(
            f"{prefix}_ArchGlass",
            radius=arch_r - 0.02,
            depth=0.05,
            vertices=12,
            location=_pt(0.0, 0.055, h * 0.5),
            rotation=(math.pi * 0.5, 0.0, yaw),
            material=glass_mat,
            parent=parent,
            bevel=0.004,
        )

    if shutter_mat is not None:
        sw = max(0.24, w * 0.46)
        for side, stag in ((-1.0, "L"), (1.0, "R")):
            core.make_box(
                f"{prefix}_Shutter_{stag}",
                size=(sw, 0.045, h + 0.02),
                location=_pt(side * (w * 0.5 + sw * 0.5 + 0.04), 0.065, 0.0),
                rotation=(0.0, 0.0, yaw - side * 0.14),
                material=shutter_mat,
                parent=parent,
                bevel=0.008,
            )

    if flower_mats is not None:
        box_mat, leaf_mat, bloom_mat = flower_mats
        core.make_box(
            f"{prefix}_FlowerBox",
            size=(w + 0.08, 0.20, 0.16),
            location=_pt(0.0, 0.14, -h * 0.5 - 0.12),
            rotation=(0.0, 0.0, yaw),
            material=box_mat,
            parent=parent,
            bevel=0.01,
        )
        for idx, frac in enumerate((-0.30, 0.0, 0.30)):
            core.make_icosphere(
                f"{prefix}_Foliage_{idx}",
                radius=0.13,
                subdivisions=1,
                scale=(1.25, 0.9, 0.75),
                location=_pt(frac * w, 0.15, -h * 0.5 - 0.01),
                material=leaf_mat,
                parent=parent,
                jitter=0.12,
                seed=idx + 3,
            )
            core.make_icosphere(
                f"{prefix}_Geranium_{idx}",
                radius=0.075,
                subdivisions=1,
                location=_pt(frac * w + 0.03, 0.19, -h * 0.5 + 0.05),
                material=bloom_mat,
                parent=parent,
                jitter=0.10,
                seed=idx + 11,
            )


def add_wall_lantern(
    prefix: str,
    x: float,
    y: float,
    z: float,
    iron_mat: bpy.types.Material,
    glow_mat: bpy.types.Material,
    parent: bpy.types.Object,
    scale: float = 1.0,
) -> None:
    """Create a warm 2600K wrought-iron alpine lantern."""
    core.make_cylinder(
        f"{prefix}_Glass",
        radius=0.11 * scale,
        depth=0.22 * scale,
        vertices=6,
        location=(x, y, z),
        material=glow_mat,
        parent=parent,
        bevel=0.005,
    )
    core.make_cone(
        f"{prefix}_Cap",
        radius1=0.16 * scale,
        radius2=0.02 * scale,
        depth=0.13 * scale,
        vertices=6,
        location=(x, y, z + 0.16 * scale),
        material=iron_mat,
        parent=parent,
    )
    core.make_cylinder(
        f"{prefix}_Base",
        radius=0.09 * scale,
        depth=0.05 * scale,
        vertices=6,
        location=(x, y, z - 0.13 * scale),
        material=iron_mat,
        parent=parent,
    )


def compute_bounds(root_obj: bpy.types.Object) -> tuple[list[float], list[float]]:
    """Compute world-space [x, y, z] min/max bounding box across all child meshes."""
    bpy.context.view_layer.update()
    mins = [1e9, 1e9, 1e9]
    maxs = [-1e9, -1e9, -1e9]

    def _walk(o: bpy.types.Object) -> None:
        if o.type == "MESH":
            mw = o.matrix_world
            for v in o.data.vertices:
                wv = mw @ v.co
                mins[0] = min(mins[0], wv.x)
                mins[1] = min(mins[1], wv.y)
                mins[2] = min(mins[2], wv.z)
                maxs[0] = max(maxs[0], wv.x)
                maxs[1] = max(maxs[1], wv.y)
                maxs[2] = max(maxs[2], wv.z)
        for ch in o.children:
            _walk(ch)

    _walk(root_obj)
    return ([round(c, 3) for c in mins], [round(c, 3) for c in maxs])


# ---------------------------------------------------------------------------
# 1. chalet_swiss_balcony (~9m x 7.5m, 2.5-story Swiss wooden chalet)
# ---------------------------------------------------------------------------

def build_chalet_swiss_balcony() -> bpy.types.Object:
    core.reset_scene()
    pal = build_palette()
    root = core.create_empty("chalet_swiss_balcony")

    w_x, l_y = 8.2, 7.0  # Main log body; eaves & wrap balcony bring span to ~9.9m x 8.8m

    # Stone basement plinth extending down to z = -1.40 m
    box_z("Plinth_Subgrade", w_x + 0.36, l_y + 0.36, -1.40, 0.05, material=pal["stone_dark"], parent=root, bevel=0.03)
    box_z("Plinth_UpperStone", w_x + 0.22, l_y + 0.22, 0.05, 0.62, material=pal["stone_mid"], parent=root, bevel=0.025)
    box_z("Plinth_WaterTable", w_x + 0.30, l_y + 0.30, 0.58, 0.68, material=pal["stone_light"], parent=root, bevel=0.02)

    # 4 corner stone quoins anchored all the way to z = -1.40 m
    for ix, sx in enumerate((-1.0, 1.0)):
        for iy, sy in enumerate((-1.0, 1.0)):
            box_z(
                f"Plinth_Quoin_{ix}_{iy}",
                0.55,
                0.55,
                -1.40,
                0.66,
                x=sx * (w_x * 0.5 - 0.05),
                y=sy * (l_y * 0.5 - 0.05),
                material=pal["stone_light"],
                parent=root,
                bevel=0.02,
            )

    # Front stone entrance steps (doorway grade z = 0.0 .. 0.65 m)
    for step_i in range(4):
        z_top = 0.02 + (step_i + 1) * 0.155
        box_z(
            f"Entry_Step_{step_i}",
            1.85 - step_i * 0.08,
            0.38,
            -0.35,
            z_top,
            x=0.0,
            y=-l_y * 0.5 - 0.95 + step_i * 0.28,
            material=pal["stone_light"],
            parent=root,
            bevel=0.015,
        )

    # Weathered dark larch 2.5-story main body & full gable prism
    box_z("Timber_GroundStory", w_x, l_y, 0.66, 3.05, material=pal["larch_dark"], parent=root, bevel=0.025)
    box_z("Timber_BeltFrieze", w_x + 0.16, l_y + 0.16, 3.00, 3.18, material=pal["spruce_warm"], parent=root, bevel=0.015)
    box_z("Timber_UpperStory", w_x, l_y, 3.16, 5.35, material=pal["larch_mid"], parent=root, bevel=0.025)

    # Interlocking Blockbau corner log projections
    for lvl_i, z_c in enumerate((1.05, 1.65, 2.25, 2.85, 3.55, 4.15, 4.75, 5.20)):
        for sx, stag in ((-1.0, "L"), (1.0, "R")):
            core.make_box(
                f"CornerLog_X_{lvl_i}_{stag}",
                size=(0.48, l_y + 0.56, 0.16),
                location=(sx * (w_x * 0.5 - 0.04), 0.0, z_c),
                material=pal["larch_dark"],
                parent=root,
                bevel=0.015,
            )
        for sy, stag in ((-1.0, "F"), (1.0, "B")):
            core.make_box(
                f"CornerLog_Y_{lvl_i}_{stag}",
                size=(w_x + 0.56, 0.48, 0.16),
                location=(0.0, sy * (l_y * 0.5 - 0.04), z_c + 0.08),
                material=pal["larch_dark"],
                parent=root,
                bevel=0.015,
            )

    # Roof geometry: overhang = 0.95 m, roof height = 2.45 m
    overhang = 0.95
    roof_h = 2.45
    hw = w_x * 0.5 + overhang
    eaves_z = 5.35 - roof_h * (overhang / hw)
    ridge_z = eaves_z + roof_h

    make_gable_prism(
        "Timber_AtticGable",
        width=w_x,
        length=l_y,
        base_z=5.30,
        ridge_z=ridge_z - 0.04,
        material=pal["larch_dark"],
        parent=root,
    )
    make_pitched_roof(
        "Roof_Shingles",
        width=w_x,
        length=l_y,
        height=roof_h,
        eaves_z=eaves_z,
        overhang=overhang,
        thickness=0.16,
        material=pal["shingle_roof"],
        parent=root,
    )
    add_roof_rafters(
        "ChaletRoof",
        width=w_x,
        length=l_y,
        height=roof_h,
        eaves_z=eaves_z,
        overhang=overhang,
        count=8,
        material=pal["spruce_warm"],
        parent=root,
    )

    # Stone chimney rising through right roof slope
    box_z("Chimney_Shaft", 0.82, 0.82, 5.10, ridge_z + 0.85, x=1.95, y=1.35, material=pal["stone_mid"], parent=root, bevel=0.02)
    box_z("Chimney_Cap", 1.00, 1.00, ridge_z + 0.85, ridge_z + 0.98, x=1.95, y=1.35, material=pal["stone_light"], parent=root, bevel=0.015)
    core.make_cylinder("Chimney_Pot", 0.16, 0.35, vertices=12, location=(1.95, 1.35, ridge_z + 1.12), material=pal["swiss_red"], parent=root)

    # Front carved larch entrance door + lantern
    box_z("FrontDoor_Frame", 1.32, 0.14, 0.66, 2.72, x=0.0, y=-l_y * 0.5 - 0.03, material=pal["spruce_warm"], parent=root)
    box_z("FrontDoor_Leaf", 1.08, 0.10, 0.68, 2.60, x=0.0, y=-l_y * 0.5 - 0.06, material=pal["larch_mid"], parent=root)
    add_wall_lantern("FrontDoor_Lantern", 0.92, -l_y * 0.5 - 0.24, 2.35, pal["iron_dark"], pal["lantern_glow"], root)

    # Carved wrap-around upper wooden balcony (front -Y + left -X + right +X)
    bal_z = 3.08
    rail_z = 4.08
    # Front balcony deck & side wing decks
    box_z("Balcony_DeckFront", w_x + 2.00, 1.15, bal_z - 0.10, bal_z, x=0.0, y=-l_y * 0.5 - 0.55, material=pal["larch_mid"], parent=root)
    for sx, stag in ((-1.0, "L"), (1.0, "R")):
        box_z(
            f"Balcony_DeckSide_{stag}",
            1.02,
            l_y - 0.4,
            bal_z - 0.10,
            bal_z,
            x=sx * (w_x * 0.5 + 0.48),
            y=0.15,
            material=pal["larch_mid"],
            parent=root,
        )
        # Carved diagonal knee-brace corbels supporting side balcony
        for ky in (-2.2, 0.0, 2.2):
            core.make_box(
                f"Balcony_SideBrace_{stag}_{int(ky*10)}",
                size=(0.85, 0.14, 0.16),
                location=(sx * (w_x * 0.5 + 0.36), ky, bal_z - 0.38),
                rotation=(0.0, sx * 0.58, 0.0),
                material=pal["spruce_warm"],
                parent=root,
            )
    for kx in (-3.2, -1.2, 1.2, 3.2):
        core.make_box(
            f"Balcony_FrontBrace_{int(kx*10)}",
            size=(0.14, 0.92, 0.16),
            location=(kx, -l_y * 0.5 - 0.42, bal_z - 0.38),
            rotation=(-0.58, 0.0, 0.0),
            material=pal["spruce_warm"],
            parent=root,
        )

    # Balcony handrails & carved vertical balustrade slats
    fy_rail = -l_y * 0.5 - 1.06
    sx_rail = w_x * 0.5 + 0.94
    box_z("Balcony_TopRail_F", w_x + 2.00, 0.12, rail_z - 0.08, rail_z, x=0.0, y=fy_rail, material=pal["spruce_warm"], parent=root)
    for i_b in range(17):
        bx = -sx_rail + 0.18 + i_b * ((2.0 * sx_rail - 0.36) / 16.0)
        box_z(f"Baluster_F_{i_b:02d}", 0.13, 0.04, bal_z, rail_z - 0.08, x=bx, y=fy_rail, material=pal["larch_mid"], parent=root, bevel=0.005)

    for sx, stag in ((-1.0, "L"), (1.0, "R")):
        box_z(f"Balcony_TopRail_{stag}", 0.12, l_y + 0.52, rail_z - 0.08, rail_z, x=sx * sx_rail, y=-0.35, material=pal["spruce_warm"], parent=root)
        for i_s in range(11):
            by = fy_rail + 0.25 + i_s * 0.62
            box_z(f"Baluster_{stag}_{i_s:02d}", 0.04, 0.13, bal_z, rail_z - 0.08, x=sx * sx_rail, y=by, material=pal["larch_mid"], parent=root, bevel=0.005)

    # Red flower boxes mounted along wrap-around balcony railings
    fb_mats = (pal["larch_dark"], pal["foliage_green"], pal["geranium_red"])
    for idx, fx in enumerate((-3.1, -1.05, 1.05, 3.1)):
        box_z(f"BalconyPlanter_F_{idx}", 1.35, 0.24, rail_z - 0.24, rail_z - 0.04, x=fx, y=fy_rail - 0.13, material=fb_mats[0], parent=root)
        for g_i, gx in enumerate((-0.42, 0.0, 0.42)):
            core.make_icosphere(
                f"BalconyLeaf_F_{idx}_{g_i}",
                radius=0.15,
                subdivisions=1,
                scale=(1.3, 0.9, 0.8),
                location=(fx + gx, fy_rail - 0.14, rail_z + 0.01),
                material=fb_mats[1],
                parent=root,
                jitter=0.14,
                seed=idx * 7 + g_i,
            )
            core.make_icosphere(
                f"BalconyBloom_F_{idx}_{g_i}",
                radius=0.085,
                subdivisions=1,
                location=(fx + gx + 0.03, fy_rail - 0.18, rail_z + 0.08),
                material=fb_mats[2],
                parent=root,
                jitter=0.10,
                seed=idx * 13 + g_i,
            )
    for sx, stag in ((-1.0, "L"), (1.0, "R")):
        for idx, fy in enumerate((-1.8, 0.8)):
            box_z(f"BalconyPlanter_{stag}_{idx}", 0.24, 1.30, rail_z - 0.24, rail_z - 0.04, x=sx * (sx_rail + 0.13), y=fy, material=fb_mats[0], parent=root)
            core.make_icosphere(
                f"BalconyLeaf_{stag}_{idx}",
                radius=0.16,
                subdivisions=1,
                scale=(0.9, 1.8, 0.8),
                location=(sx * (sx_rail + 0.14), fy, rail_z + 0.01),
                material=fb_mats[1],
                parent=root,
                jitter=0.12,
                seed=idx + 31,
            )
            core.make_icosphere(
                f"BalconyBloom_{stag}_{idx}",
                radius=0.10,
                subdivisions=1,
                scale=(0.9, 1.5, 0.8),
                location=(sx * (sx_rail + 0.17), fy, rail_z + 0.08),
                material=fb_mats[2],
                parent=root,
                jitter=0.12,
                seed=idx + 41,
            )

    # Stacked firewood under right side eaves (z = 0.0 .. 1.35 m)
    fw_x = w_x * 0.5 + 0.36
    box_z("Firewood_RackBase", 0.55, 2.85, -0.15, 0.06, x=fw_x, y=-0.3, material=pal["larch_dark"], parent=root)
    box_z("Firewood_PostA", 0.10, 0.10, 0.0, 1.38, x=fw_x, y=-1.68, material=pal["larch_mid"], parent=root)
    box_z("Firewood_PostB", 0.10, 0.10, 0.0, 1.38, x=fw_x, y=1.08, material=pal["larch_mid"], parent=root)
    for row in range(5):
        for col in range(8):
            ly = -1.48 + col * 0.34 + (row % 2) * 0.12
            lz = 0.14 + row * 0.21
            core.make_cylinder(
                f"Firewood_Log_{row}_{col}",
                radius=0.095,
                depth=0.52,
                vertices=8,
                location=(fw_x, ly, lz),
                rotation=(0.0, math.pi * 0.5, 0.0),
                material=pal["wood_cut"] if (row + col) % 2 == 0 else pal["spruce_warm"],
                parent=root,
                bevel=0.008,
            )

    # Warm 2600K glowing amber windows across all 4 walls & attic gables
    for wx, tag in ((-2.45, "FL"), (2.45, "FR")):
        add_glowing_window(
            f"Win_Gnd_{tag}", wx, -l_y * 0.5, 1.85, 1.18, 1.15, "-Y",
            pal["spruce_warm"], pal["window_amber"], root, shutter_mat=pal["larch_dark"], flower_mats=fb_mats,
        )
        add_glowing_window(
            f"Win_Up_{tag}", wx, -l_y * 0.5, 4.25, 1.15, 1.25, "-Y",
            pal["spruce_warm"], pal["window_amber"], root, shutter_mat=pal["larch_dark"],
        )
    # Upper balcony French door
    add_glowing_window(
        "Win_BalconyDoor", 0.0, -l_y * 0.5, 4.12, 1.24, 1.88, "-Y",
        pal["spruce_warm"], pal["window_amber"], root,
    )
    # Twin attic gable windows (front & back)
    for wx, tag in ((-0.85, "AL"), (0.85, "AR")):
        add_glowing_window(f"Win_AtticF_{tag}", wx, -l_y * 0.5, 6.08, 0.82, 0.92, "-Y", pal["spruce_warm"], pal["window_amber"], root)
        add_glowing_window(f"Win_AtticB_{tag}", wx, l_y * 0.5, 6.08, 0.82, 0.92, "+Y", pal["spruce_warm"], pal["window_amber"], root)
    # Rear & side windows
    for wx, tag in ((-2.2, "BL"), (0.0, "BC"), (2.2, "BR")):
        add_glowing_window(f"Win_BackG_{tag}", wx, l_y * 0.5, 1.85, 1.10, 1.10, "+Y", pal["spruce_warm"], pal["window_amber"], root, flower_mats=fb_mats)
        add_glowing_window(f"Win_BackU_{tag}", wx, l_y * 0.5, 4.25, 1.10, 1.15, "+Y", pal["spruce_warm"], pal["window_amber"], root)
    for sy, y_pos, tag in ((-1, -1.65, "S1"), (1, 1.75, "S2")):
        add_glowing_window(f"Win_LeftU_{tag}", -w_x * 0.5, y_pos, 4.25, 1.10, 1.15, "-X", pal["spruce_warm"], pal["window_amber"], root)
        add_glowing_window(f"Win_RightU_{tag}", w_x * 0.5, y_pos, 4.25, 1.10, 1.15, "+X", pal["spruce_warm"], pal["window_amber"], root)
        add_glowing_window(f"Win_LeftG_{tag}", -w_x * 0.5, y_pos, 1.95, 1.05, 1.05, "-X", pal["spruce_warm"], pal["window_amber"], root)

    return root


# ---------------------------------------------------------------------------
# 2. chalet_alpine_cottage (~7m x 6m, 1.5-story cream-plaster & timber cottage)
# ---------------------------------------------------------------------------

def build_chalet_alpine_cottage() -> bpy.types.Object:
    core.reset_scene()
    pal = build_palette()
    root = core.create_empty("chalet_alpine_cottage")

    w_x, l_y = 6.6, 5.6

    # Stone foundation plinth extending down to z = -1.40 m
    box_z("Plinth_Subgrade", w_x + 0.30, l_y + 0.30, -1.40, 0.04, material=pal["stone_dark"], parent=root, bevel=0.025)
    box_z("Plinth_Granite", w_x + 0.18, l_y + 0.18, 0.04, 0.45, material=pal["stone_mid"], parent=root, bevel=0.02)
    box_z("Plinth_Cap", w_x + 0.24, l_y + 0.24, 0.42, 0.50, material=pal["stone_light"], parent=root, bevel=0.015)

    # Cream-plaster main story + dark timber half-story knee-wall & gable
    box_z("Walls_CreamPlaster", w_x, l_y, 0.48, 3.18, material=pal["plaster_cream"], parent=root, bevel=0.02)
    box_z("Timber_MidBelt", w_x + 0.12, l_y + 0.12, 3.12, 3.28, material=pal["larch_dark"], parent=root, bevel=0.015)
    box_z("Walls_TimberKnee", w_x, l_y, 3.26, 4.05, material=pal["larch_mid"], parent=root, bevel=0.02)

    # Exposed corner timber posts framing the cream plaster
    for sx, tx in ((-1.0, "L"), (1.0, "R")):
        for sy, ty in ((-1.0, "F"), (1.0, "B")):
            box_z(
                f"CornerPost_{tx}_{ty}",
                0.22,
                0.22,
                0.48,
                4.06,
                x=sx * (w_x * 0.5 - 0.06),
                y=sy * (l_y * 0.5 - 0.06),
                material=pal["larch_dark"],
                parent=root,
            )

    overhang = 0.62
    roof_h = 2.15
    hw = w_x * 0.5 + overhang
    eaves_z = 4.05 - roof_h * (overhang / hw)
    ridge_z = eaves_z + roof_h

    make_gable_prism(
        "Timber_CottageGable",
        width=w_x,
        length=l_y,
        base_z=4.00,
        ridge_z=ridge_z - 0.04,
        material=pal["larch_mid"],
        parent=root,
    )
    make_pitched_roof(
        "Roof_CottageShingles",
        width=w_x,
        length=l_y,
        height=roof_h,
        eaves_z=eaves_z,
        overhang=overhang,
        thickness=0.14,
        material=pal["shingle_roof"],
        parent=root,
    )
    add_roof_rafters(
        "CottageRoof",
        width=w_x,
        length=l_y,
        height=roof_h,
        eaves_z=eaves_z,
        overhang=overhang,
        count=7,
        material=pal["spruce_warm"],
        parent=root,
    )

    # Cottage chimney
    box_z("Chimney_Plaster", 0.68, 0.68, 4.20, ridge_z + 0.72, x=-1.45, y=1.05, material=pal["plaster_cream"], parent=root)
    box_z("Chimney_Crown", 0.84, 0.84, ridge_z + 0.72, ridge_z + 0.84, x=-1.45, y=1.05, material=pal["stone_mid"], parent=root)
    box_z("Chimney_WeatherHood", 0.86, 0.86, ridge_z + 1.05, ridge_z + 1.10, x=-1.45, y=1.05, material=pal["iron_dark"], parent=root)

    # Front timber porch, stone threshold (z = -0.6..0.48m, step at z=0.0m) & warm porch lantern
    porch_y = -l_y * 0.5 - 0.68
    box_z("Porch_Plinth", 2.50, 1.45, -1.40, 0.04, x=-0.35, y=porch_y, material=pal["stone_dark"], parent=root)
    box_z("Porch_Deck", 2.38, 1.35, 0.04, 0.46, x=-0.35, y=porch_y, material=pal["stone_light"], parent=root)
    box_z("Porch_Step0", 1.55, 0.42, -0.30, 0.22, x=-0.35, y=porch_y - 0.82, material=pal["stone_mid"], parent=root)

    for sx, stag in ((-1.0, "L"), (1.0, "R")):
        px = -0.35 + sx * 1.02
        py = porch_y - 0.52
        box_z(f"Porch_Post_{stag}", 0.16, 0.16, 0.46, 2.52, x=px, y=py, material=pal["spruce_warm"], parent=root)
        core.make_box(
            f"Porch_Brace_{stag}",
            size=(0.52, 0.11, 0.12),
            location=(px - sx * 0.22, py, 2.26),
            rotation=(0.0, -sx * 0.65, 0.0),
            material=pal["spruce_warm"],
            parent=root,
        )

    make_pitched_roof(
        "Porch_GableRoof",
        width=2.28,
        length=1.42,
        height=0.72,
        eaves_z=2.45,
        overhang=0.22,
        thickness=0.11,
        x=-0.35,
        y=porch_y - 0.02,
        material=pal["shingle_roof"],
        parent=root,
    )
    make_gable_prism(
        "Porch_GablePediment",
        width=2.20,
        length=1.30,
        base_z=2.48,
        ridge_z=3.14,
        x=-0.35,
        y=porch_y,
        material=pal["larch_mid"],
        parent=root,
    )

    # Cottage timber door + hanging porch lantern
    box_z("Cottage_DoorFrame", 1.18, 0.14, 0.48, 2.42, x=-0.35, y=-l_y * 0.5 - 0.03, material=pal["larch_dark"], parent=root)
    box_z("Cottage_DoorLeaf", 0.96, 0.10, 0.50, 2.32, x=-0.35, y=-l_y * 0.5 - 0.06, material=pal["spruce_warm"], parent=root)
    add_wall_lantern("Porch_HangingLantern", -0.35, porch_y - 0.42, 2.34, pal["iron_dark"], pal["lantern_glow"], root, scale=1.05)

    # Green-shuttered warm 2600K glowing windows across all 4 walls
    fb_mats = (pal["larch_dark"], pal["foliage_green"], pal["geranium_red"])
    add_glowing_window(
        "Win_FrontRight", 1.85, -l_y * 0.5, 1.78, 1.15, 1.15, "-Y",
        pal["larch_dark"], pal["window_amber"], root, shutter_mat=pal["shutter_green"], flower_mats=fb_mats,
    )
    add_glowing_window(
        "Win_FrontLeft", -2.25, -l_y * 0.5, 1.78, 0.92, 1.05, "-Y",
        pal["larch_dark"], pal["window_amber"], root, shutter_mat=pal["shutter_green"],
    )
    add_glowing_window(
        "Win_FrontAttic", 0.0, -l_y * 0.5, 4.65, 1.10, 1.02, "-Y",
        pal["spruce_warm"], pal["window_amber"], root, shutter_mat=pal["shutter_green"], flower_mats=fb_mats,
    )
    add_glowing_window(
        "Win_BackAttic", 0.0, l_y * 0.5, 4.65, 1.10, 1.02, "+Y",
        pal["spruce_warm"], pal["window_amber"], root, shutter_mat=pal["shutter_green"],
    )
    for wx, tag in ((-1.7, "BL"), (1.7, "BR")):
        add_glowing_window(
            f"Win_Back_{tag}", wx, l_y * 0.5, 1.78, 1.12, 1.12, "+Y",
            pal["larch_dark"], pal["window_amber"], root, shutter_mat=pal["shutter_green"], flower_mats=fb_mats,
        )
    for y_pos, tag in ((-1.3, "A"), (1.3, "B")):
        add_glowing_window(
            f"Win_Left_{tag}", -w_x * 0.5, y_pos, 1.78, 1.05, 1.10, "-X",
            pal["larch_dark"], pal["window_amber"], root, shutter_mat=pal["shutter_green"], flower_mats=fb_mats,
        )
        add_glowing_window(
            f"Win_Right_{tag}", w_x * 0.5, y_pos, 1.78, 1.05, 1.10, "+X",
            pal["larch_dark"], pal["window_amber"], root, shutter_mat=pal["shutter_green"],
        )

    return root


# ---------------------------------------------------------------------------
# 3. station_alpine_halt (~12m x 5.5m, Swiss mountain railway halt)
# ---------------------------------------------------------------------------

def build_station_alpine_halt() -> bpy.types.Object:
    core.reset_scene()
    pal = build_palette()
    root = core.create_empty("station_alpine_halt")

    plat_w, plat_d = 12.0, 5.4  # Along X (track direction) x Y

    # Deep hillside foundation plinth down to z = -1.40 m + raised stone passenger platform (z = 0.00..0.55 m)
    box_z("Station_SubPlinth", plat_w - 0.16, plat_d - 0.16, -1.40, 0.00, material=pal["stone_dark"], parent=root, bevel=0.03)
    box_z("Platform_StoneBody", plat_w - 0.12, plat_d - 0.12, 0.00, 0.47, material=pal["stone_mid"], parent=root, bevel=0.02)
    box_z("Platform_GraniteCoping", plat_w, plat_d, 0.47, 0.55, material=pal["stone_light"], parent=root, bevel=0.015)
    # Trackside white safety kerb line along -Y platform edge
    box_z("Platform_SafetyLine", plat_w - 0.6, 0.12, 0.545, 0.558, x=0.0, y=-plat_d * 0.5 + 0.36, material=pal["sign_white"], parent=root, bevel=0.003)

    # End access steps from z = 0.00 to z = 0.55 m
    for sx, stag in ((-1.0, "W"), (1.0, "E")):
        for st in range(3):
            box_z(
                f"Platform_Step_{stag}_{st}",
                0.38,
                1.65,
                0.00,
                0.18 * (st + 1),
                x=sx * (plat_w * 0.5 + 0.56 - st * 0.22),
                y=-0.8,
                material=pal["stone_light"],
                parent=root,
            )

    # Half-timbered station house sitting atop platform (z = 0.55 .. 4.10 m + gable to 5.80 m)
    hx, hy = 0.45, 1.05
    hw_x, hd_y = 5.8, 2.85  # Ridge runs along X (yaw = pi/2)
    box_z("House_BaseCourse", hw_x + 0.14, hd_y + 0.14, 0.55, 0.92, x=hx, y=hy, material=pal["stone_dark"], parent=root)
    box_z("House_PlasterWalls", hw_x, hd_y, 0.92, 4.05, x=hx, y=hy, material=pal["plaster_cream"], parent=root, bevel=0.02)

    # Fachwerk half-timber posts, horizontal girts & diagonal cross-braces
    for px in (-2.85, -1.35, 0.25, 1.75, 2.85):
        for py_s, ptag in ((-1.0, "F"), (1.0, "B")):
            box_z(
                f"Fachwerk_Post_{ptag}_{int(px*10)}",
                0.15,
                0.08,
                0.92,
                4.06,
                x=hx + px,
                y=hy + py_s * (hd_y * 0.5 + 0.01),
                material=pal["larch_dark"],
                parent=root,
            )
    for hz in (2.15, 3.98):
        core.make_box(
            f"Fachwerk_Belt_{int(hz*10)}",
            size=(hw_x + 0.08, hd_y + 0.08, 0.14),
            location=(hx, hy, hz),
            material=pal["larch_dark"],
            parent=root,
        )
    for bx, tilt in ((-2.10, 0.62), (2.30, -0.62)):
        core.make_box(
            f"Fachwerk_Diag_{int(bx*10)}",
            size=(1.55, 0.08, 0.12),
            location=(hx + bx, hy - hd_y * 0.5 - 0.01, 1.54),
            rotation=(0.0, tilt, 0.0),
            material=pal["larch_dark"],
            parent=root,
        )

    # Pitched station roof oriented with ridge along X (yaw = pi/2)
    overhang = 0.60
    roof_h = 1.78
    span_half = hd_y * 0.5 + overhang
    eaves_z = 4.05 - roof_h * (overhang / span_half)
    ridge_z = eaves_z + roof_h

    make_gable_prism(
        "House_GableAttic",
        width=hd_y,
        length=hw_x,
        base_z=4.00,
        ridge_z=ridge_z - 0.04,
        x=hx,
        y=hy,
        yaw=math.pi * 0.5,
        material=pal["larch_mid"],
        parent=root,
    )
    make_pitched_roof(
        "House_SlateRoof",
        width=hd_y,
        length=hw_x,
        height=roof_h,
        eaves_z=eaves_z,
        overhang=overhang,
        thickness=0.14,
        x=hx,
        y=hy,
        yaw=math.pi * 0.5,
        material=pal["slate_dark"],
        parent=root,
    )
    add_roof_rafters(
        "StationRoof",
        width=hd_y,
        length=hw_x,
        height=roof_h,
        eaves_z=eaves_z,
        overhang=overhang,
        count=7,
        x=hx,
        y=hy,
        yaw=math.pi * 0.5,
        material=pal["spruce_warm"],
        parent=root,
    )

    # Station chimney
    box_z("Station_Chimney", 0.65, 0.65, 4.30, ridge_z + 0.68, x=hx + 1.85, y=hy + 0.45, material=pal["stone_mid"], parent=root)
    box_z("Station_ChimneyCap", 0.80, 0.80, ridge_z + 0.68, ridge_z + 0.78, x=hx + 1.85, y=hy + 0.45, material=pal["stone_light"], parent=root)

    # Waiting room door & ticket window + glowing 2600K windows
    front_y = hy - hd_y * 0.5
    box_z("WaitingDoor_Frame", 1.24, 0.14, 0.55, 2.75, x=hx - 0.55, y=front_y - 0.02, material=pal["larch_dark"], parent=root)
    add_glowing_window("WaitingDoor_Glass", hx - 0.55, front_y - 0.02, 1.95, 0.88, 1.20, "-Y", pal["spruce_warm"], pal["window_amber"], root)
    add_glowing_window("Ticket_Window", hx + 1.15, front_y, 1.88, 1.28, 1.15, "-Y", pal["larch_dark"], pal["window_amber"], root, shutter_mat=pal["shutter_green"])
    add_glowing_window("Office_WindowL", hx - 2.05, front_y, 1.88, 1.02, 1.15, "-Y", pal["larch_dark"], pal["window_amber"], root)
    add_glowing_window("Upper_WindowA", hx - 1.10, front_y, 3.15, 0.95, 0.88, "-Y", pal["larch_dark"], pal["window_amber"], root)
    add_glowing_window("Upper_WindowB", hx + 1.15, front_y, 3.15, 0.95, 0.88, "-Y", pal["larch_dark"], pal["window_amber"], root)
    add_glowing_window("Gable_WindowW", hx - hw_x * 0.5, hy, 4.65, 0.86, 0.86, "-X", pal["spruce_warm"], pal["window_amber"], root)
    add_glowing_window("Gable_WindowE", hx + hw_x * 0.5, hy, 4.65, 0.86, 0.86, "+X", pal["spruce_warm"], pal["window_amber"], root)
    add_glowing_window("Rear_Window1", hx - 1.2, hy + hd_y * 0.5, 1.88, 1.15, 1.15, "+Y", pal["larch_dark"], pal["window_amber"], root)
    add_glowing_window("Rear_Window2", hx + 1.4, hy + hd_y * 0.5, 1.88, 1.15, 1.15, "+Y", pal["larch_dark"], pal["window_amber"], root)

    # Platform canopy cantilevered on brackets
    can_w, can_d = 7.6, 2.05
    can_y = front_y - can_d * 0.5 + 0.06
    core.make_box(
        "Platform_CanopyDeck",
        size=(can_w, can_d, 0.11),
        location=(hx, can_y, 3.18),
        rotation=(-0.18, 0.0, 0.0),
        material=pal["zinc_canopy"],
        parent=root,
        bevel=0.01,
    )
    core.make_box(
        "Platform_CanopyValance",
        size=(can_w, 0.06, 0.22),
        location=(hx, front_y - can_d + 0.12, 2.92),
        material=pal["spruce_warm"],
        parent=root,
    )
    for idx, bx in enumerate((-3.2, -1.1, 1.1, 3.2)):
        core.make_box(
            f"Canopy_Arm_{idx}",
            size=(0.12, can_d - 0.15, 0.13),
            location=(hx + bx, can_y, 3.08),
            rotation=(-0.18, 0.0, 0.0),
            material=pal["iron_dark"],
            parent=root,
        )
        core.make_box(
            f"Canopy_Strut_{idx}",
            size=(0.10, 1.55, 0.11),
            location=(hx + bx, front_y - 0.58, 2.62),
            rotation=(-0.62, 0.0, 0.0),
            material=pal["iron_dark"],
            parent=root,
        )

    # Illuminated double-sided Swiss station clock suspended under canopy
    clk_x, clk_y, clk_z = hx + 0.25, front_y - 1.38, 2.66
    box_z("Clock_HangerStem", 0.08, 0.08, clk_z + 0.30, 3.08, x=clk_x, y=clk_y, material=pal["iron_dark"], parent=root)
    core.make_cylinder(
        "Clock_DrumRim",
        radius=0.34,
        depth=0.18,
        vertices=24,
        location=(clk_x, clk_y, clk_z),
        rotation=(0.0, math.pi * 0.5, 0.0),
        material=pal["steel_brushed"],
        parent=root,
    )
    for side, stag in ((-1.0, "W"), (1.0, "E")):
        cx = clk_x + side * 0.088
        core.make_cylinder(
            f"Clock_Face_{stag}",
            radius=0.29,
            depth=0.025,
            vertices=24,
            location=(cx, clk_y, clk_z),
            rotation=(0.0, math.pi * 0.5, 0.0),
            material=pal["clock_dial"],
            parent=root,
        )
        # Hour hand, minute hand & iconic red Swiss paddle second hand
        core.make_box(
            f"Clock_HourHand_{stag}",
            size=(0.02, 0.035, 0.16),
            location=(cx + side * 0.018, clk_y - 0.03, clk_z + 0.05),
            rotation=(0.45, 0.0, 0.0),
            material=pal["iron_dark"],
            parent=root,
            bevel=0.002,
        )
        core.make_box(
            f"Clock_MinHand_{stag}",
            size=(0.02, 0.025, 0.23),
            location=(cx + side * 0.022, clk_y + 0.05, clk_z + 0.06),
            rotation=(-0.60, 0.0, 0.0),
            material=pal["iron_dark"],
            parent=root,
            bevel=0.002,
        )
        core.make_box(
            f"Clock_RedSecHand_{stag}",
            size=(0.02, 0.018, 0.24),
            location=(cx + side * 0.026, clk_y + 0.04, clk_z - 0.04),
            rotation=(0.85, 0.0, 0.0),
            material=pal["swiss_red"],
            parent=root,
            bevel=0.002,
        )

    # Slatted wooden waiting bench under canopy
    bx0, by0 = hx - 1.95, front_y - 0.42
    for leg_dx, ltag in ((-0.78, "L"), (0.78, "R")):
        box_z(f"Bench_Leg_{ltag}", 0.08, 0.46, 0.55, 0.98, x=bx0 + leg_dx, y=by0, material=pal["iron_dark"], parent=root)
        box_z(f"Bench_BackPost_{ltag}", 0.07, 0.08, 0.95, 1.44, x=bx0 + leg_dx, y=by0 + 0.19, material=pal["iron_dark"], parent=root)
    for sl_i, sy_off in enumerate((-0.14, 0.0, 0.14)):
        box_z(f"Bench_SeatSlat_{sl_i}", 1.82, 0.11, 0.96, 1.01, x=bx0, y=by0 + sy_off, material=pal["spruce_warm"], parent=root, bevel=0.006)
    for bk_i, bz_off in enumerate((1.16, 1.32)):
        box_z(f"Bench_BackSlat_{bk_i}", 1.82, 0.05, bz_off, bz_off + 0.10, x=bx0, y=by0 + 0.18, material=pal["spruce_warm"], parent=root, bevel=0.006)

    # Red/white Swiss station signboard on twin iron posts
    sx0, sy0 = -4.25, -0.35
    for pdx, ptag in ((-0.92, "L"), (0.92, "R")):
        core.make_cylinder(f"Sign_Post_{ptag}", 0.05, 1.95, vertices=12, location=(sx0 + pdx, sy0, 1.52), material=pal["iron_dark"], parent=root)
    box_z("Sign_WhiteBorder", 2.12, 0.09, 1.82, 2.42, x=sx0, y=sy0, material=pal["sign_white"], parent=root, bevel=0.01)
    box_z("Sign_RedPanel", 1.98, 0.11, 1.88, 2.36, x=sx0, y=sy0, material=pal["swiss_red"], parent=root, bevel=0.008)
    # Crisp Swiss cross emblem + white lettering plaque bar on signboard
    box_z("Sign_CrossH", 0.28, 0.13, 2.08, 2.16, x=sx0 - 0.68, y=sy0, material=pal["sign_white"], parent=root, bevel=0.003)
    box_z("Sign_CrossV", 0.08, 0.13, 1.98, 2.26, x=sx0 - 0.68, y=sy0, material=pal["sign_white"], parent=root, bevel=0.003)
    box_z("Sign_NameBar", 1.05, 0.13, 2.06, 2.18, x=sx0 + 0.22, y=sy0, material=pal["sign_white"], parent=root, bevel=0.003)

    # Two warm 2600K cast-iron platform lamp posts + entrance wall lantern
    for lx, ltag in ((-5.15, "West"), (4.95, "East")):
        core.make_cylinder(f"PlatformLamp_Base_{ltag}", 0.14, 0.55, vertices=12, location=(lx, -1.45, 0.82), material=pal["iron_dark"], parent=root)
        core.make_cylinder(f"PlatformLamp_Pole_{ltag}", 0.06, 2.25, vertices=12, location=(lx, -1.45, 2.15), material=pal["iron_dark"], parent=root)
        add_wall_lantern(f"PlatformLamp_Head_{ltag}", lx, -1.45, 3.42, pal["iron_dark"], pal["lantern_glow"], root, scale=1.25)
    add_wall_lantern("Door_Lantern", hx + 0.15, front_y - 0.18, 2.45, pal["iron_dark"], pal["lantern_glow"], root)

    return root


# ---------------------------------------------------------------------------
# 4. church_alpine_spire (~11m x 6m, spire ~17m, whitewashed valley church)
# ---------------------------------------------------------------------------

def build_church_alpine_spire() -> bpy.types.Object:
    core.reset_scene()
    pal = build_palette()
    root = core.create_empty("church_alpine_spire")

    # Church aligned along X (~11.2m total length x ~6.0m width):
    # West bell tower at x = -3.85m, nave x = -2.2..+3.3m, choir apse x = +3.3..+5.3m

    # Stone foundation plinth extending down to z = -1.40 m
    box_z("Plinth_Tower", 3.65, 3.65, -1.40, 0.48, x=-3.85, y=0.0, material=pal["stone_dark"], parent=root, bevel=0.03)
    box_z("Plinth_Nave", 5.80, 6.05, -1.40, 0.45, x=0.55, y=0.0, material=pal["stone_mid"], parent=root, bevel=0.03)
    core.make_cylinder("Plinth_Apse", 2.25, 1.85, vertices=8, location=(3.45, 0.0, -0.475), material=pal["stone_dark"], parent=root)

    # Entrance steps at west tower portal (doorway grade at z = 0.0 m)
    for st in range(3):
        box_z(
            f"Portal_Step_{st}",
            2.15 - st * 0.14,
            0.38,
            -0.30,
            0.15 * (st + 1),
            x=-5.68 - (2 - st) * 0.28,
            y=0.0,
            material=pal["stone_light"],
            parent=root,
        )

    # Whitewashed nave walls & stepped masonry side buttresses
    nave_x, nave_l, nave_w = 0.55, 5.60, 5.60
    box_z("Nave_WhitewashWalls", nave_l, nave_w, 0.45, 5.45, x=nave_x, y=0.0, material=pal["whitewash"], parent=root, bevel=0.025)
    for bx in (-1.75, -0.20, 1.35, 2.90):
        for sy, stag in ((-1.0, "S"), (1.0, "N")):
            by = sy * (nave_w * 0.5 + 0.18)
            box_z(f"Buttress_Low_{stag}_{int(bx*10)}", 0.44, 0.46, -1.40, 3.20, x=bx, y=by, material=pal["whitewash"], parent=root)
            box_z(f"Buttress_Up_{stag}_{int(bx*10)}", 0.38, 0.30, 3.20, 5.10, x=bx, y=sy * (nave_w * 0.5 + 0.12), material=pal["whitewash"], parent=root)
            core.make_box(
                f"Buttress_SlateCap_{stag}_{int(bx*10)}",
                size=(0.44, 0.38, 0.09),
                location=(bx, sy * (nave_w * 0.5 + 0.15), 5.14),
                rotation=(sy * 0.38, 0.0, 0.0),
                material=pal["slate_dark"],
                parent=root,
            )

    # Nave dark-slate pitched roof (ridge along X, yaw = pi/2)
    overhang = 0.46
    roof_h = 2.75
    eaves_z = 5.45 - roof_h * (overhang / (nave_w * 0.5 + overhang))
    ridge_z = eaves_z + roof_h

    make_gable_prism(
        "Nave_GablePrism",
        width=nave_w,
        length=nave_l,
        base_z=5.38,
        ridge_z=ridge_z - 0.04,
        x=nave_x,
        y=0.0,
        yaw=math.pi * 0.5,
        material=pal["whitewash"],
        parent=root,
    )
    make_pitched_roof(
        "Nave_SlateRoof",
        width=nave_w,
        length=nave_l,
        height=roof_h,
        eaves_z=eaves_z,
        overhang=overhang,
        thickness=0.15,
        x=nave_x,
        y=0.0,
        yaw=math.pi * 0.5,
        material=pal["slate_dark"],
        parent=root,
    )

    # Eastern faceted choir apse & conical slate apse roof
    core.make_cylinder(
        "Apse_Walls",
        radius=2.12,
        depth=4.65,
        vertices=8,
        location=(3.45, 0.0, 2.775),
        rotation=(0.0, 0.0, math.pi / 8.0),
        material=pal["whitewash"],
        parent=root,
    )
    core.make_cone(
        "Apse_SlateRoof",
        radius1=2.38,
        radius2=0.08,
        depth=2.30,
        vertices=8,
        location=(3.45, 0.0, 6.22),
        rotation=(0.0, 0.0, math.pi / 8.0),
        material=pal["slate_dark"],
        parent=root,
    )

    # Square whitewashed bell tower (z = 0.48 .. 10.65 m) with belfry chamber
    tx = -3.85
    tw = 3.35
    box_z("Tower_LowerShaft", tw, tw, 0.48, 8.35, x=tx, y=0.0, material=pal["whitewash"], parent=root, bevel=0.025)
    box_z("Tower_MidCornice", tw + 0.20, tw + 0.20, 5.42, 5.58, x=tx, y=0.0, material=pal["stone_light"], parent=root)
    box_z("Tower_BelfrySill", tw + 0.24, tw + 0.24, 8.32, 8.50, x=tx, y=0.0, material=pal["stone_light"], parent=root)

    # Open belfry level (z = 8.50 .. 10.35 m): 4 corner masonry piers + central colonnettes + bronze bell inside!
    for sx, xtag in ((-1.0, "W"), (1.0, "E")):
        for sy, ytag in ((-1.0, "S"), (1.0, "N")):
            box_z(
                f"Belfry_CornerPier_{xtag}_{ytag}",
                0.68,
                0.68,
                8.50,
                10.42,
                x=tx + sx * (tw * 0.5 - 0.34),
                y=sy * (tw * 0.5 - 0.34),
                material=pal["whitewash"],
                parent=root,
            )
    # Central stone colonnettes in each of the 4 belfry openings
    for c_pos, ctag in (((tx - tw * 0.5 + 0.22, 0.0), "W"), ((tx + tw * 0.5 - 0.22, 0.0), "E"), ((tx, -tw * 0.5 + 0.22), "S"), ((tx, tw * 0.5 - 0.22), "N")):
        core.make_cylinder(f"Belfry_Colonnette_{ctag}", 0.10, 1.55, vertices=10, location=(c_pos[0], c_pos[1], 9.28), material=pal["stone_light"], parent=root)
    box_z("Belfry_TopEntablature", tw + 0.22, tw + 0.22, 10.12, 10.62, x=tx, y=0.0, material=pal["whitewash"], parent=root)

    # Visible cast-bronze church bell hanging inside the belfry
    box_z("Bell_YokeBeam", 0.22, 1.45, 9.85, 10.05, x=tx, y=0.0, material=pal["larch_dark"], parent=root)
    core.make_cone("Bell_BronzeBody", radius1=0.52, radius2=0.22, depth=0.72, vertices=16, location=(tx, 0.0, 9.46), material=pal["bronze_bell"], parent=root)
    core.make_icosphere("Bell_Clapper", radius=0.10, subdivisions=1, location=(tx, 0.0, 9.06), material=pal["iron_dark"], parent=root)

    # Tower clock faces on all 4 facades (z = 7.12 m)
    for face_dir, (cx, cy), rot in (
        ("W", (tx - tw * 0.5 - 0.03, 0.0), (0.0, math.pi * 0.5, 0.0)),
        ("E", (tx + tw * 0.5 + 0.03, 0.0), (0.0, math.pi * 0.5, 0.0)),
        ("S", (tx, -tw * 0.5 - 0.03), (math.pi * 0.5, 0.0, 0.0)),
        ("N", (tx, tw * 0.5 + 0.03), (math.pi * 0.5, 0.0, 0.0)),
    ):
        core.make_cylinder(f"TowerClock_GoldRim_{face_dir}", 0.54, 0.07, vertices=24, location=(cx, cy, 7.12), rotation=rot, material=pal["gold_finial"], parent=root)
        core.make_cylinder(f"TowerClock_Dial_{face_dir}", 0.46, 0.09, vertices=24, location=(cx, cy, 7.12), rotation=rot, material=pal["clock_dial"], parent=root)
        core.make_box(f"TowerClock_Hand_{face_dir}", size=(0.06, 0.06, 0.34), location=(cx, cy, 7.22), material=pal["iron_dark"], parent=root, bevel=0.004)

    # Tall pointed dark-slate steeple (z = 10.58 .. 15.90 m) + gold finial & cross reaching ~17.05 m!
    core.make_cone(
        "Steeple_FlaredSkirt",
        radius1=2.62,
        radius2=1.62,
        depth=1.05,
        vertices=4,
        location=(tx, 0.0, 11.10),
        rotation=(0.0, 0.0, math.pi * 0.25),
        material=pal["slate_dark"],
        parent=root,
    )
    core.make_cone(
        "Steeple_OctagonalSpire",
        radius1=1.64,
        radius2=0.09,
        depth=4.45,
        vertices=8,
        location=(tx, 0.0, 13.72),
        rotation=(0.0, 0.0, math.pi / 8.0),
        material=pal["slate_dark"],
        parent=root,
    )
    # Gold orb finial + glowing/metallic gold cross (z = 15.90 .. 17.06 m -> spire height ~17m!)
    core.make_icosphere("Finial_GoldOrb", radius=0.20, subdivisions=2, location=(tx, 0.0, 16.02), material=pal["gold_finial"], parent=root)
    box_z("Finial_CrossMast", 0.09, 0.09, 15.88, 17.05, x=tx, y=0.0, material=pal["gold_finial"], parent=root, bevel=0.01)
    box_z("Finial_CrossArm", 0.09, 0.64, 16.64, 16.73, x=tx, y=0.0, material=pal["gold_finial"], parent=root, bevel=0.01)

    # Arched west entrance portal + rose window + warm 2600K glowing lancet windows
    box_z("Portal_Jambs", 0.22, 1.56, 0.45, 2.70, x=tx - tw * 0.5 - 0.02, y=0.0, material=pal["stone_light"], parent=root)
    box_z("Portal_OakDoors", 0.12, 1.24, 0.48, 2.60, x=tx - tw * 0.5 - 0.05, y=0.0, material=pal["larch_dark"], parent=root)
    core.make_cylinder(
        "Portal_TympanumGlow",
        radius=0.60,
        depth=0.14,
        vertices=16,
        location=(tx - tw * 0.5 - 0.03, 0.0, 2.62),
        rotation=(0.0, math.pi * 0.5, 0.0),
        material=pal["window_amber"],
        parent=root,
    )
    # Circular west rose window above portal
    core.make_cylinder(
        "West_RoseFrame",
        radius=0.62,
        depth=0.14,
        vertices=20,
        location=(tx - tw * 0.5 - 0.02, 0.0, 4.35),
        rotation=(0.0, math.pi * 0.5, 0.0),
        material=pal["stone_light"],
        parent=root,
    )
    core.make_cylinder(
        "West_RoseGlass2600K",
        radius=0.50,
        depth=0.16,
        vertices=20,
        location=(tx - tw * 0.5 - 0.02, 0.0, 4.35),
        rotation=(0.0, math.pi * 0.5, 0.0),
        material=pal["window_amber"],
        parent=root,
    )
    add_wall_lantern("Portal_Lantern", tx - tw * 0.5 - 0.22, -1.02, 2.35, pal["iron_dark"], pal["lantern_glow"], root)

    # 6 tall glowing lancet windows along nave sides + 2 apse lancets
    for idx, wx in enumerate((-0.98, 0.58, 2.12)):
        add_glowing_window(
            f"Lancet_South_{idx}", wx, -nave_w * 0.5, 2.85, 0.78, 2.15, "-Y",
            pal["stone_light"], pal["window_amber"], root, lancet_arch=True,
        )
        add_glowing_window(
            f"Lancet_North_{idx}", wx, nave_w * 0.5, 2.85, 0.78, 2.15, "+Y",
            pal["stone_light"], pal["window_amber"], root, lancet_arch=True,
        )
    add_glowing_window(
        "Lancet_EastApse", 5.38, 0.0, 2.85, 0.72, 1.95, "+X",
        pal["stone_light"], pal["window_amber"], root, lancet_arch=True,
    )

    return root


# ---------------------------------------------------------------------------
# 5. hut_shepherd_alm (~5.5m x 4.5m, high-pasture rustic stone & log hut)
# ---------------------------------------------------------------------------

def build_hut_shepherd_alm() -> bpy.types.Object:
    core.reset_scene()
    pal = build_palette()
    root = core.create_empty("hut_shepherd_alm")

    w_x, l_y = 5.2, 4.2

    # Dry-stone foundation plinth down to z = -1.40 m + lower rubble-stone wall up to z = 1.32 m
    box_z("Plinth_DryStoneDeep", w_x + 0.34, l_y + 0.34, -1.40, 0.08, material=pal["stone_dark"], parent=root, bevel=0.04)
    box_z("Walls_RubbleStone", w_x + 0.14, l_y + 0.14, 0.08, 1.32, material=pal["stone_mid"], parent=root, bevel=0.035)

    # Irregular protruding mountain fieldstone boulders embedded at plinth corners
    for idx, (cx, cy, cz) in enumerate((
        (-2.65, -2.15, 0.25), (2.65, -2.15, 0.32), (-2.65, 2.15, 0.28), (2.65, 2.15, 0.22),
        (-2.62, -2.10, 0.85), (2.60, -2.12, 0.90), (0.0, -2.22, -0.10),
    )):
        core.make_icosphere(
            f"Fieldstone_Boulder_{idx}",
            radius=0.30,
            subdivisions=1,
            scale=(1.2, 1.0, 0.65),
            location=(cx, cy, cz),
            material=pal["stone_light"] if idx % 2 == 0 else pal["stone_dark"],
            parent=root,
            jitter=0.22,
            seed=idx + 17,
        )

    # Rustic saddle-notched round-log upper walls (z = 1.32 .. 2.48 m)
    box_z("Walls_InnerCore", w_x - 0.10, l_y - 0.10, 1.28, 2.48, material=pal["larch_dark"], parent=root)
    for row in range(5):
        zc = 1.44 + row * 0.23
        for sy, ytag in ((-1.0, "F"), (1.0, "B")):
            core.make_cylinder(
                f"LogWall_X_{row}_{ytag}",
                radius=0.125,
                depth=w_x + 0.52,
                vertices=10,
                location=(0.0, sy * (l_y * 0.5), zc),
                rotation=(0.0, math.pi * 0.5, 0.0),
                material=pal["larch_dark"] if row % 2 == 0 else pal["larch_mid"],
                parent=root,
            )
        for sx, xtag in ((-1.0, "L"), (1.0, "R")):
            core.make_cylinder(
                f"LogWall_Y_{row}_{xtag}",
                radius=0.125,
                depth=l_y + 0.52,
                vertices=10,
                location=(sx * (w_x * 0.5), 0.0, zc + 0.11),
                rotation=(math.pi * 0.5, 0.0, 0.0),
                material=pal["larch_mid"] if row % 2 == 0 else pal["larch_dark"],
                parent=root,
            )

    # Low-pitched Schwerdach shingle roof weighted by timber poles & alpine stones
    overhang = 0.55
    roof_h = 1.05
    hw = w_x * 0.5 + overhang
    eaves_z = 2.48 - roof_h * (overhang / hw)
    ridge_z = eaves_z + roof_h
    slope_angle = math.atan2(roof_h, hw)

    make_gable_prism(
        "Hut_GableLogs",
        width=w_x,
        length=l_y,
        base_z=2.42,
        ridge_z=ridge_z - 0.03,
        material=pal["larch_dark"],
        parent=root,
    )
    make_pitched_roof(
        "Hut_LowPitchRoof",
        width=w_x,
        length=l_y,
        height=roof_h,
        eaves_z=eaves_z,
        overhang=overhang,
        thickness=0.13,
        material=pal["shingle_roof"],
        parent=root,
    )
    add_roof_rafters(
        "HutRoof",
        width=w_x,
        length=l_y,
        height=roof_h,
        eaves_z=eaves_z,
        overhang=overhang,
        count=6,
        material=pal["larch_mid"],
        parent=root,
    )

    # Timber weighting poles (Stangen) + alpine fieldstones holding down the roof
    pole_len = l_y + overhang * 1.85
    stone_idx = 0
    for side, stag in ((-1.0, "L"), (1.0, "R")):
        for p_i, frac in enumerate((0.24, 0.52, 0.80)):
            px = side * hw * frac
            pz = eaves_z + roof_h * (1.0 - frac) + 0.11
            core.make_cylinder(
                f"WeightPole_{stag}_{p_i}",
                radius=0.055,
                depth=pole_len,
                vertices=8,
                location=(px, 0.0, pz),
                rotation=(math.pi * 0.5, 0.0, 0.0),
                material=pal["spruce_warm"],
                parent=root,
            )
            for sy_pos in (-1.55, -0.45, 0.65, 1.60):
                stone_idx += 1
                core.make_icosphere(
                    f"RoofWeightStone_{stone_idx:02d}",
                    radius=0.19,
                    subdivisions=1,
                    scale=(1.25, 1.05, 0.42),
                    location=(px - side * 0.05, sy_pos + (p_i % 2) * 0.12, pz + 0.075),
                    rotation=(0.0, side * slope_angle, (stone_idx * 0.7)),
                    material=pal["stone_light"] if stone_idx % 2 == 0 else pal["stone_mid"],
                    parent=root,
                    jitter=0.22,
                    seed=stone_idx * 5,
                )

    # Iron stove pipe chimney
    core.make_cylinder("Hearth_FluePipe", 0.11, 1.05, vertices=10, location=(1.15, 0.85, ridge_z + 0.25), material=pal["iron_dark"], parent=root)
    core.make_cone("Hearth_RainCap", 0.22, 0.03, 0.12, vertices=10, location=(1.15, 0.85, ridge_z + 0.83), material=pal["iron_dark"], parent=root)

    # Low heavy plank shepherd door + milk churn & bench outside + warm 2600K windows
    box_z("Hut_DoorFrame", 1.08, 0.16, 0.08, 1.92, x=-0.55, y=-l_y * 0.5 - 0.06, material=pal["larch_dark"], parent=root)
    box_z("Hut_DoorPlanks", 0.88, 0.10, 0.10, 1.84, x=-0.55, y=-l_y * 0.5 - 0.10, material=pal["spruce_warm"], parent=root)
    add_wall_lantern("Hut_DoorLantern", 0.22, -l_y * 0.5 - 0.20, 1.75, pal["iron_dark"], pal["lantern_glow"], root, scale=0.88)

    # Wooden milk bench & aluminum alpine milk churn by door
    box_z("MilkBench_Top", 1.15, 0.36, 0.44, 0.50, x=1.25, y=-l_y * 0.5 - 0.32, material=pal["spruce_warm"], parent=root)
    core.make_cylinder("MilkChurn_Body", 0.16, 0.52, vertices=12, location=(1.50, -l_y * 0.5 - 0.32, 0.76), material=pal["steel_brushed"], parent=root)
    core.make_cylinder("MilkChurn_Neck", 0.11, 0.16, vertices=12, location=(1.50, -l_y * 0.5 - 0.32, 1.08), material=pal["steel_brushed"], parent=root)

    add_glowing_window("HutWin_Front", 1.35, -l_y * 0.5 - 0.04, 1.65, 0.78, 0.74, "-Y", pal["spruce_warm"], pal["window_amber"], root, shutter_mat=pal["larch_mid"])
    add_glowing_window("HutWin_Back", 0.0, l_y * 0.5 + 0.04, 1.65, 0.78, 0.74, "+Y", pal["spruce_warm"], pal["window_amber"], root)
    add_glowing_window("HutWin_Left", -w_x * 0.5 - 0.04, 0.0, 1.65, 0.76, 0.72, "-X", pal["spruce_warm"], pal["window_amber"], root)
    add_glowing_window("HutWin_Right", w_x * 0.5 + 0.04, 0.0, 1.65, 0.76, 0.72, "+X", pal["spruce_warm"], pal["window_amber"], root)

    return root


# ---------------------------------------------------------------------------
# 6. fence_pasture_wood (4.5m rustic crossed-rail fence, z = -0.3 .. 1.1 m)
# ---------------------------------------------------------------------------

def build_fence_pasture_wood() -> bpy.types.Object:
    core.reset_scene()
    pal = build_palette()
    root = core.create_empty("fence_pasture_wood")

    # Exact span: 4.5 m along X [-2.25, +2.25], height range z = -0.30 .. +1.10 m
    post_xs = (-2.18, -0.73, 0.73, 2.18)

    # 4 pairs of weathered split-larch twin vertical stakes driven to z = -0.30 m, tops at z = +1.10 m
    for idx, px in enumerate(post_xs):
        for side, stag in ((-1.0, "F"), (1.0, "B")):
            box_z(
                f"Fence_Stake_{idx}_{stag}",
                0.095,
                0.085,
                -0.30,
                1.10,
                x=px,
                y=side * 0.075,
                material=pal["larch_dark"] if idx % 2 == 0 else pal["larch_mid"],
                parent=root,
                bevel=0.012,
            )
        # Iron / split-withe binding collar tying each twin stake pair
        core.make_box(
            f"Fence_BindingCollar_{idx}",
            size=(0.13, 0.26, 0.055),
            location=(px, 0.0, 0.94),
            material=pal["iron_dark"],
            parent=root,
            bevel=0.006,
        )

    # Upper & lower horizontal split-larch rider rails spanning 4.50 m
    core.make_box(
        "Fence_TopRiderRail",
        size=(4.50, 0.065, 0.085),
        location=(0.0, 0.0, 0.92),
        material=pal["larch_mid"],
        parent=root,
        bevel=0.01,
    )
    core.make_box(
        "Fence_LowerRail",
        size=(4.50, 0.060, 0.080),
        location=(0.0, 0.0, 0.25),
        material=pal["larch_dark"],
        parent=root,
        bevel=0.01,
    )

    # Rustic crossed-rail X-pickets (Kreuzzaun) filling all 3 bays (z stays strictly within 0.04 .. 1.06 m)
    for bay in range(3):
        bay_x0 = post_xs[bay]
        bay_x1 = post_xs[bay + 1]
        for cross_i in range(4):
            cx = bay_x0 + 0.22 + cross_i * ((bay_x1 - bay_x0 - 0.44) / 3.0)
            for tilt_s, ttag, y_off in ((-1.0, "A", -0.025), (1.0, "B", 0.025)):
                core.make_box(
                    f"Fence_CrossRail_B{bay}_{cross_i}_{ttag}",
                    size=(0.065, 0.042, 0.96),
                    location=(cx, y_off, 0.56),
                    rotation=(0.0, tilt_s * 0.42, 0.0),
                    material=pal["spruce_warm"] if (bay + cross_i) % 2 == 0 else pal["larch_mid"],
                    parent=root,
                    bevel=0.006,
                )

    return root


# ---------------------------------------------------------------------------
# Registry & CLI Entrypoint
# ---------------------------------------------------------------------------

VILLAGE_BUILDERS = [
    ("chalet_swiss_balcony", build_chalet_swiss_balcony),
    ("chalet_alpine_cottage", build_chalet_alpine_cottage),
    ("station_alpine_halt", build_station_alpine_halt),
    ("church_alpine_spire", build_church_alpine_spire),
    ("hut_shepherd_alm", build_hut_shepherd_alm),
    ("fence_pasture_wood", build_fence_pasture_wood),
]


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Build 6 Swiss Alpine Village 3D assets.")
    default_out = Path(__file__).resolve().parents[1]
    parser.add_argument("--out-dir", type=str, default=str(default_out), help="Output models directory (contains glb/ and blend/).")
    parser.add_argument("--only", type=str, default="", help="Optional single asset slug to build.")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    glb_dir = out_dir / "glb"
    blend_dir = out_dir / "blend"

    results = []
    for slug, fn in VILLAGE_BUILDERS:
        if args.only and slug != args.only:
            continue
        root = fn()
        bbox_min, bbox_max = compute_bounds(root)
        meta = core.export_asset(
            root_obj=root,
            glb_path=glb_dir / f"{slug}.glb",
            blend_path=blend_dir / f"{slug}.blend",
        )
        meta["slug"] = slug
        meta["bbox_min"] = bbox_min
        meta["bbox_max"] = bbox_max
        meta["dimensions_m"] = [round(bbox_max[i] - bbox_min[i], 3) for i in range(3)]
        results.append(meta)

    if not results:
        raise SystemExit(f"Unknown --only slug '{args.only}'. Valid: {[s for s, _ in VILLAGE_BUILDERS]}")

    print(json.dumps({"pack": "alpine_village_core", "count": len(results), "assets": results}, indent=2))


if __name__ == "__main__":
    main()
