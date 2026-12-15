"""Procedural Blender 4.0 builder for 5 distinct Alpine heritage railway carriages.

Run headless via:
    blender -b --factory-startup -P models/builders/coaches_builder.py

Exports both .glb (models/glb/coach_*.glb) and .blend (models/blend/coach_*.blend):
1. coach_green_1st         - Deep Alpine Fir Green (#214E3E) 1st-Class Heritage Salon Coach
2. coach_ochre_2nd         - Warm Mustard Ochre (#C98B2E) 2nd-Class Classic Open-Balcony Coach
3. coach_terracotta_bistro - Rich Terracotta (#B84B39) Alpine Dining & Bistro Car
4. coach_teal_panorama     - Slate Alpine Teal (#2E5E73) Glacier Panorama Observation Coach
5. coach_red_baggage       - Swiss Crimson (#9E2B25) Post & Baggage Van

Coordinate convention (Blender metric before glTF Y-up export):
- +X forward along track (x = -5.20..+5.20, total length 10.40 m)
- Y left/right (body width ~2.54 m, narrow-gauge rails at y = ±0.52 m)
- +Z up (z = 0.0 at bottom of wheel tread resting on rail top, roof peak ~3.55 m)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector

MODELS_DIR = Path(__file__).resolve().parents[1]
if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))

from bpy_core import (  # noqa: E402
    assign_material,
    create_empty,
    export_asset,
    make_box,
    make_cone,
    make_cylinder,
    make_material,
    reset_scene,
    set_shading,
)

GLB_DIR = MODELS_DIR / "glb"
BLEND_DIR = MODELS_DIR / "blend"

BOGIE_CENTERS_X = (-3.35, 3.35)
BOGIE_HALF_WHEELBASE = 0.70
AXLE_POSITIONS_X = (
    BOGIE_CENTERS_X[0] - BOGIE_HALF_WHEELBASE,  # -4.05 -> Wheel_Coach_0
    BOGIE_CENTERS_X[0] + BOGIE_HALF_WHEELBASE,  # -2.65 -> Wheel_Coach_1
    BOGIE_CENTERS_X[1] - BOGIE_HALF_WHEELBASE,  # +2.65 -> Wheel_Coach_2
    BOGIE_CENTERS_X[1] + BOGIE_HALF_WHEELBASE,  # +4.05 -> Wheel_Coach_3
)
WHEEL_RADIUS = 0.42
RAIL_Y = 0.52


# ---------------------------------------------------------------------------
# Color & Material Helpers
# ---------------------------------------------------------------------------

def hex_to_linear(hex_str: str) -> tuple[float, float, float]:
    """Convert sRGB hex string (#RRGGBB) to Blender scene-linear RGB."""
    h = hex_str.lstrip("#")
    srgb = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]

    def _c(v: float) -> float:
        return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4

    return (_c(srgb[0]), _c(srgb[1]), _c(srgb[2]))


def build_common_materials() -> dict[str, bpy.types.Material]:
    """Create shared mechanical, trim, interior, and emissive PBR materials."""
    return {
        "charcoal_steel": make_material(
            "Mat_Charcoal_Steel", hex_to_linear("#23272D"), roughness=0.52, metallic=0.65
        ),
        "dark_iron": make_material(
            "Mat_Dark_Iron", hex_to_linear("#181B20"), roughness=0.56, metallic=0.58
        ),
        "bright_steel": make_material(
            "Mat_Bright_Steel", hex_to_linear("#C0C8D0"), roughness=0.25, metallic=0.90
        ),
        "rubber": make_material(
            "Mat_Rubber_Bellows", hex_to_linear("#1C1E22"), roughness=0.86, metallic=0.04
        ),
        "roof_slate": make_material(
            "Mat_Roof_Slate", hex_to_linear("#353A42"), roughness=0.62, metallic=0.22
        ),
        "roof_dark": make_material(
            "Mat_Roof_Trim", hex_to_linear("#262A30"), roughness=0.66, metallic=0.28
        ),
        "cream": make_material(
            "Mat_Cream_Trim", hex_to_linear("#F2E8D5"), roughness=0.44, metallic=0.02
        ),
        "white": make_material(
            "Mat_Swiss_White", hex_to_linear("#F7F6F2"), roughness=0.40, metallic=0.0
        ),
        "brass": make_material(
            "Mat_Polished_Brass", hex_to_linear("#D6A446"), roughness=0.27, metallic=0.88
        ),
        "gold_trim": make_material(
            "Mat_Gold_Pinstripe", hex_to_linear("#E3B95B"), roughness=0.32, metallic=0.76
        ),
        "wood_dark": make_material(
            "Mat_Dark_Timber", hex_to_linear("#462F20"), roughness=0.72, metallic=0.0
        ),
        "wood_teak": make_material(
            "Mat_Teak_Sash", hex_to_linear("#6E472B"), roughness=0.58, metallic=0.0
        ),
        "seat_dark": make_material(
            "Mat_Seat_Silhouette", hex_to_linear("#281816"), roughness=0.76, metallic=0.0
        ),
        "seat_velvet": make_material(
            "Mat_Seat_Plush", hex_to_linear("#3A1F20"), roughness=0.74, metallic=0.0
        ),
        "warm_2700k": make_material(
            "Mat_Warm_2700K_Panel",
            hex_to_linear("#FFC168"),
            roughness=0.35,
            metallic=0.0,
            emission_color=hex_to_linear("#FFB44E"),
            emission_strength=3.2,
        ),
        "warm_2700k_soft": make_material(
            "Mat_Warm_2700K_Soft",
            hex_to_linear("#FFB85C"),
            roughness=0.45,
            metallic=0.0,
            emission_color=hex_to_linear("#FFA944"),
            emission_strength=2.6,
        ),
        "lamp_shade": make_material(
            "Mat_TableLamp_Glow",
            hex_to_linear("#FFECB8"),
            roughness=0.25,
            metallic=0.0,
            emission_color=hex_to_linear("#FFD984"),
            emission_strength=4.6,
        ),
        "lounge_seat_glow": make_material(
            "Mat_Lounge_Seat_Warm",
            hex_to_linear("#C67D3E"),
            roughness=0.62,
            metallic=0.0,
            emission_color=hex_to_linear("#E89648"),
            emission_strength=0.95,
        ),
        "lounge_headrest": make_material(
            "Mat_Lounge_Headrest_Warm",
            hex_to_linear("#F2E8D5"),
            roughness=0.55,
            metallic=0.0,
            emission_color=hex_to_linear("#FFD494"),
            emission_strength=0.80,
        ),
        "panorama_glass": make_material(
            "Mat_Panorama_Glass",
            hex_to_linear("#C4E2F5"),
            roughness=0.08,
            metallic=0.10,
            alpha=0.16,
        ),
        "enamel_green": make_material(
            "Mat_Plaque_Green", hex_to_linear("#1E3F32"), roughness=0.44, metallic=0.08
        ),
    }


# ---------------------------------------------------------------------------
# Low-Level BMesh Primitive Merge Utilities
# ---------------------------------------------------------------------------

def _bm_merge(
    dst: bmesh.types.BMesh,
    src: bmesh.types.BMesh,
    mat_idx: int = 0,
) -> None:
    vmap = {}
    for v in src.verts:
        vmap[v.index] = dst.verts.new(v.co)
    for f in src.faces:
        nf = dst.faces.new([vmap[v.index] for v in f.verts])
        nf.material_index = mat_idx


def _bm_add_box(
    dst: bmesh.types.BMesh,
    size: tuple[float, float, float],
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rot_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
    mat_idx: int = 0,
) -> None:
    tmp = bmesh.new()
    bmesh.ops.create_cube(tmp, size=1.0)
    bmesh.ops.scale(tmp, vec=Vector(size), verts=tmp.verts)
    if any(abs(a) > 1e-6 for a in rot_euler):
        rmat = Euler(rot_euler, "XYZ").to_matrix()
        bmesh.ops.rotate(tmp, cent=Vector((0.0, 0.0, 0.0)), matrix=rmat, verts=tmp.verts)
    bmesh.ops.translate(tmp, vec=Vector(center), verts=tmp.verts)
    _bm_merge(dst, tmp, mat_idx=mat_idx)
    tmp.free()


def _bm_add_cylinder_y(
    dst: bmesh.types.BMesh,
    r1: float,
    r2: float,
    length_y: float,
    center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    segs: int = 18,
    mat_idx: int = 0,
) -> None:
    tmp = bmesh.new()
    bmesh.ops.create_cone(
        tmp,
        cap_ends=True,
        cap_tris=False,
        segments=segs,
        radius1=r1,
        radius2=r2,
        depth=length_y,
    )
    rmat = Euler((-math.pi * 0.5, 0.0, 0.0), "XYZ").to_matrix()
    bmesh.ops.rotate(tmp, cent=Vector((0.0, 0.0, 0.0)), matrix=rmat, verts=tmp.verts)
    bmesh.ops.translate(tmp, vec=Vector(center), verts=tmp.verts)
    _bm_merge(dst, tmp, mat_idx=mat_idx)
    tmp.free()


def _bm_add_annulus_y(
    dst: bmesh.types.BMesh,
    r_in: float,
    r_out: float,
    y0: float,
    y1: float,
    segs: int = 28,
    mat_idx: int = 0,
) -> None:
    """Create a watertight quad-mesh annular ring coaxial with the Y axis."""
    ylo, yhi = (y0, y1) if y0 < y1 else (y1, y0)
    ring_in_0 = []
    ring_out_0 = []
    ring_in_1 = []
    ring_out_1 = []
    for i in range(segs):
        ang = (2.0 * math.pi * i) / segs
        ca, sa = math.cos(ang), math.sin(ang)
        ring_in_0.append(dst.verts.new((r_in * ca, ylo, r_in * sa)))
        ring_out_0.append(dst.verts.new((r_out * ca, ylo, r_out * sa)))
        ring_in_1.append(dst.verts.new((r_in * ca, yhi, r_in * sa)))
        ring_out_1.append(dst.verts.new((r_out * ca, yhi, r_out * sa)))

    for i in range(segs):
        j = (i + 1) % segs
        # Outer cylindrical tread
        f1 = dst.faces.new((ring_out_0[i], ring_out_0[j], ring_out_1[j], ring_out_1[i]))
        # Inner bore
        f2 = dst.faces.new((ring_in_0[j], ring_in_0[i], ring_in_1[i], ring_in_1[j]))
        # Side -Y face
        f3 = dst.faces.new((ring_in_0[i], ring_in_0[j], ring_out_0[j], ring_out_0[i]))
        # Side +Y face
        f4 = dst.faces.new((ring_out_1[i], ring_out_1[j], ring_in_1[j], ring_in_1[i]))
        for f in (f1, f2, f3, f4):
            f.material_index = mat_idx


# ---------------------------------------------------------------------------
# Spoked Wheel Axle Builder (Wheel_Coach_0..3)
# ---------------------------------------------------------------------------

def build_spoked_wheel_axle(
    index: int,
    ax_x: float,
    root: bpy.types.Object,
    mats: dict[str, bpy.types.Material],
) -> bpy.types.Object:
    """Build single named spoked wheel-axle mesh centered at (ax_x, 0.0, 0.42)."""
    name = f"Wheel_Coach_{index}"
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm = bmesh.new()

    # Material slots: 0 = dark_iron, 1 = bright_steel, 2 = brass
    # Main steel axle shaft running into left & right journal boxes
    _bm_add_cylinder_y(bm, 0.045, 0.045, 1.48, (0.0, 0.0, 0.0), segs=14, mat_idx=1)

    num_spokes = 10
    for side in (-1.0, 1.0):
        yc = side * RAIL_Y  # ±0.52 m

        # Forged wheel-seat collar & cast-iron hub
        _bm_add_cylinder_y(bm, 0.072, 0.072, 0.14, (0.0, yc, 0.0), segs=14, mat_idx=0)
        _bm_add_cylinder_y(bm, 0.118, 0.112, 0.105, (0.0, yc, 0.0), segs=16, mat_idx=0)
        # Outer brass bearing thrust ring
        _bm_add_cylinder_y(bm, 0.056, 0.052, 0.036, (0.0, side * 0.64, 0.0), segs=12, mat_idx=2)

        # 10 radial spokes in the X-Z plane
        for k in range(num_spokes):
            theta = (2.0 * math.pi * k) / num_spokes
            rc = 0.226
            sx = rc * math.cos(theta)
            sz = rc * math.sin(theta)
            _bm_add_box(
                bm,
                size=(0.244, 0.036, 0.030),
                center=(sx, yc, sz),
                rot_euler=(0.0, -theta, 0.0),
                mat_idx=0,
            )

        # Inner cast-iron wheel felloe ring
        _bm_add_annulus_y(bm, 0.336, 0.382, yc - 0.038, yc + 0.038, segs=28, mat_idx=0)

        # Polished steel tire tread (outer radius = 0.420 m -> z_bottom = 0.0 on rail)
        y_tread_in = side * 0.486
        y_tread_out = side * 0.566
        _bm_add_annulus_y(bm, 0.382, WHEEL_RADIUS, y_tread_in, y_tread_out, segs=28, mat_idx=1)

        # Gauge-inside steel wheel flange (|y| = 0.472..0.486)
        y_fl_in = side * 0.472
        y_fl_out = side * 0.486
        _bm_add_annulus_y(bm, 0.382, 0.433, y_fl_in, y_fl_out, segs=28, mat_idx=1)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    mesh.materials.append(mats["dark_iron"])
    mesh.materials.append(mats["bright_steel"])
    mesh.materials.append(mats["brass"])

    obj = bpy.data.objects.new(name, mesh)
    obj.location = (ax_x, 0.0, WHEEL_RADIUS)
    bpy.context.collection.objects.link(obj)
    obj.parent = root
    set_shading(obj, smooth=True, auto_angle_deg=38.0)
    return obj


# ---------------------------------------------------------------------------
# Shared Underframe, Twin Bogies, Buffers & Rubber Gangway Bellows
# ---------------------------------------------------------------------------

def build_running_gear(
    root: bpy.types.Object,
    mats: dict[str, bpy.types.Material],
    prefix: str,
    gangway_style: str = "full",
) -> None:
    """Build detailed charcoal steel underframe, truss rods, brake gear, twin bogies,
    4 named spoked wheelsets (Wheel_Coach_0..3), end buffers, and rubber gangway bellows.
    """
    uf = create_empty(f"{prefix}_Underframe", (0.0, 0.0, 0.0), parent=root)
    steel = mats["charcoal_steel"]
    iron = mats["dark_iron"]
    bright = mats["bright_steel"]
    brass = mats["brass"]
    rubber = mats["rubber"]

    # Longitudinal outer solebars & lower flanges
    for side in (-1.0, 1.0):
        make_box(
            f"{prefix}_Solebar_{'L' if side > 0 else 'R'}",
            size=(9.76, 0.085, 0.17),
            location=(0.0, side * 1.18, 0.955),
            material=steel,
            parent=uf,
            bevel=0.012,
        )
        make_box(
            f"{prefix}_SolebarLip_{'L' if side > 0 else 'R'}",
            size=(9.76, 0.13, 0.03),
            location=(0.0, side * 1.16, 0.875),
            material=steel,
            parent=uf,
            bevel=0.006,
        )
        # Central drawgear spine girders
        make_box(
            f"{prefix}_SpineBeam_{'L' if side > 0 else 'R'}",
            size=(9.72, 0.075, 0.145),
            location=(0.0, side * 0.24, 0.945),
            material=steel,
            parent=uf,
            bevel=0.01,
        )

    # Transverse crossbearers
    for idx, cx in enumerate((-4.25, -3.35, -1.72, 0.0, 1.72, 3.35, 4.25)):
        make_box(
            f"{prefix}_Crossbearer_{idx}",
            size=(0.11, 2.30, 0.135),
            location=(cx, 0.0, 0.945),
            material=steel,
            parent=uf,
            bevel=0.008,
        )

    # Front & rear headstocks / buffer beams
    for ex_i, ex in enumerate((-1.0, 1.0)):
        tag = "Rear" if ex < 0 else "Front"
        make_box(
            f"{prefix}_Headstock_{tag}",
            size=(0.12, 2.50, 0.21),
            location=(ex * 4.88, 0.0, 0.95),
            material=steel,
            parent=uf,
            bevel=0.014,
        )

    # Queenpost underframe truss rods (both sides)
    diag_dx = 1.12
    diag_dz = 0.33
    diag_len = math.hypot(diag_dx, diag_dz)
    diag_pitch = math.atan2(diag_dz, diag_dx)
    for side in (-1.0, 1.0):
        stag = "L" if side > 0 else "R"
        ty = side * 1.09
        for qx in (-1.10, 1.10):
            qtag = "N" if qx < 0 else "P"
            make_box(
                f"{prefix}_Queenpost_{stag}_{qtag}",
                size=(0.055, 0.055, 0.34),
                location=(qx, ty, 0.72),
                material=steel,
                parent=uf,
                bevel=0.006,
            )
            make_box(
                f"{prefix}_QueenpostShoe_{stag}_{qtag}",
                size=(0.10, 0.075, 0.045),
                location=(qx, ty, 0.555),
                material=iron,
                parent=uf,
                bevel=0.005,
            )
        # Horizontal lower tie-rod + central turnbuckle
        make_cylinder(
            f"{prefix}_TrussTie_{stag}",
            radius=0.020,
            depth=2.22,
            vertices=12,
            location=(0.0, ty, 0.56),
            rotation=(0.0, math.pi * 0.5, 0.0),
            material=iron,
            parent=uf,
            bevel=0.0,
        )
        make_cylinder(
            f"{prefix}_Turnbuckle_{stag}",
            radius=0.036,
            depth=0.24,
            vertices=12,
            location=(0.0, ty, 0.56),
            rotation=(0.0, math.pi * 0.5, 0.0),
            material=brass,
            parent=uf,
            bevel=0.005,
        )
        # Diagonal tension rods up to solebar bolsters
        for sx in (-1.0, 1.0):
            make_cylinder(
                f"{prefix}_TrussDiag_{stag}_{'N' if sx < 0 else 'P'}",
                radius=0.020,
                depth=diag_len,
                vertices=12,
                location=(sx * (1.10 + diag_dx * 0.5), ty, 0.56 + diag_dz * 0.5),
                rotation=(0.0, -sx * diag_pitch + math.pi * 0.5, 0.0),
                material=iron,
                parent=uf,
                bevel=0.0,
            )

    # Air-brake cylinder, pushrod, bell-crank lever, auxiliary reservoir & battery box
    make_cylinder(
        f"{prefix}_AirBrakeCylinder",
        radius=0.145,
        depth=0.62,
        vertices=18,
        location=(-0.62, 0.46, 0.75),
        rotation=(0.0, math.pi * 0.5, 0.0),
        material=iron,
        parent=uf,
        bevel=0.012,
        smooth=True,
    )
    make_cylinder(
        f"{prefix}_AirBrakeFlange",
        radius=0.168,
        depth=0.045,
        vertices=18,
        location=(-0.31, 0.46, 0.75),
        rotation=(0.0, math.pi * 0.5, 0.0),
        material=steel,
        parent=uf,
        bevel=0.006,
    )
    make_cylinder(
        f"{prefix}_BrakePistonRod",
        radius=0.024,
        depth=0.52,
        vertices=10,
        location=(-0.03, 0.46, 0.75),
        rotation=(0.0, math.pi * 0.5, 0.0),
        material=bright,
        parent=uf,
        bevel=0.0,
    )
    make_box(
        f"{prefix}_BrakeBellCrank",
        size=(0.07, 0.36, 0.16),
        location=(0.22, 0.32, 0.75),
        rotation=(0.0, 0.0, 0.25),
        material=steel,
        parent=uf,
        bevel=0.006,
    )
    # Longitudinal brake pull-rod to bogies
    make_cylinder(
        f"{prefix}_BrakePullRod",
        radius=0.016,
        depth=4.40,
        vertices=10,
        location=(0.0, 0.16, 0.72),
        rotation=(0.0, math.pi * 0.5, 0.0),
        material=iron,
        parent=uf,
        bevel=0.0,
    )
    # Auxiliary compressed-air reservoir tank
    make_cylinder(
        f"{prefix}_AuxAirReservoir",
        radius=0.155,
        depth=0.90,
        vertices=18,
        location=(0.68, -0.46, 0.75),
        rotation=(0.0, math.pi * 0.5, 0.0),
        material=steel,
        parent=uf,
        bevel=0.02,
        smooth=True,
    )
    for st_i, st_x in enumerate((0.40, 0.96)):
        make_box(
            f"{prefix}_ReservoirStrap_{st_i}",
            size=(0.04, 0.34, 0.24),
            location=(st_x, -0.46, 0.81),
            material=iron,
            parent=uf,
            bevel=0.004,
        )
    # Triple valve & underframe battery box
    make_box(
        f"{prefix}_TripleValve",
        size=(0.16, 0.16, 0.18),
        location=(-0.05, -0.42, 0.78),
        material=iron,
        parent=uf,
        bevel=0.01,
    )
    make_box(
        f"{prefix}_BatteryBox",
        size=(0.76, 0.44, 0.32),
        location=(-0.82, -0.66, 0.74),
        material=steel,
        parent=uf,
        bevel=0.014,
    )
    make_box(
        f"{prefix}_BatteryLatch",
        size=(0.66, 0.025, 0.22),
        location=(-0.82, -0.885, 0.74),
        material=iron,
        parent=uf,
        bevel=0.005,
    )

    # Twin 2-axle bogie assemblies at x = ±3.35
    for b_idx, bx in enumerate(BOGIE_CENTERS_X):
        btag = "Rear" if bx < 0 else "Front"
        bogie = create_empty(f"{prefix}_Bogie_{btag}", (bx, 0.0, 0.0), parent=root)

        # Transverse bolster beam, center pivot turret & inner headstocks
        make_box(
            f"{prefix}_BogieBolster_{btag}",
            size=(0.28, 1.48, 0.13),
            location=(0.0, 0.0, 0.78),
            material=steel,
            parent=bogie,
            bevel=0.012,
        )
        make_cylinder(
            f"{prefix}_BogiePivot_{btag}",
            radius=0.16,
            depth=0.08,
            vertices=16,
            location=(0.0, 0.0, 0.855),
            material=iron,
            parent=bogie,
            bevel=0.008,
        )
        for tx_i, tx in enumerate((-0.94, 0.94)):
            make_box(
                f"{prefix}_BogieTransom_{btag}_{tx_i}",
                size=(0.08, 1.44, 0.09),
                location=(tx, 0.0, 0.69),
                material=steel,
                parent=bogie,
                bevel=0.008,
            )

        for side in (-1.0, 1.0):
            stag = "L" if side > 0 else "R"
            sy = side * 0.74

            # Top side-frame chord & bottom pedestal tie-bar
            make_box(
                f"{prefix}_BogieFrameTop_{btag}_{stag}",
                size=(1.98, 0.085, 0.105),
                location=(0.0, sy, 0.73),
                material=steel,
                parent=bogie,
                bevel=0.01,
            )
            make_box(
                f"{prefix}_BogieTieBar_{btag}_{stag}",
                size=(1.78, 0.048, 0.042),
                location=(0.0, sy, 0.35),
                material=iron,
                parent=bogie,
                bevel=0.004,
            )

            # Secondary elliptical bolster leaf-spring pack at bogie center
            leaf_lengths = (0.66, 0.52, 0.38, 0.24)
            for l_i, ll in enumerate(leaf_lengths):
                make_box(
                    f"{prefix}_LeafSpring_{btag}_{stag}_{l_i}",
                    size=(ll, 0.08, 0.026),
                    location=(0.0, side * 0.755, 0.565 - l_i * 0.026),
                    material=iron,
                    parent=bogie,
                    bevel=0.004,
                )
            make_box(
                f"{prefix}_SpringBuckle_{btag}_{stag}",
                size=(0.095, 0.11, 0.135),
                location=(0.0, side * 0.755, 0.525),
                material=brass,
                parent=bogie,
                bevel=0.006,
            )

            # Axleboxes, horn-cheeks, coil springs & brake shoes at ±0.70
            for ax_local_i, ax_off in enumerate((-BOGIE_HALF_WHEELBASE, BOGIE_HALF_WHEELBASE)):
                atag = f"{stag}{ax_local_i}"
                # Horn-cheek guides
                for hc_i, hc_dx in enumerate((-0.13, 0.13)):
                    make_box(
                        f"{prefix}_HornCheek_{btag}_{atag}_{hc_i}",
                        size=(0.055, 0.08, 0.34),
                        location=(ax_off + hc_dx, sy, 0.53),
                        material=steel,
                        parent=bogie,
                        bevel=0.006,
                    )
                # Cast journal axlebox + front lid
                make_box(
                    f"{prefix}_Axlebox_{btag}_{atag}",
                    size=(0.19, 0.145, 0.20),
                    location=(ax_off, side * 0.76, 0.42),
                    material=iron,
                    parent=bogie,
                    bevel=0.012,
                )
                make_box(
                    f"{prefix}_AxleboxLid_{btag}_{atag}",
                    size=(0.13, 0.032, 0.14),
                    location=(ax_off, side * 0.84, 0.42),
                    material=steel,
                    parent=bogie,
                    bevel=0.006,
                )
                # Primary helical coil spring stack above axlebox
                for ring_i in range(3):
                    make_cylinder(
                        f"{prefix}_CoilSpring_{btag}_{atag}_{ring_i}",
                        radius=0.058,
                        depth=0.026,
                        vertices=14,
                        location=(ax_off, sy, 0.555 + ring_i * 0.042),
                        material=iron,
                        parent=bogie,
                        bevel=0.006,
                    )
                # Cast-iron brake shoe facing inner wheel tread
                shoe_dx = -0.455 if ax_off > 0 else 0.455
                make_box(
                    f"{prefix}_BrakeShoe_{btag}_{atag}",
                    size=(0.06, 0.085, 0.22),
                    location=(ax_off + shoe_dx, side * RAIL_Y, 0.43),
                    material=iron,
                    parent=bogie,
                    bevel=0.008,
                )

    # 4 Named Spoked Wheel Axle Objects: Wheel_Coach_0..3
    for w_idx, ax_x in enumerate(AXLE_POSITIONS_X):
        build_spoked_wheel_axle(w_idx, ax_x, root, mats)

    # End Buffers (y = ±0.65, z = 0.95), Couplers & Rubber Gangway Bellows
    ends_grp = create_empty(f"{prefix}_CouplersAndGangways", (0.0, 0.0, 0.0), parent=root)
    for ex in (-1.0, 1.0):
        etag = "Rear" if ex < 0 else "Front"

        # Twin side buffers at y = ±0.65, z = 0.95 reaching x = ±5.20
        for by_side in (-1.0, 1.0):
            bside = "L" if by_side > 0 else "R"
            by = by_side * 0.65
            make_box(
                f"{prefix}_BufferBase_{etag}_{bside}",
                size=(0.03, 0.22, 0.22),
                location=(ex * 4.945, by, 0.95),
                material=iron,
                parent=ends_grp,
                bevel=0.006,
            )
            make_cone(
                f"{prefix}_BufferSocket_{etag}_{bside}",
                radius1=0.084 if ex > 0 else 0.062,
                radius2=0.062 if ex > 0 else 0.084,
                depth=0.14,
                vertices=16,
                location=(ex * 5.015, by, 0.95),
                rotation=(0.0, math.pi * 0.5, 0.0),
                material=iron,
                parent=ends_grp,
            )
            make_cylinder(
                f"{prefix}_BufferPlunger_{etag}_{bside}",
                radius=0.044,
                depth=0.10,
                vertices=14,
                location=(ex * 5.125, by, 0.95),
                rotation=(0.0, math.pi * 0.5, 0.0),
                material=bright,
                parent=ends_grp,
                bevel=0.0,
            )
            make_box(
                f"{prefix}_BufferPad_{etag}_{bside}",
                size=(0.036, 0.34, 0.22),
                location=(ex * 5.182, by, 0.95),
                material=steel,
                parent=ends_grp,
                bevel=0.008,
            )

        # Central drawgear hook & screw-link coupler + hanging brake air hoses
        make_box(
            f"{prefix}_DrawhookPlate_{etag}",
            size=(0.04, 0.24, 0.18),
            location=(ex * 4.95, 0.0, 0.95),
            material=iron,
            parent=ends_grp,
            bevel=0.006,
        )
        make_box(
            f"{prefix}_CouplerHook_{etag}",
            size=(0.18, 0.055, 0.11),
            location=(ex * 5.04, 0.0, 0.94),
            material=iron,
            parent=ends_grp,
            bevel=0.008,
        )
        make_cylinder(
            f"{prefix}_CouplerTurnbuckle_{etag}",
            radius=0.026,
            depth=0.16,
            vertices=10,
            location=(ex * 5.10, 0.0, 0.87),
            rotation=(0.0, ex * 0.45 + math.pi * 0.5, 0.0),
            material=brass,
            parent=ends_grp,
            bevel=0.0,
        )
        for hy_s in (-1.0, 1.0):
            hside = "L" if hy_s > 0 else "R"
            make_cylinder(
                f"{prefix}_AirHose_{etag}_{hside}",
                radius=0.022,
                depth=0.30,
                vertices=10,
                location=(ex * 4.96, hy_s * 0.27, 0.77),
                rotation=(0.0, -ex * 0.22, 0.0),
                material=rubber,
                parent=ends_grp,
                bevel=0.0,
            )

        # Corrugated Rubber Gangway Bellows (hollow accordion portal)
        gw_top_z = 2.68 if gangway_style == "balcony" else 2.86
        gw_bot_z = 1.06
        gw_h = gw_top_z - gw_bot_z
        gw_cz = (gw_top_z + gw_bot_z) * 0.5
        gw_hw = 0.44 if gangway_style == "balcony" else 0.48

        for p_i in range(5):
            px = ex * (4.89 + p_i * 0.062)
            expand = 0.032 if (p_i % 2 == 0) else 0.0
            hw = gw_hw + expand
            col_w = 0.11 + expand
            # Left & right vertical accordion pleat legs
            for sy in (-1.0, 1.0):
                make_box(
                    f"{prefix}_BellowsLeg_{etag}_{p_i}_{'L' if sy > 0 else 'R'}",
                    size=(0.048, col_w, gw_h),
                    location=(px, sy * (hw - col_w * 0.5), gw_cz),
                    material=rubber,
                    parent=ends_grp,
                    bevel=0.008,
                )
            # Top & bottom accordion pleat bars
            make_box(
                f"{prefix}_BellowsTop_{etag}_{p_i}",
                size=(0.048, hw * 2.0, 0.13 + expand),
                location=(px, 0.0, gw_top_z - 0.05 + expand * 0.5),
                material=rubber,
                parent=ends_grp,
                bevel=0.01,
            )
            make_box(
                f"{prefix}_BellowsThreshold_{etag}_{p_i}",
                size=(0.048, hw * 2.0, 0.06),
                location=(px, 0.0, gw_bot_z + 0.03),
                material=iron,
                parent=ends_grp,
                bevel=0.004,
            )

        # Outer steel rubbing faceplate portal at x = ±5.185 (outer face at ±5.20)
        fp_x = ex * 5.185
        for sy in (-1.0, 1.0):
            make_box(
                f"{prefix}_GangwayPlateSide_{etag}_{'L' if sy > 0 else 'R'}",
                size=(0.03, 0.095, gw_h + 0.02),
                location=(fp_x, sy * (gw_hw - 0.035), gw_cz),
                material=steel,
                parent=ends_grp,
                bevel=0.005,
            )
        make_box(
            f"{prefix}_GangwayPlateTop_{etag}",
            size=(0.03, gw_hw * 2.0 + 0.02, 0.11),
            location=(fp_x, 0.0, gw_top_z - 0.03),
            material=steel,
            parent=ends_grp,
            bevel=0.006,
        )
        make_box(
            f"{prefix}_GangwayTreadPlate_{etag}",
            size=(0.34, (gw_hw - 0.06) * 2.0, 0.04),
            location=(ex * 5.02, 0.0, gw_bot_z + 0.02),
            material=steel,
            parent=ends_grp,
            bevel=0.005,
        )


# ---------------------------------------------------------------------------
# Custom BMesh Arched Roof & Shared Body Details
# ---------------------------------------------------------------------------

def make_arched_roof(
    name: str,
    length_x: float,
    half_width_y: float,
    z_eave: float,
    z_crown: float,
    thickness: float = 0.085,
    end_dome_drop: float = 0.065,
    x_center: float = 0.0,
    material: bpy.types.Material | None = None,
    trim_material: bpy.types.Material | None = None,
    parent: bpy.types.Object | None = None,
    rib_positions_x: tuple[float, ...] = (),
) -> bpy.types.Object:
    """Build a barrel-arched railway carriage roof with domed end hoods and rain gutters."""
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm = bmesh.new()

    hl = length_x * 0.5
    x_slices = [-hl]
    if hl > 0.65:
        x_slices = [
            -hl,
            -hl + 0.22,
            -hl + 0.55,
            0.0,
            hl - 0.55,
            hl - 0.22,
            hl,
        ]
    else:
        x_slices = [-hl, 0.0, hl]

    ny = 16
    arch_h = z_crown - z_eave

    def _profile_z(ty: float, x_val: float) -> float:
        # Plump 3-center carriage roof arch
        base_arch = (max(0.0, 1.0 - ty * ty)) ** 0.60
        # Subtle end-hood dome drop over last 0.55 m
        dist_from_end = hl - abs(x_val)
        dome = 0.0
        if dist_from_end < 0.55 and hl > 0.65:
            u = 1.0 - (dist_from_end / 0.55)
            dome = end_dome_drop * (u * u)
        return z_eave + arch_h * base_arch - dome * (0.35 + 0.65 * base_arch)

    top_rings: list[list[bmesh.types.BMVert]] = []
    bot_rings: list[list[bmesh.types.BMVert]] = []

    for xv in x_slices:
        t_row = []
        b_row = []
        for j in range(ny + 1):
            ty = -1.0 + (2.0 * j) / ny
            yv = ty * half_width_y
            zv = _profile_z(ty, xv)
            t_row.append(bm.verts.new((x_center + xv, yv, zv)))
            b_row.append(bm.verts.new((x_center + xv, yv * 0.985, zv - thickness)))
        top_rings.append(t_row)
        bot_rings.append(b_row)

    nx = len(x_slices)
    for ix in range(nx - 1):
        for j in range(ny):
            f_top = bm.faces.new(
                (top_rings[ix][j], top_rings[ix + 1][j], top_rings[ix + 1][j + 1], top_rings[ix][j + 1])
            )
            f_top.material_index = 0
            f_bot = bm.faces.new(
                (bot_rings[ix + 1][j], bot_rings[ix][j], bot_rings[ix][j + 1], bot_rings[ix + 1][j + 1])
            )
            f_bot.material_index = 0
        # Side eaves fascia edges (j = 0 and j = ny)
        f_l = bm.faces.new((bot_rings[ix][0], bot_rings[ix + 1][0], top_rings[ix + 1][0], top_rings[ix][0]))
        f_r = bm.faces.new((top_rings[ix][ny], top_rings[ix + 1][ny], bot_rings[ix + 1][ny], bot_rings[ix][ny]))
        f_l.material_index = 1
        f_r.material_index = 1

    # End cap faces at ix = 0 and ix = nx - 1
    for j in range(ny):
        fe0 = bm.faces.new((bot_rings[0][j + 1], bot_rings[0][j], top_rings[0][j], top_rings[0][j + 1]))
        fe1 = bm.faces.new(
            (top_rings[nx - 1][j], bot_rings[nx - 1][j], bot_rings[nx - 1][j + 1], top_rings[nx - 1][j + 1])
        )
        fe0.material_index = 1
        fe1.material_index = 1

    # Rain-gutter eaves moldings along both sides
    for side in (-1.0, 1.0):
        _bm_add_box(
            bm,
            size=(length_x - 0.08, 0.042, 0.036),
            center=(x_center, side * (half_width_y + 0.012), z_eave - 0.015),
            mat_idx=1,
        )

    # Transverse raised roof seam ribs
    for rx in rib_positions_x:
        for j in range(ny):
            ty0 = -1.0 + (2.0 * j) / ny
            ty1 = -1.0 + (2.0 * (j + 1)) / ny
            y0, y1 = ty0 * half_width_y, ty1 * half_width_y
            z0, z1 = _profile_z(ty0, rx - x_center), _profile_z(ty1, rx - x_center)
            ym = 0.5 * (y0 + y1)
            zm = 0.5 * (z0 + z1) + 0.012
            seg_len = math.hypot(y1 - y0, z1 - z0) + 0.005
            ang = math.atan2(z1 - z0, y1 - y0)
            _bm_add_box(
                bm,
                size=(0.045, seg_len, 0.026),
                center=(rx, ym, zm),
                rot_euler=(ang, 0.0, 0.0),
                mat_idx=1,
            )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    if material is not None:
        mesh.materials.append(material)
    if trim_material is not None:
        mesh.materials.append(trim_material)
    elif material is not None:
        mesh.materials.append(material)

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    set_shading(obj, smooth=True, auto_angle_deg=38.0)
    return obj


def make_end_gable_tympanum(
    name: str,
    x_pos: float,
    thickness_x: float,
    half_width_y: float,
    z_base: float,
    z_crown: float,
    material: bpy.types.Material,
    parent: bpy.types.Object,
) -> bpy.types.Object:
    """Build an arched end-wall gable bulkhead sealing flush up to the barrel roof underside."""
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm = bmesh.new()
    ny = 14
    hx = thickness_x * 0.5
    arch_h = z_crown - z_base

    front_top = []
    front_bot = []
    back_top = []
    back_bot = []
    for j in range(ny + 1):
        ty = -1.0 + (2.0 * j) / ny
        yv = ty * half_width_y
        zv = z_base + arch_h * ((max(0.0, 1.0 - ty * ty)) ** 0.60)
        front_bot.append(bm.verts.new((x_pos + hx, yv, z_base - 0.03)))
        front_top.append(bm.verts.new((x_pos + hx, yv, zv)))
        back_bot.append(bm.verts.new((x_pos - hx, yv, z_base - 0.03)))
        back_top.append(bm.verts.new((x_pos - hx, yv, zv)))

    for j in range(ny):
        bm.faces.new((front_bot[j], front_bot[j + 1], front_top[j + 1], front_top[j]))
        bm.faces.new((back_bot[j + 1], back_bot[j], back_top[j], back_top[j + 1]))
        bm.faces.new((back_top[j], front_top[j], front_top[j + 1], back_top[j + 1]))
        bm.faces.new((front_bot[j], back_bot[j], back_bot[j + 1], front_bot[j + 1]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(material)

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    set_shading(obj, smooth=False)
    return obj


def build_boarding_steps(
    parent: bpy.types.Object,
    prefix: str,
    door_x: float,
    width_x: float,
    mats: dict[str, bpy.types.Material],
) -> None:
    """Build two-tier iron & dark-timber footsteps at a doorway within ~2.60 m envelope."""
    for side in (-1.0, 1.0):
        stag = "L" if side > 0 else "R"
        # Step hanger brackets
        for dx in (-width_x * 0.42, width_x * 0.42):
            make_box(
                f"{prefix}_StepHanger_{stag}_{'N' if dx < 0 else 'P'}",
                size=(0.04, 0.10, 0.48),
                location=(door_x + dx, side * 1.20, 0.72),
                material=mats["dark_iron"],
                parent=parent,
                bevel=0.004,
            )
        # Upper & lower timber stepboards
        make_box(
            f"{prefix}_StepUpper_{stag}",
            size=(width_x, 0.13, 0.038),
            location=(door_x, side * 1.22, 0.74),
            material=mats["wood_dark"],
            parent=parent,
            bevel=0.006,
        )
        make_box(
            f"{prefix}_StepLower_{stag}",
            size=(width_x + 0.04, 0.14, 0.038),
            location=(door_x, side * 1.25, 0.50),
            material=mats["wood_dark"],
            parent=parent,
            bevel=0.006,
        )


def build_recessed_window_frame(
    parent: bpy.types.Object,
    name_prefix: str,
    cx: float,
    side: float,
    win_w: float,
    z_bot: float,
    z_top: float,
    frame_mat: bpy.types.Material,
    sill_mat: bpy.types.Material,
    brass_mat: bpy.types.Material,
    y_outer: float = 1.245,
    recess_depth: float = 0.085,
    transom_ratio: float = 0.72,
) -> None:
    """Build a crisp recessed cream/teak window frame with sill, jambs, lintel, and brass transom bar."""
    win_h = z_top - z_bot
    cz = 0.5 * (z_bot + z_top)
    fy = side * (y_outer - recess_depth * 0.42)
    border = 0.055

    # Bottom projecting sill ledge
    make_box(
        f"{name_prefix}_Sill",
        size=(win_w + border * 2.4, recess_depth + 0.045, 0.048),
        location=(cx, side * (y_outer - recess_depth * 0.30), z_bot - 0.012),
        material=sill_mat,
        parent=parent,
        bevel=0.008,
    )
    # Top lintel
    make_box(
        f"{name_prefix}_Lintel",
        size=(win_w + border * 2.0, recess_depth, border),
        location=(cx, fy, z_top - border * 0.35),
        material=frame_mat,
        parent=parent,
        bevel=0.008,
    )
    # Left & right recessed jambs
    for j_i, jx in enumerate((-1.0, 1.0)):
        make_box(
            f"{name_prefix}_Jamb_{j_i}",
            size=(border, recess_depth, win_h),
            location=(cx + jx * (win_w * 0.5 - border * 0.35), fy, cz),
            material=frame_mat,
            parent=parent,
            bevel=0.008,
        )
    # Upper brass/cream transom bar
    if transom_ratio > 0.0:
        tz = z_bot + win_h * transom_ratio
        make_box(
            f"{name_prefix}_Transom",
            size=(win_w - border * 0.5, 0.032, 0.028),
            location=(cx, side * (y_outer - recess_depth * 0.65), tz),
            material=brass_mat,
            parent=parent,
            bevel=0.004,
        )


def build_pier_wall_with_windows(
    parent: bpy.types.Object,
    prefix: str,
    x_start: float,
    x_end: float,
    window_centers_x: list[float],
    win_w: float,
    z_floor: float,
    z_sill: float,
    z_lintel: float,
    z_cantrail: float,
    lower_mat: bpy.types.Material,
    band_mat: bpy.types.Material,
    upper_mat: bpy.types.Material,
    half_width_y: float = 1.25,
    wall_thick: float = 0.11,
) -> None:
    """Build true open-aperture side walls (dado, window-belt piers, cantrail frieze) on both sides."""
    span_x = x_end - x_start
    mid_x = 0.5 * (x_start + x_end)

    for side in (-1.0, 1.0):
        stag = "L" if side > 0 else "R"
        wy = side * (half_width_y - wall_thick * 0.5)

        # Lower dado / tumblehome wall
        make_box(
            f"{prefix}_LowerWall_{stag}",
            size=(span_x, wall_thick, z_sill - z_floor),
            location=(mid_x, wy, 0.5 * (z_floor + z_sill)),
            material=lower_mat,
            parent=parent,
            bevel=0.014,
        )
        # Upper cantrail frieze
        make_box(
            f"{prefix}_UpperFrieze_{stag}",
            size=(span_x, wall_thick, z_cantrail - z_lintel),
            location=(mid_x, wy, 0.5 * (z_lintel + z_cantrail)),
            material=upper_mat,
            parent=parent,
            bevel=0.012,
        )

        # Structural piers between open window apertures
        edges = [x_start]
        for wx in sorted(window_centers_x):
            edges.append(wx - win_w * 0.5)
            edges.append(wx + win_w * 0.5)
        edges.append(x_end)

        pier_h = z_lintel - z_sill
        pier_cz = 0.5 * (z_sill + z_lintel)
        for p_idx in range(0, len(edges), 2):
            px0 = edges[p_idx]
            px1 = edges[p_idx + 1]
            pw = px1 - px0
            if pw > 0.02:
                make_box(
                    f"{prefix}_WallPier_{stag}_{p_idx // 2}",
                    size=(pw, wall_thick, pier_h),
                    location=(0.5 * (px0 + px1), wy, pier_cz),
                    material=band_mat,
                    parent=parent,
                    bevel=0.01,
                )


def build_enclosed_vestibule_ends(
    parent: bpy.types.Object,
    prefix: str,
    x_inner: float,
    x_outer: float,
    body_mat: bpy.types.Material,
    frame_mat: bpy.types.Material,
    mats: dict[str, bpy.types.Material],
    half_width_y: float = 1.25,
    roof_crown_z: float = 3.46,
) -> None:
    """Build recessed side vestibule entrance doors, handrails, footsteps, and end bulkheads."""
    vest_len = x_outer - x_inner
    door_w = 0.68
    for ex in (-1.0, 1.0):
        etag = "Rear" if ex < 0 else "Front"
        door_cx = ex * (x_inner + vest_len * 0.46)

        # End bulkhead wall with central gangway doorway framing + arched roof tympanum seal
        for sy in (-1.0, 1.0):
            stag = "L" if sy > 0 else "R"
            make_box(
                f"{prefix}_EndWall_{etag}_{stag}",
                size=(0.12, 0.80, 2.00),
                location=(ex * (x_outer - 0.06), sy * 0.85, 2.04),
                material=body_mat,
                parent=parent,
                bevel=0.012,
            )
        make_box(
            f"{prefix}_EndHeader_{etag}",
            size=(0.12, 2.50, 0.24),
            location=(ex * (x_outer - 0.06), 0.0, 2.92),
            material=body_mat,
            parent=parent,
            bevel=0.012,
        )
        make_end_gable_tympanum(
            f"{prefix}_EndGable_{etag}",
            x_pos=ex * (x_outer - 0.06),
            thickness_x=0.12,
            half_width_y=half_width_y - 0.01,
            z_base=3.02,
            z_crown=roof_crown_z - 0.06,
            material=body_mat,
            parent=parent,
        )

        # Side vestibule door jambs + recessed entrance door + window + brass grab rails
        for side in (-1.0, 1.0):
            stag = "L" if side > 0 else "R"
            # Inner & outer jamb pillars flanking the door
            jamb_in_w = (abs(door_cx) - door_w * 0.5) - x_inner
            if jamb_in_w > 0.03:
                make_box(
                    f"{prefix}_VestPillarIn_{etag}_{stag}",
                    size=(jamb_in_w, 0.11, 2.00),
                    location=(ex * (x_inner + jamb_in_w * 0.5), side * (half_width_y - 0.055), 2.04),
                    material=body_mat,
                    parent=parent,
                    bevel=0.01,
                )
            jamb_out_w = x_outer - (abs(door_cx) + door_w * 0.5)
            if jamb_out_w > 0.03:
                make_box(
                    f"{prefix}_VestPillarOut_{etag}_{stag}",
                    size=(jamb_out_w, 0.11, 2.00),
                    location=(ex * (x_outer - jamb_out_w * 0.5), side * (half_width_y - 0.055), 2.04),
                    material=body_mat,
                    parent=parent,
                    bevel=0.01,
                )

            # Recessed vestibule door lower panel, side stiles & top header framing cream window sash
            make_box(
                f"{prefix}_VestDoorLower_{etag}_{stag}",
                size=(door_w, 0.07, 1.00),
                location=(door_cx, side * (half_width_y - 0.10), 1.54),
                material=body_mat,
                parent=parent,
                bevel=0.01,
            )
            make_box(
                f"{prefix}_VestDoorTop_{etag}_{stag}",
                size=(door_w, 0.07, 0.32),
                location=(door_cx, side * (half_width_y - 0.10), 2.88),
                material=body_mat,
                parent=parent,
                bevel=0.008,
            )
            for ds_i, ds_s in enumerate((-1.0, 1.0)):
                make_box(
                    f"{prefix}_VestDoorStile_{etag}_{stag}_{ds_i}",
                    size=(0.08, 0.07, 0.74),
                    location=(
                        door_cx + ds_s * (door_w * 0.5 - 0.04),
                        side * (half_width_y - 0.10),
                        2.38,
                    ),
                    material=body_mat,
                    parent=parent,
                    bevel=0.006,
                )
            build_recessed_window_frame(
                parent,
                f"{prefix}_VestDoorWin_{etag}_{stag}",
                door_cx,
                side,
                door_w - 0.14,
                2.04,
                2.74,
                frame_mat,
                mats["wood_teak"],
                mats["brass"],
                y_outer=half_width_y - 0.06,
                recess_depth=0.055,
                transom_ratio=0.0,
            )
            # Glowing vestibule backing behind door window
            make_box(
                f"{prefix}_VestGlow_{etag}_{stag}",
                size=(door_w - 0.16, 0.04, 0.68),
                location=(door_cx, side * (half_width_y - 0.22), 2.39),
                material=mats["warm_2700k_soft"],
                parent=parent,
                bevel=0.0,
            )
            # Brass door handle & twin vertical boarding handrails
            make_box(
                f"{prefix}_DoorHandle_{etag}_{stag}",
                size=(0.11, 0.045, 0.03),
                location=(door_cx - ex * 0.20, side * (half_width_y - 0.045), 1.88),
                material=mats["brass"],
                parent=parent,
                bevel=0.004,
            )
            for hx_off in (-door_w * 0.54, door_w * 0.54):
                make_cylinder(
                    f"{prefix}_GrabRail_{etag}_{stag}_{'N' if hx_off < 0 else 'P'}",
                    radius=0.016,
                    depth=1.22,
                    vertices=10,
                    location=(door_cx + hx_off, side * (half_width_y + 0.025), 1.66),
                    material=mats["brass"],
                    parent=parent,
                    bevel=0.0,
                )

        build_boarding_steps(parent, f"{prefix}_{etag}", door_cx, door_w + 0.08, mats)


# ---------------------------------------------------------------------------
# 1. coach_green_1st — Deep Alpine Fir Green (#214E3E) 1st-Class Salon Coach
# ---------------------------------------------------------------------------

def build_coach_green_1st() -> dict:
    reset_scene()
    mats = build_common_materials()
    green = make_material("Mat_Alpine_Fir_Green", hex_to_linear("#214E3E"), roughness=0.40, metallic=0.08)

    root = create_empty("coach_green_1st", (0.0, 0.0, 0.0))
    build_running_gear(root, mats, "Green1st", gangway_style="full")

    body = create_empty("Green1st_Body", (0.0, 0.0, 0.0), parent=root)
    interior = create_empty("Green1st_Interior", (0.0, 0.0, 0.0), parent=root)
    roof_grp = create_empty("Green1st_Roof", (0.0, 0.0, 0.0), parent=root)

    # Floor slab
    make_box(
        "Green1st_Floor",
        size=(9.72, 2.48, 0.10),
        location=(0.0, 0.0, 1.07),
        material=mats["wood_dark"],
        parent=body,
        bevel=0.01,
    )

    # 5 large panoramic 1st-class salon windows per side
    win_xs = [-2.80, -1.40, 0.0, 1.40, 2.80]
    win_w = 1.10
    build_pier_wall_with_windows(
        body,
        "Green1st",
        x_start=-3.72,
        x_end=3.72,
        window_centers_x=win_xs,
        win_w=win_w,
        z_floor=1.04,
        z_sill=1.90,
        z_lintel=2.80,
        z_cantrail=3.04,
        lower_mat=green,
        band_mat=green,
        upper_mat=green,
        half_width_y=1.25,
    )

    # Enclosed end vestibules (x = ±3.72 .. ±4.86)
    build_enclosed_vestibule_ends(body, "Green1st", 3.72, 4.86, green, mats["cream"], mats, half_width_y=1.25)

    # Gold / cream waist pinstripe + upper gold cantrail pinstripe + "1" class plaques
    for side in (-1.0, 1.0):
        stag = "L" if side > 0 else "R"
        make_box(
            f"Green1st_WaistCream_{stag}",
            size=(7.52, 0.035, 0.048),
            location=(0.0, side * 1.255, 1.84),
            material=mats["cream"],
            parent=body,
            bevel=0.006,
        )
        make_box(
            f"Green1st_WaistGold_{stag}",
            size=(7.52, 0.040, 0.026),
            location=(0.0, side * 1.258, 1.795),
            material=mats["gold_trim"],
            parent=body,
            bevel=0.004,
        )
        make_box(
            f"Green1st_CantrailGold_{stag}",
            size=(9.68, 0.032, 0.028),
            location=(0.0, side * 1.254, 2.94),
            material=mats["gold_trim"],
            parent=body,
            bevel=0.004,
        )
        # 1st-Class brass numeral plaques flanking salon
        for px_i, px in enumerate((-3.58, 3.58)):
            make_box(
                f"Green1st_ClassPlaque_{stag}_{px_i}",
                size=(0.18, 0.028, 0.22),
                location=(px, side * 1.258, 2.35),
                material=mats["cream"],
                parent=body,
                bevel=0.005,
            )
            make_box(
                f"Green1st_Numeral1_{stag}_{px_i}",
                size=(0.045, 0.034, 0.14),
                location=(px, side * 1.263, 2.35),
                material=mats["brass"],
                parent=body,
                bevel=0.003,
            )

        # 5 large recessed cream-framed windows per side
        for w_i, wx in enumerate(win_xs):
            build_recessed_window_frame(
                body,
                f"Green1st_Win_{stag}_{w_i}",
                wx,
                side,
                win_w,
                1.90,
                2.80,
                mats["cream"],
                mats["wood_teak"],
                mats["brass"],
                y_outer=1.25,
                recess_depth=0.095,
                transom_ratio=0.73,
            )

    # Warm cozy 2700K emissive interior panels (emission_strength = 3.2)
    make_box(
        "Green1st_EmissiveCore",
        size=(7.30, 0.92, 1.18),
        location=(0.0, 0.0, 2.36),
        material=mats["warm_2700k"],
        parent=interior,
        bevel=0.02,
    )
    make_box(
        "Green1st_EmissiveCeiling",
        size=(7.36, 2.10, 0.12),
        location=(0.0, 0.0, 2.95),
        material=mats["warm_2700k"],
        parent=interior,
        bevel=0.01,
    )
    for eb_i, ebx in enumerate((-3.66, 3.66)):
        make_box(
            f"Green1st_InteriorBulkhead_{eb_i}",
            size=(0.08, 2.24, 1.78),
            location=(ebx, 0.0, 2.05),
            material=mats["warm_2700k"],
            parent=interior,
            bevel=0.01,
        )

    # Visible 1st-class high-back winged salon seat silhouettes inside every window bay
    for w_i, wx in enumerate(win_xs):
        for side in (-1.0, 1.0):
            stag = "L" if side > 0 else "R"
            sy = side * 0.94
            # Small window-side table
            make_box(
                f"Green1st_Table_{stag}_{w_i}",
                size=(0.30, 0.42, 0.045),
                location=(wx, side * 1.00, 1.98),
                material=mats["wood_dark"],
                parent=interior,
                bevel=0.006,
            )
            # Facing pair of plush winged 1st-class armchairs silhouetted against 2700K panel
            for dir_s in (-1.0, 1.0):
                dtag = "A" if dir_s < 0 else "B"
                sx = wx + dir_s * 0.37
                # Seat base & cushion
                make_box(
                    f"Green1st_SeatBase_{stag}_{w_i}_{dtag}",
                    size=(0.36, 0.48, 0.38),
                    location=(sx, sy, 1.62),
                    material=mats["seat_velvet"],
                    parent=interior,
                    bevel=0.012,
                )
                # Tall high backrest rising clearly into window aperture (z = 1.80..2.48)
                make_box(
                    f"Green1st_SeatBack_{stag}_{w_i}_{dtag}",
                    size=(0.11, 0.46, 0.72),
                    location=(wx + dir_s * 0.49, sy, 2.14),
                    rotation=(0.0, dir_s * 0.08, 0.0),
                    material=mats["seat_dark"],
                    parent=interior,
                    bevel=0.012,
                )
                # Winged headrest bolster
                make_box(
                    f"Green1st_Headrest_{stag}_{w_i}_{dtag}",
                    size=(0.15, 0.50, 0.18),
                    location=(wx + dir_s * 0.47, sy, 2.44),
                    material=mats["seat_velvet"],
                    parent=interior,
                    bevel=0.014,
                )

    # Arched roof (peak ~3.49 m, torpedo vents to ~3.57 m)
    make_arched_roof(
        "Green1st_ArchedRoof",
        length_x=9.84,
        half_width_y=1.28,
        z_eave=3.04,
        z_crown=3.49,
        material=mats["roof_slate"],
        trim_material=mats["roof_dark"],
        parent=roof_grp,
        rib_positions_x=(-3.50, -2.10, -0.70, 0.70, 2.10, 3.50),
    )

    # 10 Classic Torpedo Roof Ventilators (5 pairs along salon bays)
    for v_i, vx in enumerate(win_xs):
        for side in (-1.0, 1.0):
            stag = "L" if side > 0 else "R"
            vy = side * 0.46
            make_cylinder(
                f"Green1st_VentNeck_{stag}_{v_i}",
                radius=0.048,
                depth=0.11,
                vertices=12,
                location=(vx, vy, 3.46),
                material=mats["roof_dark"],
                parent=roof_grp,
                bevel=0.0,
            )
            # Double-cone torpedo aerodynamic vent body + central collar along X
            make_cylinder(
                f"Green1st_TorpedoCollar_{stag}_{v_i}",
                radius=0.076,
                depth=0.065,
                vertices=12,
                location=(vx, vy, 3.525),
                rotation=(0.0, math.pi * 0.5, 0.0),
                material=mats["roof_dark"],
                parent=roof_grp,
                bevel=0.004,
            )
            for cone_s in (-1.0, 1.0):
                make_cone(
                    f"Green1st_TorpedoCone_{stag}_{v_i}_{'N' if cone_s < 0 else 'P'}",
                    radius1=0.074 if cone_s > 0 else 0.020,
                    radius2=0.020 if cone_s > 0 else 0.074,
                    depth=0.14,
                    vertices=12,
                    location=(vx + cone_s * 0.10, vy, 3.525),
                    rotation=(0.0, math.pi * 0.5, 0.0),
                    material=mats["roof_dark"],
                    parent=roof_grp,
                )

    return export_asset(
        root,
        glb_path=GLB_DIR / "coach_green_1st.glb",
        blend_path=BLEND_DIR / "coach_green_1st.blend",
    )


# ---------------------------------------------------------------------------
# 2. coach_ochre_2nd — Warm Mustard Ochre (#C98B2E) 2nd-Class Open-Balcony Coach
# ---------------------------------------------------------------------------

def build_coach_ochre_2nd() -> dict:
    reset_scene()
    mats = build_common_materials()
    ochre = make_material("Mat_Mustard_Ochre", hex_to_linear("#C98B2E"), roughness=0.44, metallic=0.06)

    root = create_empty("coach_ochre_2nd", (0.0, 0.0, 0.0))
    build_running_gear(root, mats, "Ochre2nd", gangway_style="balcony")

    body = create_empty("Ochre2nd_Body", (0.0, 0.0, 0.0), parent=root)
    balconies = create_empty("Ochre2nd_Balconies", (0.0, 0.0, 0.0), parent=root)
    interior = create_empty("Ochre2nd_Interior", (0.0, 0.0, 0.0), parent=root)
    roof_grp = create_empty("Ochre2nd_Roof", (0.0, 0.0, 0.0), parent=root)

    # Full-length timber floor & open end-balcony decks (x = -4.86..+4.86)
    make_box(
        "Ochre2nd_DeckFloor",
        size=(9.72, 2.48, 0.09),
        location=(0.0, 0.0, 1.065),
        material=mats["wood_dark"],
        parent=body,
        bevel=0.01,
    )

    # Central enclosed cabin (x = -3.82..+3.82) with Cream Window Band (#F2E8D5) & 6 windows/side
    win_xs = [-3.05, -1.83, -0.61, 0.61, 1.83, 3.05]
    win_w = 0.86
    build_pier_wall_with_windows(
        body,
        "Ochre2nd",
        x_start=-3.82,
        x_end=3.82,
        window_centers_x=win_xs,
        win_w=win_w,
        z_floor=1.04,
        z_sill=1.88,
        z_lintel=2.78,
        z_cantrail=3.04,
        lower_mat=ochre,
        band_mat=mats["cream"],
        upper_mat=ochre,
        half_width_y=1.25,
    )

    # Waistline & cantrail belt moldings + 6 recessed teak-sashed windows per side
    for side in (-1.0, 1.0):
        stag = "L" if side > 0 else "R"
        make_box(
            f"Ochre2nd_WaistTrim_{stag}",
            size=(7.68, 0.036, 0.042),
            location=(0.0, side * 1.255, 1.875),
            material=mats["dark_iron"],
            parent=body,
            bevel=0.005,
        )
        make_box(
            f"Ochre2nd_UpperBandTrim_{stag}",
            size=(7.68, 0.034, 0.036),
            location=(0.0, side * 1.255, 2.785),
            material=mats["dark_iron"],
            parent=body,
            bevel=0.005,
        )
        for w_i, wx in enumerate(win_xs):
            build_recessed_window_frame(
                body,
                f"Ochre2nd_Win_{stag}_{w_i}",
                wx,
                side,
                win_w,
                1.92,
                2.74,
                mats["wood_teak"],
                mats["wood_dark"],
                mats["brass"],
                y_outer=1.25,
                recess_depth=0.085,
                transom_ratio=0.70,
            )

    # Cabin recessed end bulkheads (x = ±3.82) facing onto the open balconies
    for ex in (-1.0, 1.0):
        etag = "Rear" if ex < 0 else "Front"
        bx = ex * 3.80
        for sy in (-1.0, 1.0):
            stag = "L" if sy > 0 else "R"
            # Ochre lower bulkhead + cream upper window band
            make_box(
                f"Ochre2nd_CabinEndLower_{etag}_{stag}",
                size=(0.11, 0.84, 0.82),
                location=(bx, sy * 0.82, 1.47),
                material=ochre,
                parent=body,
                bevel=0.01,
            )
            make_box(
                f"Ochre2nd_CabinEndBand_{etag}_{stag}",
                size=(0.11, 0.84, 0.90),
                location=(bx, sy * 0.82, 2.33),
                material=mats["cream"],
                parent=body,
                bevel=0.01,
            )
            # Small end window looking from cabin onto open balcony
            make_box(
                f"Ochre2nd_CabinEndWinGlow_{etag}_{stag}",
                size=(0.13, 0.42, 0.56),
                location=(bx, sy * 0.82, 2.32),
                material=mats["warm_2700k_soft"],
                parent=body,
                bevel=0.005,
            )
        make_box(
            f"Ochre2nd_CabinEndHeader_{etag}",
            size=(0.11, 2.48, 0.26),
            location=(bx, 0.0, 2.91),
            material=ochre,
            parent=body,
            bevel=0.01,
        )
        make_end_gable_tympanum(
            f"Ochre2nd_CabinEndGable_{etag}",
            x_pos=bx,
            thickness_x=0.11,
            half_width_y=1.24,
            z_base=3.02,
            z_crown=3.43,
            material=ochre,
            parent=body,
        )
        # Central wooden cabin door + brass knob + warm porch lantern overhead
        make_box(
            f"Ochre2nd_CabinDoor_{etag}",
            size=(0.09, 0.78, 1.70),
            location=(bx, 0.0, 1.93),
            material=mats["wood_teak"],
            parent=body,
            bevel=0.01,
        )
        make_box(
            f"Ochre2nd_CabinDoorGlass_{etag}",
            size=(0.11, 0.46, 0.62),
            location=(bx, 0.0, 2.34),
            material=mats["warm_2700k"],
            parent=body,
            bevel=0.005,
        )
        make_cylinder(
            f"Ochre2nd_PorchLantern_{etag}",
            radius=0.075,
            depth=0.10,
            vertices=12,
            location=(ex * 4.22, 0.0, 2.98),
            material=mats["lamp_shade"],
            parent=balconies,
            bevel=0.008,
        )

        # Open End-Vestibule Balconies (x = ±3.82..±4.86): wrought-iron railings, gates & brass handrails
        end_rail_x = ex * 4.83
        for side in (-1.0, 1.0):
            stag = "L" if side > 0 else "R"

            # Outer corner roof support stanchion & gangway portal post
            make_cylinder(
                f"Ochre2nd_CornerStanchion_{etag}_{stag}",
                radius=0.026,
                depth=2.00,
                vertices=12,
                location=(end_rail_x, side * 1.19, 2.06),
                material=mats["dark_iron"],
                parent=balconies,
                bevel=0.0,
            )
            make_cylinder(
                f"Ochre2nd_PortalPost_{etag}_{stag}",
                radius=0.026,
                depth=1.84,
                vertices=12,
                location=(end_rail_x, side * 0.46, 1.98),
                material=mats["dark_iron"],
                parent=balconies,
                bevel=0.0,
            )

            # Wrought-iron end railing assembly (|y| = 0.46..1.19, z = 1.08..1.94)
            rail_cy = side * 0.825
            rail_span_y = 0.73
            for rz_i, rz in enumerate((1.14, 1.52, 1.88)):
                make_box(
                    f"Ochre2nd_EndRailBar_{etag}_{stag}_{rz_i}",
                    size=(0.032, rail_span_y, 0.030),
                    location=(end_rail_x, rail_cy, rz),
                    material=mats["dark_iron"],
                    parent=balconies,
                    bevel=0.0,
                )
            # Polished brass top handrail on end balcony railing
            make_cylinder(
                f"Ochre2nd_BrassTopRail_{etag}_{stag}",
                radius=0.020,
                depth=rail_span_y + 0.04,
                vertices=12,
                location=(end_rail_x, rail_cy, 1.95),
                rotation=(math.pi * 0.5, 0.0, 0.0),
                material=mats["brass"],
                parent=balconies,
                bevel=0.0,
            )
            # Vertical wrought-iron pickets + decorative scroll diamond
            for p_i in range(6):
                py = side * (0.52 + p_i * 0.12)
                make_box(
                    f"Ochre2nd_Picket_{etag}_{stag}_{p_i}",
                    size=(0.020, 0.020, 0.74),
                    location=(end_rail_x, py, 1.51),
                    material=mats["dark_iron"],
                    parent=balconies,
                    bevel=0.0,
                )
            make_box(
                f"Ochre2nd_ScrollDiamond_{etag}_{stag}",
                size=(0.026, 0.18, 0.18),
                location=(end_rail_x, rail_cy, 1.52),
                rotation=(math.pi * 0.25, 0.0, 0.0),
                material=mats["brass"],
                parent=balconies,
                bevel=0.0,
            )

            # Side wrought-iron folding lattice safety gate across stepway (x = ±3.88..±4.80)
            gate_cx = ex * 4.34
            gate_w = 0.86
            gy = side * 1.20
            for gz_i, gz in enumerate((1.14, 1.86)):
                make_box(
                    f"Ochre2nd_GateBar_{etag}_{stag}_{gz_i}",
                    size=(gate_w, 0.028, 0.028),
                    location=(gate_cx, gy, gz),
                    material=mats["dark_iron"],
                    parent=balconies,
                    bevel=0.0,
                )
            # Brass top bar on side gate
            make_cylinder(
                f"Ochre2nd_GateBrassBar_{etag}_{stag}",
                radius=0.018,
                depth=gate_w,
                vertices=10,
                location=(gate_cx, gy, 1.92),
                rotation=(0.0, math.pi * 0.5, 0.0),
                material=mats["brass"],
                parent=balconies,
                bevel=0.0,
            )
            # Criss-cross X-lattice wrought-iron bars on folding gate
            for lat_i in range(3):
                lx = ex * (4.04 + lat_i * 0.30)
                for ang in (-0.38, 0.38):
                    make_box(
                        f"Ochre2nd_GateLattice_{etag}_{stag}_{lat_i}_{'A' if ang < 0 else 'B'}",
                        size=(0.020, 0.020, 0.76),
                        location=(lx, gy, 1.50),
                        rotation=(0.0, ang, 0.0),
                        material=mats["dark_iron"],
                        parent=balconies,
                        bevel=0.0,
                    )

            # Vertical polished brass boarding handrails at balcony step corners
            for h_i, hx in enumerate((ex * 3.88, ex * 4.82)):
                make_cylinder(
                    f"Ochre2nd_BrassHandrail_{etag}_{stag}_{h_i}",
                    radius=0.019,
                    depth=1.42,
                    vertices=12,
                    location=(hx, side * 1.255, 1.54),
                    material=mats["brass"],
                    parent=balconies,
                    bevel=0.0,
                )

        build_boarding_steps(balconies, f"Ochre2nd_Balcony_{etag}", ex * 4.34, 0.88, mats)

    # Warm 2700K interior panels + 6 bays of wooden 2nd-class bench seat silhouettes
    make_box(
        "Ochre2nd_EmissiveCore",
        size=(7.40, 0.90, 1.14),
        location=(0.0, 0.0, 2.34),
        material=mats["warm_2700k"],
        parent=interior,
        bevel=0.02,
    )
    make_box(
        "Ochre2nd_EmissiveCeiling",
        size=(7.45, 2.10, 0.12),
        location=(0.0, 0.0, 2.94),
        material=mats["warm_2700k"],
        parent=interior,
        bevel=0.01,
    )
    for w_i, wx in enumerate(win_xs):
        for side in (-1.0, 1.0):
            stag = "L" if side > 0 else "R"
            for dir_s in (-1.0, 1.0):
                dtag = "A" if dir_s < 0 else "B"
                make_box(
                    f"Ochre2nd_BenchSeat_{stag}_{w_i}_{dtag}",
                    size=(0.30, 0.48, 0.34),
                    location=(wx + dir_s * 0.28, side * 0.94, 1.60),
                    material=mats["wood_dark"],
                    parent=interior,
                    bevel=0.008,
                )
                make_box(
                    f"Ochre2nd_BenchBack_{stag}_{w_i}_{dtag}",
                    size=(0.08, 0.48, 0.58),
                    location=(wx + dir_s * 0.39, side * 0.94, 2.04),
                    material=mats["seat_dark"],
                    parent=interior,
                    bevel=0.008,
                )

    # Full-length overhanging arched roof covering cabin and both open balconies (peak ~3.51 m)
    make_arched_roof(
        "Ochre2nd_ArchedRoof",
        length_x=9.90,
        half_width_y=1.28,
        z_eave=3.04,
        z_crown=3.50,
        material=mats["roof_slate"],
        trim_material=mats["roof_dark"],
        parent=roof_grp,
        rib_positions_x=(-3.82, -2.44, -1.22, 0.0, 1.22, 2.44, 3.82),
    )

    return export_asset(
        root,
        glb_path=GLB_DIR / "coach_ochre_2nd.glb",
        blend_path=BLEND_DIR / "coach_ochre_2nd.blend",
    )


# ---------------------------------------------------------------------------
# 3. coach_terracotta_bistro — Rich Terracotta (#B84B39) Alpine Dining & Bistro Car
# ---------------------------------------------------------------------------

def build_coach_terracotta_bistro() -> dict:
    reset_scene()
    mats = build_common_materials()
    terracotta = make_material(
        "Mat_Rich_Terracotta", hex_to_linear("#B84B39"), roughness=0.42, metallic=0.07
    )

    root = create_empty("coach_terracotta_bistro", (0.0, 0.0, 0.0))
    build_running_gear(root, mats, "Bistro", gangway_style="full")

    body = create_empty("Bistro_Body", (0.0, 0.0, 0.0), parent=root)
    interior = create_empty("Bistro_Interior", (0.0, 0.0, 0.0), parent=root)
    roof_grp = create_empty("Bistro_Roof", (0.0, 0.0, 0.0), parent=root)

    make_box(
        "Bistro_Floor",
        size=(9.72, 2.48, 0.10),
        location=(0.0, 0.0, 1.07),
        material=mats["wood_dark"],
        parent=body,
        bevel=0.01,
    )

    # 5 wide dining-table picture-window bays per side
    win_xs = [-2.84, -1.42, 0.0, 1.42, 2.84]
    win_w = 1.08
    build_pier_wall_with_windows(
        body,
        "Bistro",
        x_start=-3.74,
        x_end=3.74,
        window_centers_x=win_xs,
        win_w=win_w,
        z_floor=1.04,
        z_sill=1.90,
        z_lintel=2.80,
        z_cantrail=3.04,
        lower_mat=terracotta,
        band_mat=terracotta,
        upper_mat=terracotta,
        half_width_y=1.25,
    )

    build_enclosed_vestibule_ends(
        body, "Bistro", 3.74, 4.86, terracotta, mats["cream"], mats, half_width_y=1.25, roof_crown_z=3.35
    )

    # Cream & brass bistro beltlines + dining crest plaque + window frames
    for side in (-1.0, 1.0):
        stag = "L" if side > 0 else "R"
        make_box(
            f"Bistro_WaistCream_{stag}",
            size=(7.56, 0.036, 0.052),
            location=(0.0, side * 1.255, 1.84),
            material=mats["cream"],
            parent=body,
            bevel=0.006,
        )
        make_box(
            f"Bistro_CantrailCream_{stag}",
            size=(9.68, 0.034, 0.040),
            location=(0.0, side * 1.254, 2.90),
            material=mats["cream"],
            parent=body,
            bevel=0.005,
        )
        # Central Gourmino brass crest plaque on lower dado
        make_box(
            f"Bistro_CrestBack_{stag}",
            size=(0.68, 0.028, 0.24),
            location=(0.0, side * 1.256, 1.48),
            material=mats["cream"],
            parent=body,
            bevel=0.006,
        )
        make_box(
            f"Bistro_CrestInlay_{stag}",
            size=(0.58, 0.034, 0.16),
            location=(0.0, side * 1.260, 1.48),
            material=mats["brass"],
            parent=body,
            bevel=0.005,
        )

        for w_i, wx in enumerate(win_xs):
            build_recessed_window_frame(
                body,
                f"Bistro_Win_{stag}_{w_i}",
                wx,
                side,
                win_w,
                1.90,
                2.80,
                mats["cream"],
                mats["wood_teak"],
                mats["brass"],
                y_outer=1.25,
                recess_depth=0.095,
                transom_ratio=0.76,
            )

    # Warm glowing 2700K interior salon backdrop + table-lamp silhouettes at EVERY table bay
    make_box(
        "Bistro_EmissiveCore",
        size=(7.34, 0.84, 1.18),
        location=(0.0, 0.0, 2.36),
        material=mats["warm_2700k"],
        parent=interior,
        bevel=0.02,
    )
    make_box(
        "Bistro_EmissiveCeiling",
        size=(7.40, 2.05, 0.12),
        location=(0.0, 0.0, 2.95),
        material=mats["warm_2700k"],
        parent=interior,
        bevel=0.01,
    )
    for eb_i, ebx in enumerate((-3.68, 3.68)):
        make_box(
            f"Bistro_Bulkhead_{eb_i}",
            size=(0.08, 2.24, 1.78),
            location=(ebx, 0.0, 2.05),
            material=mats["warm_2700k"],
            parent=interior,
            bevel=0.01,
        )

    # 10 Dining Table Bays (5 left, 5 right) with crisp table-lamp silhouettes
    for w_i, wx in enumerate(win_xs):
        for side in (-1.0, 1.0):
            stag = "L" if side > 0 else "R"
            ty = side * 1.03

            # White tablecloth dining table sitting right at window sill height
            make_box(
                f"Bistro_TablePedestal_{stag}_{w_i}",
                size=(0.10, 0.10, 0.72),
                location=(wx, ty, 1.56),
                material=mats["dark_iron"],
                parent=interior,
                bevel=0.004,
            )
            make_box(
                f"Bistro_TableCloth_{stag}_{w_i}",
                size=(0.48, 0.44, 0.075),
                location=(wx, ty, 1.94),
                material=mats["white"],
                parent=interior,
                bevel=0.01,
            )

            # Tiny warm table-lamp silhouette centered in each window bay!
            # Dark bronze base + slender stem + bright glowing conical shade + dark crown rim
            make_cylinder(
                f"Bistro_LampBase_{stag}_{w_i}",
                radius=0.062,
                depth=0.032,
                vertices=14,
                location=(wx, ty, 1.995),
                material=mats["dark_iron"],
                parent=interior,
                bevel=0.005,
            )
            make_cylinder(
                f"Bistro_LampStem_{stag}_{w_i}",
                radius=0.016,
                depth=0.17,
                vertices=10,
                location=(wx, ty, 2.09),
                material=mats["dark_iron"],
                parent=interior,
                bevel=0.0,
            )
            make_cone(
                f"Bistro_LampShade_{stag}_{w_i}",
                radius1=0.118,
                radius2=0.062,
                depth=0.145,
                vertices=16,
                location=(wx, ty, 2.23),
                material=mats["lamp_shade"],
                parent=interior,
            )
            make_cylinder(
                f"Bistro_LampRimBot_{stag}_{w_i}",
                radius=0.122,
                depth=0.018,
                vertices=16,
                location=(wx, ty, 2.162),
                material=mats["dark_iron"],
                parent=interior,
                bevel=0.0,
            )
            make_cylinder(
                f"Bistro_LampRimTop_{stag}_{w_i}",
                radius=0.065,
                depth=0.018,
                vertices=16,
                location=(wx, ty, 2.302),
                material=mats["brass"],
                parent=interior,
                bevel=0.0,
            )

            # Facing dining booth chairs framing the table lamp
            for dir_s in (-1.0, 1.0):
                dtag = "A" if dir_s < 0 else "B"
                make_box(
                    f"Bistro_ChairSeat_{stag}_{w_i}_{dtag}",
                    size=(0.34, 0.46, 0.36),
                    location=(wx + dir_s * 0.38, side * 0.95, 1.62),
                    material=mats["seat_velvet"],
                    parent=interior,
                    bevel=0.01,
                )
                make_box(
                    f"Bistro_ChairBack_{stag}_{w_i}_{dtag}",
                    size=(0.10, 0.46, 0.64),
                    location=(wx + dir_s * 0.49, side * 0.95, 2.08),
                    material=mats["seat_dark"],
                    parent=interior,
                    bevel=0.01,
                )

    # Lower main arched roof deck (z_eave = 3.04, z_crown = 3.35)
    make_arched_roof(
        "Bistro_LowerRoof",
        length_x=9.84,
        half_width_y=1.28,
        z_eave=3.04,
        z_crown=3.35,
        material=mats["roof_slate"],
        trim_material=mats["roof_dark"],
        parent=roof_grp,
        rib_positions_x=(-4.10, 4.10),
    )

    # Raised Roof Clerestory Skylight Monitor (x = -3.85..+3.85, y = ±0.62, peak ~3.57 m)
    make_box(
        "Bistro_ClerestoryBase",
        size=(7.70, 1.20, 0.22),
        location=(0.0, 0.0, 3.37),
        material=terracotta,
        parent=roof_grp,
        bevel=0.012,
    )
    # Glowing clerestory skylight window strips + terracotta mullions along both monitor sides
    for side in (-1.0, 1.0):
        stag = "L" if side > 0 else "R"
        make_box(
            f"Bistro_ClerestoryGlow_{stag}",
            size=(7.36, 0.045, 0.13),
            location=(0.0, side * 0.595, 3.40),
            material=mats["warm_2700k"],
            parent=roof_grp,
            bevel=0.004,
        )
        for m_i in range(11):
            mx = -3.55 + m_i * 0.71
            make_box(
                f"Bistro_ClerestoryMullion_{stag}_{m_i}",
                size=(0.075, 0.06, 0.16),
                location=(mx, side * 0.60, 3.40),
                material=mats["roof_dark"],
                parent=roof_grp,
                bevel=0.004,
            )

    # Upper arched monitor roof capping the clerestory (z_eave = 3.47, z_crown = 3.57 m)
    make_arched_roof(
        "Bistro_ClerestoryRoof",
        length_x=7.96,
        half_width_y=0.68,
        z_eave=3.47,
        z_crown=3.57,
        thickness=0.055,
        end_dome_drop=0.025,
        material=mats["roof_slate"],
        trim_material=mats["roof_dark"],
        parent=roof_grp,
        rib_positions_x=(-2.84, -1.42, 0.0, 1.42, 2.84),
    )
    # Galley stove exhaust chimney stack
    make_cylinder(
        "Bistro_GalleyChimney",
        radius=0.062,
        depth=0.14,
        vertices=14,
        location=(3.42, -0.36, 3.53),
        material=mats["roof_dark"],
        parent=roof_grp,
        bevel=0.006,
    )
    make_cone(
        "Bistro_ChimneyCap",
        radius1=0.105,
        radius2=0.028,
        depth=0.05,
        vertices=14,
        location=(3.42, -0.36, 3.61),
        material=mats["brass"],
        parent=roof_grp,
    )

    return export_asset(
        root,
        glb_path=GLB_DIR / "coach_terracotta_bistro.glb",
        blend_path=BLEND_DIR / "coach_terracotta_bistro.blend",
    )


# ---------------------------------------------------------------------------
# 4. coach_teal_panorama — Slate Alpine Teal (#2E5E73) Glacier Panorama Coach
# ---------------------------------------------------------------------------

def _panorama_curve_point(side: float, t: float, radial_offset: float = 0.0) -> tuple[float, float]:
    """Parametric side-to-roof wrap-around profile:
    t in [0.0, 0.5] -> vertical tall side window (z = 1.84..2.80, |y| = 1.25 + offset)
    t in [0.5, 1.0] -> smooth quarter-ellipse roof shoulder to (|y| = 0.46, z = 3.49 + offset)
    """
    if t <= 0.5:
        u = t / 0.5
        y = side * (1.25 + radial_offset)
        z = 1.84 + u * (2.80 - 1.84)
        return (y, z)
    phi = ((t - 0.5) / 0.5) * (math.pi * 0.5)
    ry = 0.79 + radial_offset
    rz = 0.69 + radial_offset
    y = side * (0.46 + ry * math.cos(phi))
    z = 2.80 + rz * math.sin(phi)
    return (y, z)


def _build_panorama_rib_and_glazing(
    parent: bpy.types.Object,
    teal_mat: bpy.types.Material,
    cream_mat: bpy.types.Material,
    glass_mat: bpy.types.Material,
    dark_mat: bpy.types.Material,
) -> None:
    """Build curved wrap-around structural arch ribs with cream trim and curved upper/side glass."""
    rib_xs = (-3.75, -2.25, -0.75, 0.75, 2.25, 3.75)
    ts = [0.0, 0.25, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0]

    # Build combined structural arch ribs + cream trim mesh
    rib_mesh = bpy.data.meshes.new("Panorama_ArchRibs_mesh")
    bm = bmesh.new()

    for side in (-1.0, 1.0):
        for rx in rib_xs:
            # Inner teal structural arch rib + outer cream trim molding
            for layer_mat_idx, wx, r_in, r_out in (
                (0, 0.16, -0.075, 0.005),
                (1, 0.20, 0.005, 0.024),
            ):
                hx = wx * 0.5
                rings = []
                for t in ts:
                    yo, zo = _panorama_curve_point(side, t, r_out)
                    yi, zi = _panorama_curve_point(side, t, r_in)
                    rings.append(
                        (
                            bm.verts.new((rx - hx, yi, zi)),
                            bm.verts.new((rx + hx, yi, zi)),
                            bm.verts.new((rx + hx, yo, zo)),
                            bm.verts.new((rx - hx, yo, zo)),
                        )
                    )
                for k in range(len(rings) - 1):
                    r0, r1 = rings[k], rings[k + 1]
                    faces = (
                        bm.faces.new((r0[3], r0[2], r1[2], r1[3])),  # outer
                        bm.faces.new((r0[0], r1[0], r1[1], r0[1])),  # inner
                        bm.faces.new((r0[0], r0[3], r1[3], r1[0])),  # -X
                        bm.faces.new((r0[1], r1[1], r1[2], r0[2])),  # +X
                    )
                    for f in faces:
                        f.material_index = layer_mat_idx
                # Cap ends
                for cap_r, rev in ((rings[0], False), (rings[-1], True)):
                    verts = (cap_r[0], cap_r[1], cap_r[2], cap_r[3]) if not rev else (
                        cap_r[3], cap_r[2], cap_r[1], cap_r[0]
                    )
                    fc = bm.faces.new(verts)
                    fc.material_index = layer_mat_idx

        # Sleek longitudinal shoulder mullion rail along x = -3.75..+3.75 at curvature start (t=0.52)
        ym, zm = _panorama_curve_point(side, 0.52, 0.008)
        _bm_add_box(bm, size=(7.54, 0.036, 0.042), center=(0.0, ym, zm), mat_idx=2)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(rib_mesh)
    bm.free()
    rib_mesh.materials.append(teal_mat)
    rib_mesh.materials.append(cream_mat)
    rib_mesh.materials.append(dark_mat)

    rib_obj = bpy.data.objects.new("Panorama_WrapAroundRibs", rib_mesh)
    bpy.context.collection.objects.link(rib_obj)
    rib_obj.parent = parent
    set_shading(rib_obj, smooth=True, auto_angle_deg=38.0)

    # Separate curved glacier-glass mesh per side to preserve clean alpha sorting in WebGL
    for side in (-1.0, 1.0):
        stag = "L" if side > 0 else "R"
        g_mesh = bpy.data.meshes.new(f"Panorama_CurvedGlass_{stag}_mesh")
        gbm = bmesh.new()
        for b_i in range(len(rib_xs) - 1):
            x0 = rib_xs[b_i] + 0.08
            x1 = rib_xs[b_i + 1] - 0.08
            rows = []
            for t in ts:
                yo, zo = _panorama_curve_point(side, t, -0.005)
                rows.append((gbm.verts.new((x0, yo, zo)), gbm.verts.new((x1, yo, zo))))
            for k in range(len(rows) - 1):
                v00, v01 = rows[k]
                v10, v11 = rows[k + 1]
                if side > 0:
                    gbm.faces.new((v01, v00, v10, v11))
                else:
                    gbm.faces.new((v00, v01, v11, v10))
        bmesh.ops.recalc_face_normals(gbm, faces=gbm.faces)
        gbm.to_mesh(g_mesh)
        gbm.free()
        g_mesh.materials.append(glass_mat)
        g_obj = bpy.data.objects.new(f"Panorama_CurvedGlass_{stag}", g_mesh)
        bpy.context.collection.objects.link(g_obj)
        g_obj.parent = parent
        set_shading(g_obj, smooth=True, auto_angle_deg=45.0)


def build_coach_teal_panorama() -> dict:
    reset_scene()
    mats = build_common_materials()
    teal = make_material("Mat_Slate_Alpine_Teal", hex_to_linear("#2E5E73"), roughness=0.38, metallic=0.10)

    root = create_empty("coach_teal_panorama", (0.0, 0.0, 0.0))
    build_running_gear(root, mats, "Panorama", gangway_style="full")

    body = create_empty("Panorama_Body", (0.0, 0.0, 0.0), parent=root)
    interior = create_empty("Panorama_Interior", (0.0, 0.0, 0.0), parent=root)
    roof_grp = create_empty("Panorama_Roof", (0.0, 0.0, 0.0), parent=root)

    # Warm wood observation cabin floor
    make_box(
        "Panorama_Floor",
        size=(9.72, 2.48, 0.10),
        location=(0.0, 0.0, 1.07),
        material=mats["wood_teak"],
        parent=body,
        bevel=0.01,
    )

    # Lower teal side walls + crisp cream waist band across panorama dome (x = -3.75..+3.75)
    for side in (-1.0, 1.0):
        stag = "L" if side > 0 else "R"
        make_box(
            f"Panorama_LowerWall_{stag}",
            size=(7.54, 0.11, 0.78),
            location=(0.0, side * 1.195, 1.43),
            material=teal,
            parent=body,
            bevel=0.014,
        )
        make_box(
            f"Panorama_CreamWaistBand_{stag}",
            size=(9.70, 0.036, 0.095),
            location=(0.0, side * 1.255, 1.80),
            material=mats["cream"],
            parent=body,
            bevel=0.008,
        )
        make_box(
            f"Panorama_WindowSill_{stag}",
            size=(7.54, 0.14, 0.045),
            location=(0.0, side * 1.19, 1.84),
            material=mats["cream"],
            parent=body,
            bevel=0.006,
        )

    # Enclosed teal end vestibule portals (x = ±3.75..±4.86) + matching end roof hoods
    build_enclosed_vestibule_ends(
        body, "Panorama", 3.75, 4.86, teal, mats["cream"], mats, half_width_y=1.25, roof_crown_z=3.54
    )
    for ex in (-1.0, 1.0):
        etag = "Rear" if ex < 0 else "Front"
        make_arched_roof(
            f"Panorama_EndRoofHood_{etag}",
            length_x=1.20,
            half_width_y=1.27,
            z_eave=3.04,
            z_crown=3.54,
            end_dome_drop=0.04,
            x_center=ex * 4.30,
            material=teal,
            trim_material=mats["cream"],
            parent=roof_grp,
        )

    # Central longitudinal roof crown spine (y = -0.48..+0.48, peak = 3.56 m) with cream edge trim
    make_box(
        "Panorama_RoofCrownSpine",
        size=(7.64, 0.94, 0.11),
        location=(0.0, 0.0, 3.505),
        material=teal,
        parent=roof_grp,
        bevel=0.018,
    )
    for side in (-1.0, 1.0):
        stag = "L" if side > 0 else "R"
        make_box(
            f"Panorama_CrownCreamTrim_{stag}",
            size=(7.64, 0.055, 0.055),
            location=(0.0, side * 0.475, 3.485),
            material=mats["cream"],
            parent=roof_grp,
            bevel=0.008,
        )
    # Sleek HVAC roof pod centered on spine
    make_box(
        "Panorama_RoofACPod",
        size=(1.60, 0.68, 0.06),
        location=(0.0, 0.0, 3.57),
        material=mats["roof_slate"],
        parent=roof_grp,
        bevel=0.014,
    )

    # Tall wrap-around curved upper panorama roof windows & cream-trimmed arch ribs
    _build_panorama_rib_and_glazing(
        roof_grp,
        teal_mat=teal,
        cream_mat=mats["cream"],
        glass_mat=mats["panorama_glass"],
        dark_mat=mats["roof_dark"],
    )

    # Warm 2700K emissive ceiling cove, end bulkheads, aisle light strips & warm glowing lounge seats
    make_box(
        "Panorama_CeilingLightSpine",
        size=(7.40, 0.68, 0.08),
        location=(0.0, 0.0, 3.41),
        material=mats["warm_2700k"],
        parent=interior,
        bevel=0.012,
    )
    make_box(
        "Panorama_AisleGlowCore",
        size=(7.30, 0.34, 0.86),
        location=(0.0, 0.0, 1.72),
        material=mats["warm_2700k"],
        parent=interior,
        bevel=0.02,
    )
    for side in (-1.0, 1.0):
        stag = "L" if side > 0 else "R"
        make_box(
            f"Panorama_WallSconceStrip_{stag}",
            size=(7.34, 0.06, 0.10),
            location=(0.0, side * 1.12, 1.78),
            material=mats["warm_2700k"],
            parent=interior,
            bevel=0.006,
        )
    for eb_i, ebx in enumerate((-3.71, 3.71)):
        make_box(
            f"Panorama_EndBulkheadGlow_{eb_i}",
            size=(0.08, 2.18, 1.92),
            location=(ebx, 0.0, 2.10),
            material=mats["warm_2700k"],
            parent=interior,
            bevel=0.012,
        )

    # 5 Panorama Lounge Bays x 2 sides = 20 warm glowing ergonomic observation lounge seats
    bay_xs = (-3.00, -1.50, 0.0, 1.50, 3.00)
    for b_i, bx in enumerate(bay_xs):
        for side in (-1.0, 1.0):
            stag = "L" if side > 0 else "R"
            sy = side * 0.84

            # Curved wood observation table + glowing amber lounge table light
            make_box(
                f"Panorama_Table_{stag}_{b_i}",
                size=(0.40, 0.52, 0.05),
                location=(bx, side * 0.94, 1.92),
                material=mats["wood_teak"],
                parent=interior,
                bevel=0.01,
            )
            make_cylinder(
                f"Panorama_TableLight_{stag}_{b_i}",
                radius=0.055,
                depth=0.11,
                vertices=12,
                location=(bx, side * 0.98, 2.00),
                material=mats["lamp_shade"],
                parent=interior,
                bevel=0.01,
            )

            # Facing pair of reclined warm-glowing panorama lounge seats
            for dir_s in (-1.0, 1.0):
                dtag = "A" if dir_s < 0 else "B"
                sx = bx + dir_s * 0.42
                make_box(
                    f"Panorama_SeatPedestal_{stag}_{b_i}_{dtag}",
                    size=(0.18, 0.24, 0.34),
                    location=(sx, sy, 1.28),
                    material=mats["dark_iron"],
                    parent=interior,
                    bevel=0.006,
                )
                make_box(
                    f"Panorama_LoungeCushion_{stag}_{b_i}_{dtag}",
                    size=(0.44, 0.56, 0.16),
                    location=(sx, sy, 1.52),
                    material=mats["lounge_seat_glow"],
                    parent=interior,
                    bevel=0.018,
                )
                make_box(
                    f"Panorama_LoungeBack_{stag}_{b_i}_{dtag}",
                    size=(0.13, 0.54, 0.78),
                    location=(bx + dir_s * 0.57, sy, 1.96),
                    rotation=(0.0, dir_s * 0.16, 0.0),
                    material=mats["lounge_seat_glow"],
                    parent=interior,
                    bevel=0.018,
                )
                make_box(
                    f"Panorama_LoungeHeadrest_{stag}_{b_i}_{dtag}",
                    size=(0.15, 0.48, 0.20),
                    location=(bx + dir_s * 0.61, sy, 2.34),
                    rotation=(0.0, dir_s * 0.16, 0.0),
                    material=mats["lounge_headrest"],
                    parent=interior,
                    bevel=0.016,
                )

    return export_asset(
        root,
        glb_path=GLB_DIR / "coach_teal_panorama.glb",
        blend_path=BLEND_DIR / "coach_teal_panorama.blend",
    )


# ---------------------------------------------------------------------------
# 5. coach_red_baggage — Swiss Crimson (#9E2B25) Post & Baggage Van
# ---------------------------------------------------------------------------

def _build_posthorn_and_cross_plaques(
    parent: bpy.types.Object,
    crimson_mat: bpy.types.Material,
    mats: dict[str, bpy.types.Material],
) -> None:
    """Build raised Swiss Cross shield plaque and sculpted 3D brass PTT Posthorn plaque on both sides."""
    for side in (-1.0, 1.0):
        stag = "L" if side > 0 else "R"

        # 1) Swiss Cross Shield Plaque at x = +0.36, z = 1.88
        cx_cross = 0.36
        cz_cross = 1.88
        make_box(
            f"Baggage_CrossRim_{stag}",
            size=(0.42, 0.028, 0.46),
            location=(cx_cross, side * 1.254, cz_cross),
            material=mats["cream"],
            parent=parent,
            bevel=0.006,
        )
        make_box(
            f"Baggage_CrossShield_{stag}",
            size=(0.36, 0.034, 0.40),
            location=(cx_cross, side * 1.258, cz_cross),
            material=crimson_mat,
            parent=parent,
            bevel=0.005,
        )
        make_box(
            f"Baggage_SwissCrossH_{stag}",
            size=(0.25, 0.042, 0.082),
            location=(cx_cross, side * 1.263, cz_cross),
            material=mats["white"],
            parent=parent,
            bevel=0.002,
        )
        for arm_s in (-1.0, 1.0):
            make_box(
                f"Baggage_SwissCrossV_{stag}_{'Bot' if arm_s < 0 else 'Top'}",
                size=(0.082, 0.042, 0.084),
                location=(cx_cross, side * 1.263, cz_cross + arm_s * 0.083),
                material=mats["white"],
                parent=parent,
                bevel=0.002,
            )

        # 2) Sculpted 3D Brass Mail Horn (Posthorn) Plaque at x = -0.36, z = 1.88
        hx = -0.36
        hz = 1.88
        make_box(
            f"Baggage_HornPlaqueRim_{stag}",
            size=(0.52, 0.028, 0.34),
            location=(hx, side * 1.254, hz),
            material=mats["cream"],
            parent=parent,
            bevel=0.006,
        )
        make_box(
            f"Baggage_HornPlaqueFace_{stag}",
            size=(0.46, 0.034, 0.28),
            location=(hx, side * 1.258, hz),
            material=mats["enamel_green"],
            parent=parent,
            bevel=0.005,
        )
        # Coiled circular brass horn loop (10 segments)
        loop_r = 0.072
        for seg_i in range(10):
            a0 = (2.0 * math.pi * seg_i) / 10.0
            a1 = (2.0 * math.pi * (seg_i + 1)) / 10.0
            am = 0.5 * (a0 + a1)
            px = hx + loop_r * math.cos(am)
            pz = hz + 0.01 + loop_r * math.sin(am)
            make_box(
                f"Baggage_HornCoil_{stag}_{seg_i}",
                size=(0.052, 0.026, 0.024),
                location=(px, side * 1.268, pz),
                rotation=(0.0, -(am + math.pi * 0.5), 0.0),
                material=mats["brass"],
                parent=parent,
                bevel=0.003,
            )
        # Flared conical brass horn bell & mouthpiece tube
        make_cone(
            f"Baggage_HornBell_{stag}",
            radius1=0.046,
            radius2=0.016,
            depth=0.14,
            vertices=12,
            location=(hx + 0.11, side * 1.268, hz - 0.062),
            rotation=(0.0, -math.pi * 0.5, 0.0),
            material=mats["brass"],
            parent=parent,
        )
        make_cylinder(
            f"Baggage_HornMouthpiece_{stag}",
            radius=0.014,
            depth=0.16,
            vertices=10,
            location=(hx - 0.11, side * 1.268, hz - 0.055),
            rotation=(0.0, math.pi * 0.44, 0.0),
            material=mats["brass"],
            parent=parent,
            bevel=0.0,
        )


def build_coach_red_baggage() -> dict:
    reset_scene()
    mats = build_common_materials()
    crimson = make_material("Mat_Swiss_Crimson", hex_to_linear("#9E2B25"), roughness=0.44, metallic=0.07)

    root = create_empty("coach_red_baggage", (0.0, 0.0, 0.0))
    build_running_gear(root, mats, "Baggage", gangway_style="full")

    body = create_empty("Baggage_Body", (0.0, 0.0, 0.0), parent=root)
    interior = create_empty("Baggage_Interior", (0.0, 0.0, 0.0), parent=root)
    roof_grp = create_empty("Baggage_Roof", (0.0, 0.0, 0.0), parent=root)

    make_box(
        "Baggage_Floor",
        size=(9.72, 2.48, 0.10),
        location=(0.0, 0.0, 1.07),
        material=mats["wood_dark"],
        parent=body,
        bevel=0.01,
    )

    # Enclosed personnel vestibule doors at ends (x = ±3.98..±4.86)
    build_enclosed_vestibule_ends(
        body, "Baggage", 3.98, 4.86, crimson, mats["cream"], mats, half_width_y=1.25, roof_crown_z=3.38
    )

    # Main van wall layout (x = -3.98..+3.98):
    # - Two large recessed sliding cargo doors per side at x = -1.96 (w=1.52) and x = +2.10 (w=1.46)
    # - Three small high-set barred postal/baggage windows per side at x = -3.35, 0.0, +3.42
    cargo_doors = ((-1.96, 1.52), (2.10, 1.46))
    small_wins = (-3.35, 0.0, 3.42)
    small_win_w = 0.56

    for side in (-1.0, 1.0):
        stag = "L" if side > 0 else "R"

        # Upper cantrail frieze across entire cargo section
        make_box(
            f"Baggage_Cantrail_{stag}",
            size=(7.96, 0.11, 0.28),
            location=(0.0, side * 1.195, 2.90),
            material=crimson,
            parent=body,
            bevel=0.012,
        )

        # Solid crimson wall segments around the recessed sliding cargo doors
        wall_spans = (
            (-3.98, -1.96 - 0.76),  # -3.98 .. -2.72 (contains small_win -3.35)
            (-1.96 + 0.76, 2.10 - 0.73),  # -1.20 .. +1.37 (contains plaques & small_win 0.0)
            (2.10 + 0.73, 3.98),  # +2.83 .. +3.98 (contains small_win +3.42)
        )
        for seg_i, (sx0, sx1) in enumerate(wall_spans):
            sw = sx1 - sx0
            scx = 0.5 * (sx0 + sx1)
            wx = small_wins[seg_i]

            # Lower wall below barred window (z = 1.04..2.18)
            make_box(
                f"Baggage_WallLower_{stag}_{seg_i}",
                size=(sw, 0.11, 1.14),
                location=(scx, side * 1.195, 1.61),
                material=crimson,
                parent=body,
                bevel=0.012,
            )
            # Left & right piers flanking the small barred window (z = 2.18..2.76)
            for p_sub, (px0, px1) in enumerate(
                ((sx0, wx - small_win_w * 0.5), (wx + small_win_w * 0.5, sx1))
            ):
                pw = px1 - px0
                if pw > 0.02:
                    make_box(
                        f"Baggage_WallPier_{stag}_{seg_i}_{p_sub}",
                        size=(pw, 0.11, 0.58),
                        location=(0.5 * (px0 + px1), side * 1.195, 2.47),
                        material=crimson,
                        parent=body,
                        bevel=0.01,
                    )

            # Small barred window: recessed cream frame + 3 vertical iron security bars
            build_recessed_window_frame(
                body,
                f"Baggage_BarredWin_{stag}_{seg_i}",
                wx,
                side,
                small_win_w,
                2.18,
                2.74,
                mats["cream"],
                mats["wood_dark"],
                mats["brass"],
                y_outer=1.25,
                recess_depth=0.09,
                transom_ratio=0.0,
            )
            for bar_k, bar_dx in enumerate((-0.14, 0.0, 0.14)):
                make_cylinder(
                    f"Baggage_WinBar_{stag}_{seg_i}_{bar_k}",
                    radius=0.011,
                    depth=0.52,
                    vertices=8,
                    location=(wx + bar_dx, side * 1.205, 2.46),
                    material=mats["dark_iron"],
                    parent=body,
                    bevel=0.0,
                )

            # Vertical wooden batten ribs on solid wall panels + cream waist accent
            make_box(
                f"Baggage_WaistLine_{stag}_{seg_i}",
                size=(sw - 0.04, 0.032, 0.038),
                location=(scx, side * 1.253, 1.48),
                material=mats["cream"],
                parent=body,
                bevel=0.004,
            )

        # Recessed Sliding Cargo Doors (2 per side, recessed to |y| = 1.16)
        for cd_i, (cd_x, cd_w) in enumerate(cargo_doors):
            leaf_w = cd_w * 0.49
            # Overhead steel roller guide rail & bottom iron threshold bar
            make_box(
                f"Baggage_SlideTrackTop_{stag}_{cd_i}",
                size=(cd_w + 0.85, 0.055, 0.055),
                location=(cd_x + 0.25, side * 1.268, 2.81),
                material=mats["charcoal_steel"],
                parent=body,
                bevel=0.006,
            )
            make_box(
                f"Baggage_SlideThreshold_{stag}_{cd_i}",
                size=(cd_w + 0.12, 0.14, 0.055),
                location=(cd_x, side * 1.21, 1.075),
                material=mats["dark_iron"],
                parent=body,
                bevel=0.006,
            )
            # Cargo stirrup loading step below sliding door
            make_box(
                f"Baggage_CargoStep_{stag}_{cd_i}",
                size=(cd_w * 0.72, 0.13, 0.038),
                location=(cd_x, side * 1.22, 0.70),
                material=mats["wood_dark"],
                parent=body,
                bevel=0.006,
            )
            for st_s in (-1.0, 1.0):
                make_box(
                    f"Baggage_CargoStepIron_{stag}_{cd_i}_{'N' if st_s < 0 else 'P'}",
                    size=(0.038, 0.09, 0.36),
                    location=(cd_x + st_s * cd_w * 0.30, side * 1.20, 0.88),
                    material=mats["dark_iron"],
                    parent=body,
                    bevel=0.004,
                )

            # Double recessed sliding leaves with X-brace lower panel & small barred upper window
            for lf_s in (-1.0, 1.0):
                lftag = "A" if lf_s < 0 else "B"
                lx = cd_x + lf_s * (cd_w * 0.25)
                # Lower door leaf
                make_box(
                    f"Baggage_DoorLeafLow_{stag}_{cd_i}_{lftag}",
                    size=(leaf_w, 0.075, 1.12),
                    location=(lx, side * 1.145, 1.66),
                    material=crimson,
                    parent=body,
                    bevel=0.01,
                )
                # Raised batten trim frame & brass vertical pull handle
                make_box(
                    f"Baggage_DoorBrace_{stag}_{cd_i}_{lftag}",
                    size=(leaf_w - 0.10, 0.025, 0.065),
                    location=(lx, side * 1.185, 1.66),
                    material=crimson,
                    parent=body,
                    bevel=0.005,
                )
                make_cylinder(
                    f"Baggage_DoorHandle_{stag}_{cd_i}_{lftag}",
                    radius=0.015,
                    depth=0.28,
                    vertices=10,
                    location=(cd_x + lf_s * 0.075, side * 1.198, 1.78),
                    material=mats["brass"],
                    parent=body,
                    bevel=0.0,
                )
                # Upper door piers & top rail framing small barred door window
                make_box(
                    f"Baggage_DoorLeafTop_{stag}_{cd_i}_{lftag}",
                    size=(leaf_w, 0.075, 0.16),
                    location=(lx, side * 1.145, 2.70),
                    material=crimson,
                    parent=body,
                    bevel=0.008,
                )
                for dp_s in (-1.0, 1.0):
                    make_box(
                        f"Baggage_DoorWinStile_{stag}_{cd_i}_{lftag}_{'N' if dp_s < 0 else 'P'}",
                        size=(0.13, 0.075, 0.42),
                        location=(lx + dp_s * (leaf_w * 0.5 - 0.065), side * 1.145, 2.42),
                        material=crimson,
                        parent=body,
                        bevel=0.006,
                    )
                build_recessed_window_frame(
                    body,
                    f"Baggage_DoorWin_{stag}_{cd_i}_{lftag}",
                    lx,
                    side,
                    leaf_w - 0.24,
                    2.22,
                    2.62,
                    mats["cream"],
                    mats["wood_dark"],
                    mats["brass"],
                    y_outer=1.185,
                    recess_depth=0.06,
                    transom_ratio=0.0,
                )
                for db_k, db_dx in enumerate((-0.09, 0.0, 0.09)):
                    make_cylinder(
                        f"Baggage_DoorWinBar_{stag}_{cd_i}_{lftag}_{db_k}",
                        radius=0.009,
                        depth=0.36,
                        vertices=8,
                        location=(lx + db_dx, side * 1.16, 2.42),
                        material=mats["dark_iron"],
                        parent=body,
                        bevel=0.0,
                    )

    # Swiss Cross shield plaque & sculpted 3D Brass Mail Horn plaque
    _build_posthorn_and_cross_plaques(body, crimson, mats)

    # Warm 2700K postal sorting & mail-clerk lantern interior glow + parcel crate silhouettes
    make_box(
        "Baggage_PostalEmissiveCore",
        size=(7.60, 0.90, 0.88),
        location=(0.0, 0.0, 2.42),
        material=mats["warm_2700k_soft"],
        parent=interior,
        bevel=0.02,
    )
    for cr_i, cr_x in enumerate((-2.10, -0.45, 1.95, 3.20)):
        make_box(
            f"Baggage_MailCrate_{cr_i}",
            size=(0.64, 1.72, 0.58),
            location=(cr_x, 0.0, 2.18),
            material=mats["wood_dark"],
            parent=interior,
            bevel=0.01,
        )

    # Main arched roof (z_eave = 3.04, z_crown = 3.38 m)
    make_arched_roof(
        "Baggage_MainRoof",
        length_x=9.84,
        half_width_y=1.28,
        z_eave=3.04,
        z_crown=3.38,
        material=mats["roof_slate"],
        trim_material=mats["roof_dark"],
        parent=roof_grp,
        rib_positions_x=(-3.60, -2.20, 1.30, 2.60, 3.80),
    )

    # Raised Roof Conductor Lookout Cupola ("Zugführerkanzel") centered at x = -0.40 m (peak ~3.63 m)
    cup_x = -0.40
    # Crimson corner & center mullions + lower curb
    make_box(
        "Baggage_CupolaCurb",
        size=(1.46, 1.76, 0.22),
        location=(cup_x, 0.0, 3.30),
        material=crimson,
        parent=roof_grp,
        bevel=0.012,
    )
    # Warm glowing lantern core inside conductor lookout cupola
    make_box(
        "Baggage_CupolaGlow",
        size=(1.24, 1.52, 0.22),
        location=(cup_x, 0.0, 3.46),
        material=mats["warm_2700k"],
        parent=roof_grp,
        bevel=0.01,
    )
    # Conductor seat-back silhouette inside cupola
    make_box(
        "Baggage_CupolaSeatSilhouette",
        size=(0.14, 0.52, 0.20),
        location=(cup_x - 0.12, 0.0, 3.46),
        material=mats["seat_dark"],
        parent=roof_grp,
        bevel=0.008,
    )
    # Cupola corner posts & center window mullions framing forward/rearward/side observation windows
    for cx_s in (-1.0, 1.0):
        for cy_s in (-1.0, 1.0):
            make_box(
                f"Baggage_CupolaCorner_{'N' if cx_s < 0 else 'P'}_{'L' if cy_s > 0 else 'R'}",
                size=(0.14, 0.14, 0.22),
                location=(cup_x + cx_s * 0.65, cy_s * 0.80, 3.47),
                material=crimson,
                parent=roof_grp,
                bevel=0.008,
            )
        # Center mullion & cream window surround on forward (+X) & rearward (-X) lookout faces
        make_box(
            f"Baggage_CupolaCenterPost_{'N' if cx_s < 0 else 'P'}",
            size=(0.10, 0.12, 0.22),
            location=(cup_x + cx_s * 0.66, 0.0, 3.47),
            material=crimson,
            parent=roof_grp,
            bevel=0.006,
        )
        make_box(
            f"Baggage_CupolaCreamTrim_{'N' if cx_s < 0 else 'P'}",
            size=(0.04, 1.50, 0.03),
            location=(cup_x + cx_s * 0.71, 0.0, 3.39),
            material=mats["cream"],
            parent=roof_grp,
            bevel=0.004,
        )

    # Overhanging arched cupola roof (z_eave = 3.55, z_crown = 3.63 m)
    make_arched_roof(
        "Baggage_CupolaRoof",
        length_x=1.68,
        half_width_y=0.96,
        z_eave=3.55,
        z_crown=3.63,
        thickness=0.055,
        end_dome_drop=0.02,
        x_center=cup_x,
        material=mats["roof_slate"],
        trim_material=mats["roof_dark"],
        parent=roof_grp,
    )

    return export_asset(
        root,
        glb_path=GLB_DIR / "coach_red_baggage.glb",
        blend_path=BLEND_DIR / "coach_red_baggage.blend",
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def build_all_coaches() -> list[dict]:
    builders = (
        build_coach_green_1st,
        build_coach_ochre_2nd,
        build_coach_terracotta_bistro,
        build_coach_teal_panorama,
        build_coach_red_baggage,
    )
    results = []
    for builder_fn in builders:
        stats = builder_fn()
        if stats.get("blend"):
            Path(f"{stats['blend']}1").unlink(missing_ok=True)
        results.append(stats)
        print(
            f"[coaches_builder] Exported {stats['name']}: "
            f"{stats['meshes']} meshes, {stats['vertices']} verts, {stats['polygons']} polys -> {stats['glb']}"
        )
    print("[coaches_builder] SUMMARY_JSON=" + json.dumps(results))
    return results


if __name__ == "__main__":
    build_all_coaches()
