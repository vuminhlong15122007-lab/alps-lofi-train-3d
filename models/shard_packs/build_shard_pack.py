"""Parametric 24-Shard Swiss Alpine Expansion Asset Pack Builder (Blender 4.0 / bpy + bmesh).

Builds 24 distinct, multi-part artisanal low-poly CAD 3D models (16–30 sub-meshes each
with Principled BSDF PBR materials) using `models/bpy_core.py`, exporting:
  - `<out_dir>/glb/shard_<NN>_<slug>.glb`
  - `<out_dir>/blend/shard_<NN>_<slug>.blend`
and printing structured JSON metadata to stdout.

CLI Invocation:
  blender -b --factory-startup -P models/shard_packs/build_shard_pack.py -- --shard <1..24> [--out-dir models]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path
from typing import Callable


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
from mathutils import Euler, Matrix, Vector  # noqa: E402

import bpy_core as core  # noqa: E402


# ---------------------------------------------------------------------------
# Shared PBR Material Palette & Artisanal CAD Helpers
# ---------------------------------------------------------------------------

def build_shard_palette() -> dict[str, bpy.types.Material]:
    """Create the full Swiss Alpine railway, architecture, lake & fauna PBR palette."""
    return {
        "stone_dark": core.make_material("AlpineStoneDark", (0.19, 0.195, 0.21), roughness=0.88),
        "stone_mid": core.make_material("AlpineStoneMid", (0.31, 0.31, 0.32), roughness=0.84),
        "stone_light": core.make_material("AlpineStoneLight", (0.46, 0.44, 0.41), roughness=0.78),
        "concrete": core.make_material("MountainConcrete", (0.42, 0.43, 0.44), roughness=0.82),
        "travertine": core.make_material("RomanTravertine", (0.54, 0.49, 0.41), roughness=0.85),
        "brick_warm": core.make_material("WeatheredBrick", (0.38, 0.16, 0.11), roughness=0.80),
        "larch_dark": core.make_material("LarchDark", (0.12, 0.070, 0.040), roughness=0.78),
        "larch_mid": core.make_material("LarchMid", (0.23, 0.135, 0.075), roughness=0.74),
        "spruce_warm": core.make_material("SpruceWarm", (0.40, 0.255, 0.135), roughness=0.68),
        "mahogany": core.make_material("VarnishedMahogany", (0.26, 0.075, 0.035), roughness=0.28),
        "teak_deck": core.make_material("TeakDeckWood", (0.46, 0.30, 0.15), roughness=0.58),
        "log_bark": core.make_material("PineLogBark", (0.18, 0.11, 0.065), roughness=0.86),
        "log_heart": core.make_material("FreshSawnPine", (0.66, 0.50, 0.29), roughness=0.70),
        "wicker": core.make_material("WovenRattanWicker", (0.44, 0.28, 0.13), roughness=0.82),
        "hay_gold": core.make_material("GoldenAlpineHay", (0.64, 0.48, 0.16), roughness=0.88),
        "shingle_roof": core.make_material("ShingleRoof", (0.15, 0.115, 0.090), roughness=0.85),
        "slate_dark": core.make_material("DarkSlateRoof", (0.085, 0.095, 0.115), roughness=0.60),
        "turf_green": core.make_material("AlpineMossTurf", (0.12, 0.27, 0.10), roughness=0.88),
        "whitewash": core.make_material("WarmWhitewash", (0.86, 0.84, 0.79), roughness=0.74),
        "hotel_ochre": core.make_material("BelleEpoqueOchre", (0.78, 0.67, 0.48), roughness=0.70),
        "cream_ivory": core.make_material("SwissCreamIvory", (0.88, 0.84, 0.74), roughness=0.45),
        "sail_canvas": core.make_material("CreamSailCanvas", (0.89, 0.85, 0.76), roughness=0.72),
        "swiss_red": core.make_material("GlacierSwissRed", (0.66, 0.055, 0.060), roughness=0.38),
        "oxide_maroon": core.make_material("OxideRailMaroon", (0.32, 0.075, 0.065), roughness=0.52),
        "croc_green": core.make_material("SbbCrocodileGreen", (0.085, 0.165, 0.105), roughness=0.46),
        "navy_balloon": core.make_material("BalloonRoyalNavy", (0.06, 0.11, 0.26), roughness=0.52),
        "balloon_gold": core.make_material("BalloonSaffronGold", (0.78, 0.52, 0.10), roughness=0.48),
        "iron_dark": core.make_material("CastIronDark", (0.075, 0.080, 0.090), roughness=0.46, metallic=0.82),
        "steel_wheel": core.make_material("RailWheelSteel", (0.46, 0.48, 0.51), roughness=0.32, metallic=0.90),
        "galv_steel": core.make_material("GalvanizedLatticeSteel", (0.52, 0.55, 0.58), roughness=0.42, metallic=0.82),
        "silver_dome": core.make_material("ObservatorySilverDome", (0.72, 0.75, 0.78), roughness=0.24, metallic=0.92),
        "copper_verdigris": core.make_material("PatinaCopper", (0.18, 0.42, 0.34), roughness=0.48, metallic=0.62),
        "brass_gold": core.make_material("PolishedBrass", (0.85, 0.64, 0.18), roughness=0.26, metallic=0.92),
        "coal_black": core.make_material("AnthraciteCoal", (0.035, 0.035, 0.040), roughness=0.65),
        "deer_coat": core.make_material("RedDeerChestnut", (0.34, 0.155, 0.075), roughness=0.78),
        "deer_belly": core.make_material("DeerCreamBuff", (0.62, 0.49, 0.34), roughness=0.80),
        "antler_bone": core.make_material("AntlerIvoryBrown", (0.48, 0.38, 0.26), roughness=0.66),
        "ibex_coat": core.make_material("AlpineIbexGreyBrown", (0.28, 0.235, 0.195), roughness=0.80),
        "ibex_horn": core.make_material("SteinbockRidgedHorn", (0.13, 0.115, 0.10), roughness=0.68),
        "window_amber": core.make_material(
            "WarmAmber2600K",
            (1.0, 0.60, 0.20),
            roughness=0.16,
            emission_color=(1.0, 0.58, 0.18),
            emission_strength=3.8,
        ),
        "pano_glass": core.make_material(
            "PanoramaWarmGlass",
            (0.95, 0.68, 0.34),
            roughness=0.12,
            emission_color=(1.0, 0.62, 0.24),
            emission_strength=2.2,
            alpha=0.86,
        ),
        "headlamp_glow": core.make_material(
            "HeadlampWarm2600K",
            (1.0, 0.74, 0.36),
            roughness=0.12,
            emission_color=(1.0, 0.68, 0.28),
            emission_strength=4.6,
        ),
        "flame_glow": core.make_material(
            "BurnerFlameGlow",
            (1.0, 0.55, 0.12),
            roughness=0.15,
            emission_color=(1.0, 0.50, 0.10),
            emission_strength=5.8,
        ),
        "signal_green": core.make_material(
            "SignalEmeraldGlow",
            (0.12, 0.95, 0.38),
            roughness=0.15,
            emission_color=(0.10, 0.92, 0.35),
            emission_strength=4.2,
        ),
        "beacon_red": core.make_material(
            "AviationBeaconRed",
            (1.0, 0.15, 0.10),
            roughness=0.18,
            emission_color=(1.0, 0.12, 0.08),
            emission_strength=4.0,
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
    overhang: float = 0.45,
    thickness: float = 0.14,
    x: float = 0.0,
    y: float = 0.0,
    yaw: float = 0.0,
    material: bpy.types.Material | None = None,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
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
    hw, hl = width * 0.5, length * 0.5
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


def _merge_bm_part(dst: bmesh.types.BMesh, src: bmesh.types.BMesh) -> None:
    vmap = {v.index: dst.verts.new(v.co) for v in src.verts}
    for f in src.faces:
        dst.faces.new([vmap[v.index] for v in f.verts])
    src.free()


def make_multi_box_mesh(
    name: str,
    boxes: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]],
    material: bpy.types.Material,
    parent: bpy.types.Object,
    bevel: float = 0.008,
) -> bpy.types.Object:
    """Combine multiple (size, location, rotation_xyz) boxes into one clean named sub-mesh."""
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm = bmesh.new()
    for sz, loc, rot in boxes:
        part = bmesh.new()
        bmesh.ops.create_cube(part, size=1.0)
        bmesh.ops.scale(part, vec=Vector(sz), verts=part.verts)
        if bevel > 0.0:
            bmesh.ops.bevel(part, geom=list(part.edges), offset=min(bevel, min(sz) * 0.2), segments=1, affect="EDGES")
        if any(abs(a) > 1e-6 for a in rot):
            bmesh.ops.rotate(part, cent=Vector((0, 0, 0)), matrix=Euler(rot, "XYZ").to_matrix(), verts=part.verts)
        bmesh.ops.translate(part, vec=Vector(loc), verts=part.verts)
        _merge_bm_part(bm, part)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    core.assign_material(obj, material)
    core.set_shading(obj, smooth=False)
    return obj


def make_limb_segment(
    name: str,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    r0: float,
    r1: float,
    segments: int,
    material: bpy.types.Material,
    parent: bpy.types.Object,
) -> bpy.types.Object:
    """Create a tapered prism/cone limb oriented directly from 3D point p0 to p1."""
    v0, v1 = Vector(p0), Vector(p1)
    diff = v1 - v0
    length = max(0.01, diff.length)
    mid = (v0 + v1) * 0.5
    quat = diff.normalized().to_track_quat("Z", "Y")
    return core.make_cone(
        name=name,
        radius1=r0,
        radius2=r1,
        depth=length,
        vertices=segments,
        location=(mid.x, mid.y, mid.z),
        rotation=tuple(quat.to_euler("XYZ")),
        material=material,
        parent=parent,
    )


def make_arch_vault(
    name: str,
    inner_r: float,
    outer_r: float,
    depth_y: float,
    location: tuple[float, float, float],
    yaw: float = 0.0,
    angle_start: float = 0.0,
    angle_end: float = math.pi,
    segments: int = 12,
    material: bpy.types.Material | None = None,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    """Build a semicircular or partial voussoir stone arch ring in XZ extruded along Y."""
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm = bmesh.new()
    hy = depth_y * 0.5
    rings_f_in, rings_f_out, rings_b_in, rings_b_out = [], [], [], []
    for i in range(segments + 1):
        ang = angle_start + (angle_end - angle_start) * (i / segments)
        ca, sa = math.cos(ang), math.sin(ang)
        rings_f_in.append(bm.verts.new((inner_r * ca, -hy, inner_r * sa)))
        rings_f_out.append(bm.verts.new((outer_r * ca, -hy, outer_r * sa)))
        rings_b_in.append(bm.verts.new((inner_r * ca, hy, inner_r * sa)))
        rings_b_out.append(bm.verts.new((outer_r * ca, hy, outer_r * sa)))

    for i in range(segments):
        bm.faces.new((rings_f_in[i], rings_f_out[i], rings_f_out[i + 1], rings_f_in[i + 1]))
        bm.faces.new((rings_b_in[i + 1], rings_b_out[i + 1], rings_b_out[i], rings_b_in[i]))
        bm.faces.new((rings_f_out[i], rings_b_out[i], rings_b_out[i + 1], rings_f_out[i + 1]))
        bm.faces.new((rings_b_in[i], rings_f_in[i], rings_f_in[i + 1], rings_b_in[i + 1]))

    bm.faces.new((rings_f_in[0], rings_b_in[0], rings_b_out[0], rings_f_out[0]))
    bm.faces.new((rings_f_out[-1], rings_b_out[-1], rings_b_in[-1], rings_f_in[-1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")
    bpy.context.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    if material is not None:
        core.assign_material(obj, material)
    core.set_shading(obj, smooth=False)
    return obj


def add_rail_bogie(
    prefix: str,
    cx: float,
    wheel_r: float,
    wheelbase: float,
    gauge_half_y: float,
    frame_mat: bpy.types.Material,
    steel_mat: bpy.types.Material,
    parent: bpy.types.Object,
) -> None:
    """Create a 2-axle rail bogie (2 sub-meshes: Wheelsets resting on z=0.0 + BogieFrame)."""
    mesh_w = bpy.data.meshes.new(f"{prefix}_Wheelsets_mesh")
    bm_w = bmesh.new()
    rot_y = Euler((math.pi * 0.5, 0.0, 0.0), "XYZ").to_matrix()
    for dx in (-wheelbase * 0.5, wheelbase * 0.5):
        # Axle shaft
        ax = bmesh.new()
        bmesh.ops.create_cone(ax, cap_ends=True, cap_tris=False, segments=12, radius1=0.075, radius2=0.075, depth=gauge_half_y * 2.35)
        bmesh.ops.rotate(ax, cent=Vector((0, 0, 0)), matrix=rot_y, verts=ax.verts)
        bmesh.ops.translate(ax, vec=Vector((cx + dx, 0.0, wheel_r)), verts=ax.verts)
        _merge_bm_part(bm_w, ax)
        for sy in (-1.0, 1.0):
            wh = bmesh.new()
            bmesh.ops.create_cone(wh, cap_ends=True, cap_tris=False, segments=20, radius1=wheel_r, radius2=wheel_r, depth=0.13)
            bmesh.ops.rotate(wh, cent=Vector((0, 0, 0)), matrix=rot_y, verts=wh.verts)
            bmesh.ops.translate(wh, vec=Vector((cx + dx, sy * gauge_half_y, wheel_r)), verts=wh.verts)
            _merge_bm_part(bm_w, wh)
    bmesh.ops.recalc_face_normals(bm_w, faces=bm_w.faces)
    bm_w.to_mesh(mesh_w)
    bm_w.free()
    obj_w = bpy.data.objects.new(f"{prefix}_Wheelsets", mesh_w)
    bpy.context.collection.objects.link(obj_w)
    obj_w.parent = parent
    core.assign_material(obj_w, steel_mat)
    core.set_shading(obj_w, smooth=False)

    # Bogie sideframes + bolster beam
    frame_boxes = [
        ((wheelbase + 0.72, 0.11, 0.24), (cx, -gauge_half_y - 0.14, wheel_r + 0.05), (0.0, 0.0, 0.0)),
        ((wheelbase + 0.72, 0.11, 0.24), (cx, gauge_half_y + 0.14, wheel_r + 0.05), (0.0, 0.0, 0.0)),
        ((0.46, gauge_half_y * 2.35, 0.22), (cx, 0.0, wheel_r + 0.12), (0.0, 0.0, 0.0)),
    ]
    make_multi_box_mesh(f"{prefix}_Frame", frame_boxes, frame_mat, parent)


def add_bufferbeams(
    prefix: str,
    half_len_x: float,
    z_buf: float,
    beam_mat: bpy.types.Material,
    steel_mat: bpy.types.Material,
    parent: bpy.types.Object,
) -> None:
    """Create end bufferbeams + 4 buffers & couplers as 2 crisp sub-meshes."""
    make_multi_box_mesh(
        f"{prefix}_BufferBeams",
        [
            ((0.18, 2.36, 0.28), (-half_len_x, 0.0, z_buf), (0.0, 0.0, 0.0)),
            ((0.18, 2.36, 0.28), (half_len_x, 0.0, z_buf), (0.0, 0.0, 0.0)),
        ],
        beam_mat,
        parent,
    )
    mesh_b = bpy.data.meshes.new(f"{prefix}_Buffers_mesh")
    bm = bmesh.new()
    rot_x = Euler((0.0, math.pi * 0.5, 0.0), "XYZ").to_matrix()
    for sx in (-1.0, 1.0):
        for by in (-0.72, 0.72):
            shank = bmesh.new()
            bmesh.ops.create_cone(shank, cap_ends=True, cap_tris=False, segments=12, radius1=0.075, radius2=0.075, depth=0.38)
            bmesh.ops.rotate(shank, cent=Vector((0, 0, 0)), matrix=rot_x, verts=shank.verts)
            bmesh.ops.translate(shank, vec=Vector((sx * (half_len_x + 0.22), by, z_buf)), verts=shank.verts)
            _merge_bm_part(bm, shank)
            pad = bmesh.new()
            bmesh.ops.create_cone(pad, cap_ends=True, cap_tris=False, segments=14, radius1=0.18, radius2=0.18, depth=0.06)
            bmesh.ops.rotate(pad, cent=Vector((0, 0, 0)), matrix=rot_x, verts=pad.verts)
            bmesh.ops.translate(pad, vec=Vector((sx * (half_len_x + 0.42), by, z_buf)), verts=pad.verts)
            _merge_bm_part(bm, pad)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh_b)
    bm.free()
    obj = bpy.data.objects.new(f"{prefix}_Buffers", mesh_b)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    core.assign_material(obj, steel_mat)
    core.set_shading(obj, smooth=False)


def compute_bounds(root_obj: bpy.types.Object) -> tuple[list[float], list[float]]:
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
# Shard 01 .. 24 Dedicated Artisanal Builders
# ---------------------------------------------------------------------------

def build_01_glacier_dome_coach(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """Glacier Express panoramic dome coach (~14.8m long, rail wheels at z=0.0)."""
    add_rail_bogie("BogieWest", -4.75, 0.42, 1.95, 0.52, pal["iron_dark"], pal["steel_wheel"], root)
    add_rail_bogie("BogieEast", 4.75, 0.42, 1.95, 0.52, pal["iron_dark"], pal["steel_wheel"], root)
    add_bufferbeams("CoachEnds", 7.05, 0.78, pal["iron_dark"], pal["steel_wheel"], root)

    box_z("Chassis_Underframe", 14.1, 2.52, 0.62, 0.90, material=pal["iron_dark"], parent=root)
    make_multi_box_mesh(
        "Underslung_EquipPods",
        [
            ((1.85, 1.95, 0.36), (-1.45, 0.0, 0.48), (0.0, 0.0, 0.0)),
            ((1.65, 1.95, 0.36), (1.55, 0.0, 0.48), (0.0, 0.0, 0.0)),
        ],
        pal["iron_dark"],
        root,
    )
    # Lower Glacier-red body + crisp white Swiss waistband + end vestibules
    box_z("Body_LowerRedShell", 14.0, 2.66, 0.90, 1.78, material=pal["swiss_red"], parent=root, bevel=0.03)
    box_z("Body_WhiteWaistStripe", 14.04, 2.70, 1.54, 1.80, material=pal["cream_ivory"], parent=root, bevel=0.01)
    box_z("Vestibule_West", 1.35, 2.64, 1.78, 3.56, x=-6.32, material=pal["swiss_red"], parent=root, bevel=0.025)
    box_z("Vestibule_East", 1.35, 2.64, 1.78, 3.56, x=6.32, material=pal["swiss_red"], parent=root, bevel=0.025)
    make_multi_box_mesh(
        "Gangway_Diaphragms",
        [
            ((0.32, 1.24, 2.25), (-7.12, 0.0, 2.08), (0.0, 0.0, 0.0)),
            ((0.32, 1.24, 2.25), (7.12, 0.0, 2.08), (0.0, 0.0, 0.0)),
        ],
        pal["iron_dark"],
        root,
    )

    # Swiss Cross heraldic emblem on coach flanks
    make_multi_box_mesh(
        "SwissCross_Emblems",
        [
            ((0.52, 2.73, 0.15), (0.0, 0.0, 1.24), (0.0, 0.0, 0.0)),
            ((0.15, 2.73, 0.52), (0.0, 0.0, 1.24), (0.0, 0.0, 0.0)),
        ],
        pal["cream_ivory"],
        root,
        bevel=0.004,
    )

    # Panoramic wrap-around lower & curved upper skylight glass dome
    box_z("Panorama_SideGlass", 11.30, 2.60, 1.80, 2.98, material=pal["pano_glass"], parent=root, bevel=0.02)
    core.make_box(
        "Panorama_SkylightLeft",
        size=(11.30, 0.88, 0.08),
        location=(0.0, -0.96, 3.28),
        rotation=(0.56, 0.0, 0.0),
        material=pal["pano_glass"],
        parent=root,
    )
    core.make_box(
        "Panorama_SkylightRight",
        size=(11.30, 0.88, 0.08),
        location=(0.0, 0.96, 3.28),
        rotation=(-0.56, 0.0, 0.0),
        material=pal["pano_glass"],
        parent=root,
    )

    # Sleek dark panoramic window mullions & curved roof arches
    pillar_boxes = []
    for px in (-4.5, -2.7, -0.9, 0.9, 2.7, 4.5):
        pillar_boxes.append(((0.12, 2.65, 1.22), (px, 0.0, 2.38), (0.0, 0.0, 0.0)))
        pillar_boxes.append(((0.12, 0.92, 0.10), (px, -0.96, 3.29), (0.56, 0.0, 0.0)))
        pillar_boxes.append(((0.12, 0.92, 0.10), (px, 0.96, 3.29), (-0.56, 0.0, 0.0)))
    make_multi_box_mesh("Panorama_WindowMullions", pillar_boxes, pal["iron_dark"], root)

    # Silver roof spine + twin HVAC pods
    box_z("Roof_CenterSpine", 14.0, 1.22, 3.46, 3.68, material=pal["silver_dome"], parent=root, bevel=0.03)
    make_multi_box_mesh(
        "Roof_HvacPods",
        [
            ((2.10, 1.05, 0.18), (-4.2, 0.0, 3.74), (0.0, 0.0, 0.0)),
            ((2.10, 1.05, 0.18), (4.2, 0.0, 3.74), (0.0, 0.0, 0.0)),
        ],
        pal["galv_steel"],
        root,
    )

    # Visible interior passenger seats & warm 2600K table lamps inside the dome
    seat_boxes, lamp_boxes = [], []
    for sx in (-3.6, -1.8, 0.0, 1.8, 3.6):
        for sy in (-0.82, 0.82):
            seat_boxes.append(((0.62, 0.68, 0.85), (sx, sy, 1.55), (0.0, 0.0, 0.0)))
            lamp_boxes.append(((0.16, 0.16, 0.22), (sx + 0.45, sy * 1.12, 2.02), (0.0, 0.0, 0.0)))
    make_multi_box_mesh("Interior_PlushSeats", seat_boxes, pal["oxide_maroon"], root)
    make_multi_box_mesh("Interior_TableLamps2600K", lamp_boxes, pal["window_amber"], root)


def build_02_crocodile_ce68_loco(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """Swiss SBB Ce 6/8 II 'Krokodil' articulated electric locomotive (~15.8m, wheels at z=0.0)."""
    # 6 large coupled driving axles (r=0.58m) + 2 leading pony axles (r=0.40m) resting on z=0.0
    mesh_drv = bpy.data.meshes.new("DrivingWheelsets_mesh")
    bm_d = bmesh.new()
    rot_y = Euler((math.pi * 0.5, 0.0, 0.0), "XYZ").to_matrix()
    for wx in (-5.35, -4.05, -2.75, 2.75, 4.05, 5.35):
        ax = bmesh.new()
        bmesh.ops.create_cone(ax, cap_ends=True, cap_tris=False, segments=12, radius1=0.09, radius2=0.09, depth=1.35)
        bmesh.ops.rotate(ax, cent=Vector((0, 0, 0)), matrix=rot_y, verts=ax.verts)
        bmesh.ops.translate(ax, vec=Vector((wx, 0.0, 0.58)), verts=ax.verts)
        _merge_bm_part(bm_d, ax)
        for sy in (-0.52, 0.52):
            wh = bmesh.new()
            bmesh.ops.create_cone(wh, cap_ends=True, cap_tris=False, segments=22, radius1=0.58, radius2=0.58, depth=0.14)
            bmesh.ops.rotate(wh, cent=Vector((0, 0, 0)), matrix=rot_y, verts=wh.verts)
            bmesh.ops.translate(wh, vec=Vector((wx, sy, 0.58)), verts=wh.verts)
            _merge_bm_part(bm_d, wh)
    for px in (-6.85, 6.85):
        for sy in (-0.52, 0.52):
            pw = bmesh.new()
            bmesh.ops.create_cone(pw, cap_ends=True, cap_tris=False, segments=18, radius1=0.40, radius2=0.40, depth=0.12)
            bmesh.ops.rotate(pw, cent=Vector((0, 0, 0)), matrix=rot_y, verts=pw.verts)
            bmesh.ops.translate(pw, vec=Vector((px, sy, 0.40)), verts=pw.verts)
            _merge_bm_part(bm_d, pw)
    bmesh.ops.recalc_face_normals(bm_d, faces=bm_d.faces)
    bm_d.to_mesh(mesh_drv)
    bm_d.free()
    obj_drv = bpy.data.objects.new("Crocodile_Wheelsets", mesh_drv)
    bpy.context.collection.objects.link(obj_drv)
    obj_drv.parent = root
    core.assign_material(obj_drv, pal["steel_wheel"])

    # Articulated bogie frames & iconic bright-steel side coupling rods + jackshafts
    make_multi_box_mesh(
        "Articulated_ChassisFrames",
        [
            ((5.4, 1.48, 0.42), (-4.6, 0.0, 0.72), (0.0, 0.0, 0.0)),
            ((5.4, 1.48, 0.42), (4.6, 0.0, 0.72), (0.0, 0.0, 0.0)),
            ((5.2, 2.48, 0.36), (0.0, 0.0, 0.88), (0.0, 0.0, 0.0)),
        ],
        pal["iron_dark"],
        root,
    )
    rod_boxes = []
    for sx in (-1.0, 1.0):
        for sy in (-0.70, 0.70):
            rod_boxes.append(((3.45, 0.06, 0.11), (sx * 3.85, sy, 0.56), (0.0, 0.0, 0.0)))
            rod_boxes.append(((1.75, 0.06, 0.12), (sx * 2.55, sy, 0.72), (0.0, sx * 0.24, 0.0)))
    make_multi_box_mesh("Side_CouplingRods", rod_boxes, pal["silver_dome"], root)
    add_bufferbeams("CrocEnds", 7.45, 0.82, pal["iron_dark"], pal["steel_wheel"], root)

    # Central SBB bottle-green powerhouse cab
    box_z("Central_CabBody", 5.50, 2.66, 1.02, 3.55, material=pal["croc_green"], parent=root, bevel=0.03)
    box_z("Central_CabRoof", 5.74, 2.74, 3.52, 3.74, material=pal["silver_dome"], parent=root, bevel=0.04)

    # Two iconic long sloped Crocodile motor noses
    for sx, ntag in ((-1.0, "West"), (1.0, "East")):
        box_z(f"MotorHood_Base_{ntag}", 4.55, 2.05, 0.96, 2.08, x=sx * 5.02, material=pal["croc_green"], parent=root, bevel=0.025)
        core.make_box(
            f"MotorHood_SlopedTop_{ntag}",
            size=(4.45, 1.88, 0.32),
            location=(sx * 4.95, 0.0, 2.18),
            rotation=(0.0, sx * 0.09, 0.0),
            material=pal["croc_green"],
            parent=root,
            bevel=0.025,
        )
        box_z(f"End_PlatformDeck_{ntag}", 0.58, 2.48, 0.92, 1.04, x=sx * 7.25, material=pal["iron_dark"], parent=root)

    # Cab windshields & portholes glowing warm 2600K
    win_boxes = [
        ((0.08, 0.78, 0.68), (-2.74, -0.68, 2.86), (0.0, 0.0, 0.0)),
        ((0.08, 0.78, 0.68), (-2.74, 0.68, 2.86), (0.0, 0.0, 0.0)),
        ((0.08, 0.78, 0.68), (2.74, -0.68, 2.86), (0.0, 0.0, 0.0)),
        ((0.08, 0.78, 0.68), (2.74, 0.68, 2.86), (0.0, 0.0, 0.0)),
    ]
    for wx in (-1.65, 0.0, 1.65):
        win_boxes.append(((0.76, 2.70, 0.72), (wx, 0.0, 2.82), (0.0, 0.0, 0.0)))
    make_multi_box_mesh("Cab_Windows2600K", win_boxes, pal["window_amber"], root)

    # 3 Swiss A-pattern brass headlamps on each end
    lamp_housings, lamp_lenses = [], []
    for sx in (-1.0, 1.0):
        for ly, lz in ((-0.74, 1.24), (0.74, 1.24), (0.0, 2.15)):
            lamp_housings.append(((0.22, 0.24, 0.24), (sx * 7.36, ly, lz), (0.0, 0.0, 0.0)))
            lamp_lenses.append(((0.08, 0.17, 0.17), (sx * 7.46, ly, lz), (0.0, 0.0, 0.0)))
    make_multi_box_mesh("Headlamp_Housings", lamp_housings, pal["brass_gold"], root)
    make_multi_box_mesh("Headlamp_GlowLenses", lamp_lenses, pal["headlamp_glow"], root)

    # Twin diamond pantographs + copper roof busbars & insulators
    for sx, ptag in ((-1.0, "West"), (1.0, "East")):
        px = sx * 1.75
        panto_arms = [
            ((0.95, 1.35, 0.08), (px, 0.0, 3.82), (0.0, 0.0, 0.0)),
            ((0.88, 0.06, 0.06), (px - 0.30, -0.45, 4.18), (0.0, -0.68, 0.0)),
            ((0.88, 0.06, 0.06), (px + 0.30, -0.45, 4.18), (0.0, 0.68, 0.0)),
            ((0.88, 0.06, 0.06), (px - 0.30, 0.45, 4.18), (0.0, -0.68, 0.0)),
            ((0.88, 0.06, 0.06), (px + 0.30, 0.45, 4.18), (0.0, 0.68, 0.0)),
            ((0.88, 0.06, 0.06), (px - 0.30, 0.0, 4.70), (0.0, 0.68, 0.0)),
            ((0.88, 0.06, 0.06), (px + 0.30, 0.0, 4.70), (0.0, -0.68, 0.0)),
            ((0.18, 1.65, 0.05), (px, 0.0, 4.98), (0.0, 0.0, 0.0)),
        ]
        make_multi_box_mesh(f"Pantograph_{ptag}", panto_arms, pal["swiss_red"], root, bevel=0.004)
    box_z("Roof_CopperBusbar", 4.10, 0.08, 3.82, 3.90, material=pal["brass_gold"], parent=root)


def build_03_rotary_steam_snowplow(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """RhB Xrotd Swiss Rotary Steam Snowplow (~11.6m long, wheels on z=0.0, rotor at +X)."""
    add_rail_bogie("BogieRear", -3.25, 0.42, 1.75, 0.52, pal["iron_dark"], pal["steel_wheel"], root)
    add_rail_bogie("BogieFront", 2.35, 0.42, 1.75, 0.52, pal["iron_dark"], pal["steel_wheel"], root)

    box_z("Snowplow_Chassis", 10.6, 2.48, 0.62, 0.92, x=-0.25, material=pal["iron_dark"], parent=root)
    box_z("BoilerHouse_TimberBody", 7.85, 2.58, 0.92, 3.32, x=-0.65, material=pal["oxide_maroon"], parent=root, bevel=0.025)
    box_z("Rear_CoalBunker", 1.85, 2.48, 0.92, 2.75, x=-5.15, material=pal["iron_dark"], parent=root, bevel=0.02)
    box_z("Bunker_CoalLoad", 1.62, 2.24, 2.65, 2.98, x=-5.15, material=pal["coal_black"], parent=root, bevel=0.05)
    box_z("Roof_Clerestory", 8.05, 2.72, 3.30, 3.52, x=-0.65, material=pal["slate_dark"], parent=root, bevel=0.025)

    # Forward flared snow-scoop shroud & cylindrical rotary cutter drum (+X front)
    box_z("Scoop_OuterShroud", 1.85, 2.86, 0.24, 3.48, x=4.15, material=pal["iron_dark"], parent=root, bevel=0.02)
    core.make_cylinder(
        "Rotor_DrumCasing",
        radius=1.32,
        depth=1.35,
        vertices=24,
        location=(4.65, 0.0, 1.86),
        rotation=(0.0, math.pi * 0.5, 0.0),
        material=pal["iron_dark"],
        parent=root,
    )
    # Multi-bladed bright Swiss-red rotary snow-cutter wheel + conical ice-breaker hub!
    vane_boxes = []
    for i in range(10):
        ang = i * (math.pi / 5.0)
        cy, cz = 0.68 * math.cos(ang), 1.86 + 0.68 * math.sin(ang)
        vane_boxes.append(((0.22, 1.05, 0.09), (5.28, cy, cz), (ang + 0.22, 0.18, 0.0)))
    make_multi_box_mesh("Rotary_CutterBlades", vane_boxes, pal["swiss_red"], root, bevel=0.005)
    core.make_cone(
        "Rotary_CenterConeHub",
        radius1=0.42,
        radius2=0.06,
        depth=0.58,
        vertices=16,
        location=(5.48, 0.0, 1.86),
        rotation=(0.0, math.pi * 0.5, 0.0),
        material=pal["steel_wheel"],
        parent=root,
    )
    # Top directional snow-ejection chute
    box_z("Snow_EjectionChute", 1.15, 1.45, 3.45, 4.02, x=4.35, material=pal["swiss_red"], parent=root, bevel=0.02)

    # Flared cast-iron steam smokestack, brass steam dome & whistle
    core.make_cone("Steam_SmokestackBase", 0.36, 0.26, 0.65, vertices=16, location=(1.45, 0.0, 3.82), material=pal["iron_dark"], parent=root)
    core.make_cone("Steam_SmokestackCrown", 0.26, 0.44, 0.55, vertices=16, location=(1.45, 0.0, 4.38), material=pal["iron_dark"], parent=root)
    core.make_cylinder("Brass_SteamDome", 0.42, 0.62, vertices=16, location=(-0.35, 0.0, 3.78), material=pal["brass_gold"], parent=root)
    core.make_cylinder("Brass_Whistle", 0.08, 0.34, vertices=10, location=(0.35, 0.35, 3.68), material=pal["brass_gold"], parent=root)

    # High-intensity rotor floodlight + glowing 2600K cab & boiler house windows
    core.make_cylinder(
        "Floodlight_Housing",
        radius=0.28,
        depth=0.36,
        vertices=16,
        location=(5.05, 0.0, 3.76),
        rotation=(0.0, math.pi * 0.5, 0.0),
        material=pal["brass_gold"],
        parent=root,
    )
    core.make_cylinder(
        "Floodlight_GlowLens",
        radius=0.23,
        depth=0.08,
        vertices=16,
        location=(5.24, 0.0, 3.76),
        rotation=(0.0, math.pi * 0.5, 0.0),
        material=pal["headlamp_glow"],
        parent=root,
    )
    make_multi_box_mesh(
        "BoilerCab_Windows2600K",
        [
            ((0.88, 2.62, 0.76), (2.25, 0.0, 2.48), (0.0, 0.0, 0.0)),
            ((0.88, 2.62, 0.76), (0.15, 0.0, 2.48), (0.0, 0.0, 0.0)),
            ((0.88, 2.62, 0.76), (-2.15, 0.0, 2.48), (0.0, 0.0, 0.0)),
        ],
        pal["window_amber"],
        root,
    )


def build_04_gondola_cable_cabin(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """Swiss Panoramic Aerial Cableway Cabin (base bumper at z=0.0, 8-roller carriage at z=5.3m)."""
    # Cabin bumper & lower octagonal/chamfered red shell
    box_z("Cabin_RubberBumper", 3.28, 2.16, 0.00, 0.16, material=pal["iron_dark"], parent=root, bevel=0.04)
    box_z("Cabin_LowerRedBody", 3.16, 2.04, 0.16, 1.08, material=pal["swiss_red"], parent=root, bevel=0.05)
    box_z("Cabin_CreamBelt", 3.20, 2.08, 0.94, 1.12, material=pal["cream_ivory"], parent=root, bevel=0.02)
    make_multi_box_mesh(
        "Cabin_SwissCross",
        [
            ((0.42, 2.10, 0.12), (0.0, 0.0, 0.56), (0.0, 0.0, 0.0)),
            ((0.12, 2.10, 0.42), (0.0, 0.0, 0.56), (0.0, 0.0, 0.0)),
        ],
        pal["cream_ivory"],
        root,
    )

    # Wrap-around panoramic glass + corner pillars + sliding doors
    box_z("Cabin_PanoramaGlass", 3.04, 1.94, 1.12, 2.28, material=pal["pano_glass"], parent=root, bevel=0.03)
    pillar_boxes = []
    for sx in (-1.48, -0.52, 0.52, 1.48):
        for sy in (-0.96, 0.96):
            pillar_boxes.append(((0.09, 0.09, 1.22), (sx, sy, 1.70), (0.0, 0.0, 0.0)))
    make_multi_box_mesh("Cabin_FramePillars", pillar_boxes, pal["iron_dark"], root)
    box_z("Cabin_RoofShell", 3.18, 2.06, 2.26, 2.46, material=pal["cream_ivory"], parent=root, bevel=0.04)
    box_z("Cabin_SolarVentPod", 1.45, 1.10, 2.46, 2.58, material=pal["galv_steel"], parent=root)

    # Interior wooden benches
    make_multi_box_mesh(
        "Cabin_InteriorBenches",
        [
            ((0.48, 1.68, 0.10), (-1.18, 0.0, 0.62), (0.0, 0.0, 0.0)),
            ((0.48, 1.68, 0.10), (1.18, 0.0, 0.62), (0.0, 0.0, 0.0)),
        ],
        pal["spruce_warm"],
        root,
    )

    # Curved steel suspension hanger arm rising from roof to overhead rope carriage
    box_z("Hanger_RoofHub", 0.56, 0.56, 2.46, 2.72, material=pal["iron_dark"], parent=root)
    make_limb_segment("Hanger_LowerArm", (0.0, 0.0, 2.68), (0.0, -0.55, 3.75), 0.11, 0.10, 8, pal["galv_steel"], root)
    make_limb_segment("Hanger_UpperArm", (0.0, -0.55, 3.75), (0.0, 0.0, 4.88), 0.10, 0.09, 8, pal["galv_steel"], root)
    make_limb_segment("Hanger_DiagBrace", (0.35, 0.0, 2.62), (0.0, -0.35, 3.65), 0.055, 0.055, 8, pal["galv_steel"], root)

    # Articulated 8-roller track-rope carriage & haul-rope grip
    box_z("Carriage_MainBeam", 2.35, 0.24, 4.86, 5.12, material=pal["swiss_red"], parent=root, bevel=0.02)
    box_z("Carriage_HaulGrip", 0.48, 0.34, 4.65, 4.92, material=pal["iron_dark"], parent=root)
    mesh_r = bpy.data.meshes.new("Carriage_SheaveRollers_mesh")
    bm = bmesh.new()
    rot_y = Euler((math.pi * 0.5, 0.0, 0.0), "XYZ").to_matrix()
    for rx in (-0.98, -0.68, -0.36, -0.10, 0.10, 0.36, 0.68, 0.98):
        rl = bmesh.new()
        bmesh.ops.create_cone(rl, cap_ends=True, cap_tris=False, segments=16, radius1=0.14, radius2=0.14, depth=0.10)
        bmesh.ops.rotate(rl, cent=Vector((0, 0, 0)), matrix=rot_y, verts=rl.verts)
        bmesh.ops.translate(rl, vec=Vector((rx, 0.0, 5.18)), verts=rl.verts)
        _merge_bm_part(bm, rl)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh_r)
    bm.free()
    obj_r = bpy.data.objects.new("Carriage_SheaveRollers", mesh_r)
    bpy.context.collection.objects.link(obj_r)
    obj_r.parent = root
    core.assign_material(obj_r, pal["steel_wheel"])


def build_05_cableway_lattice_pylon(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """Galvanized Steel Alpine Aerial Cableway Lattice Pylon (plinth z=-1.4m, height ~16.6m)."""
    base_h, top_h = 2.15, 0.72  # Half-width at z=0.45m vs z=14.2m

    # 4 deep hillside concrete pier footings down to z = -1.40 m
    footings = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            footings.append(((0.95, 0.95, 1.88), (sx * base_h, sy * base_h, -0.46), (0.0, 0.0, 0.0)))
    make_multi_box_mesh("Pylon_ConcreteFootings", footings, pal["concrete"], root, bevel=0.03)

    def _corner(sx: float, sy: float, z: float) -> tuple[float, float, float]:
        t = max(0.0, min(1.0, (z - 0.45) / (14.2 - 0.45)))
        hw = base_h + (top_h - base_h) * t
        return (sx * hw, sy * hw, z)

    # 4 battered main corner angle legs
    for sx, tx in ((-1.0, "W"), (1.0, "E")):
        for sy, ty in ((-1.0, "S"), (1.0, "N")):
            make_limb_segment(
                f"Pylon_MainLeg_{tx}{ty}",
                _corner(sx, sy, 0.40),
                _corner(sx, sy, 14.25),
                0.14,
                0.10,
                6,
                pal["galv_steel"],
                root,
            )

    # 5 tiers of horizontal girts & X-bracing lattice struts (merged cleanly per tier!)
    z_levels = (0.50, 3.25, 6.00, 8.75, 11.50, 14.20)
    for tier in range(5):
        z0, z1 = z_levels[tier], z_levels[tier + 1]
        mesh_t = bpy.data.meshes.new(f"Lattice_Tier_{tier}_mesh")
        bm = bmesh.new()

        def _add_strut(pa: tuple[float, float, float], pb: tuple[float, float, float], rad: float) -> None:
            va, vb = Vector(pa), Vector(pb)
            d = vb - va
            part = bmesh.new()
            bmesh.ops.create_cone(part, cap_ends=True, cap_tris=False, segments=6, radius1=rad, radius2=rad, depth=d.length)
            bmesh.ops.rotate(part, cent=Vector((0, 0, 0)), matrix=d.normalized().to_track_quat("Z", "Y").to_matrix(), verts=part.verts)
            bmesh.ops.translate(part, vec=(va + vb) * 0.5, verts=part.verts)
            _merge_bm_part(bm, part)

        for face_corners in (
            ((-1, -1), (1, -1)),
            ((1, -1), (1, 1)),
            ((1, 1), (-1, 1)),
            ((-1, 1), (-1, -1)),
        ):
            c0, c1 = face_corners
            _add_strut(_corner(c0[0], c0[1], z1), _corner(c1[0], c1[1], z1), 0.06)
            _add_strut(_corner(c0[0], c0[1], z0), _corner(c1[0], c1[1], z1), 0.048)
            _add_strut(_corner(c1[0], c1[1], z0), _corner(c0[0], c0[1], z1), 0.048)

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh_t)
        bm.free()
        obj_t = bpy.data.objects.new(f"Lattice_Tier_{tier}", mesh_t)
        bpy.context.collection.objects.link(obj_t)
        obj_t.parent = root
        core.assign_material(obj_t, pal["galv_steel"])

    # Central maintenance ladder spine
    box_z("Access_LadderSpine", 0.10, 0.48, 0.45, 14.40, x=-0.35, y=0.0, material=pal["iron_dark"], parent=root)

    # Top cross-arm T-gantry, catwalk & safety railings
    box_z("Gantry_CrossBeam", 0.65, 6.40, 14.20, 14.72, material=pal["galv_steel"], parent=root, bevel=0.02)
    box_z("Gantry_ServiceCatwalk", 1.35, 6.20, 14.12, 14.22, x=-0.55, material=pal["iron_dark"], parent=root)
    make_multi_box_mesh(
        "Gantry_Handrails",
        [
            ((0.06, 6.20, 0.06), (-1.18, 0.0, 15.18), (0.0, 0.0, 0.0)),
            ((0.06, 0.06, 1.00), (-1.18, -3.05, 14.70), (0.0, 0.0, 0.0)),
            ((0.06, 0.06, 1.00), (-1.18, 3.05, 14.70), (0.0, 0.0, 0.0)),
            ((0.06, 0.06, 1.00), (-1.18, 0.0, 14.70), (0.0, 0.0, 0.0)),
        ],
        pal["swiss_red"],
        root,
    )

    # Twin multi-sheave roller batteries at y = ±2.95 m
    for sy, stag in ((-1.0, "Left"), (1.0, "Right")):
        by = sy * 2.95
        box_z(f"RollerBattery_Rocker_{stag}", 3.35, 0.24, 13.78, 14.18, y=by, material=pal["swiss_red"], parent=root)
        mesh_s = bpy.data.meshes.new(f"RollerBattery_Sheaves_{stag}_mesh")
        bm = bmesh.new()
        rot_y = Euler((math.pi * 0.5, 0.0, 0.0), "XYZ").to_matrix()
        for rx in (-1.35, -0.81, -0.27, 0.27, 0.81, 1.35):
            sh = bmesh.new()
            bmesh.ops.create_cone(sh, cap_ends=True, cap_tris=False, segments=16, radius1=0.22, radius2=0.22, depth=0.11)
            bmesh.ops.rotate(sh, cent=Vector((0, 0, 0)), matrix=rot_y, verts=sh.verts)
            bmesh.ops.translate(sh, vec=Vector((rx, by, 13.78)), verts=sh.verts)
            _merge_bm_part(bm, sh)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh_s)
        bm.free()
        obj_s = bpy.data.objects.new(f"RollerBattery_Sheaves_{stag}", mesh_s)
        bpy.context.collection.objects.link(obj_s)
        obj_s.parent = root
        core.assign_material(obj_s, pal["steel_wheel"])

    # Aviation red warning beacon mast at apex (~16.6m)
    core.make_cylinder("Beacon_Mast", 0.06, 1.75, vertices=10, location=(0.0, 0.0, 15.58), material=pal["swiss_red"], parent=root)
    core.make_icosphere("Beacon_WarningLamp", 0.16, subdivisions=2, location=(0.0, 0.0, 16.52), material=pal["beacon_red"], parent=root)


def build_06_lakeside_boathouse_pier(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """Timber Alpine Lakeside Boathouse & Wooden Jetty Pier (seawall & piles to z=-1.4m)."""
    # Shore stone seawall abutment (-X shore side) + oak lake pilings extending down to z = -1.40 m
    box_z("Shore_StoneSeawall", 2.40, 6.20, -1.40, 0.28, x=-3.65, y=0.0, material=pal["stone_dark"], parent=root, bevel=0.03)
    mesh_p = bpy.data.meshes.new("Lake_OakPilings_mesh")
    bm = bmesh.new()
    for px in (-1.8, 0.2, 2.2, 4.2):
        for py in (-2.45, -0.65, 1.15, 2.75):
            pl = bmesh.new()
            bmesh.ops.create_cone(pl, cap_ends=True, cap_tris=False, segments=10, radius1=0.14, radius2=0.13, depth=1.72)
            bmesh.ops.translate(pl, vec=Vector((px, py, -0.54)), verts=pl.verts)
            _merge_bm_part(bm, pl)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh_p)
    bm.free()
    obj_p = bpy.data.objects.new("Lake_OakPilings", mesh_p)
    bpy.context.collection.objects.link(obj_p)
    obj_p.parent = root
    core.assign_material(obj_p, pal["larch_dark"])

    # Pier plank walkway wrapping alongside the boathouse slip
    box_z("Pier_MainWalkway", 9.20, 1.95, 0.16, 0.30, x=0.25, y=-1.95, material=pal["spruce_warm"], parent=root, bevel=0.015)
    box_z("Pier_NorthCatwalk", 7.20, 0.78, 0.16, 0.30, x=-0.75, y=2.55, material=pal["spruce_warm"], parent=root, bevel=0.015)
    box_z("Pier_ShoreDeck", 2.20, 3.80, 0.16, 0.30, x=-3.35, y=0.45, material=pal["spruce_warm"], parent=root, bevel=0.015)

    # Mooring bollards + pier lantern post
    for idx, bx in enumerate((-2.8, 0.6, 3.9)):
        core.make_cylinder(f"Mooring_Bollard_{idx}", 0.11, 0.46, vertices=10, location=(bx, -2.72, 0.50), material=pal["iron_dark"], parent=root)
    core.make_cylinder("PierLamp_Post", 0.06, 2.15, vertices=10, location=(4.35, -2.65, 1.38), material=pal["iron_dark"], parent=root)
    core.make_cylinder("PierLamp_Lantern2600K", 0.13, 0.28, vertices=6, location=(4.35, -2.65, 2.55), material=pal["headlamp_glow"], parent=root)

    # Timber boathouse straddling the open water boat-slip (y = -0.98 .. +2.25 m)
    bh_x, bh_y, bh_l, bh_w = -0.35, 0.65, 6.20, 3.30
    box_z("Boathouse_SouthWall", bh_l, 0.22, 0.28, 3.15, x=bh_x, y=bh_y - bh_w * 0.5, material=pal["larch_mid"], parent=root)
    box_z("Boathouse_NorthWall", bh_l, 0.22, 0.28, 3.15, x=bh_x, y=bh_y + bh_w * 0.5, material=pal["larch_mid"], parent=root)
    box_z("Boathouse_ShoreBackWall", 0.22, bh_w, 0.28, 3.15, x=bh_x - bh_l * 0.5, y=bh_y, material=pal["larch_mid"], parent=root)
    # Arched lakeward boat-slip water gate at +X end
    make_arch_vault(
        "Boathouse_WaterGateArch",
        inner_r=1.22,
        outer_r=1.66,
        depth_y=0.24,
        location=(bh_x + bh_l * 0.5, bh_y, 1.55),
        yaw=math.pi * 0.5,
        material=pal["larch_dark"],
        parent=root,
    )

    # Pitched shingle gable roof (ridge along X, yaw = pi/2) + hoist beam
    overhang = 0.55
    roof_h = 1.65
    eaves_z = 3.15 - roof_h * (overhang / (bh_w * 0.5 + overhang))
    ridge_z = eaves_z + roof_h
    make_gable_prism("Boathouse_Gable", bh_w, bh_l, 3.08, ridge_z - 0.04, x=bh_x, y=bh_y, yaw=math.pi * 0.5, material=pal["larch_dark"], parent=root)
    make_pitched_roof("Boathouse_ShingleRoof", bh_w, bh_l, roof_h, eaves_z, overhang=overhang, x=bh_x, y=bh_y, yaw=math.pi * 0.5, material=pal["shingle_roof"], parent=root)
    box_z("Boathouse_HoistBeam", 1.15, 0.16, ridge_z - 0.36, ridge_z - 0.20, x=bh_x + bh_l * 0.5 + 0.35, y=bh_y, material=pal["spruce_warm"], parent=root)

    # Shore door, glowing 2600K loft windows & red/white lifebuoy ring
    box_z("Boathouse_ShoreDoor", 0.14, 1.05, 0.30, 2.25, x=bh_x - bh_l * 0.5 - 0.04, y=bh_y, material=pal["spruce_warm"], parent=root)
    make_multi_box_mesh(
        "Boathouse_GlowingWindows",
        [
            ((1.02, 0.12, 0.88), (bh_x - 1.35, bh_y - bh_w * 0.5 - 0.06, 1.85), (0.0, 0.0, 0.0)),
            ((1.02, 0.12, 0.88), (bh_x + 1.15, bh_y - bh_w * 0.5 - 0.06, 1.85), (0.0, 0.0, 0.0)),
            ((0.12, 0.82, 0.78), (bh_x - bh_l * 0.5 - 0.05, bh_y, 3.78), (0.0, 0.0, 0.0)),
        ],
        pal["window_amber"],
        root,
    )
    core.make_cylinder(
        "Lifebuoy_RedRing",
        radius=0.34,
        depth=0.10,
        vertices=16,
        location=(bh_x + 0.0, bh_y - bh_w * 0.5 - 0.14, 1.68),
        rotation=(math.pi * 0.5, 0.0, 0.0),
        material=pal["swiss_red"],
        parent=root,
    )


def build_07_alpine_wooden_sailboat(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """Varnished Mahogany & Cream Alpine Wooden Sailboat (~7.8m long, waterline z=0.0, keel z=-0.85m)."""
    # Lofted nautical wooden hull from transom stern (x=-3.6) to raked bow stem (x=+3.8)
    stations = [
        (-3.60, 0.58, 0.06, 0.52),
        (-2.80, 0.92, -0.14, 0.48),
        (-1.60, 1.16, -0.26, 0.45),
        (-0.30, 1.22, -0.30, 0.46),
        (1.00, 1.08, -0.26, 0.50),
        (2.20, 0.72, -0.18, 0.56),
        (3.20, 0.28, -0.08, 0.64),
        (3.85, 0.03, 0.08, 0.72),
    ]
    mesh_h = bpy.data.meshes.new("Hull_MahoganyTopsides_mesh")
    bm = bmesh.new()
    rings = []
    for sx, beam, keel_z, sheer_z in stations:
        pts = [
            (sx, 0.0, keel_z),
            (sx, -beam * 0.68, keel_z * 0.55),
            (sx, -beam, sheer_z * 0.35),
            (sx, -beam * 0.96, sheer_z),
            (sx, beam * 0.96, sheer_z),
            (sx, beam, sheer_z * 0.35),
            (sx, beam * 0.68, keel_z * 0.55),
        ]
        rings.append([bm.verts.new(p) for p in pts])
    n_p = len(rings[0])
    for i in range(len(rings) - 1):
        for j in range(n_p):
            jn = (j + 1) % n_p
            bm.faces.new((rings[i][j], rings[i + 1][j], rings[i + 1][jn], rings[i][jn]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh_h)
    bm.free()
    obj_h = bpy.data.objects.new("Hull_MahoganyBody", mesh_h)
    bpy.context.collection.objects.link(obj_h)
    obj_h.parent = root
    core.assign_material(obj_h, pal["mahogany"])

    # Teak deck, weighted fin keel (to z=-0.85m), stern rudder & tiller
    box_z("Deck_TeakPlanking", 6.55, 1.85, 0.42, 0.50, x=-0.05, material=pal["teak_deck"], parent=root, bevel=0.03)
    box_z("Cockpit_Coaming", 2.45, 1.28, 0.48, 0.66, x=-1.35, material=pal["mahogany"], parent=root, bevel=0.02)
    box_z("Cabin_Coachroof", 1.75, 1.18, 0.48, 0.88, x=0.55, material=pal["cream_ivory"], parent=root, bevel=0.03)
    make_multi_box_mesh(
        "Cabin_Portholes2600K",
        [
            ((0.32, 1.22, 0.18), (0.25, 0.0, 0.70), (0.0, 0.0, 0.0)),
            ((0.32, 1.22, 0.18), (0.85, 0.0, 0.70), (0.0, 0.0, 0.0)),
        ],
        pal["window_amber"],
        root,
    )
    box_z("Keel_WeightedFin", 1.55, 0.12, -0.85, -0.18, x=-0.15, material=pal["iron_dark"], parent=root, bevel=0.02)
    core.make_cylinder(
        "Keel_LeadBulb",
        radius=0.14,
        depth=1.65,
        vertices=12,
        location=(-0.15, 0.0, -0.82),
        rotation=(0.0, math.pi * 0.5, 0.0),
        material=pal["iron_dark"],
        parent=root,
    )
    box_z("Stern_RudderBlade", 0.48, 0.07, -0.62, 0.38, x=-3.68, material=pal["mahogany"], parent=root)
    core.make_box("Stern_WoodenTiller", size=(1.05, 0.06, 0.06), location=(-3.22, 0.0, 0.66), rotation=(0.0, 0.12, 0.0), material=pal["spruce_warm"], parent=root)

    # Tapered spruce mast, boom, bowsprit & rigging stays
    core.make_cone("Spruce_Mast", 0.085, 0.045, 7.90, vertices=12, location=(1.05, 0.0, 4.42), material=pal["spruce_warm"], parent=root)
    core.make_cylinder("Spruce_MainBoom", 0.055, 4.15, vertices=10, location=(-1.02, 0.0, 1.32), rotation=(0.0, math.pi * 0.5, 0.08), material=pal["spruce_warm"], parent=root)
    core.make_cylinder("Spruce_Bowsprit", 0.05, 1.45, vertices=10, location=(4.15, 0.0, 0.72), rotation=(0.0, math.pi * 0.46, 0.0), material=pal["spruce_warm"], parent=root)
    make_limb_segment("Rigging_Forestay", (4.78, 0.0, 0.78), (1.05, 0.0, 7.85), 0.014, 0.014, 6, pal["galv_steel"], root)
    make_limb_segment("Rigging_ShroudPort", (0.95, -1.08, 0.50), (1.05, 0.0, 7.40), 0.014, 0.014, 6, pal["galv_steel"], root)
    make_limb_segment("Rigging_ShroudStbd", (0.95, 1.08, 0.50), (1.05, 0.0, 7.40), 0.014, 0.014, 6, pal["galv_steel"], root)

    # Billowed cambered cream canvas mainsail & jib sail
    def _build_sail(sname: str, tack: Vector, clew: Vector, head: Vector, camber: float) -> None:
        mesh_s = bpy.data.meshes.new(f"{sname}_mesh")
        bm_s = bmesh.new()
        steps = 6
        grid = []
        for iu in range(steps + 1):
            u = iu / steps
            row = []
            max_j = steps - iu
            for iv in range(max_j + 1):
                v = 0.0 if steps == 0 else iv / steps
                w = 1.0 - u - v
                pt = tack * w + clew * u + head * v
                belly = camber * 4.0 * u * (1.0 - u) * (1.0 - v * 0.75)
                pt.y += belly
                row.append(bm_s.verts.new(pt))
            grid.append(row)
        for iu in range(steps):
            for iv in range(len(grid[iu]) - 1):
                a, b = grid[iu][iv], grid[iu][iv + 1]
                c = grid[iu + 1][iv]
                bm_s.faces.new((a, c, b))
                if iv < len(grid[iu + 1]) - 1:
                    d = grid[iu + 1][iv + 1]
                    bm_s.faces.new((b, c, d))
        bmesh.ops.solidify(bm_s, geom=list(bm_s.faces), thickness=0.025)
        bmesh.ops.recalc_face_normals(bm_s, faces=bm_s.faces)
        bm_s.to_mesh(mesh_s)
        bm_s.free()
        obj_s = bpy.data.objects.new(sname, mesh_s)
        bpy.context.collection.objects.link(obj_s)
        obj_s.parent = root
        core.assign_material(obj_s, pal["sail_canvas"])

    _build_sail("Canvas_Mainsail", Vector((0.96, 0.0, 1.40)), Vector((-2.95, -0.32, 1.45)), Vector((1.02, 0.0, 7.95)), -0.38)
    _build_sail("Canvas_JibSail", Vector((4.68, 0.0, 0.82)), Vector((1.28, -0.26, 1.38)), Vector((1.08, 0.0, 7.45)), -0.28)
    core.make_icosphere("Masthead_Lantern", 0.09, subdivisions=1, location=(1.05, 0.0, 8.42), material=pal["headlamp_glow"], parent=root)


def build_08_snow_avalanche_gallery(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """Swiss Mountain Railway Concrete & Stone Avalanche Shed (~12m segment, plinth to z=-1.4m)."""
    seg_l = 12.0
    # Subgrade foundation & trackbed plinth down to z = -1.40 m (clear gallery opening above z=0.0)
    box_z("Gallery_TrackbedPlinth", seg_l, 6.80, -1.40, 0.00, y=0.25, material=pal["stone_dark"], parent=root, bevel=0.03)
    # Massive mountain-side retaining wall (+Y upslope side)
    box_z("Upslope_RetainingWall", seg_l, 1.15, -1.40, 5.75, y=3.08, material=pal["stone_mid"], parent=root, bevel=0.03)
    box_z("Upslope_ButtressRibs", seg_l - 0.6, 1.35, 0.00, 5.55, y=3.02, material=pal["stone_dark"], parent=root, bevel=0.02)

    # Valley-side (-Y) reinforced concrete colonnade piers + arched openings
    pier_xs = (-5.25, -2.625, 0.0, 2.625, 5.25)
    for idx, px in enumerate(pier_xs):
        box_z(f"Valley_ColonnadePier_{idx}", 0.78, 0.82, -1.40, 4.78, x=px, y=-2.55, material=pal["concrete"], parent=root, bevel=0.025)
    box_z("Valley_LowParapet", seg_l, 0.45, 0.00, 0.92, y=-2.55, material=pal["stone_light"], parent=root)
    box_z("Valley_SpandrelBeam", seg_l, 0.86, 4.55, 5.02, y=-2.55, material=pal["concrete"], parent=root)

    for bay in range(4):
        ax = 0.5 * (pier_xs[bay] + pier_xs[bay + 1])
        make_arch_vault(
            f"Colonnade_Arch_{bay}",
            inner_r=0.94,
            outer_r=1.32,
            depth_y=0.76,
            location=(ax, -2.55, 3.55),
            material=pal["stone_light"],
            parent=root,
        )

    # Heavily sloped avalanche-deflecting roof slab + turf cap + transverse portal ribs
    core.make_box(
        "Avalanche_DeflectorSlab",
        size=(seg_l + 0.20, 6.75, 0.52),
        location=(0.0, 0.25, 5.38),
        rotation=(-0.18, 0.0, 0.0),
        material=pal["concrete"],
        parent=root,
        bevel=0.025,
    )
    core.make_box(
        "Avalanche_TurfCushion",
        size=(seg_l + 0.10, 6.55, 0.28),
        location=(0.0, 0.28, 5.74),
        rotation=(-0.18, 0.0, 0.0),
        material=pal["turf_green"],
        parent=root,
        bevel=0.04,
    )
    rib_boxes = []
    for px in pier_xs:
        rib_boxes.append(((0.45, 6.50, 0.36), (px, 0.25, 5.08), (-0.18, 0.0, 0.0)))
    make_multi_box_mesh("Interior_PortalRibs", rib_boxes, pal["concrete"], root)

    # Interior warm 2600K tunnel guide beacons mounted on upslope wall
    beacon_boxes = []
    for bx in (-4.0, 0.0, 4.0):
        beacon_boxes.append(((0.32, 0.16, 0.24), (bx, 2.44, 3.35), (0.0, 0.0, 0.0)))
    make_multi_box_mesh("Tunnel_SafetyLamps2600K", beacon_boxes, pal["window_amber"], root)


def build_09_stone_mountain_watchtower(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """Medieval Swiss Alpine Pass Stone Watchtower (plinth to z=-1.4m, height ~14.8m)."""
    box_z("Watchtower_BatteredPlinth", 5.20, 5.20, -1.40, 0.85, material=pal["stone_dark"], parent=root, bevel=0.04)
    core.make_cone(
        "Watchtower_TaperedShaft",
        radius1=3.25,
        radius2=2.88,
        depth=9.40,
        vertices=4,
        location=(0.0, 0.0, 5.52),
        rotation=(0.0, 0.0, math.pi * 0.25),
        material=pal["stone_mid"],
        parent=root,
    )
    # Corner stone quoins
    quoin_boxes = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            quoin_boxes.append(((0.58, 0.58, 9.35), (sx * 1.98, sy * 1.98, 5.50), (0.0, 0.0, 0.0)))
    make_multi_box_mesh("Watchtower_CornerQuoins", quoin_boxes, pal["stone_light"], root)

    # External wooden stair & landing climbing from z = 0.00 m to elevated medieval door at z = 3.15 m
    box_z("Stair_LandingDeck", 1.55, 1.25, 3.02, 3.16, x=0.55, y=-2.75, material=pal["larch_mid"], parent=root)
    make_limb_segment("Stair_SupportPostA", (-0.15, -3.28, -0.40), (-0.15, -3.28, 3.95), 0.10, 0.09, 6, pal["larch_dark"], root)
    make_limb_segment("Stair_SupportPostB", (1.25, -3.28, -0.40), (1.25, -3.28, 3.95), 0.10, 0.09, 6, pal["larch_dark"], root)
    step_boxes = []
    for st in range(10):
        t = st / 9.0
        step_boxes.append(((0.42, 0.96, 0.10), (-2.15 + t * 2.0, -2.75, 0.16 + t * 2.86), (0.0, 0.0, 0.0)))
    make_multi_box_mesh("Exterior_TimberSteps", step_boxes, pal["spruce_warm"], root)
    box_z("Elevated_OakDoor", 0.96, 0.16, 3.16, 4.95, x=0.55, y=-2.18, material=pal["larch_dark"], parent=root)

    # Crenellated parapet & projecting timber hoarding gallery (z = 10.1 .. 11.9 m)
    box_z("Corbel_StoneGalleryBase", 4.68, 4.68, 10.05, 10.42, material=pal["stone_light"], parent=root)
    merlon_boxes = []
    for pos in (-1.65, 0.0, 1.65):
        for side in (-2.18, 2.18):
            merlon_boxes.append(((0.85, 0.36, 0.72), (pos, side, 10.78), (0.0, 0.0, 0.0)))
            merlon_boxes.append(((0.36, 0.85, 0.72), (side, pos, 10.78), (0.0, 0.0, 0.0)))
    make_multi_box_mesh("Stone_BattlementMerlons", merlon_boxes, pal["stone_light"], root)
    box_z("Hoarding_TimberGallery", 5.05, 5.05, 11.02, 11.92, material=pal["larch_mid"], parent=root, bevel=0.02)

    # Steep pyramidal dark-slate roof + iron weathervane banner
    core.make_cone(
        "Watchtower_PyramidRoof",
        radius1=3.85,
        radius2=0.08,
        depth=2.65,
        vertices=4,
        location=(0.0, 0.0, 13.22),
        rotation=(0.0, 0.0, math.pi * 0.25),
        material=pal["slate_dark"],
        parent=root,
    )
    core.make_cylinder("Weathervane_Rod", 0.04, 0.85, vertices=8, location=(0.0, 0.0, 14.85), material=pal["iron_dark"], parent=root)
    box_z("Weathervane_SwissFlag", 0.42, 0.04, 14.88, 15.16, x=0.22, material=pal["swiss_red"], parent=root, bevel=0.004)

    # Glowing 2600K arrow-slit windows & watchman gallery openings
    make_multi_box_mesh(
        "Glowing_ArrowSlits2600K",
        [
            ((0.24, 4.45, 1.15), (0.0, 0.0, 6.20), (0.0, 0.0, 0.0)),
            ((4.45, 0.24, 1.15), (0.0, 0.0, 7.85), (0.0, 0.0, 0.0)),
            ((1.85, 5.12, 0.46), (0.0, 0.0, 11.48), (0.0, 0.0, 0.0)),
            ((5.12, 1.85, 0.46), (0.0, 0.0, 11.48), (0.0, 0.0, 0.0)),
        ],
        pal["window_amber"],
        root,
    )
    core.make_cylinder("Watchman_Lantern", 0.13, 0.28, vertices=6, location=(1.32, -2.42, 4.65), material=pal["headlamp_glow"], parent=root)


def build_10_alpine_watermill_wheel(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """Rustic Stone & Timber Alpine Watermill with Overshot Wooden Waterwheel (plinth to z=-1.4m)."""
    w_x, l_y = 6.2, 5.4
    # Deep stone millhouse plinth & sunken stone millrace channel down to z = -1.40 m
    box_z("Mill_StonePlinth", w_x + 0.24, l_y + 0.24, -1.40, 0.55, x=-0.55, material=pal["stone_dark"], parent=root, bevel=0.03)
    box_z("Millrace_OuterWall", 0.45, l_y + 0.60, -1.40, 0.85, x=3.65, material=pal["stone_mid"], parent=root)
    box_z("Millrace_Floor", 1.35, l_y + 0.60, -1.40, -0.55, x=3.02, material=pal["stone_dark"], parent=root)

    # Stone lower story + aged larch upper mill loft
    box_z("Mill_LowerStoneWalls", w_x, l_y, 0.55, 2.55, x=-0.55, material=pal["stone_mid"], parent=root, bevel=0.025)
    box_z("Mill_UpperTimberLoft", w_x + 0.12, l_y + 0.12, 2.52, 4.25, x=-0.55, material=pal["larch_mid"], parent=root, bevel=0.02)

    overhang, roof_h = 0.58, 2.05
    eaves_z = 4.25 - roof_h * (overhang / (w_x * 0.5 + overhang))
    ridge_z = eaves_z + roof_h
    make_gable_prism("Mill_GableAttic", w_x, l_y, 4.18, ridge_z - 0.04, x=-0.55, material=pal["larch_dark"], parent=root)
    make_pitched_roof("Mill_ShingleRoof", w_x, l_y, roof_h, eaves_z, overhang=overhang, x=-0.55, material=pal["shingle_roof"], parent=root)
    box_z("Mill_Chimney", 0.68, 0.68, 4.40, ridge_z + 0.65, x=-2.15, y=1.15, material=pal["stone_light"], parent=root)

    # Doorway, loading deck at z = 0.0..0.55m, flour sacks & warm 2600K windows
    box_z("Loading_TimberDeck", 2.45, 1.25, -0.20, 0.55, x=-1.15, y=-l_y * 0.5 - 0.62, material=pal["spruce_warm"], parent=root)
    box_z("Mill_PlankDoor", 1.12, 0.14, 0.55, 2.42, x=-1.15, y=-l_y * 0.5 - 0.04, material=pal["larch_dark"], parent=root)
    for idx, sx_off in enumerate((-1.95, -1.62)):
        core.make_icosphere(
            f"Flour_Sack_{idx}",
            radius=0.24,
            subdivisions=1,
            scale=(0.85, 0.75, 1.25),
            location=(sx_off, -l_y * 0.5 - 0.55, 0.80),
            material=pal["cream_ivory"],
            parent=root,
            jitter=0.10,
            seed=idx + 5,
        )
    make_multi_box_mesh(
        "Mill_GlowingWindows2600K",
        [
            ((1.05, 0.14, 0.98), (0.95, -l_y * 0.5 - 0.03, 1.58), (0.0, 0.0, 0.0)),
            ((1.10, 0.14, 0.98), (-1.55, -l_y * 0.5 - 0.06, 3.38), (0.0, 0.0, 0.0)),
            ((1.10, 0.14, 0.98), (0.85, -l_y * 0.5 - 0.06, 3.38), (0.0, 0.0, 0.0)),
            ((1.10, 0.14, 0.98), (-0.55, l_y * 0.5 + 0.06, 3.38), (0.0, 0.0, 0.0)),
            ((0.92, 0.14, 0.92), (-0.55, -l_y * 0.5 - 0.03, 4.92), (0.0, 0.0, 0.0)),
        ],
        pal["window_amber"],
        root,
    )

    # Elevated wooden water flume trough bringing mountain stream water over the wheel
    box_z("Flume_AqueductTrough", 0.72, 4.85, 3.72, 4.02, x=3.02, y=1.35, material=pal["spruce_warm"], parent=root)
    make_limb_segment("Flume_TrestleLegA", (2.78, 3.45, -1.40), (2.78, 3.45, 3.75), 0.11, 0.10, 6, pal["larch_dark"], root)
    make_limb_segment("Flume_TrestleLegB", (3.28, 3.45, -1.40), (3.28, 3.45, 3.75), 0.11, 0.10, 6, pal["larch_dark"], root)

    # 3.6m-diameter overshot spoked wooden waterwheel on +X side (x = 3.02m, z_center = 1.65m)
    wx, wz, wr = 3.02, 1.65, 1.80
    core.make_cylinder(
        "Waterwheel_IronAxle",
        radius=0.16,
        depth=1.45,
        vertices=14,
        location=(wx - 0.15, 0.0, wz),
        rotation=(0.0, math.pi * 0.5, 0.0),
        material=pal["iron_dark"],
        parent=root,
    )
    spoke_boxes, paddle_boxes = [], []
    for i in range(16):
        ang = i * (math.pi / 8.0)
        cy, cz = (wr - 0.18) * math.cos(ang), wz + (wr - 0.18) * math.sin(ang)
        paddle_boxes.append(((0.68, 0.36, 0.07), (wx, cy, cz), (ang, 0.0, 0.0)))
        # Rim segments
        ry, rz = wr * math.cos(ang + math.pi / 16.0), wz + wr * math.sin(ang + math.pi / 16.0)
        for rx_off in (-0.32, 0.32):
            spoke_boxes.append(((0.08, 0.14, 0.74), (wx + rx_off, ry, rz), (ang + math.pi / 16.0, 0.0, 0.0)))
        if i < 4:
            spoke_boxes.append(((0.08, 0.12, wr * 1.98), (wx - 0.30, 0.0, wz), (ang, 0.0, 0.0)))
            spoke_boxes.append(((0.08, 0.12, wr * 1.98), (wx + 0.30, 0.0, wz), (ang, 0.0, 0.0)))
    make_multi_box_mesh("Waterwheel_RimsAndSpokes", spoke_boxes, pal["larch_dark"], root)
    make_multi_box_mesh("Waterwheel_OvershotBuckets", paddle_boxes, pal["spruce_warm"], root)


def build_11_covered_timber_footbridge(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """Swiss Kapellbrucke-style Covered Timber Truss Footbridge (~11.8m span, abutments to z=-1.4m)."""
    span_x, deck_w = 9.4, 2.85
    # Twin dressed-granite riverbank abutments down to z = -1.40 m
    for sx, stag in ((-1.0, "West"), (1.0, "East")):
        box_z(f"Abutment_Granite_{stag}", 1.65, 3.55, -1.40, 0.15, x=sx * 5.20, material=pal["stone_dark"], parent=root, bevel=0.03)
        box_z(f"Abutment_Parapet_{stag}", 1.50, 0.35, 0.15, 1.05, x=sx * 5.25, y=-1.52, material=pal["stone_light"], parent=root)
        box_z(f"Abutment_ParapetN_{stag}", 1.50, 0.35, 0.15, 1.05, x=sx * 5.25, y=1.52, material=pal["stone_light"], parent=root)

    # Heavy longitudinal oak bridge girders, deck planking (z = 0.00..0.12 m) & diagonal arch struts
    box_z("Bridge_OakGirders", span_x + 1.2, 2.45, -0.28, 0.02, material=pal["larch_dark"], parent=root)
    box_z("Bridge_PlankFootway", span_x + 1.6, deck_w, 0.00, 0.12, material=pal["spruce_warm"], parent=root, bevel=0.015)
    strut_boxes = []
    for sx in (-1.0, 1.0):
        for sy in (-1.15, 1.15):
            strut_boxes.append(((2.85, 0.18, 0.20), (sx * 3.45, sy, -0.58), (0.0, -sx * 0.44, 0.0)))
    make_multi_box_mesh("Bridge_UnderArchStruts", strut_boxes, pal["larch_dark"], root)

    # Timber side parapets, Howe truss posts & diagonal braces
    box_z("Parapet_South", span_x, 0.12, 0.12, 1.12, y=-deck_w * 0.5 + 0.08, material=pal["larch_mid"], parent=root)
    box_z("Parapet_North", span_x, 0.12, 0.12, 1.12, y=deck_w * 0.5 - 0.08, material=pal["larch_mid"], parent=root)
    truss_boxes = []
    post_xs = (-4.4, -2.64, -0.88, 0.88, 2.64, 4.4)
    for px in post_xs:
        for sy in (-deck_w * 0.5 + 0.08, deck_w * 0.5 - 0.08):
            truss_boxes.append(((0.16, 0.16, 2.38), (px, sy, 1.31), (0.0, 0.0, 0.0)))
        truss_boxes.append(((0.16, deck_w + 0.15, 0.16), (px, 0.0, 2.46), (0.0, 0.0, 0.0)))
    for bay_i in range(5):
        mx = 0.5 * (post_xs[bay_i] + post_xs[bay_i + 1])
        tilt = 0.62 if bay_i % 2 == 0 else -0.62
        for sy in (-deck_w * 0.5 + 0.08, deck_w * 0.5 - 0.08):
            truss_boxes.append(((1.95, 0.10, 0.12), (mx, sy, 1.78), (0.0, tilt, 0.0)))
    make_multi_box_mesh("Bridge_HoweTimberTruss", truss_boxes, pal["larch_dark"], root)

    # Shingled gable roof spanning the bridge (ridge along X, yaw = pi/2) + interior history plaques
    overhang, roof_h = 0.56, 1.55
    eaves_z = 2.48 - roof_h * (overhang / (deck_w * 0.5 + overhang))
    ridge_z = eaves_z + roof_h
    make_pitched_roof(
        "Bridge_ShingleRoof",
        width=deck_w,
        length=span_x + 0.6,
        height=roof_h,
        eaves_z=eaves_z,
        overhang=overhang,
        x=0.0,
        y=0.0,
        yaw=math.pi * 0.5,
        material=pal["shingle_roof"],
        parent=root,
    )
    plaque_boxes = [((0.06, 1.25, 0.65), (px, 0.0, 2.86), (0.0, 0.0, 0.0)) for px in (-2.64, 0.0, 2.64)]
    make_multi_box_mesh("Bridge_HistoryPlaques", plaque_boxes, pal["hotel_ochre"], root)

    # Red flower boxes along bridge parapets + warm 2600K hanging bridge lanterns
    planter_boxes, bloom_boxes = [], []
    for fx in (-3.2, 0.0, 3.2):
        for sy in (-1.0, 1.0):
            py = sy * (deck_w * 0.5 + 0.10)
            planter_boxes.append(((1.35, 0.22, 0.20), (fx, py, 1.04), (0.0, 0.0, 0.0)))
            bloom_boxes.append(((1.22, 0.24, 0.16), (fx, py, 1.20), (0.0, 0.0, 0.0)))
    make_multi_box_mesh("Bridge_FlowerPlanters", planter_boxes, pal["larch_dark"], root)
    make_multi_box_mesh("Bridge_RedGeraniums", bloom_boxes, pal["swiss_red"], root, bevel=0.03)
    for lx, ltag in ((-2.64, "W"), (2.64, "E")):
        core.make_cylinder(f"Bridge_Lantern_{ltag}", 0.12, 0.25, vertices=6, location=(lx, 0.0, 2.22), material=pal["headlamp_glow"], parent=root)


def build_12_flatbed_log_wagon(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """RhB / SBB Stake Flatbed Timber Freight Wagon loaded with Alpine Logs (~11.8m, wheels at z=0.0)."""
    add_rail_bogie("FreightBogieW", -3.65, 0.40, 1.65, 0.52, pal["iron_dark"], pal["steel_wheel"], root)
    add_rail_bogie("FreightBogieE", 3.65, 0.40, 1.65, 0.52, pal["iron_dark"], pal["steel_wheel"], root)
    add_bufferbeams("WagonEnds", 5.55, 0.78, pal["iron_dark"], pal["steel_wheel"], root)

    box_z("Wagon_SteelUnderframe", 11.1, 2.42, 0.62, 0.88, material=pal["oxide_maroon"], parent=root)
    box_z("Wagon_TimberPlankDeck", 11.0, 2.52, 0.88, 0.98, material=pal["spruce_warm"], parent=root, bevel=0.015)

    # Brakeman's end platform & handbrake wheel at -X end
    box_z("Brakeman_Railing", 0.08, 2.42, 0.98, 2.02, x=-5.42, material=pal["iron_dark"], parent=root)
    core.make_cylinder("Brakeman_BrakeStaff", 0.035, 1.22, vertices=8, location=(-5.44, 0.65, 1.56), material=pal["iron_dark"], parent=root)
    core.make_cylinder(
        "Brakeman_Handwheel",
        radius=0.22,
        depth=0.04,
        vertices=14,
        location=(-5.48, 0.65, 2.15),
        rotation=(0.0, math.pi * 0.5, 0.0),
        material=pal["swiss_red"],
        parent=root,
    )

    # 12 tall steel stanchion stakes + red safety tips holding the log cargo
    stake_boxes, tip_boxes = [], []
    for sx in (-3.9, -2.3, -0.7, 0.9, 2.5, 4.1):
        for sy in (-1.28, 1.28):
            stake_boxes.append(((0.11, 0.10, 1.68), (sx, sy, 1.68), (0.0, 0.0, 0.0)))
            tip_boxes.append(((0.12, 0.11, 0.24), (sx, sy, 2.62), (0.0, 0.0, 0.0)))
    make_multi_box_mesh("Stanchion_SteelStakes", stake_boxes, pal["iron_dark"], root)
    make_multi_box_mesh("Stanchion_RedSafetyTips", tip_boxes, pal["swiss_red"], root)

    # Pyramid stack of 10 freshly felled alpine pine logs (bark bodies + bright sawn heartwood end-caps)
    log_coords = [
        (-0.84, 1.22, 0.24), (-0.28, 1.22, 0.25), (0.28, 1.22, 0.24), (0.84, 1.22, 0.25),
        (-0.56, 1.65, 0.24), (0.00, 1.66, 0.25), (0.56, 1.65, 0.24),
        (-0.28, 2.08, 0.23), (0.28, 2.08, 0.23),
        (0.00, 2.48, 0.22),
    ]
    mesh_bark = bpy.data.meshes.new("Cargo_LogTrunks_mesh")
    mesh_ends = bpy.data.meshes.new("Cargo_LogHeartwoodEnds_mesh")
    bm_b, bm_e = bmesh.new(), bmesh.new()
    rot_x = Euler((0.0, math.pi * 0.5, 0.0), "XYZ").to_matrix()
    for idx, (ly, lz, lr) in enumerate(log_coords):
        lx_off = 0.22 + (idx % 3 - 1) * 0.14
        tr = bmesh.new()
        bmesh.ops.create_cone(tr, cap_ends=True, cap_tris=False, segments=12, radius1=lr, radius2=lr * 0.94, depth=9.20)
        bmesh.ops.rotate(tr, cent=Vector((0, 0, 0)), matrix=rot_x, verts=tr.verts)
        bmesh.ops.translate(tr, vec=Vector((lx_off, ly, lz)), verts=tr.verts)
        _merge_bm_part(bm_b, tr)
        for end_s, r_cap in ((-1.0, lr * 0.96), (1.0, lr * 0.90)):
            cp = bmesh.new()
            bmesh.ops.create_cone(cp, cap_ends=True, cap_tris=False, segments=12, radius1=r_cap, radius2=r_cap, depth=0.05)
            bmesh.ops.rotate(cp, cent=Vector((0, 0, 0)), matrix=rot_x, verts=cp.verts)
            bmesh.ops.translate(cp, vec=Vector((lx_off + end_s * 4.60, ly, lz)), verts=cp.verts)
            _merge_bm_part(bm_e, cp)
    for bm_i, m_i in ((bm_b, mesh_bark), (bm_e, mesh_ends)):
        bmesh.ops.recalc_face_normals(bm_i, faces=bm_i.faces)
        bm_i.to_mesh(m_i)
        bm_i.free()
    for oname, m_i, mat_i in (("Cargo_PineLogBark", mesh_bark, pal["log_bark"]), ("Cargo_SawnHeartwoodCaps", mesh_ends, pal["log_heart"])):
        o = bpy.data.objects.new(oname, m_i)
        bpy.context.collection.objects.link(o)
        o.parent = root
        core.assign_material(o, mat_i)

    # Steel tension binder straps securing the log pile
    make_multi_box_mesh(
        "Cargo_BinderStraps",
        [
            ((0.08, 2.38, 1.72), (-2.3, 0.0, 1.84), (0.0, 0.0, 0.0)),
            ((0.08, 2.38, 1.72), (0.9, 0.0, 1.84), (0.0, 0.0, 0.0)),
            ((0.08, 2.38, 1.72), (3.4, 0.0, 1.84), (0.0, 0.0, 0.0)),
        ],
        pal["galv_steel"],
        root,
    )


def build_13_swiss_milk_tank_wagon(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """Vintage Swiss 'Milchwagen' Silver & Cream Dairy Tank Railcar (~9.8m, wheels at z=0.0)."""
    add_rail_bogie("TankAxleW", -2.85, 0.44, 1.40, 0.52, pal["iron_dark"], pal["steel_wheel"], root)
    add_rail_bogie("TankAxleE", 2.85, 0.44, 1.40, 0.52, pal["iron_dark"], pal["steel_wheel"], root)
    add_bufferbeams("MilkWagonEnds", 4.55, 0.80, pal["iron_dark"], pal["steel_wheel"], root)

    box_z("Chassis_SteelFrame", 9.10, 2.36, 0.64, 0.92, material=pal["iron_dark"], parent=root)
    # 3 heavy timber/steel tank saddle cradles
    make_multi_box_mesh(
        "Tank_SaddleCradles",
        [
            ((0.42, 2.20, 0.58), (-2.65, 0.0, 1.18), (0.0, 0.0, 0.0)),
            ((0.42, 2.20, 0.58), (0.00, 0.0, 1.18), (0.0, 0.0, 0.0)),
            ((0.42, 2.20, 0.58), (2.65, 0.0, 1.18), (0.0, 0.0, 0.0)),
        ],
        pal["larch_dark"],
        root,
    )

    # Gleaming cream-enamel & brushed-silver dairy tank cylinder + domed end heads
    tank_z, tank_r, tank_l = 2.15, 1.12, 7.20
    core.make_cylinder(
        "MilkTank_MainBarrel",
        radius=tank_r,
        depth=tank_l,
        vertices=28,
        location=(0.0, 0.0, tank_z),
        rotation=(0.0, math.pi * 0.5, 0.0),
        material=pal["cream_ivory"],
        parent=root,
        smooth=True,
    )
    for sx, stag in ((-1.0, "West"), (1.0, "East")):
        core.make_icosphere(
            f"MilkTank_DomeHead_{stag}",
            radius=tank_r,
            subdivisions=2,
            scale=(0.38, 1.0, 1.0),
            location=(sx * (tank_l * 0.5), 0.0, tank_z),
            material=pal["silver_dome"],
            parent=root,
        )

    # Steel cinch bands, Swiss red dairy medallion & white Swiss cross
    band_m = bpy.data.meshes.new("Tank_CinchBands_mesh")
    bm = bmesh.new()
    rot_x = Euler((0.0, math.pi * 0.5, 0.0), "XYZ").to_matrix()
    for bx in (-2.65, 0.0, 2.65):
        bd = bmesh.new()
        bmesh.ops.create_cone(bd, cap_ends=True, cap_tris=False, segments=28, radius1=tank_r + 0.025, radius2=tank_r + 0.025, depth=0.10)
        bmesh.ops.rotate(bd, cent=Vector((0, 0, 0)), matrix=rot_x, verts=bd.verts)
        bmesh.ops.translate(bd, vec=Vector((bx, 0.0, tank_z)), verts=bd.verts)
        _merge_bm_part(bm, bd)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(band_m)
    bm.free()
    obj_bd = bpy.data.objects.new("Tank_SteelCinchBands", band_m)
    bpy.context.collection.objects.link(obj_bd)
    obj_bd.parent = root
    core.assign_material(obj_bd, pal["iron_dark"])

    core.make_cylinder(
        "SwissDairy_RedMedallion",
        radius=0.52,
        depth=tank_r * 2.06,
        vertices=20,
        location=(-1.35, 0.0, tank_z),
        rotation=(math.pi * 0.5, 0.0, 0.0),
        material=pal["swiss_red"],
        parent=root,
    )
    make_multi_box_mesh(
        "SwissDairy_WhiteCross",
        [
            ((0.56, tank_r * 2.10, 0.16), (-1.35, 0.0, tank_z), (0.0, 0.0, 0.0)),
            ((0.16, tank_r * 2.10, 0.56), (-1.35, 0.0, tank_z), (0.0, 0.0, 0.0)),
        ],
        pal["whitewash"],
        root,
    )

    # Top stainless-steel filling dome, wooden catwalk, ladder & brass discharge valve
    core.make_cylinder("Top_FillingManwayDome", 0.48, 0.52, vertices=20, location=(0.0, 0.0, tank_z + tank_r + 0.16), material=pal["silver_dome"], parent=root)
    core.make_cylinder("Top_DomeLid", 0.54, 0.09, vertices=20, location=(0.0, 0.0, tank_z + tank_r + 0.44), material=pal["brass_gold"], parent=root)
    box_z("Top_InspectionCatwalk", 5.80, 0.56, tank_z + tank_r + 0.04, tank_z + tank_r + 0.10, y=-0.62, material=pal["spruce_warm"], parent=root)
    make_multi_box_mesh(
        "Side_AccessLadder",
        [
            ((0.06, 0.06, 2.38), (0.55, -tank_r - 0.10, 2.12), (0.0, 0.0, 0.0)),
            ((0.06, 0.06, 2.38), (0.98, -tank_r - 0.10, 2.12), (0.0, 0.0, 0.0)),
            ((5.80, 0.05, 0.05), (0.0, -0.88, tank_z + tank_r + 0.65), (0.0, 0.0, 0.0)),
        ],
        pal["galv_steel"],
        root,
    )
    core.make_cylinder(
        "Bottom_BrassDischargeValve",
        radius=0.14,
        depth=2.55,
        vertices=12,
        location=(0.0, 0.0, 0.92),
        rotation=(math.pi * 0.5, 0.0, 0.0),
        material=pal["brass_gold"],
        parent=root,
    )


def build_14_grand_mountain_hotel(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """Belle Epoque Swiss Grand Mountain Hotel (~16m x 9.5m, terrace plinth to z=-1.4m, height ~14.4m)."""
    # Grand granite terrace plinth extending down to z = -1.40 m + central sweeping stairs from z = 0.00 m
    box_z("Hotel_TerracePlinth", 16.2, 9.4, -1.40, 0.68, material=pal["stone_dark"], parent=root, bevel=0.04)
    box_z("Hotel_TerraceBalustrade", 16.0, 9.2, 0.68, 0.80, material=pal["stone_light"], parent=root)
    stair_boxes = []
    for st in range(5):
        stair_boxes.append(((3.40 - st * 0.16, 0.44, 0.14 * (st + 1)), (0.0, -5.85 + st * 0.32, 0.07 * (st + 1)), (0.0, 0.0, 0.0)))
    make_multi_box_mesh("Hotel_GrandStaircase", stair_boxes, pal["stone_light"], root)

    # 3.5-story Belle Epoque main block + twin projecting corner pavilion wings
    box_z("Hotel_RusticatedGround", 14.4, 7.2, 0.80, 3.65, material=pal["cream_ivory"], parent=root, bevel=0.03)
    box_z("Hotel_UpperOchreCorps", 14.2, 7.0, 3.65, 9.55, material=pal["hotel_ochre"], parent=root, bevel=0.03)
    for sx, wtag in ((-1.0, "West"), (1.0, "East")):
        box_z(f"Pavilion_Wing_{wtag}", 3.65, 7.95, 0.80, 10.15, x=sx * 5.65, material=pal["hotel_ochre"], parent=root, bevel=0.03)
        box_z(f"Pavilion_Quoins_{wtag}", 3.76, 8.05, 0.80, 3.72, x=sx * 5.65, material=pal["cream_ivory"], parent=root)
        core.make_cone(
            f"Pavilion_MansardCap_{wtag}",
            radius1=2.95,
            radius2=1.45,
            depth=2.05,
            vertices=4,
            location=(sx * 5.65, 0.0, 11.15),
            rotation=(0.0, 0.0, math.pi * 0.25),
            material=pal["slate_dark"],
            parent=root,
        )

    # Molded cornices & wrought-iron Juliet balconies
    make_multi_box_mesh(
        "Hotel_StoneCornices",
        [
            ((14.6, 7.4, 0.22), (0.0, 0.0, 3.68), (0.0, 0.0, 0.0)),
            ((14.6, 7.4, 0.22), (0.0, 0.0, 6.62), (0.0, 0.0, 0.0)),
            ((14.7, 7.5, 0.28), (0.0, 0.0, 9.55), (0.0, 0.0, 0.0)),
        ],
        pal["cream_ivory"],
        root,
    )

    # Glass-and-iron porte-cochere entrance marquee + warm entrance lanterns
    box_z("Marquee_Canopy", 3.85, 1.95, 3.35, 3.55, y=-4.45, material=pal["copper_verdigris"], parent=root, bevel=0.02)
    box_z("Marquee_GoldenCrest", 1.65, 0.12, 3.55, 3.98, y=-5.36, material=pal["brass_gold"], parent=root)
    make_multi_box_mesh(
        "Marquee_IronColumns",
        [
            ((0.14, 0.14, 2.58), (-1.72, -5.28, 2.08), (0.0, 0.0, 0.0)),
            ((0.14, 0.14, 2.58), (1.72, -5.28, 2.08), (0.0, 0.0, 0.0)),
        ],
        pal["iron_dark"],
        root,
    )
    box_z("Hotel_GrandPortalGlow", 2.15, 0.20, 0.80, 3.15, y=-3.58, material=pal["window_amber"], parent=root)

    # Dark-slate mansard main roof, chimneys & central octagonal belvedere cupola with copper dome
    make_pitched_roof("Hotel_MainSlateRoof", 7.0, 11.4, 2.35, 9.50, overhang=0.45, yaw=math.pi * 0.5, material=pal["slate_dark"], parent=root)
    make_multi_box_mesh(
        "Hotel_TwinChimneys",
        [
            ((0.85, 0.85, 2.25), (-2.85, 1.25, 11.65), (0.0, 0.0, 0.0)),
            ((0.85, 0.85, 2.25), (2.85, 1.25, 11.65), (0.0, 0.0, 0.0)),
        ],
        pal["stone_light"],
        root,
    )
    core.make_cylinder("Belvedere_TurretDrum", 1.38, 1.85, vertices=8, location=(0.0, 0.0, 12.15), material=pal["cream_ivory"], parent=root)
    core.make_cylinder("Belvedere_LanternWindows", 1.42, 0.75, vertices=8, location=(0.0, 0.0, 12.35), material=pal["window_amber"], parent=root)
    core.make_cone("Belvedere_CopperCupola", 1.55, 0.10, 1.65, vertices=8, location=(0.0, 0.0, 13.85), material=pal["copper_verdigris"], parent=root)

    # Rich array of warm 2600K glowing guestroom windows across all 3 stories & all 4 facades
    win_boxes, bal_boxes = [], []
    for z_fl in (2.25, 5.12, 8.05):
        for wx in (-5.65, -2.65, -1.35, 1.35, 2.65, 5.65):
            if z_fl < 3.0 and abs(wx) < 1.5:
                continue
            y_span = 8.02 if abs(wx) > 4.0 else 7.08
            win_boxes.append(((0.92, y_span, 1.48), (wx, 0.0, z_fl), (0.0, 0.0, 0.0)))
            if z_fl > 4.0:
                bal_boxes.append(((1.12, y_span + 0.24, 0.42), (wx, 0.0, z_fl - 0.56), (0.0, 0.0, 0.0)))
        for wy in (-2.1, 0.0, 2.1):
            win_boxes.append(((15.05, 0.92, 1.45), (0.0, wy, z_fl), (0.0, 0.0, 0.0)))
    make_multi_box_mesh("Hotel_GuestWindows2600K", win_boxes, pal["window_amber"], root)
    make_multi_box_mesh("Hotel_JulietBalconies", bal_boxes, pal["iron_dark"], root)


def build_15_timber_hay_barn(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """Rustic Alpine Hillside Log & Plank Hay Barn / Heustadel (stone piers to z=-1.4m)."""
    w_x, l_y = 7.4, 5.8
    # Hillside stone basement core + 6 anti-rodent staddle piers & mushroom caps (Mauseplatten)
    box_z("Barn_HillsideStoneCore", w_x - 0.8, l_y - 0.8, -1.40, 0.05, material=pal["stone_dark"], parent=root)
    pier_boxes, slab_boxes = [], []
    for px in (-3.2, 0.0, 3.2):
        for py in (-2.45, 2.45):
            pier_boxes.append(((0.58, 0.58, 1.62), (px, py, -0.59), (0.0, 0.0, 0.0)))
            slab_boxes.append(((0.88, 0.88, 0.14), (px, py, 0.29), (0.0, 0.0, 0.0)))
    make_multi_box_mesh("Barn_StoneStaddlePiers", pier_boxes, pal["stone_mid"], root)
    make_multi_box_mesh("Barn_MushroomSlabs", slab_boxes, pal["stone_light"], root)

    # Sloped stone-and-plank wagon ramp from z = 0.00 m up to threshing floor (z = 0.45 m)
    core.make_box(
        "Barn_WagonRamp",
        size=(2.85, 1.75, 0.28),
        location=(0.0, -l_y * 0.5 - 0.82, 0.18),
        rotation=(-0.22, 0.0, 0.0),
        material=pal["stone_light"],
        parent=root,
    )
    box_z("Barn_ThreshingFloor", w_x + 0.16, l_y + 0.16, 0.36, 0.52, material=pal["spruce_warm"], parent=root)

    # Ventilated dark vertical timber slat walls & crossed corner log cribbing
    box_z("Barn_DarkTimberWalls", w_x, l_y, 0.52, 4.05, material=pal["larch_dark"], parent=root, bevel=0.025)
    batten_boxes = []
    for bx in (-3.2, -2.2, -1.5, 1.5, 2.2, 3.2):
        batten_boxes.append(((0.14, l_y + 0.12, 3.48), (bx, 0.0, 2.26), (0.0, 0.0, 0.0)))
    for by in (-2.3, -1.1, 0.0, 1.1, 2.3):
        batten_boxes.append(((w_x + 0.12, 0.14, 3.48), (0.0, by, 2.26), (0.0, 0.0, 0.0)))
    make_multi_box_mesh("Barn_VerticalBattens", batten_boxes, pal["larch_mid"], root)

    # Double sliding barn doors ajar, revealing golden stacked hay bales & warm 2600K lantern glow inside!
    box_z("BarnDoor_LeftLeaf", 1.35, 0.12, 0.52, 3.55, x=-1.45, y=-l_y * 0.5 - 0.10, material=pal["spruce_warm"], parent=root)
    box_z("BarnDoor_RightLeaf", 1.35, 0.12, 0.52, 3.55, x=1.45, y=-l_y * 0.5 - 0.10, material=pal["spruce_warm"], parent=root)
    box_z("BarnDoor_IronTrack", 4.60, 0.10, 3.60, 3.72, y=-l_y * 0.5 - 0.12, material=pal["iron_dark"], parent=root)
    box_z("Interior_WarmBarnGlow", 1.55, 0.18, 0.55, 3.48, y=-l_y * 0.5 + 0.04, material=pal["window_amber"], parent=root)
    make_multi_box_mesh(
        "Stacked_GoldenHayBales",
        [
            ((1.15, 0.72, 0.62), (-0.42, -l_y * 0.5 - 0.25, 0.84), (0.0, 0.0, 0.08)),
            ((1.05, 0.70, 0.60), (0.58, -l_y * 0.5 - 0.22, 0.83), (0.0, 0.0, -0.05)),
            ((1.10, 0.68, 0.58), (0.06, -l_y * 0.5 - 0.18, 1.42), (0.0, 0.0, 0.04)),
        ],
        pal["hay_gold"],
        root,
        bevel=0.04,
    )

    # Wide overhanging shingle roof + hayloft pitching door & hoist beam + wooden ladder
    overhang, roof_h = 0.72, 2.35
    eaves_z = 4.05 - roof_h * (overhang / (w_x * 0.5 + overhang))
    ridge_z = eaves_z + roof_h
    make_gable_prism("Barn_AtticGable", w_x, l_y, 3.98, ridge_z - 0.04, material=pal["larch_mid"], parent=root)
    make_pitched_roof("Barn_ShingleRoof", w_x, l_y, roof_h, eaves_z, overhang=overhang, material=pal["shingle_roof"], parent=root)
    box_z("Hayloft_PitchingDoor", 1.15, 0.14, 4.25, 5.45, y=-l_y * 0.5 - 0.05, material=pal["spruce_warm"], parent=root)
    box_z("Hayloft_HoistBeam", 0.18, 1.35, 5.62, 5.80, y=-l_y * 0.5 - 0.42, material=pal["larch_dark"], parent=root)

    # Wooden ladder leaning against right wall
    ladder_boxes = [
        ((0.08, 0.08, 4.15), (w_x * 0.5 + 0.35, -0.28, 2.05), (0.0, -0.16, 0.0)),
        ((0.08, 0.08, 4.15), (w_x * 0.5 + 0.35, 0.28, 2.05), (0.0, -0.16, 0.0)),
    ]
    for r_i in range(9):
        rz = 0.35 + r_i * 0.44
        rx = w_x * 0.5 + 0.65 - r_i * 0.07
        ladder_boxes.append(((0.06, 0.56, 0.05), (rx, 0.0, rz), (0.0, 0.0, 0.0)))
    make_multi_box_mesh("Barn_LeaningLadder", ladder_boxes, pal["spruce_warm"], root)


def build_16_wayside_alpine_shrine(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """Traditional Swiss Carved Wayside Chapel / Shrine Bildstock (plinth to z=-1.4m)."""
    box_z("Shrine_TrailPlinth", 2.35, 2.15, -1.40, 0.18, material=pal["stone_dark"], parent=root, bevel=0.03)
    box_z("Shrine_GranitePedestal", 1.72, 1.48, 0.18, 0.88, y=0.18, material=pal["stone_mid"], parent=root, bevel=0.025)
    box_z("Shrine_AltarLedge", 1.88, 1.64, 0.86, 0.98, y=0.18, material=pal["stone_light"], parent=root, bevel=0.02)

    # Wooden prayer kneeler bench at trail grade (z = 0.00 .. 0.42 m)
    make_multi_box_mesh(
        "Prayer_KneelerBench",
        [
            ((1.15, 0.30, 0.07), (0.0, -0.82, 0.26), (0.0, 0.0, 0.0)),
            ((0.12, 0.28, 0.26), (-0.46, -0.82, 0.13), (0.0, 0.0, 0.0)),
            ((0.12, 0.28, 0.26), (0.46, -0.82, 0.13), (0.0, 0.0, 0.0)),
        ],
        pal["larch_mid"],
        root,
    )

    # Whitewashed shrine pillar with recessed arched devotional niche
    box_z("Shrine_BackWall", 1.56, 0.52, 0.98, 2.48, y=0.42, material=pal["whitewash"], parent=root, bevel=0.02)
    box_z("Shrine_LeftJamb", 0.34, 0.62, 0.98, 2.22, x=-0.61, y=0.08, material=pal["whitewash"], parent=root)
    box_z("Shrine_RightJamb", 0.34, 0.62, 0.98, 2.22, x=0.61, y=0.08, material=pal["whitewash"], parent=root)
    make_arch_vault(
        "Shrine_NicheArch",
        inner_r=0.44,
        outer_r=0.78,
        depth_y=0.64,
        location=(0.0, 0.08, 2.02),
        material=pal["whitewash"],
        parent=root,
    )

    # Gilded devotional cross, wildflower offerings & twin warm 2600K votive candle lanterns
    box_z("Niche_GoldCrossV", 0.09, 0.08, 1.18, 2.04, y=0.14, material=pal["brass_gold"], parent=root)
    box_z("Niche_GoldCrossH", 0.52, 0.08, 1.70, 1.79, y=0.14, material=pal["brass_gold"], parent=root)
    for sx, ctag in ((-0.30, "L"), (0.30, "R")):
        core.make_cylinder(f"Votive_Candle_{ctag}", 0.065, 0.20, vertices=8, location=(sx, -0.06, 1.08), material=pal["headlamp_glow"], parent=root)
        core.make_icosphere(f"Offering_Flowers_{ctag}", 0.11, subdivisions=1, location=(sx * 0.65, -0.14, 1.04), material=pal["swiss_red"], parent=root, jitter=0.15, seed=7)

    # Steeply pitched carved larch shingle hood & wrought-iron cross finial
    make_gable_prism("Shrine_TimberGable", 1.62, 1.28, 2.42, 3.24, y=0.14, material=pal["larch_dark"], parent=root)
    make_pitched_roof("Shrine_ShingleHood", 1.62, 1.32, 0.88, 2.38, overhang=0.36, thickness=0.11, y=0.14, material=pal["shingle_roof"], parent=root)
    make_multi_box_mesh(
        "Shrine_CarvedBrackets",
        [
            ((0.10, 0.55, 0.12), (-0.62, -0.28, 2.26), (-0.55, 0.0, 0.0)),
            ((0.10, 0.55, 0.12), (0.62, -0.28, 2.26), (-0.55, 0.0, 0.0)),
        ],
        pal["spruce_warm"],
        root,
    )
    box_z("Finial_IronCrossV", 0.05, 0.05, 3.26, 3.74, y=0.14, material=pal["iron_dark"], parent=root)
    box_z("Finial_IronCrossH", 0.28, 0.05, 3.54, 3.59, y=0.14, material=pal["iron_dark"], parent=root)


def build_17_roman_aqueduct_ruin(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """Weathered Roman / Medieval Stone Viaduct Ruin (~13.8m, 4 gorge piers to z=-1.4m, height ~9.8m)."""
    pier_xs = (-5.10, -1.50, 2.10, 5.55)
    # 4 massive travertine ashlar piers anchored to z = -1.40 m (4th pier weathered shorter!)
    pier_tops = (5.45, 5.45, 5.45, 3.85)
    for idx, (px, z_top) in enumerate(zip(pier_xs, pier_tops)):
        box_z(f"Aqueduct_Plinth_{idx}", 1.95, 2.85, -1.40, 0.65, x=px, material=pal["stone_dark"], parent=root, bevel=0.04)
        box_z(f"Aqueduct_Pier_{idx}", 1.48, 2.35, 0.65, z_top, x=px, material=pal["travertine"], parent=root, bevel=0.03)
        if idx < 3:
            box_z(f"Aqueduct_ImpostCap_{idx}", 1.72, 2.58, z_top - 0.24, z_top + 0.05, x=px, material=pal["stone_light"], parent=root)

    # Two intact semicircular stone voussoir arches + one broken cantilevered half-arch!
    for bay, (x0, x1) in enumerate(((-5.10, -1.50), (-1.50, 2.10))):
        make_arch_vault(
            f"Aqueduct_IntactArch_{bay}",
            inner_r=1.18,
            outer_r=1.82,
            depth_y=2.28,
            location=(0.5 * (x0 + x1), 0.0, 5.45),
            segments=14,
            material=pal["travertine"],
            parent=root,
        )
    make_arch_vault(
        "Aqueduct_BrokenHalfArch",
        inner_r=1.18,
        outer_r=1.82,
        depth_y=2.22,
        location=(3.82, 0.0, 5.45),
        angle_start=math.pi * 0.48,
        angle_end=math.pi,
        segments=8,
        material=pal["travertine"],
        parent=root,
    )

    # Upper spandrel masonry & open Roman water-channel specus (broken off raggedly at +X!)
    box_z("Aqueduct_SpandrelWall", 8.85, 2.18, 7.12, 8.15, x=-1.48, material=pal["travertine"], parent=root, bevel=0.03)
    box_z("Specus_CorniceLedge", 9.15, 2.52, 8.10, 8.35, x=-1.55, material=pal["stone_light"], parent=root)
    box_z("Specus_ChannelWallS", 8.55, 0.44, 8.35, 9.48, x=-1.75, y=-0.88, material=pal["travertine"], parent=root)
    box_z("Specus_ChannelWallN", 8.20, 0.44, 8.35, 9.42, x=-1.92, y=0.88, material=pal["travertine"], parent=root)

    # Fallen tumbled ashlar blocks at foot of collapsed bay + alpine moss tufts on broken crest
    make_multi_box_mesh(
        "Fallen_RuinBlocks",
        [
            ((0.88, 0.72, 0.56), (3.65, -0.45, 0.22), (0.14, -0.22, 0.35)),
            ((0.76, 0.85, 0.52), (4.25, 0.55, 0.18), (-0.18, 0.12, -0.42)),
            ((0.68, 0.64, 0.48), (3.15, 0.68, 0.15), (0.08, 0.25, 0.15)),
        ],
        pal["travertine"],
        root,
        bevel=0.03,
    )
    for idx, (mx, my, mz) in enumerate(((-3.8, 0.88, 9.55), (0.4, -0.88, 9.55), (2.75, 0.2, 8.22), (5.55, 0.0, 3.95))):
        core.make_icosphere(
            f"Alpine_MossClump_{idx}",
            radius=0.38,
            subdivisions=1,
            scale=(1.6, 0.9, 0.55),
            location=(mx, my, mz),
            material=pal["turf_green"],
            parent=root,
            jitter=0.22,
            seed=idx + 9,
        )


def build_18_trackside_signal_box(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """Swiss Interlocking Railway Signal Box / Stellwerk & Semaphore Signal (plinth to z=-1.4m)."""
    # Tall narrow stone-and-brick lower interlocking machinery story (plinth to z=-1.40m)
    box_z("SignalBox_StonePlinth", 5.05, 3.85, -1.40, 0.48, material=pal["stone_dark"], parent=root, bevel=0.03)
    box_z("SignalBox_BrickBase", 4.75, 3.55, 0.48, 3.18, material=pal["brick_warm"], parent=root, bevel=0.02)
    box_z("PointRod_ExitTrunk", 1.85, 0.55, -0.10, 0.38, x=-0.45, y=-2.02, material=pal["iron_dark"], parent=root)

    # External steel/timber stair climbing from z = 0.00 m to upper signal cabin door at z = 3.22 m
    box_z("Stair_UpperLanding", 1.35, 1.15, 3.10, 3.22, x=-3.02, y=-0.85, material=pal["iron_dark"], parent=root)
    step_boxes = [((0.36, 0.88, 0.08), (-3.02, 1.85 - i * 0.28, 0.22 + i * 0.32), (0.0, 0.0, 0.0)) for i in range(9)]
    make_multi_box_mesh("SignalBox_ExternalStair", step_boxes, pal["galv_steel"], root)
    make_limb_segment("Stair_Handrail", (-3.44, 1.95, 0.95), (-3.44, -0.45, 4.05), 0.035, 0.035, 6, pal["iron_dark"], root)

    # Cantilevered timber-clad upper observation cabin with 360-degree ribbon windows (2600K)
    box_z("Cabin_TimberSkirt", 5.35, 4.15, 3.16, 3.98, material=pal["larch_mid"], parent=root, bevel=0.02)
    box_z("Cabin_RibbonGlass2600K", 5.20, 4.00, 3.98, 5.22, material=pal["window_amber"], parent=root, bevel=0.015)
    mullion_boxes = []
    for sx in (-2.58, -0.86, 0.86, 2.58):
        for sy in (-1.98, 1.98):
            mullion_boxes.append(((0.10, 0.10, 1.30), (sx, sy, 4.60), (0.0, 0.0, 0.0)))
    make_multi_box_mesh("Cabin_WindowPosts", mullion_boxes, pal["larch_dark"], root)

    # Interior interlocking lever frame silhouetted behind the glowing windows
    lever_boxes = [((2.45, 0.42, 0.55), (0.0, -0.55, 3.65), (0.0, 0.0, 0.0))]
    for lx in (-0.95, -0.55, -0.15, 0.25, 0.65, 1.05):
        lever_boxes.append(((0.05, 0.06, 0.95), (lx, -0.55, 4.25), (-0.22, 0.0, 0.0)))
    make_multi_box_mesh("Interior_InterlockingLevers", lever_boxes, pal["iron_dark"], root)

    # Overhanging slate gable roof + chimney
    overhang, roof_h = 0.58, 1.48
    eaves_z = 5.22 - roof_h * (overhang / (4.15 * 0.5 + overhang))
    ridge_z = eaves_z + roof_h
    make_gable_prism("Cabin_Gable", 4.15, 5.35, 5.18, ridge_z - 0.03, yaw=math.pi * 0.5, material=pal["larch_mid"], parent=root)
    make_pitched_roof("Cabin_SlateRoof", 4.15, 5.35, roof_h, eaves_z, overhang=overhang, yaw=math.pi * 0.5, material=pal["slate_dark"], parent=root)
    box_z("SignalBox_Chimney", 0.52, 0.52, 5.45, ridge_z + 0.55, x=1.65, y=0.75, material=pal["brick_warm"], parent=root)

    # Adjacent Swiss red/white semaphore signal mast (x = +3.65m) with glowing emerald aspect lamp!
    box_z("Semaphore_MastFooting", 0.72, 0.72, -1.40, 0.25, x=3.65, y=-1.35, material=pal["concrete"], parent=root)
    box_z("Semaphore_SteelMast", 0.22, 0.22, 0.25, 7.35, x=3.65, y=-1.35, material=pal["galv_steel"], parent=root)
    core.make_box(
        "Semaphore_RedPaddleArm",
        size=(0.06, 1.55, 0.24),
        location=(3.65, -2.02, 6.85),
        rotation=(0.72, 0.0, 0.0),
        material=pal["swiss_red"],
        parent=root,
    )
    core.make_cylinder(
        "Semaphore_DiscTip",
        radius=0.26,
        depth=0.08,
        vertices=16,
        location=(3.65, -2.55, 7.32),
        rotation=(0.0, math.pi * 0.5, 0.0),
        material=pal["whitewash"],
        parent=root,
    )
    core.make_icosphere("Semaphore_GreenAspectGlow", 0.12, subdivisions=1, location=(3.65, -1.52, 6.52), material=pal["signal_green"], parent=root)


def build_19_steam_water_crane(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """Cast-Iron Trackside Locomotive Swivel Water Crane (valve pit plinth to z=-1.4m, height ~4.9m)."""
    box_z("WaterCrane_ValvePitPlinth", 2.15, 2.15, -1.40, 0.10, material=pal["stone_dark"], parent=root, bevel=0.03)
    box_z("WaterCrane_GraniteKerb", 2.05, 2.05, 0.10, 0.22, material=pal["stone_light"], parent=root)
    box_z("WaterCrane_DrainGrate", 0.92, 0.92, 0.20, 0.25, x=0.45, y=-0.45, material=pal["iron_dark"], parent=root)

    # Fluted cast-iron standpipe column, base flange & valve handwheel
    core.make_cylinder("Standpipe_BaseFlange", 0.44, 0.24, vertices=16, location=(-0.25, 0.25, 0.34), material=pal["iron_dark"], parent=root)
    core.make_cylinder("Standpipe_MainColumn", 0.20, 3.35, vertices=16, location=(-0.25, 0.25, 2.10), material=pal["iron_dark"], parent=root)
    core.make_cylinder("Standpipe_SwivelCollar", 0.28, 0.32, vertices=16, location=(-0.25, 0.25, 3.72), material=pal["brass_gold"], parent=root)
    core.make_cylinder("Valve_Stem", 0.04, 0.55, vertices=8, location=(-0.25, 0.25, 0.95), rotation=(0.0, math.pi * 0.5, 0.0), material=pal["galv_steel"], parent=root)
    core.make_cylinder("Valve_RedHandwheel", 0.20, 0.04, vertices=14, location=(-0.55, 0.25, 0.95), rotation=(0.0, math.pi * 0.5, 0.0), material=pal["swiss_red"], parent=root)

    # Winter coal-brazier frost warmer glowing at base of standpipe!
    core.make_cone("Brazier_FireBasket", 0.22, 0.30, 0.38, vertices=10, location=(-0.72, -0.35, 0.48), material=pal["iron_dark"], parent=root)
    core.make_icosphere("Brazier_GlowingEmbers", 0.21, subdivisions=1, location=(-0.72, -0.35, 0.62), material=pal["flame_glow"], parent=root, jitter=0.15, seed=3)

    # Rotating gooseneck jib pipe, tie-rod stay, counterweight & leather filler hose
    core.make_cylinder(
        "Jib_HorizontalPipe",
        radius=0.145,
        depth=2.85,
        vertices=14,
        location=(0.95, -0.55, 3.85),
        rotation=(0.0, math.pi * 0.5, -0.58),
        material=pal["iron_dark"],
        parent=root,
    )
    make_limb_segment("Jib_TopKingpost", (-0.25, 0.25, 3.88), (-0.25, 0.25, 4.55), 0.07, 0.05, 8, pal["iron_dark"], root)
    make_limb_segment("Jib_TieRodStay", (-0.25, 0.25, 4.50), (1.95, -1.22, 3.92), 0.025, 0.025, 6, pal["galv_steel"], root)
    core.make_icosphere("Jib_CounterweightBall", 0.24, subdivisions=1, location=(-0.82, 0.63, 3.85), material=pal["swiss_red"], parent=root)
    core.make_cone("Filler_DropFunnel", 0.16, 0.22, 0.34, vertices=12, location=(2.12, -1.32, 3.62), material=pal["iron_dark"], parent=root)
    core.make_cylinder("Filler_CanvasHose", 0.12, 0.95, vertices=10, location=(2.12, -1.32, 3.02), material=pal["cream_ivory"], parent=root)

    # Rotating top water-crane aspect lantern box (glowing warm 2600K)
    box_z("TopLantern_Casing", 0.32, 0.32, 4.55, 4.92, x=-0.25, y=0.25, material=pal["iron_dark"], parent=root)
    box_z("TopLantern_GlowPanes", 0.35, 0.24, 4.62, 4.85, x=-0.25, y=0.25, material=pal["headlamp_glow"], parent=root)


def build_20_coal_coaling_stage(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """Trackside Steam Locomotive Timber & Stone Coaling Stage + Jib Crane (plinth to z=-1.4m)."""
    w_x, l_y = 8.2, 4.8
    # Heavy stone coaling dock platform extending down to z = -1.40 m, deck at z = 1.58 m
    box_z("CoalDock_StonePlinth", w_x, l_y, -1.40, 1.46, material=pal["stone_dark"], parent=root, bevel=0.035)
    box_z("CoalDock_PlankDeck", w_x + 0.22, l_y + 0.22, 1.46, 1.58, material=pal["larch_mid"], parent=root)

    # Timber access stairs from z = 0.00 m to z = 1.58 m on -X end
    stair_boxes = [((0.40, 1.15, 0.12), (-w_x * 0.5 - 1.45 + i * 0.26, -1.25, 0.18 + i * 0.24), (0.0, 0.0, 0.0)) for i in range(6)]
    make_multi_box_mesh("CoalDock_AccessSteps", stair_boxes, pal["spruce_warm"], root)

    # Timber cribbing bunker walls enclosing heaped black anthracite coal mounds
    make_multi_box_mesh(
        "Bunker_CribbingWalls",
        [
            ((4.65, 0.22, 1.15), (-1.45, l_y * 0.5 - 0.25, 2.15), (0.0, 0.0, 0.0)),
            ((0.22, 3.85, 1.15), (-3.75, 0.35, 2.15), (0.0, 0.0, 0.0)),
            ((0.22, 3.85, 1.15), (0.85, 0.35, 2.15), (0.0, 0.0, 0.0)),
            ((4.65, 0.22, 0.65), (-1.45, -1.45, 1.90), (0.0, 0.0, 0.0)),
        ],
        pal["larch_dark"],
        root,
    )
    for idx, (cx, cy, r_c) in enumerate(((-2.55, 0.45, 1.18), (-1.15, 0.55, 1.28), (-0.15, 0.25, 1.02), (-1.85, -0.45, 0.95))):
        core.make_icosphere(
            f"Anthracite_CoalMound_{idx}",
            radius=r_c,
            subdivisions=1,
            scale=(1.25, 1.05, 0.72),
            location=(cx, cy, 2.12),
            material=pal["coal_black"],
            parent=root,
            jitter=0.26,
            seed=idx + 21,
        )

    # Hinged steel tender-loading chute projecting over trackside (-Y)
    core.make_box(
        "Tender_SteelLoadingChute",
        size=(1.45, 1.65, 0.24),
        location=(-1.45, -l_y * 0.5 - 0.55, 1.95),
        rotation=(0.38, 0.0, 0.0),
        material=pal["iron_dark"],
        parent=root,
    )

    # Covered worker shelter shed on +X half + glowing 2600K work window & lamp
    box_z("Shelter_TimberCabin", 2.45, 3.15, 1.58, 3.85, x=2.65, y=0.45, material=pal["larch_mid"], parent=root)
    core.make_box(
        "Shelter_CorrugatedRoof",
        size=(2.95, 3.75, 0.11),
        location=(2.65, 0.45, 4.02),
        rotation=(-0.18, 0.0, 0.0),
        material=pal["galv_steel"],
        parent=root,
    )
    box_z("Shelter_Window2600K", 0.92, 0.14, 2.55, 3.35, x=2.65, y=-1.14, material=pal["window_amber"], parent=root)
    core.make_cylinder("Dock_WorkLamp2600K", 0.13, 0.26, vertices=6, location=(1.25, -1.25, 3.55), material=pal["headlamp_glow"], parent=root)

    # Hand-cranked slewing jib crane + suspended iron coal bucket tub
    core.make_cylinder("Crane_MastPost", 0.16, 3.55, vertices=12, location=(1.15, -1.65, 3.35), material=pal["larch_dark"], parent=root)
    make_limb_segment("Crane_DiagonalJibBoom", (1.15, -1.65, 2.45), (-0.45, -2.95, 4.88), 0.11, 0.09, 8, pal["spruce_warm"], root)
    make_limb_segment("Crane_TopTieBar", (1.15, -1.65, 4.95), (-0.45, -2.95, 4.85), 0.04, 0.04, 6, pal["iron_dark"], root)
    make_limb_segment("Crane_HoistChain", (-0.42, -2.92, 4.82), (-0.42, -2.92, 3.15), 0.02, 0.02, 6, pal["iron_dark"], root)
    core.make_cone("Crane_CoalBucketTub", 0.34, 0.44, 0.58, vertices=10, location=(-0.42, -2.92, 2.86), material=pal["iron_dark"], parent=root)


def build_21_lowpoly_red_deer_stag(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """Artisanal Faceted Low-Poly Alpine Red Deer Stag (hooves on z=0.0, 10-pt antlers to z=2.3m)."""
    # 4 articulated low-poly legs + dark cloven hooves resting cleanly at z = 0.00 m
    leg_defs = [
        ("FL", (0.52, -0.21, 0.92), (0.56, -0.20, 0.48), (0.54, -0.20, 0.06)),
        ("FR", (0.52, 0.21, 0.92), (0.56, 0.20, 0.48), (0.54, 0.20, 0.06)),
        ("BL", (-0.58, -0.23, 0.94), (-0.68, -0.22, 0.50), (-0.60, -0.22, 0.06)),
        ("BR", (-0.58, 0.23, 0.94), (-0.68, 0.22, 0.50), (-0.60, 0.22, 0.06)),
    ]
    hoof_boxes = []
    for tag, hip, knee, ankle in leg_defs:
        make_limb_segment(f"Stag_UpperLeg_{tag}", hip, knee, 0.13, 0.075, 7, pal["deer_coat"], root)
        make_limb_segment(f"Stag_LowerLeg_{tag}", knee, ankle, 0.072, 0.048, 7, pal["deer_coat"], root)
        hoof_boxes.append(((0.13, 0.10, 0.07), (ankle[0] + 0.02, ankle[1], 0.035), (0.0, 0.0, 0.0)))
    make_multi_box_mesh("Stag_ClovenHooves", hoof_boxes, pal["iron_dark"], root, bevel=0.01)

    # Faceted muscular chest, barrel torso, pale rump mirror & tail
    core.make_icosphere("Stag_BarrelChest", 0.44, subdivisions=1, scale=(1.25, 0.82, 0.95), location=(0.35, 0.0, 1.06), material=pal["deer_coat"], parent=root)
    core.make_icosphere("Stag_MidTorso", 0.41, subdivisions=1, scale=(1.45, 0.78, 0.86), location=(-0.18, 0.0, 1.05), material=pal["deer_coat"], parent=root)
    core.make_icosphere("Stag_CreamRump", 0.33, subdivisions=1, scale=(0.95, 0.78, 0.85), location=(-0.62, 0.0, 1.06), material=pal["deer_belly"], parent=root)
    make_limb_segment("Stag_ShortTail", (-0.86, 0.0, 1.14), (-0.98, 0.0, 0.96), 0.07, 0.03, 6, pal["deer_coat"], root)

    # Proud rutting neck, mane ruff, sculpted head, ears & dark muzzle
    make_limb_segment("Stag_ProudNeck", (0.52, 0.0, 1.12), (0.86, 0.0, 1.62), 0.26, 0.16, 7, pal["deer_coat"], root)
    core.make_icosphere("Stag_NeckManeRuff", 0.25, subdivisions=1, scale=(1.1, 0.85, 1.25), location=(0.68, 0.0, 1.32), material=pal["larch_dark"], parent=root)
    make_limb_segment("Stag_HeadSkull", (0.82, 0.0, 1.64), (1.18, 0.0, 1.56), 0.15, 0.085, 7, pal["deer_coat"], root)
    core.make_icosphere("Stag_WetNose", 0.065, subdivisions=1, location=(1.20, 0.0, 1.55), material=pal["coal_black"], parent=root)
    for sy, etag in ((-1.0, "L"), (1.0, "R")):
        make_limb_segment(f"Stag_Ear_{etag}", (0.84, sy * 0.11, 1.70), (0.74, sy * 0.28, 1.84), 0.055, 0.025, 5, pal["deer_coat"], root)

    # Majestic 10-point branching antler rack (merged cleanly into Left & Right antler sub-meshes!)
    for sy, atag in ((-1.0, "Left"), (1.0, "Right")):
        mesh_a = bpy.data.meshes.new(f"Antler_Rack_{atag}_mesh")
        bm = bmesh.new()
        segments = [
            ((0.85, sy * 0.08, 1.73), (0.76, sy * 0.24, 1.96), 0.042, 0.034),
            ((0.76, sy * 0.24, 1.96), (0.68, sy * 0.36, 2.18), 0.034, 0.026),
            ((0.68, sy * 0.36, 2.18), (0.78, sy * 0.34, 2.34), 0.026, 0.012),
            # Brow tine, bez tine, trez tine & royal crown fork (5 tines per side = 10-point royal stag!)
            ((0.82, sy * 0.14, 1.82), (1.04, sy * 0.18, 1.90), 0.028, 0.010),
            ((0.76, sy * 0.24, 1.96), (0.96, sy * 0.28, 2.08), 0.025, 0.010),
            ((0.71, sy * 0.31, 2.08), (0.86, sy * 0.44, 2.24), 0.022, 0.010),
            ((0.68, sy * 0.36, 2.18), (0.56, sy * 0.42, 2.32), 0.022, 0.010),
        ]
        for pa, pb, ra, rb in segments:
            va, vb = Vector(pa), Vector(pb)
            d = vb - va
            part = bmesh.new()
            bmesh.ops.create_cone(part, cap_ends=True, cap_tris=True, segments=6, radius1=ra, radius2=rb, depth=d.length)
            bmesh.ops.rotate(part, cent=Vector((0, 0, 0)), matrix=d.normalized().to_track_quat("Z", "Y").to_matrix(), verts=part.verts)
            bmesh.ops.translate(part, vec=(va + vb) * 0.5, verts=part.verts)
            _merge_bm_part(bm, part)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh_a)
        bm.free()
        obj_a = bpy.data.objects.new(f"Antler_Rack_{atag}", mesh_a)
        bpy.context.collection.objects.link(obj_a)
        obj_a.parent = root
        core.assign_material(obj_a, pal["antler_bone"])


def build_22_lowpoly_alpine_ibex(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """Artisanal Faceted Low-Poly Swiss Steinbock / Alpine Ibex (hooves on z=0.0, scimitar horns to z=1.82m)."""
    # 4 stocky nimble mountain legs + split dark hooves at z = 0.00 m
    leg_defs = [
        ("FL", (0.42, -0.18, 0.76), (0.45, -0.17, 0.40), (0.44, -0.17, 0.06)),
        ("FR", (0.42, 0.18, 0.76), (0.45, 0.17, 0.40), (0.44, 0.17, 0.06)),
        ("BL", (-0.46, -0.19, 0.78), (-0.54, -0.18, 0.42), (-0.48, -0.18, 0.06)),
        ("BR", (-0.46, 0.19, 0.78), (-0.54, 0.18, 0.42), (-0.48, 0.18, 0.06)),
    ]
    hoof_boxes = []
    for tag, hip, knee, ankle in leg_defs:
        make_limb_segment(f"Ibex_UpperLeg_{tag}", hip, knee, 0.125, 0.075, 7, pal["ibex_coat"], root)
        make_limb_segment(f"Ibex_LowerLeg_{tag}", knee, ankle, 0.072, 0.052, 7, pal["larch_dark"], root)
        hoof_boxes.append(((0.13, 0.10, 0.07), (ankle[0] + 0.015, ankle[1], 0.035), (0.0, 0.0, 0.0)))
    make_multi_box_mesh("Ibex_MountainHooves", hoof_boxes, pal["coal_black"], root, bevel=0.01)

    # Stocky muscular Steinbock shoulders, torso, pale belly & upright caprine tail
    core.make_icosphere("Ibex_MuscularShoulders", 0.39, subdivisions=1, scale=(1.2, 0.85, 1.02), location=(0.26, 0.0, 0.92), material=pal["ibex_coat"], parent=root)
    core.make_icosphere("Ibex_MidBody", 0.36, subdivisions=1, scale=(1.35, 0.82, 0.90), location=(-0.18, 0.0, 0.90), material=pal["ibex_coat"], parent=root)
    core.make_icosphere("Ibex_PaleUnderbelly", 0.28, subdivisions=1, scale=(1.5, 0.72, 0.55), location=(0.0, 0.0, 0.72), material=pal["deer_belly"], parent=root)
    make_limb_segment("Ibex_UprightTail", (-0.64, 0.0, 0.96), (-0.74, 0.0, 1.12), 0.06, 0.03, 6, pal["larch_dark"], root)

    # Strong neck, chiseled head, chin beard goatee & pricked ears
    make_limb_segment("Ibex_StrongNeck", (0.40, 0.0, 0.98), (0.68, 0.0, 1.36), 0.23, 0.15, 7, pal["ibex_coat"], root)
    make_limb_segment("Ibex_Head", (0.66, 0.0, 1.38), (0.96, 0.0, 1.28), 0.145, 0.08, 7, pal["ibex_coat"], root)
    make_limb_segment("Ibex_ChinBeardGoatee", (0.86, 0.0, 1.23), (0.82, 0.0, 1.06), 0.055, 0.018, 5, pal["larch_dark"], root)
    for sy, etag in ((-1.0, "L"), (1.0, "R")):
        make_limb_segment(f"Ibex_Ear_{etag}", (0.66, sy * 0.11, 1.42), (0.58, sy * 0.24, 1.52), 0.045, 0.02, 5, pal["ibex_coat"], root)

    # Iconic sweeping backward-arching Steinbock scimitar horns with transverse growth ridges!
    for sy, htag in ((-1.0, "Left"), (1.0, "Right")):
        mesh_h = bpy.data.meshes.new(f"Ibex_ScimitarHorn_{htag}_mesh")
        bm = bmesh.new()
        n_seg = 10
        arc_pts = []
        for i in range(n_seg + 1):
            t = i / n_seg
            ang = 0.25 + t * 2.25
            hx = 0.68 - 0.56 * (1.0 - math.cos(ang * 0.85))
            hy = sy * (0.07 + t * 0.24)
            hz = 1.44 + 0.44 * math.sin(ang * 0.82)
            rad = 0.072 * (1.0 - t * 0.78)
            arc_pts.append((Vector((hx, hy, hz)), rad))
        for i in range(n_seg):
            pa, ra = arc_pts[i]
            pb, rb = arc_pts[i + 1]
            d = pb - pa
            quat_m = d.normalized().to_track_quat("Z", "Y").to_matrix()
            seg_bm = bmesh.new()
            bmesh.ops.create_cone(seg_bm, cap_ends=True, cap_tris=True, segments=7, radius1=ra, radius2=rb, depth=d.length * 1.05)
            bmesh.ops.rotate(seg_bm, cent=Vector((0, 0, 0)), matrix=quat_m, verts=seg_bm.verts)
            bmesh.ops.translate(seg_bm, vec=(pa + pb) * 0.5, verts=seg_bm.verts)
            _merge_bm_part(bm, seg_bm)
            # Prominent transverse horn ridge knot on outer curvature
            if i < n_seg - 1:
                ridge_bm = bmesh.new()
                bmesh.ops.create_cone(ridge_bm, cap_ends=True, cap_tris=False, segments=7, radius1=ra * 1.18, radius2=ra * 1.12, depth=0.035)
                bmesh.ops.rotate(ridge_bm, cent=Vector((0, 0, 0)), matrix=quat_m, verts=ridge_bm.verts)
                bmesh.ops.translate(ridge_bm, vec=pa + d * 0.45, verts=ridge_bm.verts)
                _merge_bm_part(bm, ridge_bm)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh_h)
        bm.free()
        obj_h = bpy.data.objects.new(f"Ibex_ScimitarHorn_{htag}", mesh_h)
        bpy.context.collection.objects.link(obj_h)
        obj_h.parent = root
        core.assign_material(obj_h, pal["ibex_horn"])


def build_23_vintage_hot_air_balloon(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """Belle Epoque 16-Gore Striped Hot Air Balloon (wicker basket at z=0.0, crown at z=18.6m)."""
    # Woven wicker gondola basket (base at z = 0.00 m) + suede padded rim + 8 sandbag ballast pouches
    box_z("Gondola_WickerBase", 1.65, 1.65, 0.00, 0.14, material=pal["larch_dark"], parent=root, bevel=0.02)
    box_z("Gondola_WickerWalls", 1.72, 1.72, 0.14, 1.18, material=pal["wicker"], parent=root, bevel=0.04)
    box_z("Gondola_PaddedSuedeRim", 1.84, 1.84, 1.14, 1.28, material=pal["mahogany"], parent=root, bevel=0.05)

    sandbag_m = bpy.data.meshes.new("Gondola_BallastSandbags_mesh")
    bm_sb = bmesh.new()
    for sx in (-0.48, 0.48):
        for side_xy in ((sx, -0.94), (sx, 0.94), (-0.94, sx), (0.94, sx)):
            sb = bmesh.new()
            bmesh.ops.create_icosphere(sb, subdivisions=1, radius=0.14)
            bmesh.ops.scale(sb, vec=Vector((0.85, 0.85, 1.35)), verts=sb.verts)
            bmesh.ops.translate(sb, vec=Vector((side_xy[0], side_xy[1], 0.82)), verts=sb.verts)
            _merge_bm_part(bm_sb, sb)
    bmesh.ops.recalc_face_normals(bm_sb, faces=bm_sb.faces)
    bm_sb.to_mesh(sandbag_m)
    bm_sb.free()
    obj_sb = bpy.data.objects.new("Gondola_BallastSandbags", sandbag_m)
    bpy.context.collection.objects.link(obj_sb)
    obj_sb.parent = root
    core.assign_material(obj_sb, pal["sail_canvas"])

    # 4 corner upright rods, twin brass burner coils & vivid glowing 2600K burner flame!
    for sx, tx in ((-1.0, "W"), (1.0, "E")):
        for sy, ty in ((-1.0, "S"), (1.0, "N")):
            make_limb_segment(
                f"Burner_SupportRod_{tx}{ty}",
                (sx * 0.78, sy * 0.78, 1.24),
                (sx * 0.56, sy * 0.56, 2.55),
                0.032,
                0.028,
                6,
                pal["brass_gold"],
                root,
            )
            make_limb_segment(
                f"Flying_SuspensionCable_{tx}{ty}",
                (sx * 0.56, sy * 0.56, 2.55),
                (sx * 1.18, sy * 1.18, 4.15),
                0.020,
                0.020,
                6,
                pal["galv_steel"],
                root,
            )
    box_z("Burner_GimbalFrame", 1.20, 1.20, 2.48, 2.58, material=pal["galv_steel"], parent=root)
    core.make_cylinder("Burner_TwinCoils", 0.28, 0.32, vertices=16, location=(0.0, 0.0, 2.72), material=pal["brass_gold"], parent=root)
    core.make_cone("Burner_GlowingFlame", 0.24, 0.05, 1.15, vertices=12, location=(0.0, 0.0, 3.42), material=pal["flame_glow"], parent=root)

    # Teardrop Montgolfier envelope built as 4 interleaved 16-gore PBR color groups!
    profile = [
        (1.65, 4.10),
        (2.55, 5.45),
        (3.85, 7.20),
        (5.15, 9.25),
        (6.05, 11.45),
        (6.28, 13.40),
        (5.75, 15.20),
        (4.55, 16.75),
        (2.80, 17.88),
        (1.05, 18.48),
        (0.04, 18.65),
    ]
    n_gores = 16
    gore_groups = [
        ("Envelope_Gores_SwissRed", pal["swiss_red"], (0, 4, 8, 12)),
        ("Envelope_Gores_CreamIvory", pal["cream_ivory"], (1, 5, 9, 13)),
        ("Envelope_Gores_SaffronGold", pal["balloon_gold"], (2, 6, 10, 14)),
        ("Envelope_Gores_RoyalNavy", pal["navy_balloon"], (3, 7, 11, 15)),
    ]
    d_ang = (2.0 * math.pi) / n_gores
    for gname, gmat, indices in gore_groups:
        mesh_g = bpy.data.meshes.new(f"{gname}_mesh")
        bm = bmesh.new()
        for g_idx in indices:
            a0 = g_idx * d_ang
            a1 = (g_idx + 1) * d_ang
            am = 0.5 * (a0 + a1)
            rows = []
            for r_p, z_p in profile:
                # Slight outward pillowing along gore centerline for authentic inflated fabric look!
                r_mid = r_p * 1.032
                rows.append((
                    bm.verts.new((r_p * math.cos(a0), r_p * math.sin(a0), z_p)),
                    bm.verts.new((r_mid * math.cos(am), r_mid * math.sin(am), z_p)),
                    bm.verts.new((r_p * math.cos(a1), r_p * math.sin(a1), z_p)),
                ))
            for ir in range(len(rows) - 1):
                bm.faces.new((rows[ir][0], rows[ir][1], rows[ir + 1][1], rows[ir + 1][0]))
                bm.faces.new((rows[ir][1], rows[ir][2], rows[ir + 1][2], rows[ir + 1][1]))
        bmesh.ops.solidify(bm, geom=list(bm.faces), thickness=0.04)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh_g)
        bm.free()
        obj_g = bpy.data.objects.new(gname, mesh_g)
        bpy.context.collection.objects.link(obj_g)
        obj_g.parent = root
        core.assign_material(obj_g, gmat)

    # Throat collar ring & golden equator/crown decorative bands
    core.make_cylinder("Envelope_ThroatRing", 1.68, 0.22, vertices=24, location=(0.0, 0.0, 4.12), material=pal["mahogany"], parent=root)
    core.make_cylinder("Envelope_CrownCap", 1.12, 0.14, vertices=20, location=(0.0, 0.0, 18.52), material=pal["swiss_red"], parent=root)


def build_24_peak_observatory_dome(root: bpy.types.Object, pal: dict[str, bpy.types.Material]) -> None:
    """Sphinx / Gornergrat-inspired Summit Astronomical Observatory & Weather Mast (plinth to z=-1.4m)."""
    # Rock-anchored summit granite bastion terrace extending down to z = -1.40 m
    box_z("Summit_BastionPlinth", 9.80, 8.80, -1.40, 1.38, material=pal["stone_dark"], parent=root, bevel=0.04)
    box_z("Summit_DeckSlab", 10.20, 9.20, 1.38, 1.54, material=pal["concrete"], parent=root, bevel=0.02)

    # Entry steps climbing from z = 0.00 m to summit deck (z = 1.54 m)
    step_boxes = [((2.15, 0.38, 0.19 * (i + 1)), (2.45, -5.85 + i * 0.28, 0.095 * (i + 1)), (0.0, 0.0, 0.0)) for i in range(8)]
    make_multi_box_mesh("Summit_EntrySteps", step_boxes, pal["stone_light"], root)

    # Perimeter steel observation deck handrails
    rail_boxes = [
        ((10.0, 0.06, 0.06), (0.0, 4.48, 2.52), (0.0, 0.0, 0.0)),
        ((0.06, 9.0, 0.06), (-4.98, 0.0, 2.52), (0.0, 0.0, 0.0)),
        ((0.06, 9.0, 0.06), (4.98, 0.0, 2.52), (0.0, 0.0, 0.0)),
        ((5.8, 0.06, 0.06), (-2.1, -4.48, 2.52), (0.0, 0.0, 0.0)),
    ]
    for px in (-4.98, -1.5, 1.5, 4.98):
        rail_boxes.append(((0.07, 0.07, 1.02), (px, 4.48, 2.04), (0.0, 0.0, 0.0)))
    for py in (-4.48, -1.5, 1.5, 4.48):
        rail_boxes.append(((0.07, 0.07, 1.02), (-4.98, py, 2.04), (0.0, 0.0, 0.0)))
        rail_boxes.append(((0.07, 0.07, 1.02), (4.98, py, 2.04), (0.0, 0.0, 0.0)))
    make_multi_box_mesh("Observation_DeckRailings", rail_boxes, pal["galv_steel"], root)

    # Research laboratory wing + warm 2600K glowing lab windows & entrance door
    box_z("ResearchLab_StoneWing", 4.65, 5.45, 1.54, 4.55, x=2.25, y=0.65, material=pal["stone_mid"], parent=root, bevel=0.03)
    box_z("ResearchLab_CopperRoof", 4.88, 5.68, 4.55, 4.76, x=2.25, y=0.65, material=pal["copper_verdigris"], parent=root, bevel=0.02)
    box_z("ResearchLab_SteelDoor", 1.08, 0.16, 1.54, 3.55, x=2.45, y=-2.08, material=pal["iron_dark"], parent=root)
    make_multi_box_mesh(
        "ResearchLab_Windows2600K",
        [
            ((1.15, 0.18, 1.15), (3.65, -2.08, 3.12), (0.0, 0.0, 0.0)),
            ((0.18, 1.35, 1.15), (4.58, -0.35, 3.12), (0.0, 0.0, 0.0)),
            ((0.18, 1.35, 1.15), (4.58, 1.65, 3.12), (0.0, 0.0, 0.0)),
            ((1.35, 0.18, 1.15), (2.55, 3.38, 3.12), (0.0, 0.0, 0.0)),
        ],
        pal["window_amber"],
        root,
    )

    # Cylindrical stone rotunda tower (-X side) + rotating ring cornice
    tx, ty = -1.55, 0.15
    core.make_cylinder("Rotunda_StoneDrum", 2.95, 3.85, vertices=16, location=(tx, ty, 3.46), material=pal["stone_light"], parent=root)
    core.make_cylinder("Rotunda_TrackRing", 3.12, 0.28, vertices=24, location=(tx, ty, 5.38), material=pal["iron_dark"], parent=root)
    make_multi_box_mesh(
        "Rotunda_Windows2600K",
        [
            ((0.75, 6.02, 1.05), (tx, ty, 3.45), (0.0, 0.0, 0.0)),
            ((6.02, 0.75, 1.05), (tx, ty, 3.45), (0.0, 0.0, 0.0)),
        ],
        pal["window_amber"],
        root,
    )

    # Hemispherical silver astronomical dome with open viewing shutter slit (-Y south sky!)
    dome_m = bpy.data.meshes.new("Observatory_HemisphereDome_mesh")
    bm = bmesh.new()
    r_d, z_base = 3.02, 5.48
    n_az, n_el = 20, 8
    a_start, a_end = -math.pi * 0.5 + 0.24, 1.5 * math.pi - 0.24
    grid = []
    for ie in range(n_el + 1):
        phi = (ie / n_el) * (math.pi * 0.48)
        rp = r_d * math.cos(phi)
        zp = z_base + r_d * math.sin(phi)
        row = []
        for ia in range(n_az + 1):
            th = a_start + (a_end - a_start) * (ia / n_az)
            row.append(bm.verts.new((tx + rp * math.cos(th), ty + rp * math.sin(th), zp)))
        grid.append(row)
    for ie in range(n_el):
        for ia in range(n_az):
            bm.faces.new((grid[ie][ia], grid[ie][ia + 1], grid[ie + 1][ia + 1], grid[ie + 1][ia]))
    bmesh.ops.solidify(bm, geom=list(bm.faces), thickness=0.12)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(dome_m)
    bm.free()
    obj_d = bpy.data.objects.new("Observatory_SilverDome", dome_m)
    bpy.context.collection.objects.link(obj_d)
    obj_d.parent = root
    core.assign_material(obj_d, pal["silver_dome"])

    # Open dome shutter rails + brass & steel equatorial refractor telescope aimed at the stars!
    for sx, stag in ((-0.78, "L"), (0.78, "R")):
        core.make_box(
            f"Dome_ShutterRib_{stag}",
            size=(0.14, 2.85, 0.22),
            location=(tx + sx, ty - 1.55, 7.15),
            rotation=(0.72, 0.0, 0.0),
            material=pal["galv_steel"],
            parent=root,
        )
    core.make_cylinder("Telescope_MountPier", 0.36, 1.35, vertices=12, location=(tx, ty, 5.85), material=pal["iron_dark"], parent=root)
    make_limb_segment("Telescope_MainTube", (tx, ty + 0.35, 6.25), (tx, ty - 2.65, 7.85), 0.32, 0.28, 16, pal["brass_gold"], root)
    make_limb_segment("Telescope_GuideScope", (tx + 0.34, ty - 0.15, 6.45), (tx + 0.34, ty - 1.95, 7.45), 0.09, 0.08, 12, pal["iron_dark"], root)

    # Summit meteorological weather & radio mast rising from lab roof to z = 11.8 m
    mx, my = 3.35, 2.15
    core.make_cone("Weather_LatticeMast", 0.28, 0.07, 6.85, vertices=4, location=(mx, my, 8.15), material=pal["swiss_red"], parent=root)
    box_z("Weather_AnemometerCrossbar", 1.35, 0.07, 10.65, 10.72, x=mx, y=my, material=pal["galv_steel"], parent=root)
    core.make_icosphere("Weather_RadarSensor", 0.22, subdivisions=1, location=(mx - 0.65, my, 10.78), material=pal["whitewash"], parent=root)
    core.make_icosphere("Weather_BeaconLamp", 0.14, subdivisions=2, location=(mx, my, 11.68), material=pal["beacon_red"], parent=root)


# ---------------------------------------------------------------------------
# 24-Shard Registry & CLI Entrypoint
# ---------------------------------------------------------------------------

SHARD_REGISTRY: dict[int, tuple[str, Callable[[bpy.types.Object, dict[str, bpy.types.Material]], None]]] = {
    1: ("glacier_dome_coach", build_01_glacier_dome_coach),
    2: ("crocodile_ce68_loco", build_02_crocodile_ce68_loco),
    3: ("rotary_steam_snowplow", build_03_rotary_steam_snowplow),
    4: ("gondola_cable_cabin", build_04_gondola_cable_cabin),
    5: ("cableway_lattice_pylon", build_05_cableway_lattice_pylon),
    6: ("lakeside_boathouse_pier", build_06_lakeside_boathouse_pier),
    7: ("alpine_wooden_sailboat", build_07_alpine_wooden_sailboat),
    8: ("snow_avalanche_gallery", build_08_snow_avalanche_gallery),
    9: ("stone_mountain_watchtower", build_09_stone_mountain_watchtower),
    10: ("alpine_watermill_wheel", build_10_alpine_watermill_wheel),
    11: ("covered_timber_footbridge", build_11_covered_timber_footbridge),
    12: ("flatbed_log_wagon", build_12_flatbed_log_wagon),
    13: ("swiss_milk_tank_wagon", build_13_swiss_milk_tank_wagon),
    14: ("grand_mountain_hotel", build_14_grand_mountain_hotel),
    15: ("timber_hay_barn", build_15_timber_hay_barn),
    16: ("wayside_alpine_shrine", build_16_wayside_alpine_shrine),
    17: ("roman_aqueduct_ruin", build_17_roman_aqueduct_ruin),
    18: ("trackside_signal_box", build_18_trackside_signal_box),
    19: ("steam_water_crane", build_19_steam_water_crane),
    20: ("coal_coaling_stage", build_20_coal_coaling_stage),
    21: ("lowpoly_red_deer_stag", build_21_lowpoly_red_deer_stag),
    22: ("lowpoly_alpine_ibex", build_22_lowpoly_alpine_ibex),
    23: ("vintage_hot_air_balloon", build_23_vintage_hot_air_balloon),
    24: ("peak_observatory_dome", build_24_peak_observatory_dome),
}


def build_single_shard(shard_num: int, out_dir: Path) -> dict:
    if shard_num not in SHARD_REGISTRY:
        raise ValueError(f"Invalid shard ID {shard_num}. Expected integer in 1..24.")
    slug, builder_fn = SHARD_REGISTRY[shard_num]
    asset_name = f"shard_{shard_num:02d}_{slug}"

    core.reset_scene()
    pal = build_shard_palette()
    root = core.create_empty(asset_name)
    builder_fn(root, pal)

    bbox_min, bbox_max = compute_bounds(root)
    glb_path = out_dir / "glb" / f"{asset_name}.glb"
    blend_path = out_dir / "blend" / f"{asset_name}.blend"
    stats = core.export_asset(root_obj=root, glb_path=glb_path, blend_path=blend_path)
    return {
        "shard": shard_num,
        "shard_id": f"shard_{shard_num:02d}",
        "slug": slug,
        "name": stats["name"],
        "meshes": stats["meshes"],
        "vertices": stats["vertices"],
        "polygons": stats["polygons"],
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "dimensions_m": [round(bbox_max[i] - bbox_min[i], 3) for i in range(3)],
        "glb": stats["glb"],
        "blend": stats["blend"],
    }


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Build Swiss Alpine 24-Shard Expansion 3D Asset Pack.")
    default_out = Path(__file__).resolve().parents[1]
    parser.add_argument("--shard", type=int, default=None, help="Shard ID to build (1..24).")
    parser.add_argument("--all", action="store_true", help="Build all 24 shards sequentially.")
    parser.add_argument("--out-dir", type=str, default=str(default_out), help="Output models directory.")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()

    if args.all:
        items = [build_single_shard(sid, out_dir) for sid in sorted(SHARD_REGISTRY)]
        print(json.dumps({"pack": "alpine_shard_pack_24", "count": len(items), "shards": items}, indent=2))
        return

    if args.shard is None:
        raise SystemExit("Error: pass --shard <1..24> (or --all) after '--'.")
    if args.shard not in SHARD_REGISTRY:
        raise SystemExit(f"Error: --shard must be in 1..24 (got {args.shard}).")

    meta = build_single_shard(args.shard, out_dir)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
