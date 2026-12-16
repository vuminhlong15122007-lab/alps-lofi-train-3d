#!/usr/bin/env python3
"""Neutral Multi-Regional Timber & Stone Railway Halt Builder (Blender 4.2 / bpy + bmesh).

Builds and exports `models/glb/station_world_timber_halt.glb` using `models/bpy_core.py`.
Designed for World Tour regions outside the Swiss Alps (Peru, Vietnam, China, Scotland, Japan)
with culturally neutral vernacular timber joinery, broad sheltering overhanging eaves,
veranda columns with knee braces, waiting benches, warm yellow station lamps, and an
ashlar stone platform plinth extending deeply down to z = -2.0 m.

Coordinate convention (aligned with `station_alpine_halt.glb`):
  - +X / -X : along track (~12.6 m overall width)
  - -Y      : trackside platform frontage
  - +Z      : up; z = 0.0 is ground/track datum; platform deck z = 0.56 m
  - Plinth  : battered stone foundation reaching z = -2.00 m

Usage:
  blender -b --factory-startup -P models/builders/station_world_builder.py [-- --out-dir models]
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path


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
# Color & Material Palette (harmonizes with cycles_shaders architecture mode)
# ---------------------------------------------------------------------------


def _srgb_to_lin(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _hex(hex_str: str) -> tuple[float, float, float]:
    h = hex_str.lstrip("#")
    return (
        _srgb_to_lin(int(h[0:2], 16) / 255.0),
        _srgb_to_lin(int(h[2:4], 16) / 255.0),
        _srgb_to_lin(int(h[4:6], 16) / 255.0),
    )


def build_palette() -> dict[str, bpy.types.Material]:
    """Create cohesive neutral cut-stone & seasoned timber station PBR palette."""
    return {
        "stone_dark": core.make_material("WorldStationStoneDark", _hex("#3A3835"), roughness=0.90),
        "stone_mid": core.make_material("WorldStationStoneMid", _hex("#5B574F"), roughness=0.86),
        "stone_light": core.make_material("WorldStationStoneLight", _hex("#7F796D"), roughness=0.82),
        "stone_curb": core.make_material("WorldStationStoneCurb", _hex("#9D927D"), roughness=0.80),
        "timber_dark": core.make_material("WorldStationTimberDark", _hex("#2E2016"), roughness=0.78),
        "timber_warm": core.make_material("WorldStationTimberWarm", _hex("#5C3D26"), roughness=0.72),
        "timber_plank": core.make_material("WorldStationTimberPlank", _hex("#775234"), roughness=0.74),
        "plaster_warm": core.make_material("WorldStationPlasterWarm", _hex("#C8BCAA"), roughness=0.82),
        "roof_tile": core.make_material("WorldStationRoofTile", _hex("#2C3137"), roughness=0.76),
        "roof_ridge": core.make_material("WorldStationRoofRidge", _hex("#4A3C33"), roughness=0.74),
        "iron_dark": core.make_material("WorldStationIronDark", _hex("#1D2024"), roughness=0.48, metallic=0.82),
        "brass_aged": core.make_material("WorldStationBrassAged", _hex("#9C7B3C"), roughness=0.38, metallic=0.86),
        "sign_board": core.make_material("WorldStationSignBoard", _hex("#D8CDB8"), roughness=0.74),
        "window_glow": core.make_material(
            "WorldStationWindowGlow",
            (1.0, 0.54, 0.16),
            roughness=0.16,
            metallic=0.0,
            emission_color=(1.0, 0.54, 0.16),
            emission_strength=2.8,
        ),
        "lamp_glow": core.make_material(
            "WorldStationLampGlow",
            (1.0, 0.56, 0.14),
            roughness=0.14,
            metallic=0.0,
            emission_color=(1.0, 0.58, 0.14),
            emission_strength=3.6,
        ),
    }


# ---------------------------------------------------------------------------
# Geometry Helpers
# ---------------------------------------------------------------------------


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
    bevel: float = 0.012,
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


def add_diagonal_brace(
    name: str,
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    thickness: float,
    material: bpy.types.Material,
    parent: bpy.types.Object,
) -> bpy.types.Object:
    """Create a timber brace running strictly between 3D endpoints p1 and p2."""
    v1 = Vector(p1)
    v2 = Vector(p2)
    diff = v2 - v1
    length = diff.length + 0.06
    mid = 0.5 * (v1 + v2)
    quat = Vector((1.0, 0.0, 0.0)).rotation_difference(diff.normalized())
    return core.make_box(
        name=name,
        size=(length, thickness, thickness),
        location=(mid.x, mid.y, mid.z),
        rotation=tuple(quat.to_euler("XYZ")),
        material=material,
        parent=parent,
        bevel=0.0,
    )


def build_stair_flight_mesh(
    name: str,
    x_outer: float,
    x_inner: float,
    y_center: float,
    width_y: float,
    z_top: float,
    steps: int,
    material: bpy.types.Material,
    parent: bpy.types.Object,
) -> bpy.types.Object:
    """Create a single watertight non-overlapping stone staircase bmesh."""
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm = bmesh.new()
    y0 = y_center - 0.5 * width_y
    y1 = y_center + 0.5 * width_y
    step_dx = (x_inner - x_outer) / float(steps)
    step_dz = z_top / float(steps)

    # Outer profile polygon along X-Z (stepped treads extruded across Y)
    prof_pts: list[tuple[float, float]] = [(x_outer, 0.0)]
    for i in range(steps):
        xa = x_outer + i * step_dx
        xb = x_outer + (i + 1) * step_dx
        za = (i + 1) * step_dz
        prof_pts.append((xa, za))
        prof_pts.append((xb, za))
    prof_pts.append((x_inner, 0.0))

    v_f = [bm.verts.new((px, y0, pz)) for (px, pz) in prof_pts]
    v_b = [bm.verts.new((px, y1, pz)) for (px, pz) in prof_pts]
    bm.faces.new(v_f)
    bm.faces.new(list(reversed(v_b)))
    for k in range(len(prof_pts)):
        nk = (k + 1) % len(prof_pts)
        bm.faces.new((v_f[k], v_f[nk], v_b[nk], v_b[k]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    core.assign_material(obj, material)
    core.set_shading(obj, smooth=False)
    return obj


def build_asymmetric_roof_and_rafters(
    name_prefix: str,
    x0: float,
    x1: float,
    y_front: float,
    y_ridge: float,
    y_back: float,
    z_front: float,
    z_ridge: float,
    z_back: float,
    thickness: float,
    pal: dict[str, bpy.types.Material],
    parent: bpy.types.Object,
) -> None:
    """Build sweeping roof planes, stepped shingle courses, purlins, fascia, ridge & rafters."""
    x_mid = 0.5 * (x0 + x1)
    x_len = x1 - x0

    # Solid gable infill under the ridge for enclosed hall portion (x = -1.25 .. +4.35)
    hx0, hx1 = -1.25, 4.35
    mesh_g = bpy.data.meshes.new(f"{name_prefix}_Gable_mesh")
    bm_g = bmesh.new()
    wy0, wy1 = -0.15, 2.65
    base_z = 3.58
    t_front = (wy0 - y_ridge) / (y_front - y_ridge)
    t_back = (wy1 - y_ridge) / (y_back - y_ridge)
    z_g_front = max(base_z + 0.1, z_ridge + t_front * (z_front - z_ridge))
    z_g_back = max(base_z + 0.1, z_ridge + t_back * (z_back - z_ridge))
    for gx, gtag, sign in ((hx0, "W", -1.0), (hx1, "E", 1.0)):
        pts = [
            Vector((gx, wy0, base_z)),
            Vector((gx, wy1, base_z)),
            Vector((gx, wy1, z_g_back)),
            Vector((gx, y_ridge, z_ridge - 0.04)),
            Vector((gx, wy0, z_g_front)),
        ]
        pts_in = [Vector((p.x - sign * 0.12, p.y, p.z)) for p in pts]
        vf = [bm_g.verts.new(p) for p in pts]
        vb = [bm_g.verts.new(p) for p in pts_in]
        bm_g.faces.new(vf if sign > 0 else list(reversed(vf)))
        bm_g.faces.new(list(reversed(vb)) if sign > 0 else vb)
        for i in range(len(vf)):
            ni = (i + 1) % len(vf)
            bm_g.faces.new((vf[i], vf[ni], vb[ni], vb[i]))
    bmesh.ops.recalc_face_normals(bm_g, faces=bm_g.faces)
    bm_g.to_mesh(mesh_g)
    bm_g.free()
    obj_g = bpy.data.objects.new(f"{name_prefix}_GableWalls", mesh_g)
    bpy.context.collection.objects.link(obj_g)
    obj_g.parent = parent
    core.assign_material(obj_g, pal["timber_warm"])
    core.set_shading(obj_g, smooth=False)

    # Front & Back roof slopes plus stepped roof-tile courses (joined into 1 detailed roof mesh)
    mesh_r = bpy.data.meshes.new(f"{name_prefix}_RoofTiles_mesh")
    bm_r = bmesh.new()

    def _add_local_box(bm_dst, sx, sy, sz, loc, rot_euler, bevel_off: float = 0.0):
        bm_tmp = bmesh.new()
        bmesh.ops.create_cube(bm_tmp, size=1.0)
        bmesh.ops.scale(bm_tmp, vec=Vector((sx, sy, sz)), verts=bm_tmp.verts)
        if bevel_off > 0.0:
            bmesh.ops.bevel(bm_tmp, geom=list(bm_tmp.edges), offset=bevel_off, segments=1, affect="EDGES")
        bmesh.ops.rotate(bm_tmp, cent=Vector((0, 0, 0)), matrix=Euler(rot_euler, "XYZ").to_matrix(), verts=bm_tmp.verts)
        bmesh.ops.translate(bm_tmp, vec=Vector(loc), verts=bm_tmp.verts)
        vmap = {v.index: bm_dst.verts.new(v.co) for v in bm_tmp.verts}
        for f in bm_tmp.faces:
            bm_dst.faces.new([vmap[v.index] for v in f.verts])
        bm_tmp.free()

    slopes = [
        (y_front, z_front, y_ridge, z_ridge, 6),  # Longer front shelter slope (track side)
        (y_ridge, z_ridge, y_back, z_back, 4),    # Rear slope
    ]
    for ya, za, yb, zb, n_courses in slopes:
        dy = yb - ya
        dz = zb - za
        slope_len = math.hypot(dy, dz)
        pitch = math.atan2(dz, dy)
        ym = 0.5 * (ya + yb)
        zm = 0.5 * (za + zb)
        _add_local_box(bm_r, x_len, slope_len + 0.08, thickness, (x_mid, ym, zm), (pitch, 0.0, 0.0), bevel_off=0.01)
        for ci in range(n_courses):
            frac = (ci + 0.5) / n_courses
            yc = ya + dy * frac
            zc = za + dz * frac + thickness * 0.52
            _add_local_box(
                bm_r,
                x_len - 0.02,
                (slope_len / n_courses) * 0.92,
                0.042,
                (x_mid, yc, zc),
                (pitch - (0.04 if dy > 0 else -0.04), 0.0, 0.0),
                bevel_off=0.0,
            )

    bmesh.ops.recalc_face_normals(bm_r, faces=bm_r.faces)
    bm_r.to_mesh(mesh_r)
    bm_r.free()
    obj_r = bpy.data.objects.new(f"{name_prefix}_TileRoof", mesh_r)
    bpy.context.collection.objects.link(obj_r)
    obj_r.parent = parent
    core.assign_material(obj_r, pal["roof_tile"])
    core.set_shading(obj_r, smooth=False)

    # Raised ridge cap beam + verge trim boards
    core.make_box(
        f"{name_prefix}_RidgeCap",
        size=(x_len + 0.14, 0.28, 0.18),
        location=(x_mid, y_ridge, z_ridge + thickness * 0.65),
        material=pal["roof_ridge"],
        parent=parent,
        bevel=0.014,
    )
    box_z(f"{name_prefix}_FrontFascia", x_len + 0.06, 0.08, z_front - 0.16, z_front + 0.04, x=x_mid, y=y_front - 0.02, material=pal["timber_dark"], parent=parent, bevel=0.0)
    box_z(f"{name_prefix}_BackFascia", x_len + 0.06, 0.08, z_back - 0.15, z_back + 0.04, x=x_mid, y=y_back + 0.02, material=pal["timber_dark"], parent=parent, bevel=0.0)

    # Joined timber rafters + longitudinal purlins underneath roof slopes
    mesh_raf = bpy.data.meshes.new(f"{name_prefix}_Rafters_mesh")
    bm_raf = bmesh.new()
    n_rafters = 11
    for i in range(n_rafters):
        rx = x0 + 0.25 + (x_len - 0.50) * (i / max(1, n_rafters - 1))
        for ya, za, yb, zb in ((y_front, z_front, y_ridge, z_ridge), (y_ridge, z_ridge, y_back, z_back)):
            dy = yb - ya
            dz = zb - za
            slen = math.hypot(dy, dz)
            pitch = math.atan2(dz, dy)
            _add_local_box(
                bm_raf,
                0.095,
                slen + 0.04,
                0.13,
                (rx, 0.5 * (ya + yb), 0.5 * (za + zb) - thickness * 0.72),
                (pitch, 0.0, 0.0),
                bevel_off=0.0,
            )
    for yf, zf in ((y_front + 0.95, z_front + 0.52), (y_ridge, z_ridge - 0.16), (y_back - 0.55, z_back + 0.30)):
        _add_local_box(bm_raf, x_len - 0.12, 0.14, 0.16, (x_mid, yf, zf), (0.0, 0.0, 0.0), bevel_off=0.0)

    bmesh.ops.recalc_face_normals(bm_raf, faces=bm_raf.faces)
    bm_raf.to_mesh(mesh_raf)
    bm_raf.free()
    obj_raf = bpy.data.objects.new(f"{name_prefix}_TimberRafters", mesh_raf)
    bpy.context.collection.objects.link(obj_raf)
    obj_raf.parent = parent
    core.assign_material(obj_raf, pal["timber_dark"])
    core.set_shading(obj_raf, smooth=False)


def add_framed_window(
    name: str,
    x: float,
    y: float,
    z: float,
    w: float,
    h: float,
    facing: str,
    frame_mat: bpy.types.Material,
    glass_mat: bpy.types.Material,
    sill_mat: bpy.types.Material,
    parent: bpy.types.Object,
    bars_v: int = 1,
    bars_h: int = 1,
) -> None:
    """Create a recessed timber-mullioned glowing station window with projecting stone/wood sill."""
    yaw = {"-Y": 0.0, "+Y": math.pi, "+X": math.pi * 0.5, "-X": -math.pi * 0.5}[facing]
    n_vec = {"-Y": (0.0, -1.0), "+Y": (0.0, 1.0), "+X": (1.0, 0.0), "-X": (-1.0, 0.0)}[facing]
    nx, ny = n_vec

    core.make_box(
        f"{name}_Glass",
        size=(w - 0.10, 0.05, h - 0.10),
        location=(x + nx * 0.015, y + ny * 0.015, z),
        rotation=(0.0, 0.0, yaw),
        material=glass_mat,
        parent=parent,
        bevel=0.0,
    )
    mesh_f = bpy.data.meshes.new(f"{name}_Frame_mesh")
    bm_f = bmesh.new()
    rot_m = Euler((0.0, 0.0, yaw), "XYZ").to_matrix()

    def _add_part(lx, ly, lz, sx, sy, sz):
        bm_t = bmesh.new()
        bmesh.ops.create_cube(bm_t, size=1.0)
        bmesh.ops.scale(bm_t, vec=Vector((sx, sy, sz)), verts=bm_t.verts)
        bmesh.ops.translate(bm_t, vec=Vector((lx, ly, lz)), verts=bm_t.verts)
        bmesh.ops.rotate(bm_t, cent=Vector((0, 0, 0)), matrix=rot_m, verts=bm_t.verts)
        bmesh.ops.translate(bm_t, vec=Vector((x, y, z)), verts=bm_t.verts)
        vmap = {v.index: bm_f.verts.new(v.co) for v in bm_t.verts}
        for f in bm_t.faces:
            bm_f.faces.new([vmap[v.index] for v in f.verts])
        bm_t.free()

    _add_part(-0.5 * w + 0.04, -0.025, 0.0, 0.08, 0.11, h)
    _add_part(0.5 * w - 0.04, -0.025, 0.0, 0.08, 0.11, h)
    _add_part(0.0, -0.035, 0.5 * h - 0.04, w + 0.10, 0.13, 0.09)
    _add_part(0.0, -0.025, -0.5 * h + 0.04, w, 0.11, 0.08)
    for iv in range(bars_v):
        mx = -0.5 * w + (w * (iv + 1) / (bars_v + 1))
        _add_part(mx, -0.015, 0.0, 0.038, 0.07, h - 0.10)
    for ih in range(bars_h):
        mz = -0.5 * h + (h * (ih + 1) / (bars_h + 1))
        _add_part(0.0, -0.015, mz, w - 0.10, 0.07, 0.038)

    bmesh.ops.recalc_face_normals(bm_f, faces=bm_f.faces)
    bm_f.to_mesh(mesh_f)
    bm_f.free()
    obj_f = bpy.data.objects.new(f"{name}_Frame", mesh_f)
    bpy.context.collection.objects.link(obj_f)
    obj_f.parent = parent
    core.assign_material(obj_f, frame_mat)
    core.set_shading(obj_f, smooth=False)

    core.make_box(
        f"{name}_Sill",
        size=(w + 0.16, 0.16, 0.075),
        location=(x + nx * 0.055, y + ny * 0.055, z - 0.5 * h - 0.01),
        rotation=(0.0, 0.0, yaw),
        material=sill_mat,
        parent=parent,
        bevel=0.0,
    )


def add_wooden_bench(
    name: str,
    x: float,
    y: float,
    z_floor: float,
    length: float,
    yaw: float,
    pal: dict[str, bpy.types.Material],
    parent: bpy.types.Object,
) -> None:
    """Create a multi-slat seasoned timber waiting bench on dark iron/timber frames."""
    bench_root = core.create_empty(name, location=(x, y, z_floor), parent=parent)
    bench_root.rotation_euler = (0.0, 0.0, yaw)

    for sdx, ltag in ((-0.42 * length, "L"), (0.42 * length, "R")):
        box_z(f"{name}_LegF_{ltag}", 0.065, 0.065, 0.0, 0.44, x=sdx, y=-0.19, material=pal["iron_dark"], parent=bench_root, bevel=0.0)
        box_z(f"{name}_LegB_{ltag}", 0.065, 0.065, 0.0, 0.90, x=sdx, y=0.20, material=pal["iron_dark"], parent=bench_root, bevel=0.0)
        box_z(f"{name}_Arm_{ltag}", 0.07, 0.44, 0.56, 0.62, x=sdx, y=0.0, material=pal["timber_dark"], parent=bench_root, bevel=0.0)

    for si, sy in enumerate((-0.14, 0.0, 0.14)):
        box_z(f"{name}_SeatSlat_{si}", length, 0.11, 0.43, 0.475, x=0.0, y=sy, material=pal["timber_plank"], parent=bench_root, bevel=0.008)
    for bi, bz in enumerate((0.63, 0.79)):
        box_z(
            f"{name}_BackSlat_{bi}",
            length,
            0.045,
            bz,
            bz + 0.11,
            x=0.0,
            y=0.20,
            rotation=(-0.10, 0.0, 0.0),
            material=pal["timber_plank"],
            parent=bench_root,
            bevel=0.008,
        )


def add_pendant_lantern(
    name: str,
    x: float,
    y: float,
    z_ceiling: float,
    drop: float,
    pal: dict[str, bpy.types.Material],
    parent: bpy.types.Object,
) -> None:
    """Create a hanging warm yellow station veranda pendant lamp."""
    z_lamp = z_ceiling - drop
    core.make_cylinder(
        f"{name}_Rod",
        radius=0.024,
        depth=drop,
        vertices=8,
        location=(x, y, z_ceiling - 0.5 * drop),
        material=pal["iron_dark"],
        parent=parent,
        bevel=0.0,
        smooth=True,
    )
    core.make_cone(
        f"{name}_Shade",
        radius1=0.24,
        radius2=0.07,
        depth=0.14,
        vertices=12,
        location=(x, y, z_lamp + 0.09),
        material=pal["iron_dark"],
        parent=parent,
    )
    core.make_cylinder(
        f"{name}_Collar",
        radius=0.065,
        depth=0.07,
        vertices=10,
        location=(x, y, z_lamp + 0.17),
        material=pal["brass_aged"],
        parent=parent,
        bevel=0.0,
        smooth=True,
    )
    globe = core.make_icosphere(
        f"{name}_Bulb",
        radius=0.135,
        subdivisions=2,
        scale=(0.95, 0.95, 1.15),
        location=(x, y, z_lamp - 0.02),
        material=pal["lamp_glow"],
        parent=parent,
    )
    core.set_shading(globe, smooth=True)


def add_platform_lamp_post(
    name: str,
    x: float,
    y: float,
    z_plat: float,
    pal: dict[str, bpy.types.Material],
    parent: bpy.types.Object,
) -> None:
    """Create a classic regional timber & iron station lamp post with warm yellow lantern."""
    box_z(f"{name}_StoneBase", 0.38, 0.38, z_plat, z_plat + 0.42, x=x, y=y, material=pal["stone_light"], parent=parent, bevel=0.015)
    core.make_cylinder(
        f"{name}_Post",
        radius=0.085,
        depth=2.18,
        vertices=10,
        location=(x, y, z_plat + 0.42 + 1.09),
        material=pal["timber_dark"],
        parent=parent,
        bevel=0.0,
        smooth=True,
    )
    core.make_box(
        f"{name}_NeckCollar",
        size=(0.24, 0.24, 0.10),
        location=(x, y, z_plat + 2.58),
        material=pal["iron_dark"],
        parent=parent,
        bevel=0.0,
    )
    core.make_cylinder(
        f"{name}_LanternGlow",
        radius=0.16,
        depth=0.34,
        vertices=10,
        location=(x, y, z_plat + 2.80),
        material=pal["lamp_glow"],
        parent=parent,
        bevel=0.0,
        smooth=True,
    )
    for dx, dy in ((-0.15, -0.15), (0.15, -0.15), (0.15, 0.15), (-0.15, 0.15)):
        core.make_box(
            f"{name}_CageStrut_{dx}_{dy}",
            size=(0.032, 0.032, 0.36),
            location=(x + dx, y + dy, z_plat + 2.80),
            material=pal["iron_dark"],
            parent=parent,
            bevel=0.0,
        )
    core.make_cone(
        f"{name}_Hood",
        radius1=0.28,
        radius2=0.05,
        depth=0.22,
        vertices=10,
        location=(x, y, z_plat + 3.06),
        material=pal["iron_dark"],
        parent=parent,
    )
    fin = core.make_icosphere(
        f"{name}_Finial",
        radius=0.055,
        subdivisions=1,
        location=(x, y, z_plat + 3.20),
        material=pal["brass_aged"],
        parent=parent,
    )
    core.set_shading(fin, smooth=True)


def add_wall_lantern(
    name: str,
    x: float,
    y: float,
    z: float,
    pal: dict[str, bpy.types.Material],
    parent: bpy.types.Object,
) -> None:
    core.make_box(
        f"{name}_Arm",
        size=(0.08, 0.24, 0.08),
        location=(x, y - 0.10, z + 0.14),
        material=pal["iron_dark"],
        parent=parent,
        bevel=0.0,
    )
    core.make_cylinder(
        f"{name}_Glow",
        radius=0.11,
        depth=0.24,
        vertices=10,
        location=(x, y - 0.20, z - 0.02),
        material=pal["lamp_glow"],
        parent=parent,
        bevel=0.0,
        smooth=True,
    )
    core.make_cone(
        f"{name}_Cap",
        radius1=0.17,
        radius2=0.04,
        depth=0.14,
        vertices=10,
        location=(x, y - 0.20, z + 0.14),
        material=pal["iron_dark"],
        parent=parent,
    )


def compute_bounds(root_obj: bpy.types.Object) -> tuple[list[float], list[float]]:
    bpy.context.view_layer.update()
    mins = [math.inf, math.inf, math.inf]
    maxs = [-math.inf, -math.inf, -math.inf]

    def _visit(o: bpy.types.Object):
        if o.type == "MESH" and o.data:
            mw = o.matrix_world
            for v in o.data.vertices:
                w = mw @ v.co
                mins[0] = min(mins[0], w.x)
                mins[1] = min(mins[1], w.y)
                mins[2] = min(mins[2], w.z)
                maxs[0] = max(maxs[0], w.x)
                maxs[1] = max(maxs[1], w.y)
                maxs[2] = max(maxs[2], w.z)
        for ch in o.children:
            _visit(ch)

    _visit(root_obj)
    return [round(v, 4) for v in mins], [round(v, 4) for v in maxs]


# ---------------------------------------------------------------------------
# Main Station Assembly: station_world_timber_halt
# ---------------------------------------------------------------------------


def build_station_world_timber_halt() -> bpy.types.Object:
    core.reset_scene()
    pal = build_palette()
    root = core.create_empty("station_world_timber_halt")

    plat_w, plat_d = 12.6, 5.5  # Track along X, platform faces -Y
    plat_top = 0.56

    # 1. Deep ashlar stone foundation plinth strictly down to z = -2.00 m
    box_z("Plinth_SubBase", plat_w - 0.14, plat_d - 0.14, -2.00, -0.05, material=pal["stone_dark"], parent=root, bevel=0.03)
    box_z("Plinth_WaterTable", plat_w + 0.04, plat_d + 0.04, -0.08, 0.06, material=pal["stone_mid"], parent=root, bevel=0.02)
    box_z("Platform_AshlarWall", plat_w - 0.10, plat_d - 0.10, 0.04, 0.48, material=pal["stone_mid"], parent=root, bevel=0.02)
    box_z("Platform_CopingDeck", plat_w, plat_d, 0.48, plat_top, material=pal["stone_light"], parent=root, bevel=0.018)

    # Front trackside buttress piers anchoring down to z = -2.00 m for crisp vertical masonry depth
    for px in (-5.95, -3.55, -1.35, 0.85, 3.05, 5.95):
        box_z(
            f"Plinth_Pier_{px:.2f}",
            0.52,
            0.28,
            -2.00,
            0.52,
            x=px,
            y=-plat_d * 0.5 + 0.02,
            material=pal["stone_dark"],
            parent=root,
            bevel=0.0,
        )

    # Neutral sandstone safety strip along trackside edge (-Y)
    box_z(
        "Platform_SafetyCurb",
        plat_w - 0.40,
        0.16,
        plat_top - 0.01,
        plat_top + 0.012,
        x=0.0,
        y=-plat_d * 0.5 + 0.28,
        material=pal["stone_curb"],
        parent=root,
        bevel=0.0,
    )

    # Watertight 3-step stone stairs at West (-X) and East (+X) resting on deep stone cheek plinths
    for sx, stag in ((-1.0, "W"), (1.0, "E")):
        cx = sx * (plat_w * 0.5 + 0.42)
        box_z(f"Stair_CheekPlinth_{stag}", 0.96, 1.96, -2.00, 0.02, x=cx, y=-0.90, material=pal["stone_dark"], parent=root, bevel=0.015)
        x_edge = sx * (plat_w * 0.5 - 0.02)
        x_out = sx * (plat_w * 0.5 + 0.88)
        build_stair_flight_mesh(
            f"Platform_Stairs_{stag}",
            x_outer=x_out,
            x_inner=x_edge,
            y_center=-0.90,
            width_y=1.66,
            z_top=plat_top - 0.02,
            steps=3,
            material=pal["stone_light"],
            parent=root,
        )
        # Side wrought-iron stair safety rails placed cleanly outside tread edges with top & bottom posts
        for ry, rtag in ((-1.80, "Front"), (0.00, "Back")):
            core.make_cylinder(
                f"Stair_PostLo_{stag}_{rtag}",
                radius=0.028,
                depth=0.92,
                vertices=8,
                location=(x_out - sx * 0.06, ry, 0.46),
                material=pal["iron_dark"],
                parent=root,
                bevel=0.0,
                smooth=True,
            )
            core.make_cylinder(
                f"Stair_PostHi_{stag}_{rtag}",
                radius=0.028,
                depth=0.88,
                vertices=8,
                location=(x_edge + sx * 0.02, ry, plat_top + 0.44),
                material=pal["iron_dark"],
                parent=root,
                bevel=0.0,
                smooth=True,
            )
            add_diagonal_brace(
                f"Stair_Rail_{stag}_{rtag}",
                (x_out - sx * 0.06, ry, 0.90),
                (x_edge + sx * 0.02, ry, plat_top + 0.86),
                0.042,
                pal["iron_dark"],
                root,
            )

    # 2. Enclosed Ticket & Waiting Hall (x in [-1.25, +4.35], y in [-0.15, +2.65])
    hx0, hx1 = -1.25, 4.35
    hx_mid = 0.5 * (hx0 + hx1)
    hw = hx1 - hx0
    hy_front, hy_back = -0.15, 2.65
    hy_mid = 0.5 * (hy_front + hy_back)
    hd = hy_back - hy_front

    box_z("Hall_StoneWainscot", hw + 0.12, hd + 0.12, plat_top, 1.38, x=hx_mid, y=hy_mid, material=pal["stone_dark"], parent=root, bevel=0.02)
    box_z("Hall_PlasterWalls", hw, hd, 1.38, 3.62, x=hx_mid, y=hy_mid, material=pal["plaster_warm"], parent=root, bevel=0.015)

    for px in (hx0 + 0.04, 0.85, 2.65, hx1 - 0.04):
        for py, ptag in ((hy_front - 0.01, "F"), (hy_back + 0.01, "B")):
            box_z(f"Hall_WallPost_{ptag}_{px:.1f}", 0.16, 0.14, plat_top, 3.64, x=px, y=py, material=pal["timber_dark"], parent=root, bevel=0.0)
    for bz in (1.38, 2.75, 3.55):
        box_z(f"Hall_BeltBeam_{bz:.2f}", hw + 0.16, hd + 0.16, bz - 0.07, bz + 0.07, x=hx_mid, y=hy_mid, material=pal["timber_dark"], parent=root, bevel=0.0)

    box_z("Hall_ChimneyShaft", 0.68, 0.68, 3.45, 5.88, x=3.15, y=2.10, material=pal["stone_mid"], parent=root, bevel=0.018)
    box_z("Hall_ChimneyCrown", 0.84, 0.84, 5.86, 6.02, x=3.15, y=2.10, material=pal["stone_light"], parent=root, bevel=0.018)

    box_z("Hall_DoorSurround", 1.24, 0.16, plat_top, 2.76, x=-0.15, y=hy_front - 0.03, material=pal["timber_dark"], parent=root, bevel=0.0)
    box_z("Hall_DoorPlanks", 1.02, 0.10, plat_top + 0.02, 1.78, x=-0.15, y=hy_front - 0.01, material=pal["timber_warm"], parent=root, bevel=0.0)
    add_framed_window("Hall_DoorUpperGlass", -0.15, hy_front - 0.03, 2.24, 0.90, 0.78, "-Y", pal["timber_warm"], pal["window_glow"], pal["stone_light"], root, bars_v=1, bars_h=0)
    add_framed_window("Hall_TicketWindow", 1.75, hy_front, 2.02, 1.38, 1.12, "-Y", pal["timber_dark"], pal["window_glow"], pal["timber_warm"], root, bars_v=2, bars_h=1)
    box_z("Hall_TicketShelf", 1.56, 0.34, 1.34, 1.44, x=1.75, y=hy_front - 0.15, material=pal["timber_plank"], parent=root, bevel=0.0)
    add_framed_window("Hall_OfficeWindowE", 3.50, hy_front, 2.02, 1.05, 1.10, "-Y", pal["timber_dark"], pal["window_glow"], pal["stone_light"], root, bars_v=1, bars_h=1)
    add_framed_window("Hall_SideWindowE", hx1, hy_mid + 0.25, 2.15, 1.10, 1.06, "+X", pal["timber_dark"], pal["window_glow"], pal["stone_light"], root, bars_v=1, bars_h=1)
    add_framed_window("Hall_RearWindowA", 0.35, hy_back, 2.10, 1.18, 1.05, "+Y", pal["timber_dark"], pal["window_glow"], pal["stone_light"], root, bars_v=1, bars_h=1)
    add_framed_window("Hall_RearWindowB", 2.95, hy_back, 2.10, 1.18, 1.05, "+Y", pal["timber_dark"], pal["window_glow"], pal["stone_light"], root, bars_v=1, bars_h=1)

    # 3. Open Covered Waiting Pavilion (x in [-5.05, -1.25], y in [-1.95, +2.35])
    box_z("Pavilion_RearDwarfWall", 3.85, 0.36, plat_top, 1.24, x=-3.15, y=2.25, material=pal["stone_mid"], parent=root, bevel=0.015)
    box_z("Pavilion_RearCoping", 3.92, 0.42, 1.24, 1.34, x=-3.15, y=2.25, material=pal["stone_light"], parent=root, bevel=0.0)
    box_z("Pavilion_RearTopRail", 3.72, 0.14, 1.72, 1.84, x=-3.15, y=2.25, material=pal["timber_dark"], parent=root, bevel=0.0)
    for b_i in range(9):
        bx = -4.78 + b_i * 0.41
        box_z(f"Pavilion_RearBaluster_{b_i}", 0.08, 0.08, 1.32, 1.74, x=bx, y=2.25, material=pal["timber_warm"], parent=root, bevel=0.0)

    box_z("Pavilion_WestDwarfWall", 0.36, 4.15, plat_top, 1.24, x=-4.95, y=0.25, material=pal["stone_mid"], parent=root, bevel=0.015)
    box_z("Pavilion_WestCoping", 0.42, 4.22, 1.24, 1.34, x=-4.95, y=0.25, material=pal["stone_light"], parent=root, bevel=0.0)
    box_z("Pavilion_WestTopRail", 0.14, 4.02, 1.72, 1.84, x=-4.95, y=0.25, material=pal["timber_dark"], parent=root, bevel=0.0)
    for w_i in range(7):
        wy = -1.45 + w_i * 0.56
        box_z(f"Pavilion_WestBaluster_{w_i}", 0.08, 0.08, 1.32, 1.74, x=-4.95, y=wy, material=pal["timber_warm"], parent=root, bevel=0.0)

    # 4. Timber Columns on Stone Plinth Bases + Veranda Header Beam + Diagonal Knee Braces
    veranda_y = -1.92
    eaves_header_z = 3.04
    rear_plate_z = 3.45
    front_cols = (-4.95, -3.10, -1.25, 0.85, 2.65, 4.35)
    rear_pav_cols = (-4.95, -3.10)

    def _add_column_assembly(tag: str, cx: float, cy: float, top_z: float, braces_x: bool = True):
        box_z(f"ColPlinth_{tag}", 0.36, 0.36, plat_top, plat_top + 0.34, x=cx, y=cy, material=pal["stone_light"], parent=root, bevel=0.015)
        box_z(f"ColShaft_{tag}", 0.21, 0.21, plat_top + 0.34, top_z, x=cx, y=cy, material=pal["timber_warm"], parent=root, bevel=0.012)
        box_z(f"ColCapital_{tag}", 0.30, 0.30, top_z - 0.14, top_z + 0.02, x=cx, y=cy, material=pal["timber_dark"], parent=root, bevel=0.0)
        if braces_x:
            for side, btag in ((-1.0, "L"), (1.0, "R")):
                if cx + side * 0.65 < -5.35 or cx + side * 0.65 > 4.75:
                    continue
                add_diagonal_brace(
                    f"ColBrace_{tag}_{btag}",
                    (cx + side * 0.04, cy, top_z - 0.68),
                    (cx + side * 0.68, cy, top_z - 0.04),
                    0.105,
                    pal["timber_dark"],
                    root,
                )

    for cx in front_cols:
        _add_column_assembly(f"F_{cx:.2f}", cx, veranda_y, eaves_header_z, braces_x=True)
    for rx in rear_pav_cols:
        _add_column_assembly(f"R_{rx:.2f}", rx, 2.25, rear_plate_z, braces_x=True)

    box_z("Veranda_HeaderBeam", 9.65, 0.24, eaves_header_z, eaves_header_z + 0.20, x=-0.30, y=veranda_y, material=pal["timber_dark"], parent=root, bevel=0.0)
    box_z("Pavilion_RearPlate", 3.95, 0.22, rear_plate_z, rear_plate_z + 0.19, x=-3.15, y=2.25, material=pal["timber_dark"], parent=root, bevel=0.0)
    for tx in (-4.95, -3.10, -1.25):
        box_z(f"Pavilion_TieBeam_{tx:.2f}", 0.18, 4.35, eaves_header_z + 0.02, eaves_header_z + 0.22, x=tx, y=0.16, material=pal["timber_dark"], parent=root, bevel=0.0)
        add_diagonal_brace(
            f"Veranda_TieBrace_{tx:.2f}",
            (tx, veranda_y + 0.04, eaves_header_z - 0.58),
            (tx, veranda_y + 0.68, eaves_header_z + 0.04),
            0.10,
            pal["timber_dark"],
            root,
        )

    # 5. Sweeping Overhanging Sheltering Timber & Slate-Tile Roof
    build_asymmetric_roof_and_rafters(
        name_prefix="StationRoof",
        x0=-5.48,
        x1=4.95,
        y_front=-2.48,
        y_ridge=1.20,
        y_back=3.24,
        z_front=2.92,
        z_ridge=5.42,
        z_back=3.28,
        thickness=0.13,
        pal=pal,
        parent=root,
    )

    # 6. Three Wooden Waiting Benches
    add_wooden_bench("Bench_PavilionWest", -3.95, 0.72, plat_top, length=1.78, yaw=0.0, pal=pal, parent=root)
    add_wooden_bench("Bench_PavilionEast", -2.10, 0.72, plat_top, length=1.78, yaw=0.0, pal=pal, parent=root)
    add_wooden_bench("Bench_HallVeranda", 2.65, -0.78, plat_top, length=1.64, yaw=0.0, pal=pal, parent=root)

    # 7. Warm Yellow Station Lamps (3 visible hanging veranda pendants, 2 platform posts clear of roof, 1 door sconce)
    add_pendant_lantern("Pendant_PavilionW", -4.02, -1.48, 3.55, 1.05, pal, root)
    add_pendant_lantern("Pendant_DoorBay", -0.18, -1.48, 3.55, 1.05, pal, root)
    add_pendant_lantern("Pendant_TicketVeranda", 1.75, -1.48, 3.55, 1.05, pal, root)

    add_platform_lamp_post("LampPost_West", -5.96, -2.18, plat_top, pal, root)
    add_platform_lamp_post("LampPost_East", 5.75, -2.18, plat_top, pal, root)

    add_wall_lantern("Door_SconceLantern", 0.56, hy_front - 0.04, 2.42, pal, root)

    # 8. Culturally Neutral Hanging Timber Signboard centered cleanly in bay between -3.10 and -1.25 columns
    sign_x = -2.18
    box_z("Sign_Frame", 1.44, 0.11, 2.42, 2.94, x=sign_x, y=veranda_y, material=pal["timber_dark"], parent=root, bevel=0.01)
    box_z("Sign_Plaque", 1.28, 0.13, 2.48, 2.88, x=sign_x, y=veranda_y, material=pal["sign_board"], parent=root, bevel=0.0)
    for sx in (-0.52, 0.52):
        core.make_cylinder(
            f"Sign_Hanger_{sx:.1f}",
            radius=0.022,
            depth=0.20,
            vertices=8,
            location=(sign_x + sx, veranda_y, 2.99),
            material=pal["iron_dark"],
            parent=root,
            bevel=0.0,
            smooth=True,
        )

    # East veranda wooden freight crate & iron-strapped luggage trunk
    box_z("Freight_CrateMain", 0.78, 0.62, plat_top, plat_top + 0.58, x=3.92, y=-0.76, material=pal["timber_plank"], parent=root, bevel=0.012)
    box_z("Freight_TrunkTop", 0.58, 0.42, plat_top + 0.58, plat_top + 0.94, x=3.96, y=-0.78, material=pal["timber_warm"], parent=root, bevel=0.01)
    box_z("Freight_TrunkStrapL", 0.06, 0.44, plat_top + 0.58, plat_top + 0.95, x=3.80, y=-0.78, material=pal["iron_dark"], parent=root, bevel=0.0)
    box_z("Freight_TrunkStrapR", 0.06, 0.44, plat_top + 0.58, plat_top + 0.95, x=4.12, y=-0.78, material=pal["iron_dark"], parent=root, bevel=0.0)

    return root


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Build neutral World Tour timber railway halt GLB.")
    default_out = Path(__file__).resolve().parents[1]
    parser.add_argument("--out-dir", type=str, default=str(default_out), help="Output models directory (contains glb/).")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    glb_path = out_dir / "glb" / "station_world_timber_halt.glb"

    root = build_station_world_timber_halt()
    bbox_min, bbox_max = compute_bounds(root)
    meta = core.export_asset(
        root_obj=root,
        glb_path=glb_path,
        blend_path=None,
    )
    meta["slug"] = "station_world_timber_halt"
    meta["bbox_min"] = bbox_min
    meta["bbox_max"] = bbox_max
    meta["dimensions_m"] = [round(bbox_max[i] - bbox_min[i], 3) for i in range(3)]
    meta["glb_bytes"] = glb_path.stat().st_size if glb_path.exists() else 0
    print(json.dumps({"asset": meta}, indent=2))


if __name__ == "__main__":
    main()
