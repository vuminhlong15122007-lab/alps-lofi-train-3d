#!/usr/bin/env python3
"""Core v5.0 High-Detail Blender 4.2 Builder for 7 Americas & Egypt Landmarks & Props.

Rebuilds and exports high-detail multi-material `.glb` assets into `models/glb/`
without modifying `models/builders/world_landmarks_builder.py`:
  1. landmark_inca_terrace_ruin.glb
  2. landmark_butte_mesa.glb
  3. landmark_pyramid_giza.glb
  4. landmark_desert_kasbah.glb
  5. prop_desert_station_arch.glb
  6. prop_felucca_sailboat.glb
  7. landmark_waterfall_cascade.glb
"""
from __future__ import annotations

import json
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
    roughness: float = 0.80,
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


def _det_hash(i: int, seed: int = 17) -> float:
    x = math.sin((i + 1) * 12.9898 + seed * 78.233) * 43758.5453123
    return x - math.floor(x)


def _link_obj(
    name: str,
    bm: bmesh.types.BMesh,
    material: bpy.types.Material,
    parent: bpy.types.Object,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    smooth: bool = False,
) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        f.smooth = smooth
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = Euler(rotation, "XYZ")
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    assign_material(obj, material)
    set_shading(obj, smooth=smooth)
    return obj


def _compute_world_bbox(root: bpy.types.Object) -> tuple[list[float], list[float], list[float]]:
    bpy.context.view_layer.update()
    inf = 1e9
    bmin = [inf, inf, inf]
    bmax = [-inf, -inf, -inf]

    def _walk(o: bpy.types.Object):
        if o.type == "MESH" and o.data:
            mw = o.matrix_world
            for corner in o.bound_box:
                wc = mw @ Vector(corner)
                for ax in range(3):
                    bmin[ax] = min(bmin[ax], float(wc[ax]))
                    bmax[ax] = max(bmax[ax], float(wc[ax]))
        for ch in o.children:
            _walk(ch)

    _walk(root)
    return (
        [round(v, 3) for v in bmin],
        [round(v, 3) for v in bmax],
        [round(bmax[i] - bmin[i], 3) for i in range(3)],
    )


def _export_glb(root: bpy.types.Object, slug: str, smooth_prefixes: tuple[str, ...] = ()) -> dict:
    for obj in bpy.data.objects:
        if obj.type == "MESH" and any(obj.name.startswith(p) for p in smooth_prefixes):
            set_shading(obj, smooth=True)
    GLB_DIR.mkdir(parents=True, exist_ok=True)
    info = export_asset(root, glb_path=GLB_DIR / f"{slug}.glb", blend_path=None)
    bmin, bmax, dims = _compute_world_bbox(root)
    info.update(
        {
            "slug": slug,
            "bbox_min": bmin,
            "bbox_max": bmax,
            "dimensions_m": dims,
        }
    )
    return info


# ---------------------------------------------------------------------------
# Shared Architectural & Geological BMesh Primitives
# ---------------------------------------------------------------------------


def make_battered_box(
    name: str,
    bot_size: tuple[float, float],
    top_size: tuple[float, float],
    height: float,
    location: tuple[float, float, float],
    material: bpy.types.Material,
    parent: bpy.types.Object,
    bevel: float = 0.03,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    """Create a tapered rectangular prism (origin at bottom center)."""
    bw, bd = bot_size[0] * 0.5, bot_size[1] * 0.5
    tw, td = top_size[0] * 0.5, top_size[1] * 0.5
    bm = bmesh.new()
    v0 = bm.verts.new((-bw, -bd, 0.0))
    v1 = bm.verts.new((bw, -bd, 0.0))
    v2 = bm.verts.new((bw, bd, 0.0))
    v3 = bm.verts.new((-bw, bd, 0.0))
    v4 = bm.verts.new((-tw, -td, height))
    v5 = bm.verts.new((tw, -td, height))
    v6 = bm.verts.new((tw, td, height))
    v7 = bm.verts.new((-tw, td, height))
    bm.faces.new((v3, v2, v1, v0))
    bm.faces.new((v4, v5, v6, v7))
    bm.faces.new((v0, v1, v5, v4))
    bm.faces.new((v1, v2, v6, v5))
    bm.faces.new((v2, v3, v7, v6))
    bm.faces.new((v3, v0, v4, v7))
    if bevel > 0.0:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=min(bevel, height * 0.18, min(tw, td) * 0.25),
            segments=1,
            affect="EDGES",
        )
    return _link_obj(name, bm, material, parent, location=location, rotation=rotation, smooth=False)


def make_fluted_rock_tier(
    name: str,
    rings: list[tuple[float, float]],
    n_sides: int,
    seed_val: int,
    mat: bpy.types.Material,
    parent: bpy.types.Object,
    xy_offset: tuple[float, float] = (0.0, 0.0),
    stretch: tuple[float, float] = (1.0, 1.0),
    flute_amp: float = 0.18,
    gully_count: int = 5,
    cap_top: bool = True,
    cap_bottom: bool = True,
) -> bpy.types.Object:
    """Create a multi-ring faceted rock/mesa/foundation volume with angular gullies & ribs."""
    bm = bmesh.new()
    ox, oy = xy_offset
    sx, sy = stretch
    ring_verts: list[list[bmesh.types.BMVert]] = []
    for ri, (rz, r_base) in enumerate(rings):
        row: list[bmesh.types.BMVert] = []
        for i in range(n_sides):
            ang = (i / float(n_sides)) * math.tau
            ridge = (
                0.50 * math.sin(ang * 3.0 + seed_val * 0.7)
                + 0.40 * math.cos(ang * 5.0 - seed_val * 1.15)
                + 0.35 * math.sin(ang * gully_count + rz * 0.14)
            )
            gully = abs(math.sin(ang * max(2, gully_count) * 0.5 + seed_val * 0.37)) ** 2.1
            jitter = (_det_hash(ri * n_sides + i, seed_val) - 0.5) * 0.14
            rr = max(0.25, r_base * (1.0 + flute_amp * (ridge - 0.35 * gully) + jitter))
            z_jit = (_det_hash(ri * 73 + i, seed_val + 9) - 0.5) * 0.22 if 0 < ri < len(rings) - 1 else 0.0
            row.append(
                bm.verts.new((ox + math.cos(ang) * rr * sx, oy + math.sin(ang) * rr * sy, rz + z_jit))
            )
        ring_verts.append(row)

    for k in range(len(ring_verts) - 1):
        r0 = ring_verts[k]
        r1 = ring_verts[k + 1]
        for i in range(n_sides):
            ni = (i + 1) % n_sides
            bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
    if cap_top:
        bm.faces.new(ring_verts[-1])
    if cap_bottom:
        bm.faces.new(list(reversed(ring_verts[0])))
    return _link_obj(name, bm, mat, parent, smooth=False)


def make_moorish_arch(
    name: str,
    span_w: float,
    total_h: float,
    spring_h: float,
    depth: float,
    arch_thick: float,
    location: tuple[float, float, float],
    material: bpy.types.Material,
    parent: bpy.types.Object,
    pointed: float = 0.26,
    horseshoe: float = 0.14,
    segments: int = 16,
) -> bpy.types.Object:
    """Create a 3D Arabian pointed/horseshoe arch frame facing -Y (in X-Z plane, extruded along Y)."""
    hw_in = span_w * 0.5
    hw_out = hw_in + arch_thick
    top_z = total_h + arch_thick * 0.72
    hy = depth * 0.5

    # Both inner_pts and spandrel_outer strictly progress LEFT (-X) -> RIGHT (+X) so quads never twist!
    inner_pts: list[tuple[float, float]] = [(-hw_in, 0.0)]
    arch_rise = max(0.25, total_h - spring_h)

    for i in range(segments + 1):
        t = i / float(segments)  # 0 (left) -> 1 (right)
        ang = math.pi * (1.0 - t)  # pi (left, cos=-1) -> 0 (right, cos=+1)
        pinch = 1.0 + horseshoe * (math.sin(ang) ** 1.35)
        ix = math.cos(ang) * hw_in * pinch  # -hw_in (t=0) -> +hw_in (t=1)
        center_w = 1.0 - abs(2.0 * t - 1.0)
        iz = spring_h + math.sin(ang) * (arch_rise * (1.0 - pointed * 0.42)) + pointed * arch_rise * (center_w ** 1.55)
        inner_pts.append((ix, iz))
    inner_pts.append((hw_in, 0.0))

    # Build matching outer spandrel outline going strictly LEFT (-X) -> RIGHT (+X)
    spandrel_outer: list[tuple[float, float]] = [(-hw_out, 0.0)]
    n_arc = segments + 1
    for i in range(n_arc):
        t = i / float(max(1, n_arc - 1))
        spandrel_outer.append((-hw_out + t * (2.0 * hw_out), top_z))
    spandrel_outer.append((hw_out, 0.0))

    assert len(inner_pts) == len(spandrel_outer), f"{len(inner_pts)} != {len(spandrel_outer)}"

    bm = bmesh.new()
    front_in = [bm.verts.new((px, -hy, pz)) for px, pz in inner_pts]
    back_in = [bm.verts.new((px, hy, pz)) for px, pz in inner_pts]
    front_out = [bm.verts.new((px, -hy, pz)) for px, pz in spandrel_outer]
    back_out = [bm.verts.new((px, hy, pz)) for px, pz in spandrel_outer]

    n_pts = len(inner_pts)
    for i in range(n_pts - 1):
        bm.faces.new((front_in[i], front_in[i + 1], front_out[i + 1], front_out[i]))
        bm.faces.new((back_out[i], back_out[i + 1], back_in[i + 1], back_in[i]))
        bm.faces.new((front_in[i], back_in[i], back_in[i + 1], front_in[i + 1]))
        bm.faces.new((front_out[i], front_out[i + 1], back_out[i + 1], back_out[i]))

    bm.faces.new((front_in[0], front_out[0], back_out[0], back_in[0]))
    bm.faces.new((front_out[-1], front_in[-1], back_in[-1], back_out[-1]))

    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=min(0.015, depth * 0.08), segments=1, affect="EDGES")
    return _link_obj(name, bm, material, parent, location=location, smooth=False)


def make_trapezoid_opening(
    name: str,
    bot_w: float,
    top_w: float,
    height: float,
    jamb_thick: float,
    depth: float,
    location: tuple[float, float, float],
    frame_mat: bpy.types.Material,
    recess_mat: bpy.types.Material,
    parent: bpy.types.Object,
) -> None:
    """Create an authentic Inca trapezoidal doorway/window with battered jambs, heavy lintel & recessed dark interior."""
    hb = bot_w * 0.5
    ht = top_w * 0.5
    jt = jamb_thick
    hy = depth * 0.5
    bm = bmesh.new()

    for side in (-1.0, 1.0):
        x_in_b = side * hb
        x_in_t = side * ht
        x_out_b = side * (hb + jt)
        x_out_t = side * (ht + jt * 0.92)
        pts = [
            (min(x_in_b, x_out_b), 0.0),
            (max(x_in_b, x_out_b), 0.0),
            (max(x_in_t, x_out_t), height),
            (min(x_in_t, x_out_t), height),
        ]
        f_v = [bm.verts.new((px, -hy, pz)) for px, pz in pts]
        b_v = [bm.verts.new((px, hy, pz)) for px, pz in pts]
        bm.faces.new(f_v)
        bm.faces.new(list(reversed(b_v)))
        for k in range(4):
            nk = (k + 1) % 4
            bm.faces.new((f_v[k], b_v[k], b_v[nk], f_v[nk]))

    lw = ht + jt * 1.15
    lh = jt * 1.25
    l_pts = [(-lw, height), (lw, height), (lw * 0.96, height + lh), (-lw * 0.96, height + lh)]
    lf = [bm.verts.new((px, -hy * 1.08, pz)) for px, pz in l_pts]
    lb = [bm.verts.new((px, hy * 1.08, pz)) for px, pz in l_pts]
    bm.faces.new(lf)
    bm.faces.new(list(reversed(lb)))
    for k in range(4):
        nk = (k + 1) % 4
        bm.faces.new((lf[k], lb[k], lb[nk], lf[nk]))

    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.018, segments=1, affect="EDGES")
    _link_obj(f"{name}_Frame", bm, frame_mat, parent, location=location, smooth=False)

    bm_r = bmesh.new()
    r_pts = [(-hb * 0.98, 0.0), (hb * 0.98, 0.0), (ht * 0.98, height), (-ht * 0.98, height)]
    rf = [bm_r.verts.new((px, -hy * 0.15, pz)) for px, pz in r_pts]
    rb = [bm_r.verts.new((px, hy * 0.95, pz)) for px, pz in r_pts]
    bm_r.faces.new(rf)
    bm_r.faces.new(list(reversed(rb)))
    for k in range(4):
        nk = (k + 1) % 4
        bm_r.faces.new((rf[k], rb[k], rb[nk], rf[nk]))
    _link_obj(f"{name}_Recess", bm_r, recess_mat, parent, location=location, smooth=False)


def add_fitted_stone_courses(
    name: str,
    bot_size: tuple[float, float],
    top_size: tuple[float, float],
    height: float,
    z_base: float,
    xy_center: tuple[float, float],
    n_courses: int,
    mats: list[bpy.types.Material],
    parent: bpy.types.Object,
    seed: int = 11,
    skip_front_door_w: float = 0.0,
    block_width_target: float = 0.85,
) -> None:
    """Build staggered polygonal-feel Inca stone courses around a battered rectangular terrace or wall."""
    bms = [bmesh.new() for _ in mats]
    cx, cy = xy_center
    course_h = height / float(n_courses)

    def _add_block(bm: bmesh.types.BMesh, p0: Vector, p1: Vector, p2: Vector, p3: Vector, z0: float, z1: float, thick: float, out_n: Vector):
        q0 = p0 + out_n * thick
        q1 = p1 + out_n * thick
        q2 = p2 + out_n * thick
        q3 = p3 + out_n * thick
        vb = [
            bm.verts.new((p0.x, p0.y, z0)),
            bm.verts.new((p1.x, p1.y, z0)),
            bm.verts.new((q1.x, q1.y, z0)),
            bm.verts.new((q0.x, q0.y, z0)),
            bm.verts.new((p3.x, p3.y, z1)),
            bm.verts.new((p2.x, p2.y, z1)),
            bm.verts.new((q2.x, q2.y, z1)),
            bm.verts.new((q3.x, q3.y, z1)),
        ]
        bm.faces.new((vb[3], vb[2], vb[1], vb[0]))
        bm.faces.new((vb[4], vb[5], vb[6], vb[7]))
        bm.faces.new((vb[0], vb[1], vb[5], vb[4]))
        bm.faces.new((vb[1], vb[2], vb[6], vb[5]))
        bm.faces.new((vb[2], vb[3], vb[7], vb[6]))
        bm.faces.new((vb[3], vb[0], vb[4], vb[7]))

    for ci in range(n_courses):
        t0 = ci / float(n_courses)
        t1 = (ci + 1) / float(n_courses)
        z0 = z_base + ci * course_h + 0.015
        z1 = z_base + (ci + 1) * course_h - 0.015
        w0 = (bot_size[0] + (top_size[0] - bot_size[0]) * t0) * 0.5
        d0 = (bot_size[1] + (top_size[1] - bot_size[1]) * t0) * 0.5
        w1 = (bot_size[0] + (top_size[0] - bot_size[0]) * t1) * 0.5
        d1 = (bot_size[1] + (top_size[1] - bot_size[1]) * t1) * 0.5

        sides = [
            ((-w0, -d0), (w0, -d0), (-w1, -d1), (w1, -d1), Vector((0.0, -1.0, 0.0)), True),
            ((w0, -d0), (w0, d0), (w1, -d1), (w1, d1), Vector((1.0, 0.0, 0.0)), False),
            ((w0, d0), (-w0, d0), (w1, d1), (-w1, d1), Vector((0.0, 1.0, 0.0)), False),
            ((-w0, d0), (-w0, -d0), (-w1, d1), (-w1, -d1), Vector((-1.0, 0.0, 0.0)), False),
        ]
        for si, (a0, b0, a1, b1, out_n, is_front) in enumerate(sides):
            span = math.hypot(b0[0] - a0[0], b0[1] - a0[1])
            n_blocks = max(3, int(round(span / block_width_target)))
            stagger = 0.35 / n_blocks if (ci % 2 == 1) else 0.0
            for bi in range(n_blocks):
                u0 = max(0.0, bi / float(n_blocks) - (stagger if bi > 0 else 0.0)) + 0.008
                u1 = min(1.0, (bi + 1) / float(n_blocks) - (stagger if bi < n_blocks - 1 else 0.0)) - 0.008
                if u1 <= u0 + 0.02:
                    continue
                if is_front and skip_front_door_w > 0.0:
                    xm = cx + a0[0] + (b0[0] - a0[0]) * ((u0 + u1) * 0.5)
                    if abs(xm - cx) < skip_front_door_w * 0.55:
                        continue
                p0 = Vector((cx + a0[0] + (b0[0] - a0[0]) * u0, cy + a0[1] + (b0[1] - a0[1]) * u0, 0.0))
                p1 = Vector((cx + a0[0] + (b0[0] - a0[0]) * u1, cy + a0[1] + (b0[1] - a0[1]) * u1, 0.0))
                p3 = Vector((cx + a1[0] + (b1[0] - a1[0]) * u0, cy + a1[1] + (b1[1] - a1[1]) * u0, 0.0))
                p2 = Vector((cx + a1[0] + (b1[0] - a1[0]) * u1, cy + a1[1] + (b1[1] - a1[1]) * u1, 0.0))
                h_rnd = _det_hash(ci * 97 + si * 31 + bi, seed)
                thick = 0.08 + h_rnd * 0.11
                mi = int(h_rnd * len(mats)) % len(mats)
                _add_block(bms[mi], p0, p1, p2, p3, z0, z1, thick, out_n)

    for mi, bm in enumerate(bms):
        if len(bm.verts) > 0:
            _link_obj(f"{name}_Courses_{mi}", bm, mats[mi], parent, smooth=False)
        else:
            bm.free()


# ---------------------------------------------------------------------------
# 1. Peru Andes: Machu Picchu Terraces, Trapezoidal Temple & Deep Stepped Foundation
# ---------------------------------------------------------------------------


def build_landmark_inca_terrace_ruin():
    reset_scene()
    root = create_empty("landmark_inca_terrace_ruin")

    # Core v5.0 Andes weathered dark grey granite (#6B6B64) deep foundation + upper terrace ashlar
    andes_base = mat_hex("AndesBedrockDark", "#6B6B64", 0.93)
    andes_shadow = mat_hex("AndesCreviceStone", "#54554E", 0.94)
    andes_ledge = mat_hex("AndesLedgeRock", "#787870", 0.92)
    ashlar_a = mat_hex("IncaGraniteA", "#8B887C", 0.88)
    ashlar_b = mat_hex("IncaGraniteB", "#7B786D", 0.89)
    ashlar_c = mat_hex("IncaGraniteC", "#989487", 0.87)
    mortar_dark = mat_hex("IncaShadowCore", "#4A4A43", 0.93)
    turf_main = mat_hex("AndesTerraceTurf", "#466E3A", 0.89)
    turf_moss = mat_hex("AndesMossEdge", "#567D44", 0.90)
    thatch_a = mat_hex("IncaThatchMid", "#9E824C", 0.89)
    thatch_b = mat_hex("IncaThatchDark", "#83693A", 0.91)
    thatch_c = mat_hex("IncaThatchTip", "#B0945E", 0.88)
    timber = mat_hex("IncaTimber", "#4D3725", 0.88)
    door_dark = mat_hex("IncaPortalShadow", "#23211C", 0.92)
    brazier_glow = mat_hex("IncaEmberGlow", "#FF9A44", 0.45, emission_hex="#FF9A44", emission_strength=0.9)

    # 1) Deep Stepped Andes Bedrock & Cyclopean Foundation (z = -10.5 .. +0.18m)
    # 5 irregular, fluted, stepped rocky ledges + stepped cyclopean retaining courses (ZERO smooth pillars!)
    foundation_steps = [
        (-10.55, -8.35, 19.2, 13.0, 17.8, 12.0, 2, 7.8, andes_shadow, "FoundStep_0"),
        (-8.40, -6.20, 17.6, 11.8, 16.5, 10.9, 2, 7.2, andes_base, "FoundStep_1"),
        (-6.25, -4.10, 16.3, 10.7, 15.3, 9.9, 2, 6.7, andes_ledge, "FoundStep_2"),
        (-4.15, -2.05, 15.1, 9.8, 14.3, 9.1, 2, 6.3, andes_base, "FoundStep_3"),
        (-2.10, 0.15, 14.2, 9.0, 13.7, 8.5, 2, 6.0, andes_shadow, "FoundStep_4"),
    ]
    for z0, z1, bw, bd, tw, td, nc, rad, mat_f, fname in foundation_steps:
        make_battered_box(
            f"{fname}_Core",
            (bw * 0.95, bd * 0.95),
            (tw * 0.95, td * 0.95),
            z1 - z0,
            (0.0, 0.2, z0),
            andes_shadow,
            root,
            bevel=0.08,
        )
        add_fitted_stone_courses(
            f"{fname}_Cyclopean",
            (bw * 0.96, bd * 0.96),
            (tw * 0.96, td * 0.96),
            z1 - z0,
            z0,
            (0.0, 0.2),
            nc,
            [andes_base, andes_shadow, andes_ledge],
            root,
            seed=90 + int(abs(z0) * 10),
            block_width_target=1.35,
        )
        make_fluted_rock_tier(
            f"{fname}_Outcrop",
            [(z0, rad + 0.8), ((z0 + z1) * 0.5, rad + 0.45), (z1, rad + 0.15)],
            20,
            int(abs(z0) * 13) + 17,
            mat_f,
            root,
            xy_offset=(0.0, 0.2),
            stretch=(1.18, 0.72),
            flute_amp=0.22,
            gully_count=6,
        )

    # Stepped angled cliffside stone spur outcrops wedged around corners & slopes down to z=-10.5
    for ci, (cx, cy, z0, z1, r_b, r_t, sd) in enumerate(
        [
            (-6.9, -3.4, -10.55, -1.4, 3.4, 1.8, 31),
            (6.9, -3.3, -10.55, -1.3, 3.4, 1.8, 43),
            (-2.7, -4.1, -10.55, -2.2, 2.9, 1.5, 57),
            (2.9, -4.0, -10.55, -2.0, 2.9, 1.6, 69),
            (-7.4, 1.2, -10.55, -0.7, 3.6, 2.0, 83),
            (7.4, 1.4, -10.55, -0.7, 3.6, 2.0, 97),
            (0.0, 4.4, -10.55, -1.1, 3.7, 2.1, 111),
        ]
    ):
        spur_rings = [
            (z0, r_b),
            (z0 + (z1 - z0) * 0.22, r_b * 0.96),
            (z0 + (z1 - z0) * 0.44, r_b * 0.78),
            (z0 + (z1 - z0) * 0.64, r_t * 1.24),
            (z0 + (z1 - z0) * 0.84, r_t * 1.06),
            (z1, r_t * 0.88),
        ]
        make_fluted_rock_tier(
            f"AndesCliffSpur_{ci}",
            spur_rings,
            18,
            sd,
            andes_base if ci % 2 == 0 else andes_ledge,
            root,
            xy_offset=(cx, cy),
            stretch=(1.12, 0.88),
            flute_amp=0.30,
            gully_count=7,
        )

    # Extra faceted Andes crag outcrops breaking up lower slope planes (-10.5 .. -2.5m)
    for oi, (ox, oy, oz, sx, sy, sz, omat) in enumerate(
        [
            (-5.4, -4.3, -6.2, 2.3, 1.7, 2.4, andes_shadow),
            (5.3, -4.2, -6.6, 2.4, 1.7, 2.5, andes_ledge),
            (-7.8, -1.6, -5.0, 2.1, 2.0, 2.7, andes_base),
            (7.9, -1.4, -5.2, 2.2, 2.0, 2.8, andes_shadow),
            (-0.8, -4.8, -7.8, 2.6, 1.8, 2.3, andes_base),
            (1.6, -4.7, -8.3, 2.5, 1.8, 2.1, andes_ledge),
        ]
    ):
        make_icosphere(
            f"AndesSlopeOutcrop_{oi}",
            1.15,
            2,
            (sx, sy, sz),
            (ox, oy, oz),
            (0.14 * oi, -0.18 * oi, 0.52 * oi),
            omat,
            root,
            jitter=0.28,
            seed=220 + oi * 13,
        )

    # 2) Three Stepped Battered Machu Picchu Agricultural Terraces (Andenes, z = 0.0 .. 4.65m)
    terrace_specs = [
        (13.6, 8.4, 1.65, 0.0, (0.0, 0.0), 3),
        (11.0, 6.8, 1.55, 1.60, (0.0, 0.55), 3),
        (8.4, 5.2, 1.50, 3.10, (0.0, 1.05), 3),
    ]
    for ti, (w, d, h, z0, (cx, cy), nc) in enumerate(terrace_specs):
        make_battered_box(
            f"TerraceCore_{ti}",
            (w, d),
            (w - 0.42, d - 0.42),
            h,
            (cx, cy, z0),
            mortar_dark,
            root,
            bevel=0.04,
        )
        add_fitted_stone_courses(
            f"TerraceWall_{ti}",
            (w, d),
            (w - 0.42, d - 0.42),
            h,
            z0,
            (cx, cy),
            nc,
            [ashlar_a, ashlar_b, ashlar_c],
            root,
            seed=200 + ti * 13,
        )
        make_battered_box(
            f"TerraceTurf_{ti}",
            (w - 0.50, d - 0.50),
            (w - 0.58, d - 0.58),
            0.22,
            (cx, cy, z0 + h - 0.04),
            turf_main if ti % 2 == 0 else turf_moss,
            root,
            bevel=0.02,
        )
        for sx in (-w * 0.42, -w * 0.28, -w * 0.14, w * 0.28, w * 0.42):
            make_box(
                f"TerraceCoping_{ti}_{sx:.1f}",
                (1.15, 0.36, 0.24),
                (cx + sx, cy - (d - 0.52) * 0.5, z0 + h + 0.16),
                (0.0, 0.0, 0.0),
                ashlar_b,
                root,
                0.02,
            )
        make_box(
            f"DrainSpout_{ti}",
            (0.24, 0.45, 0.16),
            (cx - w * 0.22, cy - d * 0.5 - 0.08, z0 + h - 0.22),
            (0.06, 0.0, 0.0),
            ashlar_c,
            root,
            0.015,
        )

    # Cantilevered flying stone steps (sarunas) embedded into front wall of Terrace 0
    for fi in range(4):
        make_box(
            f"FlyingStep_{fi}",
            (0.85, 0.58, 0.18),
            (-4.2 + fi * 0.48, -4.18 + fi * 0.08, 0.38 + fi * 0.32),
            (0.0, 0.0, 0.0),
            ashlar_c,
            root,
            0.02,
        )

    # 3) Multi-Tier Inca Granite Staircase (Escalera)
    stair_x = 1.85
    stair_flights = [
        (6, 0.02, 1.68, -4.65, -3.65),
        (6, 1.68, 3.22, -3.40, -2.45),
        (6, 3.22, 4.70, -2.20, -1.25),
    ]
    for fl_idx, (ns, zs, ze, ys, ye) in enumerate(stair_flights):
        step_h = (ze - zs) / float(ns)
        step_d = (ye - ys) / float(ns)
        for si in range(ns):
            sz = zs + si * step_h
            sy = ys + si * step_d
            make_box(
                f"IncaStep_{fl_idx}_{si}",
                (1.42, abs(step_d) + 0.24, step_h + 0.08),
                (stair_x, sy + step_d * 0.5, sz + step_h * 0.45),
                (0.0, 0.0, 0.0),
                ashlar_a if si % 2 == 0 else ashlar_c,
                root,
                0.02,
            )
        for side in (-1.0, 1.0):
            ang_x = math.atan2(ze - zs, ye - ys)
            fl_len = math.hypot(ye - ys, ze - zs)
            make_box(
                f"StairCheek_{fl_idx}_{side}",
                (0.28, fl_len + 0.25, 0.48),
                (stair_x + side * 0.82, (ys + ye) * 0.5, (zs + ze) * 0.5 + 0.18),
                (ang_x, 0.0, 0.0),
                ashlar_b,
                root,
                0.02,
            )

    # 4) Inca Stone Sanctuary Temple (z = 4.66 .. 8.85m)
    tx, ty, tz = -0.35, 1.15, 4.66
    tw_bot, td_bot = 5.1, 3.55
    tw_top, td_top = 4.65, 3.15
    wall_h = 2.45

    make_battered_box("TempleWallCore", (tw_bot, td_bot), (tw_top, td_top), wall_h, (tx, ty, tz), mortar_dark, root, bevel=0.04)
    add_fitted_stone_courses(
        "TempleStone",
        (tw_bot, td_bot),
        (tw_top, td_top),
        wall_h,
        tz,
        (tx, ty),
        5,
        [ashlar_a, ashlar_b, ashlar_c],
        root,
        seed=501,
        skip_front_door_w=1.45,
    )
    make_trapezoid_opening(
        "IncaMainDoor",
        bot_w=1.24,
        top_w=0.84,
        height=1.78,
        jamb_thick=0.26,
        depth=0.46,
        location=(tx, ty - td_bot * 0.5 + 0.08, tz + 0.02),
        frame_mat=ashlar_c,
        recess_mat=door_dark,
        parent=root,
    )
    make_icosphere("TempleEmber", 0.18, 1, (1.0, 0.7, 0.8), (tx, ty - td_bot * 0.5 + 0.25, tz + 0.35), (0.0, 0.0, 0.0), brazier_glow, root)

    for w_side, rot_z in ((-1.0, math.pi * 0.5), (1.0, -math.pi * 0.5)):
        wx = tx + w_side * (tw_bot * 0.49)
        bm_w = bmesh.new()
        w_hb, w_ht, wh, jt, wd = 0.36, 0.24, 0.86, 0.14, 0.30
        for s in (-1.0, 1.0):
            pts = [
                (min(s * w_hb, s * (w_hb + jt)), 0.0),
                (max(s * w_hb, s * (w_hb + jt)), 0.0),
                (max(s * w_ht, s * (w_ht + jt * 0.9)), wh),
                (min(s * w_ht, s * (w_ht + jt * 0.9)), wh),
            ]
            fv = [bm_w.verts.new((px, -wd * 0.5, pz)) for px, pz in pts]
            bv = [bm_w.verts.new((px, wd * 0.5, pz)) for px, pz in pts]
            bm_w.faces.new(fv)
            bm_w.faces.new(list(reversed(bv)))
            for k in range(4):
                nk = (k + 1) % 4
                bm_w.faces.new((fv[k], bv[k], bv[nk], fv[nk]))
        lw = w_ht + jt * 1.15
        lf = [bm_w.verts.new((px, -wd * 0.55, pz)) for px, pz in [(-lw, wh), (lw, wh), (lw * 0.95, wh + 0.18), (-lw * 0.95, wh + 0.18)]]
        lb = [bm_w.verts.new((px, wd * 0.55, pz)) for px, pz in [(-lw, wh), (lw, wh), (lw * 0.95, wh + 0.18), (-lw * 0.95, wh + 0.18)]]
        bm_w.faces.new(lf)
        bm_w.faces.new(list(reversed(lb)))
        for k in range(4):
            nk = (k + 1) % 4
            bm_w.faces.new((lf[k], lb[k], lb[nk], lf[nk]))
        _link_obj(f"SideTrapWin_{w_side}", bm_w, ashlar_c, root, location=(wx, ty, tz + 0.88), rotation=(0.0, 0.0, rot_z))

    roof_z = tz + wall_h
    roof_h = 1.85
    for g_side in (-1.0, 1.0):
        gx = tx + g_side * (tw_top * 0.48)
        bm_g = bmesh.new()
        gd = td_top * 0.5
        gf = [bm_g.verts.new((-0.16, -gd, 0.0)), bm_g.verts.new((-0.16, gd, 0.0)), bm_g.verts.new((-0.16, 0.0, roof_h))]
        gb = [bm_g.verts.new((0.16, -gd, 0.0)), bm_g.verts.new((0.16, gd, 0.0)), bm_g.verts.new((0.16, 0.0, roof_h))]
        bm_g.faces.new(gf)
        bm_g.faces.new(list(reversed(gb)))
        for k in range(3):
            nk = (k + 1) % 3
            bm_g.faces.new((gf[k], gb[k], gb[nk], gf[nk]))
        _link_obj(f"TempleGable_{g_side}", bm_g, ashlar_b, root, location=(gx, ty, roof_z - 0.05))
        for py_off, pz_off in ((-0.85, 0.45), (0.85, 0.45), (-0.42, 1.02), (0.42, 1.02)):
            make_cylinder(f"RoofPeg_{g_side}_{py_off}", 0.06, 0.32, 6, (gx + g_side * 0.16, ty + py_off, roof_z + pz_off), (0.0, math.pi * 0.5, 0.0), ashlar_c, root, 0.01)

    make_cylinder("TempleRidgePole", 0.09, tw_top + 0.95, 8, (tx, ty, roof_z + roof_h - 0.12), (0.0, math.pi * 0.5, 0.0), timber, root, 0.01)
    for rx in (-2.0, -1.2, -0.4, 0.4, 1.2, 2.0):
        for r_side in (-1.0, 1.0):
            make_cylinder(f"Rafter_{rx}_{r_side}", 0.055, 2.25, 6, (tx + rx, ty + r_side * 1.0, roof_z + 0.65), (r_side * 0.86, 0.0, 0.0), timber, root, 0.008)

    thatch_mats = [thatch_b, thatch_a, thatch_c]
    for li, (mat_t, z_off, w_ext, d_ext, t_thick) in enumerate(
        [
            (thatch_mats[0], 0.00, 0.65, 0.55, 0.18),
            (thatch_mats[1], 0.18, 0.48, 0.36, 0.16),
            (thatch_mats[2], 0.34, 0.32, 0.20, 0.14),
        ]
    ):
        bm_th = bmesh.new()
        hw_r = (tw_top * 0.5) + w_ext
        hd_r = (td_top * 0.5) + d_ext
        nx, ny = 10, 5
        for side in (-1.0, 1.0):
            grid = []
            for iy in range(ny + 1):
                vy = iy / float(ny)
                row = []
                for ix in range(nx + 1):
                    ux = ix / float(nx)
                    px = -hw_r + ux * (2.0 * hw_r)
                    py = side * ((1.0 - vy) * hd_r)
                    eave_jit = (_det_hash(li * 100 + ix * 17 + iy, 88) - 0.5) * 0.09
                    pz = roof_z + z_off + vy * (roof_h - 0.12) + eave_jit * (1.0 - vy * 0.7)
                    if vy < 0.08:
                        py += side * (_det_hash(li * 50 + ix, 91) - 0.5) * 0.12
                    row.append(bm_th.verts.new((tx + px, ty + py, pz)))
                grid.append(row)
            for iy in range(ny):
                for ix in range(nx):
                    f = bm_th.faces.new((grid[iy][ix], grid[iy][ix + 1], grid[iy + 1][ix + 1], grid[iy + 1][ix]))
                    if side < 0:
                        f.normal_flip()
        bmesh.ops.solidify(bm_th, geom=bm_th.faces[:], thickness=t_thick)
        _link_obj(f"IncaThatchLayer_{li}", bm_th, mat_t, root, smooth=False)

    make_cylinder("ThatchRidgeCap", 0.22, tw_top + 0.92, 8, (tx, ty, roof_z + roof_h + 0.28), (0.0, math.pi * 0.5, 0.0), thatch_c, root, 0.03)

    # 5) Intihuatana Carved Sun-Pillar Altar
    make_battered_box("IntihuatanaBase", (1.35, 1.15), (1.12, 0.95), 0.55, (2.85, 1.35, 4.66), ashlar_b, root, bevel=0.03)
    make_box("IntihuatanaGnomon", (0.34, 0.30, 0.62), (2.85, 1.35, 5.45), (0.0, 0.0, 0.15), ashlar_c, root, 0.02)

    return _export_glb(root, "landmark_inca_terrace_ruin")


# ---------------------------------------------------------------------------
# 2. USA Grand Canyon: Stratified Red-Rock Butte Mesa
# ---------------------------------------------------------------------------


def build_landmark_butte_mesa():
    reset_scene()
    root = create_empty("landmark_butte_mesa")

    talus_dark = mat_hex("MesaTalusDark", "#6E3A28", 0.93)
    talus_warm = mat_hex("MesaTalusWarm", "#884A32", 0.91)
    shale_band = mat_hex("MesaShaleBench", "#B36844", 0.91)
    cliff_red = mat_hex("MesaCliffRed", "#96462C", 0.90)
    cliff_terra = mat_hex("MesaCliffTerra", "#AC5738", 0.89)
    cap_ochre = mat_hex("MesaCapOchre", "#CA9060", 0.88)
    cap_top = mat_hex("MesaCapTop", "#D7A87A", 0.87)

    # 1) Deeply fluted eroded talus apron down to z = -24.0m (no smooth cone ribs!)
    make_fluted_rock_tier(
        "TalusApron",
        [(-24.0, 23.5), (-14.0, 19.2), (-5.0, 15.6), (0.0, 14.0), (4.8, 12.2)],
        32,
        11,
        talus_dark,
        root,
        stretch=(1.22, 0.88),
        flute_amp=0.22,
        gully_count=8,
    )

    # 2) Ten jagged stratified sedimentary cliff & recessed shale strata layers (z = 4.2 .. 19.4m)
    strata_specs = [
        ("Strata_0_Shale", [(3.8, 12.8), (5.3, 11.4), (6.4, 10.7)], 28, 19, shale_band, (0.0, 0.0), 0.21),
        ("Strata_1_LowerCliff", [(6.1, 10.9), (7.3, 10.6), (8.2, 10.2)], 28, 27, cliff_red, (0.12, -0.08), 0.18),
        ("Strata_2_Notch", [(8.0, 10.2), (9.2, 9.2)], 26, 33, talus_warm, (0.05, 0.05), 0.20),
        ("Strata_3_MidCliff", [(8.9, 9.7), (10.5, 9.4), (11.6, 8.9)], 26, 41, cliff_terra, (-0.1, 0.1), 0.19),
        ("Strata_4_ShaleBand", [(11.3, 9.1), (12.6, 8.3)], 24, 53, shale_band, (-0.15, 0.12), 0.20),
        ("Strata_5_RedWall", [(12.3, 8.6), (13.8, 8.3), (14.8, 7.9)], 24, 67, cliff_red, (-0.2, 0.18), 0.18),
        ("Strata_6_ShaleShelf", [(14.6, 8.1), (15.9, 7.5)], 24, 71, talus_warm, (-0.22, 0.18), 0.19),
        ("Strata_7_UpperCliff", [(15.6, 8.2), (17.2, 7.8)], 22, 79, cap_ochre, (-0.25, 0.20), 0.17),
        ("Strata_8_CrownLedge", [(17.0, 7.7), (18.4, 7.2)], 22, 91, cap_top, (-0.28, 0.22), 0.15),
        ("Strata_9_MesaRim", [(18.2, 6.9), (19.3, 6.2)], 20, 103, cap_ochre, (-0.30, 0.24), 0.14),
    ]
    for sname, rings, ns, sd, mat_s, off, f_amp in strata_specs:
        make_fluted_rock_tier(
            sname,
            rings,
            ns,
            sd,
            mat_s,
            root,
            xy_offset=off,
            stretch=(1.18, 0.85),
            flute_amp=f_amp,
            gully_count=7,
        )

    # Irregular fractured sandstone ledge slabs & rugged talus crags hugging lower cliff (organic, NOT vertical obelisks)
    for ri, (rx, ry, rz, sx, sy, sz, rot_z) in enumerate(
        [
            (-7.8, -5.8, 6.2, 4.2, 2.5, 2.2, 0.45),
            (6.4, -6.2, 5.4, 4.4, 2.6, 2.5, -0.35),
            (0.8, -7.1, 7.4, 4.8, 2.4, 2.1, 0.12),
            (-9.2, 3.4, 5.8, 4.0, 2.8, 2.4, -0.60),
            (8.2, 4.1, 6.6, 4.2, 2.7, 2.3, 0.55),
        ]
    ):
        make_fluted_rock_tier(
            f"MesaRockShoulder_{ri}",
            [(rz - sz * 1.4, sx * 0.92), (rz, sx * 0.78), (rz + sz * 0.85, sx * 0.58)],
            12,
            125 + ri * 17,
            cliff_terra if ri % 2 == 0 else shale_band,
            root,
            xy_offset=(rx, ry),
            stretch=(1.0, sy / max(0.5, sx)),
            flute_amp=0.24,
            gully_count=4,
        )

    # 3) Iconic Monument Valley "Mitten" Thumb Spire (+X/-Y flank, stepped stratified spire rooted to z=-16m)
    make_fluted_rock_tier("MittenBase", [(-16.0, 5.5), (-5.0, 4.3), (3.4, 3.4)], 16, 61, talus_dark, root, xy_offset=(9.4, -2.8), stretch=(0.95, 0.90), flute_amp=0.20)
    make_fluted_rock_tier("MittenTier1", [(3.1, 3.5), (6.2, 3.0), (8.4, 2.8)], 14, 73, cliff_red, root, xy_offset=(9.4, -2.8), stretch=(0.95, 0.90), flute_amp=0.18)
    make_fluted_rock_tier("MittenTier2", [(8.1, 2.85), (11.8, 2.35)], 14, 83, cliff_terra, root, xy_offset=(9.4, -2.8), stretch=(0.95, 0.90), flute_amp=0.17)
    make_fluted_rock_tier("MittenCap", [(11.5, 2.50), (14.4, 1.90)], 12, 95, cap_ochre, root, xy_offset=(9.4, -2.8), stretch=(0.95, 0.90), flute_amp=0.14)

    # 4) Secondary eroded sandstone hoodoo/fin on opposite -X flank
    make_fluted_rock_tier("WestHoodooBase", [(-14.0, 4.2), (-2.0, 3.1), (5.5, 2.2)], 12, 149, talus_warm, root, xy_offset=(-10.4, 2.2), stretch=(0.90, 1.10), flute_amp=0.22)
    make_fluted_rock_tier("WestHoodooTop", [(5.2, 2.3), (8.8, 1.6), (11.5, 1.15)], 11, 163, cliff_terra, root, xy_offset=(-10.4, 2.2), stretch=(0.90, 1.10), flute_amp=0.20)

    # 5) Fallen angular red-sandstone scree boulders around the talus skirt
    for bi in range(18):
        ang = (bi / 18.0) * math.tau + 0.19
        dist = 14.0 + _det_hash(bi, 31) * 4.5
        bx = math.cos(ang) * dist * 1.18
        by = math.sin(ang) * dist * 0.88
        bz = -2.2 - _det_hash(bi, 44) * 3.0
        sc = 1.0 + _det_hash(bi, 55) * 1.4
        make_icosphere(
            f"MesaBoulder_{bi:02d}",
            1.1,
            1,
            (sc * 1.2, sc * 0.95, sc * 0.78),
            (bx, by, bz),
            (0.2 * bi, 0.3 * bi, ang),
            talus_warm if bi % 2 == 0 else cliff_red,
            root,
            jitter=0.28,
            seed=210 + bi,
        )

    return _export_glb(root, "landmark_butte_mesa")


# ---------------------------------------------------------------------------
# 3. Egypt Giza: Stepped Limestone Pyramid, Bright Tura Apex & Entrance Portal
# ---------------------------------------------------------------------------


def build_landmark_pyramid_giza():
    reset_scene()
    root = create_empty("landmark_pyramid_giza")

    stone_a = mat_hex("GizaStoneA", "#D7B478", 0.90)
    stone_b = mat_hex("GizaStoneB", "#C49C60", 0.91)
    stone_c = mat_hex("GizaStoneC", "#B4894E", 0.92)
    casing_bright = mat_hex("GizaTuraLimestone", "#F1E3C1", 0.62)
    pyramidion_gold = mat_hex("GizaPyramidion", "#D8AF5A", 0.38, metallic=0.58)
    bedrock = mat_hex("GizaBedrockPlinth", "#A67E47", 0.93)
    portal_dark = mat_hex("GizaSanctuaryDark", "#1D1914", 0.94)
    ember = mat_hex("GizaBrazier", "#FFAE4E", 0.45, emission_hex="#FFAE4E", emission_strength=1.2)

    # 1) Deep stepped sandstone bedrock plinth (z = -14.0 .. +0.15m)
    make_battered_box("BedrockLower", (60.0, 60.0), (56.5, 56.5), 9.0, (0.0, 0.0, -14.0), bedrock, root, bevel=0.10)
    make_battered_box("BedrockUpper", (56.6, 56.6), (53.2, 53.2), 5.2, (0.0, 0.0, -5.0), stone_c, root, bevel=0.08)

    # 2) 25 Crisp Stepped Limestone Masonry Tiers (clean square stepped treads & vertical stone risers—zero floating bumps!)
    total_h = 35.4
    base_w = 52.0
    n_stepped_courses = 25
    step_h = 28.0 / float(n_stepped_courses)
    stone_mats = [stone_a, stone_b, stone_c]

    for ci in range(n_stepped_courses):
        z0 = ci * step_h
        frac_cur = 1.0 - (z0 / total_h) * 0.94
        wb = base_w * frac_cur
        # Crisp nearly-vertical stone course riser (96% top width) so every tier forms an authentic walkable Giza ledge!
        wt = wb * 0.975
        c_mat = stone_mats[ci % len(stone_mats)]
        make_battered_box(
            f"PyramidStepTier_{ci:02d}",
            (wb, wb),
            (wt, wt),
            step_h + 0.04,
            (0.0, 0.0, z0),
            c_mat,
            root,
            bevel=0.035,
        )

    # Integrated weathered stone joint segments flush along every 2nd tier riser (no sticking-out domino tabs)
    bm_edge = bmesh.new()
    for ci in range(0, n_stepped_courses, 2):
        z0 = ci * step_h
        wb = base_w * (1.0 - (z0 / total_h) * 0.94)
        wt = wb * 0.975
        hw_mid = (wb + wt) * 0.25
        n_seg = max(6, int(round(wb / 3.4)))
        for side_ang in (0.0, math.pi * 0.5, math.pi, -math.pi * 0.5):
            ca, sa = math.cos(side_ang), math.sin(side_ang)
            for si in range(n_seg):
                if (ci + si) % 3 == 0:
                    continue
                u = ((si + 0.5) / float(n_seg)) * 2.0 - 1.0
                lx = u * (hw_mid - 1.1)
                ly = -hw_mid + 0.36
                wx = ca * lx - sa * ly
                wy = sa * lx + ca * ly
                bmesh.ops.create_cube(bm_edge, size=1.0)
                seg_w = (wb / float(n_seg)) * (0.72 + 0.14 * _det_hash(ci * 13 + si, 41))
                for v in bm_edge.verts[-8:]:
                    vx = v.co.x * seg_w
                    vy = v.co.y * 0.78
                    v.co.x = wx + ca * vx - sa * vy
                    v.co.y = wy + sa * vx + ca * vy
                    v.co.z = z0 + step_h * 0.45 + v.co.z * (step_h * 0.84)
    _link_obj("MasonryCourseSegments", bm_edge, stone_b, root, smooth=False)

    # 3) Bright Polished Tura Limestone Upper Casing (z = 27.6 .. 34.4m) + Chipped Casing Skirt
    casing_z0 = 27.6
    casing_h = 6.7
    casing_w_bot = base_w * (1.0 - (casing_z0 / total_h) * 0.94) + 0.32
    make_battered_box(
        "TuraLimestoneCap",
        (casing_w_bot, casing_w_bot),
        (1.65, 1.65),
        casing_h,
        (0.0, 0.0, casing_z0),
        casing_bright,
        root,
        bevel=0.04,
    )
    skirt_z0 = 26.86
    skirt_w_bot = base_w * (1.0 - (skirt_z0 / total_h) * 0.94) + 0.16
    for side_idx, rot_z in enumerate((0.0, math.pi * 0.5, math.pi, -math.pi * 0.5)):
        for ti in (-1, 1):
            lx = ti * (skirt_w_bot * 0.22)
            ly = -skirt_w_bot * 0.465
            wx = lx * math.cos(rot_z) - ly * math.sin(rot_z)
            wy = lx * math.sin(rot_z) + ly * math.cos(rot_z)
            make_battered_box(
                f"CasingSkirt_{side_idx}_{ti}",
                (2.35, 1.35),
                (1.65, 0.85),
                0.88,
                (wx, wy, skirt_z0),
                casing_bright,
                root,
                bevel=0.03,
                rotation=(0.0, 0.0, rot_z),
            )

    make_cone("PyramidionApex", 1.22, 0.06, 1.65, 4, (0.0, 0.0, casing_z0 + casing_h + 0.72), (0.0, 0.0, math.pi * 0.25), pyramidion_gold, root)

    # 4) Monumental Northern/Front Entrance Portal (-Y face)
    ent_y = -base_w * 0.5 - 0.15
    for si in range(5):
        make_box(f"EntranceStep_{si}", (7.2 - si * 0.45, 5.2 - si * 0.65, 0.55), (0.0, ent_y - 1.5 + si * 0.35, si * 0.48), (0.0, 0.0, 0.0), stone_b, root, 0.03)
    for side in (-1.0, 1.0):
        make_battered_box(f"PortalPylon_{side}", (2.2, 3.2), (1.7, 2.5), 5.2, (side * 2.55, ent_y + 0.6, 1.8), stone_a, root, bevel=0.04)
        make_cylinder(f"BrazierPed_{side}", 0.45, 1.2, 8, (side * 3.8, ent_y - 2.2, 0.6), (0.0, 0.0, 0.0), stone_c, root, 0.02)
        make_icosphere(f"BrazierFlame_{side}", 0.34, 1, (1.0, 1.0, 1.3), (side * 3.8, ent_y - 2.2, 1.38), (0.0, 0.0, 0.0), ember, root)

    make_box("PortalRecess", (2.45, 2.2, 3.25), (0.0, ent_y + 1.35, 3.25), (0.0, 0.0, 0.0), portal_dark, root, 0.02)
    # Triangular stone tympanum cleanly closing doorway soffit beneath chevrons
    bm_tymp = bmesh.new()
    tymp_y0, tymp_y1 = ent_y + 0.30, ent_y + 1.45
    tf = [
        bm_tymp.verts.new((-1.75, tymp_y0, 4.70)),
        bm_tymp.verts.new((1.75, tymp_y0, 4.70)),
        bm_tymp.verts.new((0.0, tymp_y0, 5.78)),
    ]
    tb = [
        bm_tymp.verts.new((-1.75, tymp_y1, 4.70)),
        bm_tymp.verts.new((1.75, tymp_y1, 4.70)),
        bm_tymp.verts.new((0.0, tymp_y1, 5.78)),
    ]
    bm_tymp.faces.new((tf[0], tf[1], tf[2]))
    bm_tymp.faces.new((tb[2], tb[1], tb[0]))
    for k in range(3):
        nk = (k + 1) % 3
        bm_tymp.faces.new((tf[k], tb[k], tb[nk], tf[nk]))
    bmesh.ops.recalc_face_normals(bm_tymp, faces=bm_tymp.faces)
    _link_obj("PortalTympanum", bm_tymp, stone_a, root, smooth=False)

    # Two watertight mitered chevron relieving lintels (convex quads, zero coplanar overlap)
    for c_row, (z_eave, z_apex, thick, y0, c_mat) in enumerate(
        [
            (4.55, 5.75, 0.80, ent_y - 0.25, stone_a),
            (5.36, 6.56, 0.82, ent_y - 0.29, casing_bright),
        ]
    ):
        bm_ch = bmesh.new()
        y1 = ent_y + 1.45
        prof = [
            (-2.25, z_eave),
            (0.0, z_apex),
            (2.25, z_eave),
            (2.25, z_eave + thick),
            (0.0, z_apex + thick),
            (-2.25, z_eave + thick),
        ]
        vf = [bm_ch.verts.new((px, y0, pz)) for px, pz in prof]
        vb = [bm_ch.verts.new((px, y1, pz)) for px, pz in prof]
        # Front & back split into 2 convex quads at x=0 miter
        bm_ch.faces.new((vf[0], vf[1], vf[4], vf[5]))
        bm_ch.faces.new((vf[1], vf[2], vf[3], vf[4]))
        bm_ch.faces.new((vb[5], vb[4], vb[1], vb[0]))
        bm_ch.faces.new((vb[4], vb[3], vb[2], vb[1]))
        for k in range(6):
            nk = (k + 1) % 6
            bm_ch.faces.new((vf[k], vb[k], vb[nk], vf[nk]))
        bmesh.ops.recalc_face_normals(bm_ch, faces=bm_ch.faces)
        _link_obj(f"ChevronLintel_{c_row}", bm_ch, c_mat, root, smooth=False)

    make_battered_box("MortuaryMastaba", (7.4, 5.2), (6.4, 4.4), 2.8, (-18.5, ent_y - 2.6, -0.3), stone_c, root, bevel=0.04)
    make_box("MastabaDoor", (1.2, 0.4, 1.8), (-18.5, ent_y - 5.15, 0.8), (0.0, 0.0, 0.0), portal_dark, root, 0.02)

    return _export_glb(root, "landmark_pyramid_giza")


# ---------------------------------------------------------------------------
# 4. Egypt / Sahara: Detailed Mudbrick Kasbah Fortress
# ---------------------------------------------------------------------------


def build_landmark_desert_kasbah():
    reset_scene()
    root = create_empty("landmark_desert_kasbah")

    clay_main = mat_hex("KasbahClayMain", "#C78D56", 0.90)
    clay_warm = mat_hex("KasbahClayWarm", "#D49D69", 0.89)
    clay_trim = mat_hex("KasbahClayTrim", "#9E6A3E", 0.91)
    stone_base = mat_hex("KasbahBaseStone", "#7D593D", 0.93)
    timber = mat_hex("KasbahCedarTimber", "#543723", 0.88)
    reed_mat = mat_hex("KasbahReedShade", "#9C7B4A", 0.90)
    door_dark = mat_hex("KasbahRecessDark", "#251A12", 0.92)
    win_glow = mat_hex("KasbahWarmWindow", "#FFB85E", 0.40, emission_hex="#FFB85E", emission_strength=1.45)

    # 1) Deep tapered stone-and-earth plinth down to z = -8.5m
    make_battered_box("KasbahFoundDeep", (12.2, 11.0), (10.5, 9.2), 8.65, (0.0, 0.0, -8.5), stone_base, root, bevel=0.06)

    # 2) Battered main fortress keep (z = 0.0 .. 6.8m) + recessed inner citadel (z = 6.7 .. 9.3m)
    make_battered_box("FortMainBody", (9.6, 8.4), (8.4, 7.2), 6.8, (0.0, 0.0, 0.0), clay_main, root, bevel=0.05)
    make_battered_box("FortBandTrim", (9.2, 8.0), (8.9, 7.7), 0.34, (0.0, 0.0, 3.85), clay_trim, root, bevel=0.02)
    make_battered_box("FortParapetCornice", (8.6, 7.4), (8.85, 7.65), 0.36, (0.0, 0.0, 6.55), clay_trim, root, bevel=0.02)
    make_battered_box("UpperCitadel", (5.4, 4.6), (4.6, 3.9), 2.6, (0.0, 0.4, 6.7), clay_warm, root, bevel=0.04)

    def _add_sawtooth_crenellations(cx: float, cy: float, w: float, d: float, z_top: float, mat_m: bpy.types.Material, tag: str, step_pitch: float = 0.78):
        # True pointed pyramidal mudbrick sawtooth merlons (răng cưa)
        bm = bmesh.new()
        hw, hd = w * 0.5, d * 0.5
        edges = [
            ((-hw, -hd), (hw, -hd), (0.0, -1.0)),
            ((hw, -hd), (hw, hd), (1.0, 0.0)),
            ((hw, hd), (-hw, hd), (0.0, 1.0)),
            ((-hw, hd), (-hw, -hd), (-1.0, 0.0)),
        ]
        for (ax, ay), (bx, by), (nx, ny) in edges:
            elen = math.hypot(bx - ax, by - ay)
            n_m = max(2, int(round(elen / step_pitch)))
            tx, ty = (bx - ax) / elen, (by - ay) / elen
            for mi in range(n_m):
                u = (mi + 0.5) / float(n_m)
                mx = ax + (bx - ax) * u
                my = ay + (by - ay) * u
                mw, md, mh_b, mh_t = 0.24, 0.14, 0.30, 0.44
                pts_bot = [(-mw, -md), (mw, -md), (mw, md), (-mw, md)]
                pts_mid = [(-mw * 0.85, -md * 0.85), (mw * 0.85, -md * 0.85), (mw * 0.85, md * 0.85), (-mw * 0.85, md * 0.85)]

                def _wpt(lx, ly, lz):
                    return Vector((cx + mx + tx * lx - nx * ly, cy + my + ty * lx - ny * ly, z_top + lz))

                vb = [bm.verts.new(_wpt(lx, ly, 0.0)) for lx, ly in pts_bot]
                vm = [bm.verts.new(_wpt(lx, ly, mh_b)) for lx, ly in pts_mid]
                vt = bm.verts.new(_wpt(0.0, 0.0, mh_b + mh_t))
                for k in range(4):
                    nk = (k + 1) % 4
                    bm.faces.new((vb[k], vb[nk], vm[nk], vm[k]))
                    bm.faces.new((vm[k], vm[nk], vt))
        _link_obj(f"Sawtooth_{tag}", bm, mat_m, root, smooth=False)

    _add_sawtooth_crenellations(0.0, 0.0, 8.2, 7.0, 6.90, clay_warm, "MainWall", step_pitch=0.78)
    _add_sawtooth_crenellations(0.0, 0.4, 4.3, 3.6, 9.28, clay_warm, "UpperKeep", step_pitch=0.72)

    # 3) Four strongly battered corner towers + slightly taller NE watchtower (proportionate Ait Benhaddou silhouette)
    tower_specs = [
        (-4.5, -3.9, 2.95, 2.05, 9.2, "SW"),
        (4.5, -3.9, 2.95, 2.05, 9.4, "SE"),
        (-4.5, 3.9, 3.05, 2.12, 9.8, "NW"),
        (4.5, 3.9, 3.15, 2.18, 11.2, "NE_Watch"),
    ]
    for tx, ty, bw, tw, th, tname in tower_specs:
        make_battered_box(f"TowerPlinth_{tname}", (bw * 1.24, bw * 1.24), (bw * 1.02, bw * 1.02), 8.6, (tx, ty, -8.5), stone_base, root, bevel=0.05)
        make_battered_box(f"Tower_{tname}", (bw, bw), (tw, tw), th, (tx, ty, 0.0), clay_main, root, bevel=0.05)
        make_battered_box(f"TowerBand_{tname}", (bw * 0.88, bw * 0.88), (bw * 0.85, bw * 0.85), 0.28, (tx, ty, th * 0.56), clay_trim, root, bevel=0.02)
        make_battered_box(f"TowerCrown_{tname}", (tw * 1.04, tw * 1.04), (tw * 1.12, tw * 1.12), 0.36, (tx, ty, th - 0.14), clay_trim, root, bevel=0.03)
        _add_sawtooth_crenellations(tx, ty, tw * 1.02, tw * 1.02, th + 0.20, clay_warm, tname, step_pitch=0.58)

        # Berber geometric blind-arcade panels & tower windows
        face_y = ty - tw * 0.56 if ty < 0 else ty + tw * 0.56
        sign_y = -1.0 if ty < 0 else 1.0
        for row_z in (th - 1.45, th - 2.55):
            for px in (-0.42, 0.0, 0.42):
                make_box(f"BerberNiche_{tname}_{row_z:.1f}_{px}", (0.24, 0.16, 0.55), (tx + px, face_y, row_z), (0.0, 0.0, 0.0), clay_trim, root, 0.01)
                if row_z < th - 2.0 and px == 0.0:
                    make_box(f"TowerWin_{tname}", (0.30, 0.18, 0.58), (tx, face_y + sign_y * 0.04, row_z), (0.0, 0.0, 0.0), win_glow, root, 0.01)

    # 4) Protruding cedar timber roof joists along upper earthen walls
    for jx in (-2.6, -1.5, -0.5, 0.5, 1.5, 2.6):
        for sy, jtag in ((-3.72, "F"), (3.72, "B")):
            make_cylinder(f"Joist_{jtag}_{jx}", 0.09, 0.65, 6, (jx, sy, 6.05), (math.pi * 0.5, 0.0, 0.0), timber, root, 0.01)

    # 5) Untwisted Curved Moorish Horseshoe Entrance Arch (-Y face) with recessed vestibule & cedar doors
    make_battered_box("EntrySteps", (3.2, 1.6), (2.8, 1.2), 0.52, (0.0, -4.45, -0.05), stone_base, root, bevel=0.03)
    make_moorish_arch(
        "KasbahEntryArch",
        span_w=1.85,
        total_h=3.05,
        spring_h=1.85,
        depth=0.92,
        arch_thick=0.44,
        location=(0.0, -4.12, 0.35),
        material=clay_trim,
        parent=root,
        pointed=0.28,
        horseshoe=0.14,
        segments=16,
    )
    make_box("EntryVaultShadow", (1.80, 0.45, 2.75), (0.0, -3.88, 1.72), (0.0, 0.0, 0.0), door_dark, root, 0.02)
    make_box("EntryCedarDoors", (1.42, 0.20, 2.25), (0.0, -3.76, 1.48), (0.0, 0.0, 0.0), timber, root, 0.02)

    # 6) Shaded Timber & Reed Pergola Porch (Hiên bóng mát) on front facade
    porch_y = -4.32
    porch_z = 3.48
    for px in (-2.75, -1.55, 1.55, 2.75):
        make_cylinder(f"VerandaPost_{px}", 0.11, 3.55, 8, (px, porch_y - 0.32, 1.75), (0.0, 0.0, 0.0), timber, root, 0.01)
    make_box("VerandaBeam", (6.0, 0.22, 0.22), (0.0, porch_y - 0.32, porch_z), (0.0, 0.0, 0.0), timber, root, 0.01)
    for si in range(11):
        sx = -2.65 + si * 0.53
        make_box(f"ShadeRafter_{si}", (0.11, 1.40, 0.10), (sx, porch_y + 0.18, porch_z + 0.14), (0.08, 0.0, 0.0), timber if si % 2 == 0 else reed_mat, root, 0.008)
    make_box("ShadeReedCanopy", (5.8, 1.30, 0.08), (0.0, porch_y + 0.15, porch_z + 0.22), (0.08, 0.0, 0.0), reed_mat, root, 0.01)

    # 7) Warm glowing recessed windows with timber lintels/sills across front & upper keep
    for wx, wz in ((-2.15, 2.05), (2.15, 2.05), (-2.1, 4.95), (0.0, 4.95), (2.1, 4.95), (-0.95, 7.9), (0.95, 7.9)):
        wy = -3.95 if wz < 6.5 else -1.85
        make_box(f"KWinFrame_{wx}_{wz}", (0.76, 0.28, 1.06), (wx, wy, wz), (0.0, 0.0, 0.0), clay_trim, root, 0.02)
        make_box(f"KWinSill_{wx}_{wz}", (0.88, 0.38, 0.12), (wx, wy - 0.06, wz - 0.52), (0.0, 0.0, 0.0), timber, root, 0.01)
        make_box(f"KWinGlow_{wx}_{wz}", (0.52, 0.20, 0.82), (wx, wy - 0.06, wz), (0.0, 0.0, 0.0), win_glow, root, 0.01)
        make_box(f"KWinCross_{wx}_{wz}", (0.54, 0.24, 0.07), (wx, wy - 0.08, wz + 0.06), (0.0, 0.0, 0.0), timber, root, 0.005)

    return _export_glb(root, "landmark_desert_kasbah")


# ---------------------------------------------------------------------------
# 5. Egypt: Desert Arabian Arched Train Station (`prop_desert_station_arch.glb`)
# ---------------------------------------------------------------------------


def build_prop_desert_station_arch():
    reset_scene()
    root = create_empty("prop_desert_station_arch")

    sandstone = mat_hex("DesertStnWall", "#D8B37C", 0.88)
    ochre_trim = mat_hex("DesertStnTrim", "#AD7E48", 0.90)
    plinth_stone = mat_hex("DesertStnPlinth", "#8A6741", 0.92)
    dome_cream = mat_hex("DesertStnDome", "#ECE0C2", 0.82)
    awning_clay = mat_hex("DesertStnAwning", "#B45E3E", 0.88)
    timber = mat_hex("DesertStnTimber", "#523622", 0.86)
    brass = mat_hex("DesertStnBrass", "#C59742", 0.38, metallic=0.70)
    sign_teal = mat_hex("DesertStnSignTeal", "#225862", 0.72)
    sign_cream = mat_hex("DesertStnSignCream", "#F2E7CF", 0.78)
    arch_glow = mat_hex("DesertStnGlow", "#FFBD63", 0.42, emission_hex="#FFBD63", emission_strength=1.45)
    door_wood = mat_hex("DesertStnDoor", "#3D2719", 0.86)

    # 1) Raised Masonry Platform & Deep Retaining Plinth (z = -5.0 .. +0.26m, y in [-3.55, +2.75])
    make_battered_box("StationPlinth", (14.2, 6.4), (13.6, 5.95), 5.26, (0.0, -0.35, -5.0), plinth_stone, root, bevel=0.04)
    make_box("PlatformCurb", (13.9, 1.35, 0.22), (0.0, -2.75, 0.22), (0.0, 0.0, 0.0), dome_cream, root, 0.02)

    # 2) Main Station Pavilion Core (y in [-1.85, +2.45], z = 0.26 .. 4.78m)
    make_box("StationCore", (13.0, 4.3, 4.55), (0.0, 0.30, 2.52), (0.0, 0.0, 0.0), sandstone, root, 0.05)
    make_box("UpperCornice", (13.5, 4.65, 0.34), (0.0, 0.25, 4.86), (0.0, 0.0, 0.0), ochre_trim, root, 0.03)

    # 3) 5-Bay Arabian Pointed/Horseshoe Arched Colonnade facing -Y (y = -2.62m)
    col_xs = [-6.25, -3.75, -1.25, 1.25, 3.75, 6.25]
    for ci, cx in enumerate(col_xs):
        make_box(f"ColBase_{ci}", (0.64, 0.64, 0.40), (cx, -2.62, 0.46), (0.0, 0.0, 0.0), ochre_trim, root, 0.02)
        make_cylinder(f"ColShaft_{ci}", 0.22, 2.45, 8, (cx, -2.62, 1.88), (0.0, 0.0, math.pi / 8.0), dome_cream, root, 0.015)
        make_battered_box(f"ColCap_{ci}", (0.46, 0.46), (0.70, 0.70), 0.32, (cx, -2.62, 3.08), ochre_trim, root, bevel=0.02)

    # 5 True Untwisted Curved Arabian Pointed Arches cleanly separated by proud spandrel piers (z = 3.38 .. 4.62m)
    for bi in range(5):
        bx = -5.0 + bi * 2.50
        make_moorish_arch(
            f"ArcadeArch_{bi}",
            span_w=1.92,
            total_h=1.18,
            spring_h=0.16,
            depth=0.54,
            arch_thick=0.26,
            location=(bx, -2.62, 3.38),
            material=sandstone if bi % 2 == 0 else ochre_trim,
            parent=root,
            pointed=0.34,
            horseshoe=0.12,
            segments=16,
        )
        # Recessed rear wall arched ticket windows & central doorway (y = -1.86)
        if bi == 2:
            make_moorish_arch(
                "MainDoorArch",
                span_w=1.45,
                total_h=2.75,
                spring_h=1.70,
                depth=0.30,
                arch_thick=0.28,
                location=(0.0, -1.86, 0.28),
                material=ochre_trim,
                parent=root,
                pointed=0.30,
                horseshoe=0.10,
            )
            make_box("MainDoorLeaves", (1.28, 0.16, 2.02), (0.0, -1.78, 1.30), (0.0, 0.0, 0.0), door_wood, root, 0.015)
            make_box("MainTransomGlow", (0.88, 0.14, 0.56), (0.0, -1.80, 2.42), (0.0, 0.0, 0.0), arch_glow, root, 0.01)
        else:
            make_moorish_arch(
                f"TicketWinArch_{bi}",
                span_w=1.18,
                total_h=1.95,
                spring_h=1.15,
                depth=0.26,
                arch_thick=0.24,
                location=(bx, -1.86, 0.92),
                material=ochre_trim,
                parent=root,
                pointed=0.28,
                horseshoe=0.10,
            )
            make_box(f"TicketWinGlow_{bi}", (0.98, 0.12, 1.24), (bx, -1.81, 1.56), (0.0, 0.0, 0.0), arch_glow, root, 0.01)
            make_box(f"TicketWinCrownGlow_{bi}", (0.58, 0.12, 0.54), (bx, -1.81, 2.34), (0.0, 0.0, 0.0), arch_glow, root, 0.01)
            make_box(f"TicketWinSill_{bi}", (1.38, 0.28, 0.14), (bx, -1.90, 0.92), (0.0, 0.0, 0.0), dome_cream, root, 0.01)

    for ci, cx in enumerate(col_xs):
        make_box(f"ArcadePier_{ci}", (0.28, 0.62, 1.24), (cx, -2.62, 4.00), (0.0, 0.0, 0.0), ochre_trim, root, 0.02)

    # 4) Sloped Sun-Shade Awning Canopy projecting smoothly from BELOW the pointed arch crowns (z = 3.36 -> 3.04, y = -2.85 -> -3.55)
    # This keeps all 5 Moorish pointed arches above completely unobstructed!
    make_box("CanopySlab", (13.3, 1.10, 0.11), (0.0, -3.14, 3.22), (0.28, 0.0, 0.0), awning_clay, root, 0.015)
    make_box("CanopyValance", (13.32, 0.09, 0.18), (0.0, -3.65, 3.04), (0.0, 0.0, 0.0), ochre_trim, root, 0.01)
    for ri in range(13):
        rx = -6.0 + ri * 1.0
        make_box(f"CanopyRafter_{ri}", (0.09, 1.12, 0.09), (rx, -3.14, 3.14), (0.28, 0.0, 0.0), timber, root, 0.008)
    for cx in col_xs:
        make_box(f"CanopyBracket_{cx}", (0.10, 0.56, 0.08), (cx, -2.92, 2.95), (-0.58, 0.0, 0.0), brass, root, 0.008)

    # 5) 6 Hanging Brass Lanterns (Đèn lồng) suspended cleanly UNDER the awning canopy (z <= 3.12m, never poking canopy roof!)
    for li, lx in enumerate((-5.0, -2.5, -0.95, 0.95, 2.5, 5.0)):
        make_cylinder(f"LanternChain_{li}", 0.020, 0.30, 6, (lx, -3.28, 2.97), (0.0, 0.0, 0.0), brass, root, 0.004)
        make_cone(f"LanternCap_{li}", 0.18, 0.04, 0.16, 6, (lx, -3.28, 2.78), (0.0, 0.0, 0.0), brass, root)
        make_cylinder(f"LanternGlass_{li}", 0.14, 0.26, 6, (lx, -3.28, 2.60), (0.0, 0.0, 0.0), arch_glow, root, 0.01)
        make_cone(f"LanternBot_{li}", 0.15, 0.03, 0.14, 6, (lx, -3.28, 2.42), (math.pi, 0.0, 0.0), brass, root)

    # 6) Ornate Heritage Station Signboard (Biển ga) centered cleanly above middle arch + Side Hanging Blade Sign
    make_box("StationSignFrame", (4.4, 0.24, 0.80), (0.0, -2.95, 4.92), (0.0, 0.0, 0.0), brass, root, 0.02)
    make_box("StationSignBoard", (4.2, 0.26, 0.66), (0.0, -2.97, 4.92), (0.0, 0.0, 0.0), sign_teal, root, 0.015)
    make_box("StationSignCream", (3.85, 0.28, 0.46), (0.0, -2.99, 4.92), (0.0, 0.0, 0.0), sign_cream, root, 0.01)
    for li, lx in enumerate((-1.35, -0.78, -0.22, 0.32, 0.88, 1.38)):
        make_box(f"SignGlyph_{li}", (0.36, 0.06, 0.22), (lx, -3.13, 4.92), (0.0, 0.0, 0.0), sign_teal, root, 0.005)

    make_box("BladeBracket", (1.05, 0.08, 0.08), (-6.82, -2.62, 2.82), (0.0, 0.0, 0.0), brass, root, 0.01)
    make_box("BladeSignBoard", (0.76, 0.10, 0.44), (-6.98, -2.62, 2.52), (0.0, 0.0, 0.0), sign_teal, root, 0.01)
    make_box("BladeSignFace", (0.62, 0.12, 0.30), (-6.98, -2.62, 2.52), (0.0, 0.0, 0.0), sign_cream, root, 0.008)

    # 7) Sculpted Ribbed Central Arabian Dome on Octagonal Drum + Brass Crescent Finial + Sawtooth Parapet
    make_cylinder("DomeDrum", 2.45, 0.98, 8, (0.0, 0.40, 5.36), (0.0, 0.0, math.pi / 8.0), sandstone, root, 0.02)
    make_cylinder("DomeNeckRing", 2.55, 0.22, 16, (0.0, 0.40, 5.90), (0.0, 0.0, 0.0), ochre_trim, root, 0.02, smooth=True)
    for di in range(8):
        ang = di * (math.tau / 8.0)
        make_box(f"DrumWin_{di}", (0.45, 0.18, 0.48), (math.sin(ang) * 2.30, 0.40 - math.cos(ang) * 2.30, 5.40), (0.0, 0.0, ang), arch_glow, root, 0.01)

    bm_d = bmesh.new()
    n_u, n_v = 24, 14
    d_rings = []
    for iv in range(n_v + 1):
        v = iv / float(n_v)
        ang_v = v * math.pi * 0.52
        r_v = 2.38 * math.cos(ang_v * 0.96) * (1.0 + 0.08 * math.sin(v * math.pi))
        z_v = 5.96 + 2.15 * math.sin(ang_v) + 0.28 * (v ** 3)
        row = []
        for iu in range(n_u):
            ang_u = (iu / float(n_u)) * math.tau
            rib = 1.0 + 0.028 * math.cos(ang_u * 12.0) * math.sin(v * math.pi)
            row.append(bm_d.verts.new((math.cos(ang_u) * r_v * rib, 0.40 + math.sin(ang_u) * r_v * rib, z_v)))
        d_rings.append(row)
    for iv in range(n_v):
        for iu in range(n_u):
            niu = (iu + 1) % n_u
            bm_d.faces.new((d_rings[iv][iu], d_rings[iv][niu], d_rings[iv + 1][niu], d_rings[iv + 1][iu]))
    bm_d.faces.new(d_rings[-1])
    _link_obj("CentralRibbedDome", bm_d, dome_cream, root, smooth=True)

    make_cylinder("FinialMast", 0.07, 1.15, 10, (0.0, 0.40, 8.72), (0.0, 0.0, 0.0), brass, root, 0.01, smooth=True)
    make_icosphere("FinialOrbA", 0.19, 2, (1.0, 1.0, 0.85), (0.0, 0.40, 8.46), (0.0, 0.0, 0.0), brass, root)
    make_icosphere("FinialOrbB", 0.13, 2, (1.0, 1.0, 0.85), (0.0, 0.40, 8.92), (0.0, 0.0, 0.0), brass, root)

    for mx in (-6.0, -5.0, -4.0, -3.0, 3.0, 4.0, 5.0, 6.0):
        make_box(f"StnMerlonBase_{mx}", (0.56, 0.34, 0.42), (mx, -1.78, 5.24), (0.0, 0.0, 0.0), sandstone, root, 0.02)
        make_box(f"StnMerlonTip_{mx}", (0.34, 0.28, 0.28), (mx, -1.78, 5.56), (0.0, 0.0, 0.0), ochre_trim, root, 0.015)

    return _export_glb(root, "prop_desert_station_arch", smooth_prefixes=("ColShaft", "CentralRibbedDome", "Finial"))


# ---------------------------------------------------------------------------
# 6. Egypt Nile: Lofted Planked Wooden Felucca Sailboat (`prop_felucca_sailboat.glb`)
# ---------------------------------------------------------------------------


def build_prop_felucca_sailboat():
    reset_scene()
    root = create_empty("prop_felucca_sailboat")

    hull_teak = mat_hex("FeluccaHullTeak", "#583A23", 0.82)
    hull_cedar = mat_hex("FeluccaHullCedar", "#6D492E", 0.84)
    hull_dark = mat_hex("FeluccaKeelDark", "#3A2516", 0.86)
    deck_wood = mat_hex("FeluccaDeckPlank", "#8B6441", 0.85)
    stripe_teal = mat_hex("FeluccaNileTeal", "#2B7885", 0.72)
    stripe_ochre = mat_hex("FeluccaOchreTrim", "#D89D43", 0.74)
    mast_wood = mat_hex("FeluccaMastSpar", "#63452C", 0.82)
    rope_hemp = mat_hex("FeluccaRope", "#A89068", 0.90)
    sail_linen = mat_hex("FeluccaLateenSail", "#F4ECDC", 0.85)
    sail_hem = mat_hex("FeluccaSailHem", "#DFCCA6", 0.88)
    cushion_red = mat_hex("FeluccaCushionRed", "#B54533", 0.88)
    brass = mat_hex("FeluccaBrass", "#C49844", 0.40, metallic=0.68)
    lantern_glow = mat_hex("FeluccaLantern", "#FFBF66", 0.40, emission_hex="#FFBF66", emission_strength=1.5)

    # Hull stations (waterline z = 0.0)
    stations = [
        (-2.95, 0.14, 0.18, 0.80),
        (-2.50, 0.56, -0.22, 0.75),
        (-1.85, 0.86, -0.44, 0.69),
        (-1.05, 1.00, -0.50, 0.64),
        (-0.20, 1.04, -0.52, 0.62),
        (0.65, 0.98, -0.50, 0.64),
        (1.45, 0.84, -0.44, 0.70),
        (2.15, 0.60, -0.30, 0.79),
        (2.75, 0.30, -0.10, 0.89),
        (3.28, 0.05, 0.25, 1.02),
    ]
    n_prof = 11

    def _hull_pt(sx: float, hb: float, zk: float, zs: float, s: float, flare: float = 1.0) -> tuple[float, float, float]:
        abs_s = abs(s)
        y = math.copysign(hb * (abs_s ** 0.78) * flare, s)
        z = zk + (zs - zk) * (abs_s ** 1.38)
        return (sx, y, z)

    def _station_geom(x_q: float) -> tuple[float, float, float]:
        for k in range(len(stations) - 1):
            x0, hb0, zk0, zs0 = stations[k]
            x1, hb1, zk1, zs1 = stations[k + 1]
            if x0 <= x_q <= x1:
                t = (x_q - x0) / max(1e-5, x1 - x0)
                return (hb0 + (hb1 - hb0) * t, zk0 + (zk1 - zk0) * t, zs0 + (zs1 - zs0) * t)
        return (0.9, -0.45, 0.65)

    # 1) Lofted curved wooden shell
    bm_hull = bmesh.new()
    outer_grid = []
    inner_grid = []
    wall_t = 0.065
    for sx, hb, zk, zs in stations:
        row_out = []
        row_in = []
        for ip in range(n_prof):
            s = -1.0 + 2.0 * (ip / float(n_prof - 1))
            row_out.append(bm_hull.verts.new(_hull_pt(sx, hb, zk, zs, s)))
            row_in.append(bm_hull.verts.new(_hull_pt(sx, max(0.02, hb - wall_t), zk + wall_t * 1.15, zs - 0.015, s)))
        outer_grid.append(row_out)
        inner_grid.append(row_in)

    for si in range(len(stations) - 1):
        for ip in range(n_prof - 1):
            bm_hull.faces.new((outer_grid[si][ip], outer_grid[si + 1][ip], outer_grid[si + 1][ip + 1], outer_grid[si][ip + 1]))
            bm_hull.faces.new((inner_grid[si][ip + 1], inner_grid[si + 1][ip + 1], inner_grid[si + 1][ip], inner_grid[si][ip]))
        bm_hull.faces.new((outer_grid[si][0], inner_grid[si][0], inner_grid[si + 1][0], outer_grid[si + 1][0]))
        bm_hull.faces.new((inner_grid[si][-1], outer_grid[si][-1], outer_grid[si + 1][-1], inner_grid[si + 1][-1]))

    for ip in range(n_prof - 1):
        bm_hull.faces.new((outer_grid[0][ip + 1], inner_grid[0][ip + 1], inner_grid[0][ip], outer_grid[0][ip]))
        bm_hull.faces.new((outer_grid[-1][ip], inner_grid[-1][ip], inner_grid[-1][ip + 1], outer_grid[-1][ip + 1]))
    _link_obj("FeluccaHullShell", bm_hull, hull_teak, root, smooth=True)

    # 2) Clinker-planked exterior hull strakes & sheer stripes
    strake_bands = [
        (0.84, 0.99, stripe_teal, "HullSheerTeal"),
        (0.75, 0.84, stripe_ochre, "HullTrimOchre"),
        (0.56, 0.74, hull_cedar, "HullStrakeUpper"),
        (0.36, 0.56, hull_teak, "HullStrakeMid"),
        (0.16, 0.36, hull_dark, "HullStrakeLower"),
    ]
    for s_lo, s_hi, s_mat, s_name in strake_bands:
        bm_st = bmesh.new()
        for side in (-1.0, 1.0):
            r_lo = []
            r_hi = []
            for sx, hb, zk, zs in stations:
                r_lo.append(bm_st.verts.new(_hull_pt(sx, hb + 0.018, zk, zs, side * s_lo)))
                r_hi.append(bm_st.verts.new(_hull_pt(sx, hb + 0.028, zk, zs, side * s_hi)))
            for si in range(len(stations) - 1):
                if side > 0:
                    bm_st.faces.new((r_lo[si], r_lo[si + 1], r_hi[si + 1], r_hi[si]))
                else:
                    bm_st.faces.new((r_hi[si], r_hi[si + 1], r_lo[si + 1], r_lo[si]))
        bmesh.ops.solidify(bm_st, geom=bm_st.faces[:], thickness=0.025)
        _link_obj(s_name, bm_st, s_mat, root, smooth=True)

    # Keel spine, stempost, stern rudder & tiller
    bm_k = bmesh.new()
    keel_pts = [(sx, 0.0, zk) for sx, _, zk, _ in stations]
    k_bot = [bm_k.verts.new((px, -0.055, pz - 0.10)) for px, _, pz in keel_pts]
    k_top = [bm_k.verts.new((px, -0.055, pz + 0.05)) for px, _, pz in keel_pts]
    kr_bot = [bm_k.verts.new((px, 0.055, pz - 0.10)) for px, _, pz in keel_pts]
    kr_top = [bm_k.verts.new((px, 0.055, pz + 0.05)) for px, _, pz in keel_pts]
    for si in range(len(stations) - 1):
        bm_k.faces.new((k_bot[si], k_bot[si + 1], k_top[si + 1], k_top[si]))
        bm_k.faces.new((kr_top[si], kr_top[si + 1], kr_bot[si + 1], kr_bot[si]))
        bm_k.faces.new((kr_bot[si], kr_bot[si + 1], k_bot[si + 1], k_bot[si]))
        bm_k.faces.new((k_top[si], k_top[si + 1], kr_top[si + 1], kr_top[si]))
    _link_obj("FeluccaKeelSpine", bm_k, hull_dark, root, smooth=False)

    make_box("StemPost", (0.14, 0.10, 1.15), (3.32, 0.0, 0.78), (0.0, 0.34, 0.0), hull_dark, root, 0.015)
    make_box("RudderBlade", (0.52, 0.07, 0.92), (-3.05, 0.0, 0.24), (0.0, -0.14, 0.0), hull_dark, root, 0.015)
    make_cylinder("TillerArm", 0.032, 1.05, 8, (-2.68, 0.0, 0.78), (0.0, math.pi * 0.5 - 0.08, 0.0), deck_wood, root, 0.006, smooth=True)

    # 3) Fitted Tapered Deck Floorboards & Curved Internal Hull Ribs (100% INSIDE the curved hull—zero poke-through!)
    bm_fl = bmesh.new()
    for pi in range(-3, 4):
        y_off = pi * 0.18
        # Compute safe x span inside the hull at y_off
        max_x = 1.95 - abs(pi) * 0.22
        bmesh.ops.create_cube(bm_fl, size=1.0)
        for v in bm_fl.verts[-8:]:
            v.co.x = 0.05 + v.co.x * (max_x * 2.0)
            v.co.y = y_off + v.co.y * 0.15
            v.co.z = 0.06 + v.co.z * 0.05
    _link_obj("FeluccaFloorPlanks", bm_fl, deck_wood, root, smooth=False)

    # Curved U-shaped internal hull ribs matching inner shell
    bm_ribs = bmesh.new()
    for rx in (-1.85, -1.15, -0.45, 0.25, 0.95, 1.65):
        hb_r, zk_r, zs_r = _station_geom(rx)
        rib_in = max(0.05, hb_r - wall_t - 0.015)
        rib_zk = zk_r + wall_t + 0.02
        rib_zs = zs_r - 0.05
        prof_pts = [_hull_pt(rx, rib_in, rib_zk, rib_zs, -0.92 + 1.84 * (k / 8.0)) for k in range(9)]
        r_f = [bm_ribs.verts.new((px - 0.03, py, pz)) for px, py, pz in prof_pts]
        r_b = [bm_ribs.verts.new((px + 0.03, py, pz)) for px, py, pz in prof_pts]
        r_fi = [bm_ribs.verts.new((px - 0.03, py * 0.88, pz + 0.055)) for px, py, pz in prof_pts]
        r_bi = [bm_ribs.verts.new((px + 0.03, py * 0.88, pz + 0.055)) for px, py, pz in prof_pts]
        for k in range(8):
            bm_ribs.faces.new((r_f[k], r_f[k + 1], r_fi[k + 1], r_fi[k]))
            bm_ribs.faces.new((r_bi[k], r_bi[k + 1], r_b[k + 1], r_b[k]))
            bm_ribs.faces.new((r_fi[k], r_fi[k + 1], r_bi[k + 1], r_bi[k]))
            bm_ribs.faces.new((r_b[k], r_b[k + 1], r_f[k + 1], r_f[k]))
    _link_obj("FeluccaInnerRibs", bm_ribs, hull_dark, root, smooth=False)

    for bi, (bx, has_cushion) in enumerate(((-1.60, True), (-0.65, True), (0.35, False), (1.35, True))):
        hb_b, _, zs_b = _station_geom(bx)
        bw = max(0.6, (hb_b - 0.14) * 1.80)
        make_box(f"ThwartBench_{bi}", (0.34, bw, 0.07), (bx, 0.0, zs_b - 0.14), (0.0, 0.0, 0.0), deck_wood, root, 0.01)
        if has_cushion:
            make_box(f"NileCushion_{bi}", (0.30, bw * 0.72, 0.08), (bx, 0.0, zs_b - 0.08), (0.0, 0.0, 0.0), cushion_red if bi % 2 == 0 else stripe_teal, root, 0.02)

    make_cylinder("RopeCoil", 0.22, 0.08, 12, (2.25, 0.08, 0.56), (0.0, 0.0, 0.0), rope_hemp, root, 0.02, smooth=True)
    make_cylinder("LanternStaff", 0.025, 0.48, 6, (3.22, 0.0, 1.35), (0.0, 0.18, 0.0), brass, root, 0.005)
    make_icosphere("BowLantern", 0.11, 1, (1.0, 1.0, 1.3), (3.28, 0.0, 1.56), (0.0, 0.0, 0.0), lantern_glow, root)

    # 4) Tapered Timber Mast, Shrouds & Curved Spliced Lateen Yard Spar
    mast = make_cone("FeluccaMast", 0.105, 0.055, 5.85, 12, (0.30, 0.0, 3.05), (0.0, -0.06, 0.0), mast_wood, root)
    set_shading(mast, smooth=True)

    for s_side in (-1.0, 1.0):
        p_top = Vector((0.15, 0.0, 5.72))
        p_gun = Vector((-0.55, s_side * 0.92, 0.62))
        sv = p_top - p_gun
        sm = (p_top + p_gun) * 0.5
        rot = sv.to_track_quat("Z", "Y").to_euler()
        make_cylinder(f"Shroud_{s_side}", 0.014, sv.length, 6, (sm.x, sm.y, sm.z), (rot.x, rot.y, rot.z), rope_hemp, root, 0.0)
    p_stay = Vector((3.22, 0.0, 1.02))
    p_mtop = Vector((0.15, 0.0, 5.75))
    fv = p_mtop - p_stay
    fm = (p_mtop + p_stay) * 0.5
    frot = fv.to_track_quat("Z", "Y").to_euler()
    make_cylinder("Forestay", 0.014, fv.length, 6, (fm.x, fm.y, fm.z), (frot.x, frot.y, frot.z), rope_hemp, root, 0.0)

    pt_tack = Vector((2.65, 0.03, 1.25))
    pt_peak = Vector((-2.45, 0.05, 7.10))
    pt_clew = Vector((-2.15, 0.06, 1.65))

    def _yard_pt(u: float) -> Vector:
        base = pt_tack.lerp(pt_peak, u)
        return Vector((base.x, base.y + 0.10 * math.sin(u * math.pi), base.z + 0.24 * math.sin(u * math.pi)))

    bm_y = bmesh.new()
    ny_seg = 16
    y_rings = []
    for iy in range(ny_seg + 1):
        u = iy / float(ny_seg)
        pc = _yard_pt(u)
        tan = (_yard_pt(min(1.0, u + 0.02)) - _yard_pt(max(0.0, u - 0.02))).normalized()
        b1 = tan.cross(Vector((0.0, 1.0, 0.0))).normalized()
        b2 = tan.cross(b1).normalized()
        rad = 0.072 * (1.0 - 0.42 * abs(u - 0.45))
        y_rings.append([bm_y.verts.new(pc + b1 * math.cos((ic / 8.0) * math.tau) * rad + b2 * math.sin((ic / 8.0) * math.tau) * rad) for ic in range(8)])
    for iy in range(ny_seg):
        for ic in range(8):
            nic = (ic + 1) % 8
            bm_y.faces.new((y_rings[iy][ic], y_rings[iy][nic], y_rings[iy + 1][nic], y_rings[iy + 1][ic]))
    bm_y.faces.new(list(reversed(y_rings[0])))
    bm_y.faces.new(y_rings[-1])
    _link_obj("LateenYardSpar", bm_y, mast_wood, root, smooth=True)

    # 5) Wind-Billowed Triangular Lateen Sail + Woven Hem
    bm_s = bmesh.new()
    nu, nv = 20, 16
    v_tack = bm_s.verts.new(pt_tack)
    cols = []
    for iu in range(1, nu + 1):
        u = iu / float(nu)
        col_v = []
        foot_pt = pt_tack.lerp(pt_clew, u) + Vector((0.0, 0.14 * math.sin(u * math.pi), -0.18 * math.sin(u * math.pi)))
        luff_pt = _yard_pt(u)
        for iv in range(nv + 1):
            v = iv / float(nv)
            p = foot_pt.lerp(luff_pt, v)
            belly = 0.62 * (math.sin(u * math.pi) ** 0.85) * math.sin(v * math.pi) * (1.0 - 0.15 * v)
            ripple = 0.045 * math.sin(u * math.pi * 3.0 + v * 4.0) * math.sin(v * math.pi)
            leech_curve = 0.18 * math.sin(v * math.pi) * (u ** 2)
            col_v.append(bm_s.verts.new((p.x - leech_curve, p.y + belly + ripple, p.z)))
        cols.append(col_v)

    for iv in range(nv):
        bm_s.faces.new((v_tack, cols[0][iv], cols[0][iv + 1]))
    for iu in range(len(cols) - 1):
        c0 = cols[iu]
        c1 = cols[iu + 1]
        for iv in range(nv):
            bm_s.faces.new((c0[iv], c1[iv], c1[iv + 1], c0[iv + 1]))
    bmesh.ops.solidify(bm_s, geom=bm_s.faces[:], thickness=0.038)
    _link_obj("FeluccaLateenSail", bm_s, sail_linen, root, smooth=True)

    bm_hem = bmesh.new()
    foot_pts = [pt_tack.lerp(pt_clew, iu / float(nu)) + Vector((0.0, 0.14 * math.sin((iu / float(nu)) * math.pi), -0.18 * math.sin((iu / float(nu)) * math.pi))) for iu in range(nu + 1)]
    for iu in range(nu):
        p0, p1 = foot_pts[iu], foot_pts[iu + 1]
        v0 = bm_hem.verts.new((p0.x, p0.y - 0.025, p0.z - 0.03))
        v1 = bm_hem.verts.new((p1.x, p1.y - 0.025, p1.z - 0.03))
        v2 = bm_hem.verts.new((p1.x, p1.y + 0.035, p1.z + 0.06))
        v3 = bm_hem.verts.new((p0.x, p0.y + 0.035, p0.z + 0.06))
        bm_hem.faces.new((v0, v1, v2, v3))
    bmesh.ops.solidify(bm_hem, geom=bm_hem.faces[:], thickness=0.03)
    _link_obj("SailFootHem", bm_hem, sail_hem, root, smooth=True)

    p_stern = Vector((-2.45, 0.38, 0.72))
    sh_v = pt_clew - p_stern
    sh_m = (pt_clew + p_stern) * 0.5
    sh_r = sh_v.to_track_quat("Z", "Y").to_euler()
    make_cylinder("SheetLine", 0.015, sh_v.length, 6, (sh_m.x, sh_m.y, sh_m.z), (sh_r.x, sh_r.y, sh_r.z), rope_hemp, root, 0.0)

    return _export_glb(root, "prop_felucca_sailboat")


# ---------------------------------------------------------------------------
# 7. Andes / China / Alps: Layered Waterfall Cascade & Foam Plunge Pool
# ---------------------------------------------------------------------------


def build_landmark_waterfall_cascade():
    reset_scene()
    root = create_empty("landmark_waterfall_cascade")

    basalt_wet = mat_hex("WaterfallWetBasalt", "#323839", 0.28)
    rock_ledge = mat_hex("WaterfallRockLedge", "#464D4E", 0.38)
    rock_moss = mat_hex("WaterfallMossRock", "#415940", 0.78)
    aqua_deep = mat_hex("WaterfallAquaDeep", "#67B0C9", 0.18)
    aqua_light = mat_hex("WaterfallAquaLight", "#9FD7E6", 0.28)
    foam_pure = mat_hex("WaterfallFoamWhite", "#F3FBFC", 0.66)
    foam_mist = mat_hex("WaterfallMistCrest", "#DFF1F5", 0.72)

    # 1) Natural Stepped Wet Basalt Cliff Amphitheater (multi-ring strata shelves, ZERO boxy monolith walls)
    cliff_tiers = [
        (
            "CliffTier_0",
            [(-1.2, 5.8), (1.2, 5.4), (3.8, 5.0), (6.0, 4.9), (8.4, 4.4)],
            24,
            17,
            basalt_wet,
            (0.0, 2.3),
            (1.28, 0.74),
        ),
        (
            "CliffTier_1",
            [(7.6, 4.6), (10.0, 4.3), (12.4, 4.4), (14.6, 3.9), (16.8, 3.7)],
            24,
            31,
            rock_ledge,
            (-0.25, 2.45),
            (1.20, 0.70),
        ),
        (
            "CliffTier_2",
            [(15.8, 3.9), (18.4, 3.6), (20.8, 3.5), (22.8, 3.2), (24.6, 2.9)],
            22,
            47,
            basalt_wet,
            (0.20, 2.60),
            (1.12, 0.68),
        ),
    ]
    for cname, rings, ns, sd, cmat, off, strc in cliff_tiers:
        make_fluted_rock_tier(cname, rings, ns, sd, cmat, root, xy_offset=off, stretch=strc, flute_amp=0.30, gully_count=9)

    # Flanking stepped rocky crag shoulders & canyon rim cheeks framing the top water gorge asymmetrically
    wing_crags = [
        ("CliffCrag_L0", [(-1.2, 4.0), (2.8, 3.6), (6.8, 3.2), (10.5, 2.6), (13.8, 1.7)], (-5.6, 1.5), 11, basalt_wet),
        ("CliffCrag_L1", [(11.5, 3.2), (15.8, 2.8), (20.2, 2.5), (24.0, 2.1), (25.6, 1.5)], (-4.6, 2.0), 29, rock_ledge),
        ("CliffCrag_R0", [(-1.2, 4.2), (3.2, 3.7), (7.6, 3.3), (11.8, 2.7), (15.2, 1.8)], (5.8, 1.4), 41, basalt_wet),
        ("CliffCrag_R1", [(11.0, 3.1), (15.2, 2.7), (19.6, 2.4), (23.2, 2.0), (24.7, 1.4)], (4.7, 2.1), 53, rock_ledge),
    ]
    for wname, wrings, woff, wsd, wmat in wing_crags:
        make_fluted_rock_tier(wname, wrings, 16, wsd, wmat, root, xy_offset=woff, stretch=(1.05, 0.92), flute_amp=0.32, gully_count=6)

    # Protruding wet ledges & mossy side boulders dividing the waterfall into organic steps
    for li, (lx, ly, lz, sx, sy, sz, mat_r) in enumerate(
        [
            (-1.1, 0.20, 17.6, 2.5, 1.3, 1.1, rock_ledge),
            (1.6, 0.05, 13.0, 2.0, 1.2, 1.0, basalt_wet),
            (-0.3, -0.35, 8.0, 2.8, 1.4, 1.2, rock_ledge),
            (-4.4, -0.45, 1.1, 2.3, 1.7, 1.5, rock_moss),
            (4.5, -0.50, 1.2, 2.4, 1.7, 1.5, rock_moss),
            (-4.2, 0.70, 9.2, 2.0, 1.5, 2.5, basalt_wet),
            (4.3, 0.65, 13.8, 2.1, 1.5, 2.6, basalt_wet),
            (-3.4, 0.95, 22.8, 1.9, 1.5, 2.2, rock_moss),
            (3.5, 0.90, 23.0, 2.0, 1.5, 2.2, rock_moss),
            (-5.8, 1.40, 4.2, 2.1, 1.7, 2.4, rock_moss),
            (5.9, 1.30, 5.2, 2.2, 1.7, 2.6, rock_ledge),
            (0.0, 2.85, 23.8, 3.8, 1.8, 1.1, basalt_wet),
        ]
    ):
        make_icosphere(
            f"CascadeRock_{li}",
            1.12,
            2,
            (sx, sy, sz),
            (lx, ly, lz),
            (((li % 3) - 1) * 0.14, (((li + 1) % 3) - 1) * 0.12, 0.55 * li),
            mat_r,
            root,
            jitter=0.28,
            seed=300 + li * 11,
        )

    # Top Gorge River Spill Sheet feeding cleanly over the lip (z = 25.4 -> 24.4, y = +3.0 -> +0.45, ZERO dark gap!)
    bm_lip = bmesh.new()
    lip_grid = []
    for iy in range(10):
        ty = iy / 9.0  # 0 at back gorge, 1 at crest drop
        y_cur = 2.95 - ty * 2.50
        z_cur = 25.65 - 1.15 * (ty ** 2.4)
        w_cur = 4.6 + 1.4 * ty
        row = []
        for ix in range(13):
            tx = (ix / 12.0) - 0.5
            wave = 0.12 * math.sin(tx * 12.0 + ty * 4.0)
            row.append(bm_lip.verts.new((tx * w_cur, y_cur, z_cur + wave)))
        lip_grid.append(row)
    for iy in range(9):
        for ix in range(12):
            bm_lip.faces.new((lip_grid[iy][ix], lip_grid[iy][ix + 1], lip_grid[iy + 1][ix + 1], lip_grid[iy + 1][ix]))
    bmesh.ops.solidify(bm_lip, geom=bm_lip.faces[:], thickness=0.22)
    _link_obj("WaterRiverLip", bm_lip, aqua_deep, root, smooth=True)

    def _build_curved_water_veil(
        vname: str,
        x_center: float,
        z_top: float,
        z_bot: float,
        w_top: float,
        w_bot: float,
        y_crest: float,
        y_plunge: float,
        arc_out: float,
        thick: float,
        mat_w: bpy.types.Material,
        seed_w: int,
        nx: int = 12,
        nz: int = 28,
        taper_ends: bool = False,
    ):
        bm = bmesh.new()
        grid = []
        for iz in range(nz + 1):
            tz = iz / float(nz)  # 0 at bottom, 1 at top lip
            z_cur = z_bot + tz * (z_top - z_bot)
            y_base = y_plunge + (y_crest - y_plunge) * (tz ** 1.45) - arc_out * math.sin(tz * math.pi)
            ledge_bounce = 0.28 * math.exp(-(((tz - 0.68) / 0.08) ** 2)) + 0.34 * math.exp(-(((tz - 0.31) / 0.09) ** 2))
            w_cur = w_bot + (w_top - w_bot) * (tz ** 0.72)
            if taper_ends:
                # Feather both bottom dispersion and natural stream ends
                w_cur *= 0.48 + 0.52 * math.sin(min(1.0, tz * 1.45) * math.pi * 0.5)
            row = []
            for ix in range(nx + 1):
                tx = (ix / float(nx)) - 0.5
                edge_wave = 0.16 * math.sin(tz * 8.5 + seed_w) * (abs(tx) * 2.0)
                cascade_rip = (
                    0.12 * math.cos(tx * 11.0 + tz * 6.5 + seed_w)
                    + 0.08 * math.sin(tx * 17.0 - tz * 9.0 + seed_w * 0.6)
                ) * (1.0 - abs(tx) * 1.1)
                x_cur = x_center + tx * w_cur + edge_wave
                y_cur = y_base - ledge_bounce - cascade_rip + 0.18 * (abs(tx) ** 1.8)
                row.append(bm.verts.new((x_cur, y_cur, z_cur)))
            grid.append(row)

        for iz in range(nz):
            for ix in range(nx):
                bm.faces.new((grid[iz][ix], grid[iz][ix + 1], grid[iz + 1][ix + 1], grid[iz + 1][ix]))
        bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=thick)
        _link_obj(vname, bm, mat_w, root, smooth=True)

    # 2) Layer 1: Deep Aqua Main Water Sheet (seamless curve down from WaterRiverLip)
    _build_curved_water_veil("WaterSheet_Main", 0.0, 25.15, -0.8, 5.5, 8.0, 0.55, -1.65, 1.30, 0.22, aqua_deep, 11, 14, 30)

    # 3) Layer 2: Mid Braided Aqua-Light Ribbons splitting around wet ledges
    for args in [
        ("StreamBraid_L", -1.85, 25.05, -0.5, 2.3, 3.3, 0.42, -2.00, 1.50, 0.16, aqua_light, 23),
        ("StreamBraid_C", 0.15, 25.00, -0.5, 2.7, 3.6, 0.34, -2.10, 1.68, 0.16, aqua_light, 37),
        ("StreamBraid_R", 1.95, 24.95, -0.5, 2.2, 3.1, 0.44, -1.95, 1.42, 0.16, aqua_light, 51),
    ]:
        _build_curved_water_veil(*args)

    # 4) Layer 3: Multi-Stage Cascading White Foam Curtains (Upper Drop -> Mid Bounce Plumes -> Lower Fan)
    for args in [
        # Continuous slender aerated guide ribbons
        ("FoamStream_L1", -2.15, 25.00, -0.1, 0.85, 1.35, 0.32, -2.20, 1.48, 0.10, foam_pure, 61, 8, 28, True),
        ("FoamStream_C", 0.10, 24.95, -0.1, 1.10, 1.85, 0.28, -2.38, 1.72, 0.11, foam_pure, 89, 8, 28, True),
        ("FoamStream_R1", 2.15, 24.90, -0.1, 0.85, 1.35, 0.34, -2.18, 1.42, 0.10, foam_mist, 97, 8, 28, True),
        # Upper stage crest veil cascading onto the z=17.5 shelf
        ("FoamStageTop_L", -1.10, 25.05, 15.8, 1.45, 2.05, 0.26, -0.95, 0.85, 0.11, foam_pure, 113, 10, 18, True),
        ("FoamStageTop_R", 1.25, 25.00, 15.6, 1.35, 1.95, 0.28, -0.90, 0.80, 0.11, foam_mist, 127, 10, 18, True),
        # Mid-ledge bounce veil blooming outward after z=17.5 rock shelf
        ("FoamStageMid_L", -1.35, 17.8, 6.8, 1.35, 2.35, -0.85, -1.55, 0.95, 0.12, foam_pure, 139, 10, 18, True),
        ("FoamStageMid_R", 1.45, 17.4, 6.6, 1.30, 2.25, -0.80, -1.50, 0.90, 0.12, foam_pure, 149, 10, 18, True),
        # Lower aerated plunge fan exploding off z=8.0 ledge into pool
        ("FoamStageBot_L", -1.55, 8.6, -0.2, 1.55, 2.85, -1.35, -2.42, 0.72, 0.12, foam_mist, 163, 10, 18, True),
        ("FoamStageBot_R", 1.50, 8.4, -0.2, 1.55, 2.80, -1.30, -2.38, 0.70, 0.12, foam_pure, 173, 10, 18, True),
    ]:
        _build_curved_water_veil(*args)

    # Smooth billowing foam crests at top lip & mid-rock impact shelves (subdiv=3 smooth puffs, zero dark teeth)
    for bi, (bx, by, bz, sx, sy, sz, fmat) in enumerate(
        [
            (-1.55, 0.45, 25.05, 1.65, 0.95, 0.55, foam_pure),
            (0.05, 0.40, 25.10, 1.95, 1.05, 0.62, foam_pure),
            (1.60, 0.45, 25.00, 1.60, 0.92, 0.54, foam_mist),
            (-1.05, -0.70, 17.45, 1.65, 1.00, 0.58, foam_pure),
            (1.50, -0.65, 13.00, 1.48, 0.92, 0.54, foam_mist),
            (-0.25, -1.10, 7.95, 2.25, 1.15, 0.66, foam_pure),
        ]
    ):
        make_icosphere(f"FoamCrestBoil_{bi}", 0.92, 3, (sx, sy, sz), (bx, by, bz), (0.08, 0.0, 0.25 * bi), fmat, root, jitter=0.16, seed=400 + bi)

    # 5) Soft Layered Plunge-Pool Whitewater Apron & Smooth Spray Mist Clouds
    make_fluted_rock_tier("PlungePoolFoamRing", [(-0.22, 5.1), (0.06, 4.6), (0.30, 3.7)], 28, 511, foam_mist, root, xy_offset=(0.0, -2.30), stretch=(1.38, 0.80), flute_amp=0.18, gully_count=9)
    for mi in range(22):
        ang = (mi / 22.0) * math.tau + 0.15
        ring_r = 1.3 + (mi % 3) * 1.12
        mx = math.cos(ang) * ring_r * 1.40
        my = -2.30 + math.sin(ang) * ring_r * 0.72
        mz = 0.18 + (mi % 3) * 0.42
        sc = 0.88 + _det_hash(mi, 77) * 0.78
        make_icosphere(
            f"SplashMist_{mi:02d}",
            1.02,
            3,
            (sc * 1.48, sc * 1.18, sc * 0.56),
            (mx, my, mz),
            (0.06 * mi, -0.05 * mi, ang),
            foam_pure if mi % 2 == 0 else foam_mist,
            root,
            jitter=0.16,
            seed=600 + mi,
        )

    return _export_glb(
        root,
        "landmark_waterfall_cascade",
        smooth_prefixes=("Water", "Stream", "Foam", "PlungePool", "SplashMist"),
    )


BUILDERS = [
    build_landmark_inca_terrace_ruin,
    build_landmark_butte_mesa,
    build_landmark_pyramid_giza,
    build_landmark_desert_kasbah,
    build_prop_desert_station_arch,
    build_prop_felucca_sailboat,
    build_landmark_waterfall_cascade,
]


def main():
    results = []
    for fn in BUILDERS:
        info = fn()
        results.append(info)
        print(f"[landmarks_americas_egypt] Built {json.dumps(info)}", flush=True)
    print(f"[landmarks_americas_egypt] SUCCESS: Exported all {len(results)} GLBs.", flush=True)


if __name__ == "__main__":
    main()
