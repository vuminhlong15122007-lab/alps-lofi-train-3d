#!/usr/bin/env python3
"""Core v5.0 High-Detail Botanical Builder for 5 Regional Trees & 2 Peru/Andes Trees.

Standalone builder (does NOT touch `world_landmarks_builder.py`) exporting 7 sculpted
multi-material glTF 2.0 `.glb` assets directly into `models/glb/`:
  1. tree_sakura_blossom.glb       (8.5m gnarled cherry bark + multi-tier sakura clouds)
  2. tree_tropical_palm.glb        (9.8m gently ringed curved trunk + coconuts + 18 pinnate fronds)
  3. tree_bamboo_grove.glb         (8.8m 12-culm nodal grove + twigs + lanceolate leaf fans)
  4. tree_saguaro_cactus.glb       (6.0m 14-rib pleated cactus + 4 smooth curved arms + blossoms)
  5. tree_mediterranean_cypress.glb (11.8m soft layered Tuscan flame cypress + bark + cones)
  6. tree_andes_cloud_canopy.glb   (9.4m Peru cloud-forest buttressed umbrella + epiphytes)
  7. tree_andes_polylepis.glb      (6.8m high-Andean Queñua twisted peeling-bark tree)

Coordinate convention (Blender metric):
- `+Z` up, trunk root collar seated around `(x=0, y=0, z=0)`.
- Buried root skirt anchored down to `z = -0.44 .. -0.45 m` so trees never float on slopes.

Run via:
    /home/antigravity/tools/blender42/blender -b --factory-startup -P models/builders/world_flora_builder.py
"""
from __future__ import annotations

import math
import random
from pathlib import Path
import sys

import bpy
import bmesh
from mathutils import Euler, Vector

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.bpy_core import (  # noqa: E402
    create_empty,
    export_asset,
    make_material,
    reset_scene,
    set_shading,
)

GLB_DIR = REPO_ROOT / "models" / "glb"
SKIRT_Z = -0.44
GOLDEN_ANGLE = math.radians(137.507764)


# ---------------------------------------------------------------------------
# Color, Painterly Matte Materials & Deterministic Noise Helpers
# ---------------------------------------------------------------------------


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
    roughness: float = 0.85,
    metallic: float = 0.0,
    specular: float = 0.12,
) -> bpy.types.Material:
    """Create a matte painterly botanical Principled BSDF material (no plastic sheen)."""
    mat = make_material(
        name=name,
        color=hex_col(hex_str),
        roughness=roughness,
        metallic=metallic,
    )
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None and "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(specular)
    return mat


def noise3(x: float, y: float, z: float, seed: int = 0) -> float:
    s = float(seed) * 17.137
    v1 = math.sin(x * 1.73 + y * 1.31 + z * 1.97 + s)
    v2 = math.cos(x * 2.91 - y * 2.47 + z * 1.43 - s * 0.71)
    v3 = math.sin(-x * 1.19 + y * 3.37 - z * 2.63 + s * 1.33)
    return v1 * 0.48 + v2 * 0.32 + v3 * 0.20


def finalize_bm(
    bm: bmesh.types.BMesh,
    name: str,
    materials: list[bpy.types.Material],
    parent: bpy.types.Object,
    smooth: bool = False,
) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = (0.0, 0.0, 0.0)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    for m in materials:
        obj.data.materials.append(m)
    set_shading(obj, smooth=smooth)
    return obj


def _catmull_subdivide_spine(
    pts: list[tuple[float, float, float, float]],
    sub_steps: int = 2,
) -> list[tuple[float, float, float, float]]:
    """Smoothly subdivide a `(x, y, z, rad)` spine via Catmull-Rom interpolation."""
    if sub_steps <= 1 or len(pts) < 3:
        return pts
    out: list[tuple[float, float, float, float]] = []
    n = len(pts)
    for i in range(n - 1):
        p0 = pts[max(0, i - 1)]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[min(n - 1, i + 2)]
        for s in range(sub_steps):
            t = s / float(sub_steps)
            t2 = t * t
            t3 = t2 * t
            vals = []
            for k in range(4):
                v = 0.5 * (
                    (2.0 * p1[k])
                    + (-p0[k] + p2[k]) * t
                    + (2.0 * p0[k] - 5.0 * p1[k] + 4.0 * p2[k] - p3[k]) * t2
                    + (-p0[k] + 3.0 * p1[k] - 3.0 * p2[k] + p3[k]) * t3
                )
                vals.append(v)
            vals[3] = max(0.01, vals[3])
            out.append((vals[0], vals[1], vals[2], vals[3]))
    out.append(pts[-1])
    return out


def _parallel_transport_frames(positions: list[Vector]) -> list[tuple[Vector, Vector, Vector]]:
    """Compute twist-free parallel-transport `(tangent, u, v)` frames along a 3D curve."""
    frames: list[tuple[Vector, Vector, Vector]] = []
    n = len(positions)
    tangents: list[Vector] = []
    for i in range(n):
        if i == 0:
            t = positions[1] - positions[0]
        elif i == n - 1:
            t = positions[i] - positions[i - 1]
        else:
            t = positions[i + 1] - positions[i - 1]
        if t.length < 1e-6:
            t = Vector((0.0, 0.0, 1.0))
        else:
            t.normalize()
        tangents.append(t)

    t0 = tangents[0]
    ref = Vector((0.0, 1.0, 0.0)) if abs(t0.z) > 0.92 else Vector((0.0, 0.0, 1.0))
    u = t0.cross(ref).normalized()
    v = t0.cross(u).normalized()
    frames.append((t0, u, v))

    for i in range(1, n):
        t_prev = tangents[i - 1]
        t_cur = tangents[i]
        rot_axis = t_prev.cross(t_cur)
        if rot_axis.length > 1e-6:
            rot_axis.normalize()
            angle = math.acos(max(-1.0, min(1.0, t_prev.dot(t_cur))))
            from mathutils import Quaternion
            q = Quaternion(rot_axis, angle)
            u = (q @ u).normalized()
        u = (u - t_cur * u.dot(t_cur))
        if u.length < 1e-6:
            ref_alt = Vector((0.0, 1.0, 0.0)) if abs(t_cur.z) > 0.92 else Vector((0.0, 0.0, 1.0))
            u = t_cur.cross(ref_alt).normalized()
        else:
            u.normalize()
        v = t_cur.cross(u).normalized()
        frames.append((t_cur, u, v))
    return frames


# ---------------------------------------------------------------------------
# Shared Botanical BMesh Generators (All baked cleanly in root space)
# ---------------------------------------------------------------------------


def build_organic_trunk(
    name: str,
    spine: list[tuple[float, float, float, float]],
    materials: list[bpy.types.Material],
    parent: bpy.types.Object,
    sides: int = 10,
    root_lobes: int = 5,
    root_flare: float = 0.45,
    root_top_z: float = 0.72,
    bark_jitter: float = 0.07,
    twist_rate: float = 0.12,
    flute_depth: float = 0.0,
    flute_count: int = 4,
    skirt_z: float = SKIRT_Z,
    smooth_subdivide: int = 1,
    seed: int = 1,
    ring_mat_fn=None,
    smooth: bool = False,
) -> bpy.types.Object:
    """Create a tapered, gnarled/fluted trunk or limb with flared root buttresses."""
    eff_spine = _catmull_subdivide_spine(spine, smooth_subdivide) if smooth_subdivide > 1 else spine
    positions = [Vector((p[0], p[1], p[2])) for p in eff_spine]
    frames = _parallel_transport_frames(positions)

    bm = bmesh.new()
    rings: list[list[bmesh.types.BMVert]] = []
    phase = (seed * 1.6180339) % math.tau

    for r_idx, (cx, cy, cz, rad) in enumerate(eff_spine):
        _, u_axis, v_axis = frames[r_idx]
        ring_verts: list[bmesh.types.BMVert] = []
        twist = (r_idx / float(max(1, smooth_subdivide))) * twist_rate + seed * 0.37

        for s_idx in range(sides):
            ang = (math.tau * s_idx) / sides + twist
            local_r = rad
            if root_lobes > 0 and cz < root_top_z:
                t_root = max(0.0, min(1.0, (root_top_z - cz) / max(0.2, root_top_z - skirt_z)))
                lobe_wave = max(0.0, math.cos(ang * root_lobes + phase))
                skirt_taper = 0.90 if cz <= skirt_z + 0.04 else 1.0
                local_r *= (1.0 + root_flare * (t_root ** 1.35) * (0.28 + 1.02 * lobe_wave)) * skirt_taper
            if flute_depth > 0.0:
                flute = math.sin(s_idx * (math.tau / sides) * flute_count + (r_idx / max(1, smooth_subdivide)) * 0.55 + phase)
                local_r *= 1.0 + flute * flute_depth
            if bark_jitter > 0.0:
                n = noise3(math.cos(ang) * 1.9, math.sin(ang) * 1.9, cz * 0.95, seed)
                local_r *= 1.0 + n * bark_jitter

            offset = (u_axis * math.cos(ang) + v_axis * math.sin(ang)) * local_r
            pt = Vector((cx, cy, cz)) + offset
            if r_idx == 0 and abs(cz - skirt_z) < 0.04:
                pt.z = skirt_z
            ring_verts.append(bm.verts.new(pt))
        rings.append(ring_verts)

    for r_idx in range(len(rings) - 1):
        r0 = rings[r_idx]
        r1 = rings[r_idx + 1]
        z_mid = 0.5 * (eff_spine[r_idx][2] + eff_spine[r_idx + 1][2])
        for s_idx in range(sides):
            s_next = (s_idx + 1) % sides
            f = bm.faces.new((r0[s_idx], r0[s_next], r1[s_next], r1[s_idx]))
            if ring_mat_fn is not None:
                f.material_index = ring_mat_fn(r_idx, z_mid, s_idx)

    bot_center = bm.verts.new(Vector((eff_spine[0][0], eff_spine[0][1], eff_spine[0][2])))
    for s_idx in range(sides):
        s_next = (s_idx + 1) % sides
        f = bm.faces.new((rings[0][s_next], rings[0][s_idx], bot_center))
        if ring_mat_fn is not None:
            f.material_index = ring_mat_fn(0, eff_spine[0][2], s_idx)

    top_center = bm.verts.new(Vector((eff_spine[-1][0], eff_spine[-1][1], eff_spine[-1][2])))
    top_r = rings[-1]
    for s_idx in range(sides):
        s_next = (s_idx + 1) % sides
        f = bm.faces.new((top_r[s_idx], top_r[s_next], top_center))
        if ring_mat_fn is not None:
            f.material_index = ring_mat_fn(len(rings) - 1, eff_spine[-1][2], s_idx)

    return finalize_bm(bm, name, materials, parent=parent, smooth=smooth)


def _append_puff_to_bm(
    bm: bmesh.types.BMesh,
    radius: float,
    scale: tuple[float, float, float],
    location: tuple[float, float, float],
    rotation: tuple[float, float, float],
    mat_index: int = 0,
    subdivisions: int = 2,
    lumpiness: float = 0.24,
    flat_bottom: float = 0.30,
    seed: int = 0,
) -> None:
    tmp = bmesh.new()
    bmesh.ops.create_icosphere(tmp, subdivisions=subdivisions, radius=radius)
    rot_m = Euler(rotation, "XYZ").to_matrix()
    loc_v = Vector(location)

    for v in tmp.verts:
        nx = v.co.x / max(radius, 1e-4)
        ny = v.co.y / max(radius, 1e-4)
        nz = v.co.z / max(radius, 1e-4)
        n1 = noise3(nx * 1.5, ny * 1.5, nz * 1.5, seed)
        n2 = noise3(nx * 3.1 + 3.1, ny * 3.1 - 1.7, nz * 3.1, seed + 19)
        disp = 1.0 + (n1 * 0.68 + n2 * 0.32) * lumpiness
        p = Vector((v.co.x * scale[0] * disp, v.co.y * scale[1] * disp, v.co.z * scale[2] * disp))
        if p.z < 0.0 and flat_bottom > 0.0:
            p.z *= 1.0 - flat_bottom
        v.co = (rot_m @ p) + loc_v

    v_map = {v.index: bm.verts.new(v.co) for v in tmp.verts}
    for f in tmp.faces:
        nf = bm.faces.new([v_map[v.index] for v in f.verts])
        nf.material_index = mat_index
    tmp.free()


def _append_prism_blade(
    bm: bmesh.types.BMesh,
    base_pt: Vector,
    fwd: Vector,
    side: Vector,
    up: Vector,
    length: float,
    width: float,
    droop: float,
    v_fold: float,
    thick: float,
    mat_index: int = 0,
) -> None:
    """Append a solid, manifold, V-folded pointed leaf/leaflet blade (zero backface issues)."""
    fwd_n = fwd.normalized()
    side_n = side.normalized()
    up_n = up.normalized()

    p0 = base_pt
    p1 = base_pt + fwd_n * (length * 0.38) + up_n * (length * 0.06)
    p2 = base_pt + fwd_n * (length * 0.74) - up_n * (droop * 0.42)
    tip = base_pt + fwd_n * length - up_n * droop

    w1 = width * 0.50
    w2 = width * 0.32
    t1 = thick * 0.5
    t2 = thick * 0.32

    b_l = bm.verts.new(p0 - side_n * (w1 * 0.45) + up_n * (v_fold * 0.3))
    b_r = bm.verts.new(p0 + side_n * (w1 * 0.45) + up_n * (v_fold * 0.3))
    b_d = bm.verts.new(p0 - up_n * (t1 * 0.8))

    m1_l = bm.verts.new(p1 - side_n * w1 + up_n * v_fold)
    m1_r = bm.verts.new(p1 + side_n * w1 + up_n * v_fold)
    m1_d = bm.verts.new(p1 - up_n * t1)

    m2_l = bm.verts.new(p2 - side_n * w2 + up_n * (v_fold * 0.7))
    m2_r = bm.verts.new(p2 + side_n * w2 + up_n * (v_fold * 0.7))
    m2_d = bm.verts.new(p2 - up_n * t2)

    v_tip = bm.verts.new(tip)

    def _tri(a, b, c):
        f = bm.faces.new((a, b, c))
        f.material_index = mat_index

    def _quad(a, b, c, d):
        f = bm.faces.new((a, b, c, d))
        f.material_index = mat_index

    _tri(b_r, b_l, b_d)
    _quad(b_l, b_r, m1_r, m1_l)
    _quad(b_r, b_d, m1_d, m1_r)
    _quad(b_d, b_l, m1_l, m1_d)

    _quad(m1_l, m1_r, m2_r, m2_l)
    _quad(m1_r, m1_d, m2_d, m2_r)
    _quad(m1_d, m1_l, m2_l, m2_d)

    _tri(m2_l, m2_r, v_tip)
    _tri(m2_r, m2_d, v_tip)
    _tri(m2_d, m2_l, v_tip)


def normalize_hierarchy_height_and_skirt(
    root: bpy.types.Object,
    target_max_z: float,
    target_skirt_z: float = SKIRT_Z,
) -> dict:
    """Scale `(x, y, z>=0)` uniformly to `target_max_z` and anchor `min_z` to `target_skirt_z`."""
    bpy.context.view_layer.update()
    meshes: list[bpy.types.Object] = []

    def _gather(o: bpy.types.Object):
        if o.type == "MESH" and o.data and len(o.data.vertices) > 0:
            meshes.append(o)
        for ch in o.children:
            _gather(ch)

    _gather(root)
    if not meshes:
        return {}

    min_z = float("inf")
    max_z = float("-inf")
    for obj in meshes:
        mw = obj.matrix_world
        for v in obj.data.vertices:
            wz = (mw @ v.co).z
            if wz < min_z:
                min_z = wz
            if wz > max_z:
                max_z = wz

    scale_above = target_max_z / max(max_z, 1e-4)
    scale_below = target_skirt_z / min(min_z, -1e-4)

    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    for obj in meshes:
        mw = obj.matrix_world
        mw_inv = mw.inverted()
        for v in obj.data.vertices:
            w = mw @ v.co
            w.x *= scale_above
            w.y *= scale_above
            if w.z >= 0.0:
                w.z *= scale_above
            else:
                w.z *= scale_below
            v.co = mw_inv @ w
            mins.x, mins.y, mins.z = min(mins.x, w.x), min(mins.y, w.y), min(mins.z, w.z)
            maxs.x, maxs.y, maxs.z = max(maxs.x, w.x), max(maxs.y, w.y), max(maxs.z, w.z)
        obj.data.update()

    return {
        "min": (round(mins.x, 3), round(mins.y, 3), round(mins.z, 3)),
        "max": (round(maxs.x, 3), round(maxs.y, 3), round(maxs.z, 3)),
        "size": (round(maxs.x - mins.x, 3), round(maxs.y - mins.y, 3), round(maxs.z - mins.z, 3)),
    }


def _export_tree(root: bpy.types.Object, slug: str, target_max_z: float, skirt_z: float = SKIRT_Z) -> dict:
    bounds = normalize_hierarchy_height_and_skirt(root, target_max_z=target_max_z, target_skirt_z=skirt_z)
    GLB_DIR.mkdir(parents=True, exist_ok=True)
    info = export_asset(root, glb_path=GLB_DIR / f"{slug}.glb", blend_path=None)
    info["bounds"] = bounds
    print(
        f"[world_flora] Exported {slug}.glb | meshes={info['meshes']} verts={info['vertices']} "
        f"polys={info['polygons']} size={bounds.get('size')} z=[{bounds.get('min', (0,0,0))[2]}, {bounds.get('max', (0,0,0))[2]}]"
    )
    return info


# ---------------------------------------------------------------------------
# 1. tree_sakura_blossom.glb
# ---------------------------------------------------------------------------


def build_tree_sakura_blossom() -> dict:
    """8.5m gnarled Japanese cherry tree with S-curved dark lenticel bark & layered sakura clouds."""
    reset_scene()
    root = create_empty("tree_sakura_blossom")

    # Keep "Sakura" only on the 3 blossom tiers (Deep/Mid/Pale) for cycles_shaders compatibility.
    bark_dark = mat_hex("CherryBarkDark", "#2E1E1B", roughness=0.90, specular=0.10)
    bark_lenticel = mat_hex("CherryBarkLenticel", "#4C332D", roughness=0.86, specular=0.12)
    bark_moss = mat_hex("CherryMossBase", "#3A4E2C", roughness=0.92, specular=0.08)
    blossom_deep = mat_hex("SakuraPinkDeep", "#CF6A8C", roughness=0.84, specular=0.09)
    blossom_mid = mat_hex("SakuraPinkMid", "#F2A8C1", roughness=0.82, specular=0.09)
    blossom_pale = mat_hex("SakuraPinkPale", "#FCE6EE", roughness=0.80, specular=0.09)
    bud_crimson = mat_hex("CherryBudCrimson", "#B43C62", roughness=0.82, specular=0.10)

    trunk_spine = [
        (0.00, 0.00, SKIRT_Z, 0.48),
        (0.00, 0.00, 0.00, 0.42),
        (-0.08, 0.05, 0.65, 0.31),
        (-0.18, 0.10, 1.45, 0.27),
        (-0.06, -0.02, 2.35, 0.24),
        (0.12, -0.10, 3.15, 0.20),
        (0.24, -0.08, 3.85, 0.15),
    ]

    def _cherry_bark_slot(r_idx: int, z_mid: float, s_idx: int) -> int:
        if z_mid < 0.22 and noise3(s_idx * 0.9, z_mid * 3.0, r_idx * 0.5, 19) > 0.15:
            return 2  # organic mossy root patches near soil only
        if r_idx % 3 == 1 and (s_idx % 2 == 0):
            return 1  # horizontal lenticel streaks
        return 0

    build_organic_trunk(
        "Cherry_TrunkMain",
        spine=trunk_spine,
        materials=[bark_dark, bark_lenticel, bark_moss],
        parent=root,
        sides=12,
        root_lobes=6,
        root_flare=0.58,
        root_top_z=0.78,
        bark_jitter=0.075,
        twist_rate=0.08,
        smooth_subdivide=2,
        seed=101,
        ring_mat_fn=_cherry_bark_slot,
    )

    boughs = [
        ([(0.06, -0.05, 2.75, 0.18), (-0.85, 0.42, 3.70, 0.13), (-1.95, 0.85, 4.55, 0.085), (-2.75, 1.05, 5.15, 0.045)], 8, 111),
        ([(0.14, -0.09, 3.05, 0.17), (1.10, -0.48, 4.05, 0.12), (2.20, -0.82, 4.95, 0.080), (2.95, -0.92, 5.45, 0.042)], 8, 112),
        ([(0.18, -0.06, 3.35, 0.15), (0.35, 0.95, 4.45, 0.105), (0.55, 1.95, 5.45, 0.070), (0.68, 2.55, 6.05, 0.038)], 8, 113),
        ([(0.08, -0.08, 3.15, 0.15), (-0.42, -1.05, 4.15, 0.105), (-0.75, -2.05, 5.05, 0.068), (-0.92, -2.65, 5.65, 0.036)], 8, 114),
        ([(0.22, -0.08, 3.65, 0.14), (0.12, 0.15, 5.05, 0.10), (-0.18, 0.35, 6.35, 0.068), (-0.32, 0.25, 7.10, 0.035)], 8, 115),
        ([(-1.25, 0.58, 4.05, 0.08), (-1.85, -0.15, 4.85, 0.045), (-2.25, -0.55, 5.35, 0.025)], 6, 121),
        ([(1.45, -0.60, 4.35, 0.08), (1.85, 0.35, 5.20, 0.045), (2.15, 0.95, 5.75, 0.025)], 6, 122),
        ([(0.42, 1.35, 4.85, 0.075), (-0.35, 1.95, 5.75, 0.042), (-0.85, 2.35, 6.20, 0.024)], 6, 123),
        ([(-0.55, -1.45, 4.55, 0.075), (0.35, -1.95, 5.40, 0.042), (0.85, -2.25, 5.85, 0.024)], 6, 124),
        ([(0.05, 0.20, 5.45, 0.072), (0.95, 0.45, 6.45, 0.042), (1.45, 0.65, 6.95, 0.024)], 6, 125),
    ]
    for b_idx, (sp, sides, sd) in enumerate(boughs):
        build_organic_trunk(
            f"Cherry_Bough_{b_idx + 1:02d}",
            spine=sp,
            materials=[bark_dark, bark_lenticel],
            parent=root,
            sides=sides,
            root_lobes=0,
            bark_jitter=0.05,
            twist_rate=0.06,
            smooth_subdivide=2,
            seed=sd,
            ring_mat_fn=lambda r, _z, s: 1 if (r + s) % 4 == 0 else 0,
        )

    # Organic cascading sakura clouds across 4 value tiers (0=Deep, 1=Mid, 2=Pale, 3=CrimsonBud)
    cloud_specs = [
        # Lower / shaded inner cloud bases (Deep)
        ((-2.45, 0.95, 4.95), 0.98, (1.22, 1.08, 0.64), 0),
        ((2.60, -0.85, 5.25), 1.02, (1.24, 1.10, 0.64), 0),
        ((0.60, 2.25, 5.70), 0.94, (1.18, 1.06, 0.62), 0),
        ((-0.85, -2.35, 5.35), 0.96, (1.20, 1.08, 0.62), 0),
        ((-1.95, -0.45, 5.15), 0.88, (1.16, 1.04, 0.60), 0),
        ((1.95, 0.85, 5.55), 0.90, (1.18, 1.04, 0.60), 0),
        ((-0.75, 2.15, 5.95), 0.84, (1.14, 1.02, 0.58), 0),
        ((0.75, -2.05, 5.60), 0.86, (1.14, 1.04, 0.58), 0),
        ((0.05, 0.05, 5.85), 1.05, (1.26, 1.18, 0.66), 0),
        ((-3.15, 0.72, 4.68), 0.68, (1.12, 1.04, 0.62), 0),
        # Mid billowing blossom clusters (Mid)
        ((-2.85, 1.15, 5.45), 0.98, (1.20, 1.08, 0.68), 1),
        ((-1.65, 0.72, 5.85), 1.02, (1.18, 1.12, 0.70), 1),
        ((2.95, -0.95, 5.75), 1.00, (1.22, 1.10, 0.68), 1),
        ((1.65, -0.58, 6.15), 1.04, (1.20, 1.12, 0.70), 1),
        ((0.68, 2.45, 6.28), 0.94, (1.18, 1.08, 0.66), 1),
        ((-0.92, -2.55, 5.90), 0.96, (1.18, 1.10, 0.66), 1),
        ((-2.25, -0.58, 5.65), 0.84, (1.14, 1.04, 0.64), 1),
        ((2.15, 0.95, 6.08), 0.86, (1.14, 1.06, 0.64), 1),
        ((1.35, 0.62, 6.85), 0.98, (1.18, 1.10, 0.68), 1),
        ((-1.15, -0.85, 6.65), 0.94, (1.16, 1.08, 0.66), 1),
        ((0.15, 1.35, 6.95), 0.92, (1.16, 1.08, 0.66), 1),
        ((-0.25, -1.25, 6.72), 0.92, (1.16, 1.06, 0.66), 1),
        ((3.35, -0.45, 5.05), 0.70, (1.14, 1.04, 0.64), 1),
        # Sunlit crown clouds (Pale)
        ((-0.30, 0.25, 7.62), 1.10, (1.24, 1.16, 0.74), 2),
        ((0.85, -0.25, 7.45), 0.98, (1.18, 1.10, 0.70), 2),
        ((-1.25, 0.48, 6.98), 0.92, (1.16, 1.06, 0.68), 2),
        ((1.55, 0.45, 7.25), 0.88, (1.14, 1.06, 0.66), 2),
        ((0.25, 1.75, 6.85), 0.84, (1.14, 1.04, 0.64), 2),
        ((-0.65, -1.65, 6.55), 0.84, (1.12, 1.04, 0.64), 2),
        ((-2.25, 1.05, 5.95), 0.78, (1.12, 1.04, 0.62), 2),
        ((2.35, -0.75, 6.28), 0.80, (1.12, 1.04, 0.62), 2),
        ((0.05, 0.00, 8.05), 0.86, (1.18, 1.12, 0.64), 2),
        ((-0.85, -0.42, 7.72), 0.72, (1.14, 1.08, 0.64), 2),
        # Delicate outer crimson bud clusters
        ((-3.35, 1.10, 5.05), 0.44, (1.15, 1.06, 0.66), 3),
        ((3.45, -1.05, 5.38), 0.46, (1.14, 1.06, 0.66), 3),
        ((0.75, 2.95, 5.95), 0.42, (1.12, 1.04, 0.64), 3),
        ((-1.05, -3.05, 5.55), 0.44, (1.12, 1.06, 0.64), 3),
        ((1.85, 1.25, 6.55), 0.40, (1.10, 1.04, 0.64), 3),
        ((-1.65, -1.15, 6.25), 0.42, (1.10, 1.04, 0.64), 3),
        ((-2.55, 1.45, 5.65), 0.38, (1.10, 1.04, 0.64), 3),
    ]

    bm_canopy = bmesh.new()
    for idx, (loc, rad, scl, m_idx) in enumerate(cloud_specs):
        _append_puff_to_bm(
            bm_canopy,
            radius=rad,
            scale=scl,
            location=loc,
            rotation=(0.08 * math.sin(idx), 0.08 * math.cos(idx), idx * GOLDEN_ANGLE),
            mat_index=m_idx,
            subdivisions=2,
            lumpiness=0.25,
            flat_bottom=0.24,
            seed=200 + idx,
        )
    finalize_bm(bm_canopy, "Sakura_BlossomClouds", [blossom_deep, blossom_mid, blossom_pale, bud_crimson], root, smooth=False)

    return _export_tree(root, "tree_sakura_blossom", target_max_z=8.50, skirt_z=SKIRT_Z)


# ---------------------------------------------------------------------------
# 2. tree_tropical_palm.glb
# ---------------------------------------------------------------------------


def build_tree_tropical_palm() -> dict:
    """9.8m gently-ringed curved coconut palm with 3 nut clusters & 18 V-folded pinnate fronds."""
    reset_scene()
    root = create_empty("tree_tropical_palm")

    bark_dark = mat_hex("PalmTrunkDark", "#5C432F", roughness=0.90, specular=0.10)
    bark_light = mat_hex("PalmTrunkLight", "#7E6248", roughness=0.88, specular=0.12)
    crownshaft = mat_hex("PalmCrownshaft", "#4C6B32", roughness=0.82, specular=0.12)
    coco_gold = mat_hex("CoconutHuskGold", "#8C6229", roughness=0.80, specular=0.14)
    coco_green = mat_hex("CoconutHuskGreen", "#5D7327", roughness=0.78, specular=0.14)
    frond_deep = mat_hex("PalmFrondDeep", "#214B24", roughness=0.80, specular=0.12)
    frond_mid = mat_hex("PalmFrondMid", "#386D2E", roughness=0.78, specular=0.14)
    frond_sun = mat_hex("PalmFrondSun", "#5B8E38", roughness=0.76, specular=0.14)
    rachis_mat = mat_hex("PalmRachisStem", "#526D2E", roughness=0.82, specular=0.12)

    # 1. Continuous curved palm trunk with subtle natural leaf-scar rings (not sharp sawteeth)
    bm_trunk = bmesh.new()
    n_internodes = 28
    total_h = 7.65

    def _palm_center(t: float) -> Vector:
        x = 1.25 * (math.sin(t * math.pi * 0.65) ** 1.35) - 0.10 * math.sin(t * math.pi * 1.4)
        y = 0.26 * math.sin(t * math.pi * 0.9)
        z = t * total_h
        return Vector((x, y, z))

    ring_verts_list: list[list[bmesh.types.BMVert]] = []
    ring_mats: list[int] = []
    sides = 12

    def _add_trunk_ring(pos: Vector, tangent: Vector, rad: float, mat_idx: int, z_clamp: float | None = None, jitter_seed: int = 0):
        up_ref = Vector((0.0, 1.0, 0.0)) if abs(tangent.z) > 0.92 else Vector((0.0, 0.0, 1.0))
        u_ax = tangent.cross(up_ref).normalized()
        v_ax = tangent.cross(u_ax).normalized()
        rv = []
        for s_i in range(sides):
            ang = (math.tau * s_i) / sides + jitter_seed * 0.07
            r_loc = rad * (1.0 + 0.03 * noise3(math.cos(ang), math.sin(ang), pos.z * 1.4, 301 + jitter_seed))
            pt = pos + (u_ax * math.cos(ang) + v_ax * math.sin(ang)) * r_loc
            if z_clamp is not None:
                pt.z = z_clamp
            rv.append(bm_trunk.verts.new(pt))
        ring_verts_list.append(rv)
        ring_mats.append(mat_idx)

    # Smooth continuous root flare from buried skirt z=-0.45 up into trunk base
    bulb_rings = [
        (Vector((0.00, 0.00, -0.45)), 0.34, 0),
        (Vector((0.00, 0.00, -0.05)), 0.35, 0),
        (Vector((0.01, 0.00, 0.22)), 0.30, 0),
        (Vector((0.02, 0.00, 0.44)), 0.27, 1),
    ]
    for idx, (pos, rad, m_i) in enumerate(bulb_rings):
        _add_trunk_ring(pos, Vector((0.03, 0.01, 1.0)).normalized(), rad, m_i, z_clamp=(-0.45 if idx == 0 else None), jitter_seed=idx)

    for k in range(n_internodes):
        t0 = 0.058 + (k / n_internodes) * 0.942
        t1 = 0.058 + ((k + 1) / n_internodes) * 0.942
        p0 = _palm_center(t0)
        p1 = _palm_center(t1)
        tang = (p1 - p0).normalized()
        base_r = 0.272 * (1.0 - t0 * 0.45)
        top_r = 0.272 * (1.0 - t1 * 0.45)
        # Subtle bark leaf-scar step (~3.5% lip) so trunk reads cleanly without sawtooth ridges
        _add_trunk_ring(p0.lerp(p1, 0.14), tang, base_r * 1.035, 0 if (k % 2 == 0) else 1, jitter_seed=k + 10)
        _add_trunk_ring(p0.lerp(p1, 0.88), tang, top_r * 0.98, 1 if (k % 2 == 0) else 0, jitter_seed=k + 40)

    crown_base = _palm_center(1.0)
    crown_tang = (_palm_center(1.0) - _palm_center(0.95)).normalized()
    _add_trunk_ring(crown_base + crown_tang * 0.12, crown_tang, 0.185, 2, jitter_seed=91)
    _add_trunk_ring(crown_base + crown_tang * 0.45, crown_tang, 0.195, 2, jitter_seed=92)
    _add_trunk_ring(crown_base + crown_tang * 0.78, crown_tang, 0.125, 2, jitter_seed=93)

    for r_i in range(len(ring_verts_list) - 1):
        r0 = ring_verts_list[r_i]
        r1 = ring_verts_list[r_i + 1]
        m_i = ring_mats[r_i]
        for s_i in range(sides):
            sn = (s_i + 1) % sides
            f = bm_trunk.faces.new((r0[s_i], r0[sn], r1[sn], r1[s_i]))
            f.material_index = m_i

    bot_c = bm_trunk.verts.new(Vector((0.0, 0.0, -0.45)))
    for s_i in range(sides):
        sn = (s_i + 1) % sides
        bm_trunk.faces.new((ring_verts_list[0][sn], ring_verts_list[0][s_i], bot_c)).material_index = 0
    top_c = bm_trunk.verts.new(crown_base + crown_tang * 0.84)
    for s_i in range(sides):
        sn = (s_i + 1) % sides
        bm_trunk.faces.new((ring_verts_list[-1][s_i], ring_verts_list[-1][sn], top_c)).material_index = 2

    finalize_bm(bm_trunk, "Palm_RingedTrunk", [bark_dark, bark_light, crownshaft], root, smooth=False)

    # 2. Coconut clusters tucked beneath the crownshaft
    bm_coco = bmesh.new()
    crown_top = crown_base + crown_tang * 0.54
    for c_idx, c_ang in enumerate([0.2, 2.3, 4.4]):
        for n_i in range(3 if c_idx != 1 else 4):
            ang = c_ang + (n_i - 1) * 0.42
            dist = 0.25 + (n_i % 2) * 0.08
            dz = -0.18 - (n_i // 2) * 0.16
            loc = (
                crown_top.x + math.cos(ang) * dist,
                crown_top.y + math.sin(ang) * dist,
                crown_top.z + dz,
            )
            _append_puff_to_bm(
                bm_coco,
                radius=0.145,
                scale=(0.95, 0.95, 1.24),
                location=loc,
                rotation=(0.25 * math.sin(ang), -0.25 * math.cos(ang), ang),
                mat_index=0 if (c_idx + n_i) % 2 == 0 else 1,
                subdivisions=1,
                lumpiness=0.06,
                flat_bottom=0.0,
                seed=350 + c_idx * 10 + n_i,
            )
    finalize_bm(bm_coco, "Palm_Coconuts", [coco_gold, coco_green], root, smooth=False)

    # 3. 18 graceful arching pinnate fronds with V-folded tapering leaflets
    bm_fronds = bmesh.new()
    rng = random.Random(42)
    whorl_specs = [
        (6, 10.0, 1.38, 3.38, 0.02, 0),    # lower drooping mature fronds
        (7, 34.0, 1.18, 3.65, 0.14, 1),    # mid wide-arching fronds
        (5, 58.0, 0.92, 2.95, 0.26, 2),    # upper sunlit ascending fronds
    ]
    frond_origin_base = crown_base + crown_tang * 0.62

    for w_idx, (count, start_deg, droop_pow, f_len, z_off, m_idx) in enumerate(whorl_specs):
        for i in range(count):
            yaw = (math.tau * i) / count + w_idx * 0.44 + rng.uniform(-0.12, 0.12)
            roll = rng.uniform(-0.18, 0.18)
            f_len_j = f_len * rng.uniform(0.92, 1.08)
            start_rad = math.radians(start_deg + rng.uniform(-4.0, 5.0))
            horiz_dir = Vector((math.cos(yaw), math.sin(yaw), 0.0))

            n_r = 10
            rachis_pts: list[Vector] = []
            rachis_dirs: list[Vector] = []
            for s in range(n_r + 1):
                t = s / n_r
                reach = f_len_j * t
                arc_z = reach * math.tan(start_rad) * (1.0 - t * 0.62) - (t ** droop_pow) * (f_len_j * 0.56)
                pt = frond_origin_base + Vector((0, 0, z_off)) + horiz_dir * reach + Vector((0, 0, arc_z))
                rachis_pts.append(pt)
            for s in range(n_r + 1):
                d = (rachis_pts[s + 1] - rachis_pts[s]).normalized() if s < n_r else (rachis_pts[s] - rachis_pts[s - 1]).normalized()
                rachis_dirs.append(d)

            r_rings = []
            for s in range(n_r + 1):
                t = s / n_r
                rad_s = 0.048 * (1.0 - 0.80 * t)
                d = rachis_dirs[s]
                s_vec = d.cross(Vector((0, 0, 1))).normalized()
                u_vec = s_vec.cross(d).normalized()
                p = rachis_pts[s]
                r_rings.append([
                    bm_fronds.verts.new(p + u_vec * rad_s),
                    bm_fronds.verts.new(p - s_vec * rad_s - u_vec * rad_s * 0.5),
                    bm_fronds.verts.new(p + s_vec * rad_s - u_vec * rad_s * 0.5),
                ])
            for s in range(n_r):
                a0, a1 = r_rings[s], r_rings[s + 1]
                for k in range(3):
                    kn = (k + 1) % 3
                    bm_fronds.faces.new((a0[k], a0[kn], a1[kn], a1[k])).material_index = 3

            n_pairs = 21
            for p_i in range(n_pairs):
                u = 0.13 + (p_i / max(1, n_pairs - 1)) * 0.85
                f_idx = u * n_r
                i0 = min(n_r - 1, int(f_idx))
                frac = f_idx - i0
                anchor = rachis_pts[i0].lerp(rachis_pts[i0 + 1], frac)
                tang = rachis_dirs[i0].lerp(rachis_dirs[i0 + 1], frac).normalized()
                lat = tang.cross(Vector((0, 0, 1))).normalized()
                up_loc = lat.cross(tang).normalized()

                env = math.sin(math.pi * ((u - 0.08) / 0.94))
                leaf_len = (0.38 + 0.65 * max(0.15, env)) * (f_len_j / 3.35)
                leaf_w = 0.062 + 0.052 * max(0.1, env)
                droop_l = leaf_len * (0.34 + 0.25 * u)

                for side_sign in (-1.0, 1.0):
                    fwd_l = (lat * side_sign * 0.82 + tang * 0.48 + up_loc * (0.20 + roll * side_sign)).normalized()
                    side_l = fwd_l.cross(up_loc).normalized()
                    up_l = side_l.cross(fwd_l).normalized()
                    _append_prism_blade(
                        bm_fronds,
                        base_pt=anchor + lat * side_sign * 0.015,
                        fwd=fwd_l,
                        side=side_l,
                        up=up_l,
                        length=leaf_len,
                        width=leaf_w,
                        droop=droop_l,
                        v_fold=0.018,
                        thick=0.014,
                        mat_index=m_idx,
                    )

    finalize_bm(
        bm_fronds,
        "Palm_PinnateFronds",
        [frond_deep, frond_mid, frond_sun, rachis_mat],
        root,
        smooth=False,
    )

    return _export_tree(root, "tree_tropical_palm", target_max_z=9.80, skirt_z=-0.45)


# ---------------------------------------------------------------------------
# 3. tree_bamboo_grove.glb
# ---------------------------------------------------------------------------


def build_tree_bamboo_grove() -> dict:
    """8.8m 12-culm bamboo clump with raised nodal rings, shoots, twigs & lanceolate leaf fans."""
    reset_scene()
    root = create_empty("tree_bamboo_grove")

    culm_mature = mat_hex("BambooCulmMature", "#4F7836", roughness=0.72, specular=0.15)
    culm_young = mat_hex("BambooCulmYoung", "#6D9444", roughness=0.70, specular=0.15)
    culm_gold = mat_hex("BambooCulmGold", "#8F9643", roughness=0.74, specular=0.14)
    node_ring = mat_hex("BambooNodeRing", "#355024", roughness=0.78, specular=0.12)
    sheath_mat = mat_hex("BambooShootSheath", "#6E5838", roughness=0.88, specular=0.10)
    leaf_deep = mat_hex("BambooLeafDeep", "#224B27", roughness=0.80, specular=0.12)
    leaf_mid = mat_hex("BambooLeafMid", "#3E7235", roughness=0.78, specular=0.13)
    leaf_sun = mat_hex("BambooLeafSun", "#659943", roughness=0.76, specular=0.14)

    rng = random.Random(303)
    culm_specs = [
        (0.00, 0.00, 8.55, 0.092, 0.28, 0.16, 0),
        (-0.38, 0.28, 8.20, 0.085, -0.62, 0.44, 1),
        (0.42, 0.22, 8.40, 0.088, 0.65, 0.36, 0),
        (-0.32, -0.42, 7.65, 0.078, -0.48, -0.70, 2),
        (0.36, -0.38, 7.90, 0.082, 0.58, -0.60, 1),
        (-0.75, -0.05, 6.95, 0.072, -1.08, -0.10, 0),
        (0.76, 0.04, 7.25, 0.075, 1.05, 0.12, 1),
        (0.08, 0.72, 7.40, 0.074, 0.18, 1.08, 0),
        (-0.08, -0.74, 6.75, 0.068, -0.15, -1.10, 2),
        (-0.62, 0.62, 5.95, 0.062, -0.90, 0.88, 1),
        (0.64, -0.58, 6.15, 0.064, 0.94, -0.84, 0),
        (0.18, -0.15, 5.10, 0.056, 0.40, -0.46, 1),
    ]

    bm_culms = bmesh.new()
    bm_foliage = bmesh.new()
    sides = 8

    for c_i, (bx, by, h, r0, lx, ly, cm_idx) in enumerate(culm_specs):
        n_segs = max(8, int(h / 0.54))
        node_positions: list[tuple[Vector, Vector, float]] = []
        ring_verts_list: list[list[bmesh.types.BMVert]] = []
        ring_mat_list: list[int] = []

        def _culm_pt(t: float) -> Vector:
            bend = t ** 1.78
            return Vector((bx + lx * bend, by + ly * bend, -0.45 + (h + 0.45) * t))

        def _push_ring(p: Vector, tang: Vector, rad: float, mat_idx: int, z_force: float | None = None):
            up_r = Vector((0, 1, 0)) if abs(tang.z) > 0.92 else Vector((0, 0, 1))
            u = tang.cross(up_r).normalized()
            v = tang.cross(u).normalized()
            rv = []
            for s in range(sides):
                a = (math.tau * s) / sides + c_i * 0.4
                pt = p + (u * math.cos(a) + v * math.sin(a)) * rad
                if z_force is not None:
                    pt.z = z_force
                rv.append(bm_culms.verts.new(pt))
            ring_verts_list.append(rv)
            ring_mat_list.append(mat_idx)

        for k in range(n_segs):
            t0 = k / n_segs
            t1 = (k + 1) / n_segs
            p0 = _culm_pt(t0)
            p1 = _culm_pt(t1)
            tang = (p1 - p0).normalized()
            rad0 = r0 * (1.0 - 0.62 * t0)
            rad1 = r0 * (1.0 - 0.62 * t1)

            if k == 0:
                _push_ring(p0, tang, rad0 * 1.15, 4, z_force=-0.45)
                _push_ring(p0.lerp(p1, 0.45), tang, rad0 * 1.02, 4)
            else:
                _push_ring(p0.lerp(p1, 0.03), tang, rad0 * 1.24, 3)
                _push_ring(p0.lerp(p1, 0.09), tang, rad0 * 1.16, 3)
            _push_ring(p0.lerp(p1, 0.94), tang, rad1 * 0.97, cm_idx)
            if p1.z > h * 0.40:
                node_positions.append((p1, tang, rad1))

        p_end = _culm_pt(1.0)
        _push_ring(p_end, Vector((lx, ly, h)).normalized(), r0 * 0.25, cm_idx)

        for r_idx in range(len(ring_verts_list) - 1):
            ra, rb = ring_verts_list[r_idx], ring_verts_list[r_idx + 1]
            mi = ring_mat_list[r_idx]
            for s in range(sides):
                sn = (s + 1) % sides
                bm_culms.faces.new((ra[s], ra[sn], rb[sn], rb[s])).material_index = mi

        bot_c = bm_culms.verts.new(Vector((bx, by, -0.45)))
        top_c = bm_culms.verts.new(p_end)
        for s in range(sides):
            sn = (s + 1) % sides
            bm_culms.faces.new((ring_verts_list[0][sn], ring_verts_list[0][s], bot_c)).material_index = 4
            bm_culms.faces.new((ring_verts_list[-1][s], ring_verts_list[-1][sn], top_c)).material_index = cm_idx

        for n_idx, (n_pos, n_tang, n_rad) in enumerate(node_positions):
            is_top = (n_idx == len(node_positions) - 1)
            n_twigs = 2 if (n_idx % 2 == 0 or is_top) else 1
            for tw_i in range(n_twigs):
                yaw = c_i * 1.9 + n_idx * GOLDEN_ANGLE + tw_i * 2.4 + rng.uniform(-0.3, 0.3)
                twig_len = rng.uniform(0.55, 0.92) * (0.75 + 0.25 * (n_pos.z / h))
                twig_dir = Vector((math.cos(yaw) * 0.85, math.sin(yaw) * 0.85, 0.50)).normalized()
                twig_end = n_pos + twig_dir * twig_len + Vector((0, 0, -0.08))

                up_r = Vector((0, 0, 1))
                u_tw = twig_dir.cross(up_r).normalized()
                v_tw = twig_dir.cross(u_tw).normalized()
                t_r0 = [bm_culms.verts.new(n_pos + (u_tw * math.cos(a) + v_tw * math.sin(a)) * 0.017) for a in (0, 1.57, 3.14, 4.71)]
                t_r1 = [bm_culms.verts.new(twig_end + (u_tw * math.cos(a) + v_tw * math.sin(a)) * 0.007) for a in (0, 1.57, 3.14, 4.71)]
                for k in range(4):
                    kn = (k + 1) % 4
                    bm_culms.faces.new((t_r0[k], t_r0[kn], t_r1[kn], t_r1[k])).material_index = 3

                n_leaves = 5 + ((c_i + n_idx + tw_i) % 2)
                for lf_i in range(n_leaves):
                    anchor = n_pos.lerp(twig_end, 0.52 + 0.48 * (lf_i / max(1, n_leaves - 1)))
                    fan_ang = yaw + (lf_i - (n_leaves - 1) * 0.5) * 0.42 + rng.uniform(-0.1, 0.1)
                    pitch = rng.uniform(-0.32, 0.22)
                    fwd_lf = Vector((math.cos(fan_ang) * math.cos(pitch), math.sin(fan_ang) * math.cos(pitch), math.sin(pitch))).normalized()
                    side_lf = fwd_lf.cross(Vector((0, 0, 1)))
                    side_lf = Vector((1, 0, 0)) if side_lf.length < 1e-4 else side_lf.normalized()
                    up_lf = side_lf.cross(fwd_lf).normalized()
                    _append_prism_blade(
                        bm_foliage,
                        base_pt=anchor,
                        fwd=fwd_lf,
                        side=side_lf,
                        up=up_lf,
                        length=rng.uniform(0.46, 0.68),
                        width=rng.uniform(0.065, 0.092),
                        droop=rng.uniform(0.16, 0.28),
                        v_fold=0.012,
                        thick=0.010,
                        mat_index=(c_i + n_idx + lf_i) % 3,
                    )

    for sx, sy, sh_h in [(-0.48, 0.46, 1.15), (0.52, -0.35, 0.95), (-0.18, -0.58, 1.30)]:
        r_b = [bm_culms.verts.new(Vector((sx + math.cos(a) * 0.10, sy + math.sin(a) * 0.10, -0.45))) for a in [k * math.tau / 7 for k in range(7)]]
        r_m = [bm_culms.verts.new(Vector((sx + math.cos(a) * 0.08, sy + math.sin(a) * 0.08, 0.35))) for a in [k * math.tau / 7 for k in range(7)]]
        tip_v = bm_culms.verts.new(Vector((sx * 1.05, sy * 1.05, sh_h)))
        bot_v = bm_culms.verts.new(Vector((sx, sy, -0.45)))
        for k in range(7):
            kn = (k + 1) % 7
            bm_culms.faces.new((r_b[k], r_b[kn], r_m[kn], r_m[k])).material_index = 4
            bm_culms.faces.new((r_m[k], r_m[kn], tip_v)).material_index = 4
            bm_culms.faces.new((r_b[kn], r_b[k], bot_v)).material_index = 4

    finalize_bm(bm_culms, "Bamboo_SegmentedCulms", [culm_mature, culm_young, culm_gold, node_ring, sheath_mat], root, smooth=False)
    finalize_bm(bm_foliage, "Bamboo_LanceolateLeaves", [leaf_deep, leaf_mid, leaf_sun], root, smooth=False)

    return _export_tree(root, "tree_bamboo_grove", target_max_z=8.80, skirt_z=-0.45)


# ---------------------------------------------------------------------------
# 4. tree_saguaro_cactus.glb
# ---------------------------------------------------------------------------


def _build_pleated_cactus_tube(
    bm: bmesh.types.BMesh,
    spine: list[tuple[Vector, float]],
    n_ribs: int,
    rib_depth: float,
    mat_ridge: int,
    mat_groove: int,
    mat_base: int | None = None,
    base_z_cutoff: float = -99.0,
    plane_normal: Vector | None = None,
) -> None:
    """Build a pleated cactus tube using twist-free parallel transport (or planar lock)."""
    positions = [p for p, _ in spine]
    if plane_normal is not None:
        # Zero-twist lock for planar curved arms so ribs glide smoothly around 90° elbows!
        pn = plane_normal.normalized()
        frames = []
        for i, pos in enumerate(positions):
            if i == 0:
                t = (positions[1] - pos).normalized()
            elif i == len(positions) - 1:
                t = (pos - positions[i - 1]).normalized()
            else:
                t = (positions[i + 1] - positions[i - 1]).normalized()
            u = pn
            v = t.cross(u).normalized()
            frames.append((t, u, v))
    else:
        frames = _parallel_transport_frames(positions)

    n_verts = n_ribs * 2
    rings: list[list[bmesh.types.BMVert]] = []

    for r_i, (pos, rad) in enumerate(spine):
        _, u, v = frames[r_i]
        rv = []
        for s_i in range(n_verts):
            ang = (math.tau * s_i) / n_verts
            is_ridge = (s_i % 2 == 0)
            r_loc = rad * (1.0 + rib_depth if is_ridge else 1.0 - rib_depth)
            pt = pos + (u * math.cos(ang) + v * math.sin(ang)) * r_loc
            rv.append(bm.verts.new(pt))
        rings.append(rv)

    for r_i in range(len(rings) - 1):
        r0, r1 = rings[r_i], rings[r_i + 1]
        z_mid = 0.5 * (spine[r_i][0].z + spine[r_i + 1][0].z)
        for s_i in range(n_verts):
            sn = (s_i + 1) % n_verts
            f = bm.faces.new((r0[s_i], r0[sn], r1[sn], r1[s_i]))
            if mat_base is not None and z_mid < base_z_cutoff:
                f.material_index = mat_base
            else:
                f.material_index = mat_ridge if (s_i % 2 == 0) else mat_groove

    bc = bm.verts.new(spine[0][0])
    for s_i in range(n_verts):
        sn = (s_i + 1) % n_verts
        f = bm.faces.new((rings[0][sn], rings[0][s_i], bc))
        f.material_index = mat_base if mat_base is not None else mat_groove

    tc = bm.verts.new(spine[-1][0] + (spine[-1][0] - spine[-2][0]).normalized() * (spine[-1][1] * 0.45))
    for s_i in range(n_verts):
        sn = (s_i + 1) % n_verts
        f = bm.faces.new((rings[-1][s_i], rings[-1][sn], tc))
        f.material_index = mat_ridge if (s_i % 2 == 0) else mat_groove


def _append_saguaro_flower(bm: bmesh.types.BMesh, center: Vector, up_dir: Vector, scale: float, m_petal: int, m_center: int, m_calyx: int):
    up_n = up_dir.normalized()
    ref = Vector((1, 0, 0)) if abs(up_n.x) < 0.8 else Vector((0, 1, 0))
    u = up_n.cross(ref).normalized()
    v = up_n.cross(u).normalized()

    c_bot = [bm.verts.new(center + (u * math.cos(a) + v * math.sin(a)) * 0.06 * scale - up_n * 0.04 * scale) for a in [k * math.tau / 7 for k in range(7)]]
    c_top = [bm.verts.new(center + (u * math.cos(a) + v * math.sin(a)) * 0.11 * scale + up_n * 0.06 * scale) for a in [k * math.tau / 7 for k in range(7)]]
    bc = bm.verts.new(center - up_n * 0.05 * scale)
    for k in range(7):
        kn = (k + 1) % 7
        bm.faces.new((c_bot[k], c_bot[kn], c_top[kn], c_top[k])).material_index = m_calyx
        bm.faces.new((c_bot[kn], c_bot[k], bc)).material_index = m_calyx

    for k in range(7):
        ang = (math.tau * k) / 7.0
        radial = (u * math.cos(ang) + v * math.sin(ang)).normalized()
        fwd_p = (radial * 0.72 + up_n * 0.68).normalized()
        side_p = fwd_p.cross(up_n).normalized()
        up_p = side_p.cross(fwd_p).normalized()
        _append_prism_blade(
            bm,
            base_pt=center + radial * 0.07 * scale + up_n * 0.04 * scale,
            fwd=fwd_p,
            side=side_p,
            up=up_p,
            length=0.22 * scale,
            width=0.11 * scale,
            droop=0.05 * scale,
            v_fold=-0.015 * scale,
            thick=0.018 * scale,
            mat_index=m_petal,
        )

    _append_puff_to_bm(
        bm,
        radius=0.085 * scale,
        scale=(1.0, 1.0, 0.75),
        location=tuple(center + up_n * 0.09 * scale),
        rotation=(0, 0, 0),
        mat_index=m_center,
        subdivisions=1,
        lumpiness=0.10,
        flat_bottom=0.2,
        seed=405,
    )


def build_tree_saguaro_cactus() -> dict:
    """6.0m 14-rib pleated Sonoran Saguaro with 4 pinch-free curved arms, blossoms & rock cluster."""
    reset_scene()
    root = create_empty("tree_saguaro_cactus")

    rib_ridge = mat_hex("SaguaroRibRidge", "#567B47", roughness=0.78, specular=0.12)
    rib_groove = mat_hex("SaguaroRibGroove", "#34512D", roughness=0.84, specular=0.09)
    woody_base = mat_hex("SaguaroWoodyBase", "#6E5D46", roughness=0.90, specular=0.09)
    rock_mat = mat_hex("DesertBaseRock", "#964C32", roughness=0.92, specular=0.10)
    petal_mat = mat_hex("SaguaroFlowerPetal", "#F5F1E3", roughness=0.78, specular=0.12)
    center_mat = mat_hex("SaguaroFlowerCenter", "#E3AE3B", roughness=0.76, specular=0.14)
    calyx_mat = mat_hex("SaguaroBudCoral", "#B8644B", roughness=0.80, specular=0.12)

    bm_cac = bmesh.new()
    main_spine = [
        (Vector((0.00, 0.00, -0.44)), 0.34),
        (Vector((0.00, 0.00, 0.00)), 0.35),
        (Vector((0.00, 0.00, 0.38)), 0.38),
        (Vector((-0.02, 0.01, 1.15)), 0.42),
        (Vector((-0.03, 0.02, 2.15)), 0.43),
        (Vector((-0.01, 0.01, 3.30)), 0.42),
        (Vector((0.02, -0.01, 4.45)), 0.40),
        (Vector((0.03, -0.01, 5.25)), 0.36),
        (Vector((0.03, -0.01, 5.60)), 0.27),
        (Vector((0.03, -0.01, 5.76)), 0.14),
    ]
    _build_pleated_cactus_tube(
        bm_cac,
        main_spine,
        n_ribs=14,
        rib_depth=0.16,
        mat_ridge=0,
        mat_groove=1,
        mat_base=2,
        base_z_cutoff=0.36,
    )

    arm_configs = [
        (1.85, 0.15, 1.18, 4.35, 0.25, 0.16),
        (2.55, 2.85, 1.12, 4.95, 0.24, 0.14),
        (3.15, 4.65, 0.98, 4.75, 0.22, 0.10),
        (2.15, -1.25, 0.92, 3.45, 0.21, 0.12),
    ]
    flower_tips: list[tuple[Vector, float]] = [(Vector((0.03, -0.01, 5.82)), 1.05)]

    for a_i, (az, yaw, reach, top_z, ar, dip) in enumerate(arm_configs):
        dir_xy = Vector((math.cos(yaw), math.sin(yaw), 0.0))
        plane_n = dir_xy.cross(Vector((0.0, 0.0, 1.0))).normalized()
        p_in = Vector((0.0, 0.0, az)) + dir_xy * 0.18
        p_neck = Vector((0.0, 0.0, az - 0.03)) + dir_xy * 0.40
        arm_spine: list[tuple[Vector, float]] = [
            (p_in, ar * 0.65),
            (p_neck, ar * 0.72),
        ]
        for step in range(1, 8):
            t = step / 7.0
            ang_e = t * (math.pi * 0.5)
            r_xy = 0.40 + (reach - 0.40) * math.sin(ang_e)
            z_e = az - dip * math.sin(t * math.pi) + (1.0 - math.cos(ang_e)) * 0.62
            rad_e = ar * (0.76 + 0.26 * math.sin(t * math.pi * 0.5))
            arm_spine.append((Vector((0.0, 0.0, z_e)) + dir_xy * r_xy, rad_e))

        elbow_top_z = arm_spine[-1][0].z
        vert_h = max(0.4, top_z - elbow_top_z)
        for v_step in range(1, 5):
            vt = v_step / 4.0
            arm_spine.append((Vector((0.0, 0.0, elbow_top_z + vert_h * vt)) + dir_xy * reach, ar * (1.0 - 0.08 * vt)))
        arm_spine.append((Vector((0.0, 0.0, top_z + ar * 0.48)) + dir_xy * reach, ar * 0.72))
        arm_spine.append((Vector((0.0, 0.0, top_z + ar * 0.76)) + dir_xy * reach, ar * 0.36))

        _build_pleated_cactus_tube(
            bm_cac, arm_spine, n_ribs=12, rib_depth=0.15, mat_ridge=0, mat_groove=1, plane_normal=plane_n
        )
        if a_i in (0, 1, 2):
            flower_tips.append((Vector((0.0, 0.0, top_z + ar * 0.84)) + dir_xy * reach, 0.85))

    bud_dir = Vector((math.cos(1.25), math.sin(1.25), 0.0))
    bud_n = bud_dir.cross(Vector((0.0, 0.0, 1.0))).normalized()
    bud_spine = [
        (Vector((0, 0, 3.65)) + bud_dir * 0.18, 0.11),
        (Vector((0, 0, 3.63)) + bud_dir * 0.44, 0.13),
        (Vector((0, 0, 3.74)) + bud_dir * 0.62, 0.16),
        (Vector((0, 0, 4.08)) + bud_dir * 0.66, 0.15),
        (Vector((0, 0, 4.24)) + bud_dir * 0.66, 0.08),
    ]
    _build_pleated_cactus_tube(bm_cac, bud_spine, n_ribs=10, rib_depth=0.14, mat_ridge=0, mat_groove=1, plane_normal=bud_n)

    for tip_pos, sc in flower_tips:
        _append_saguaro_flower(bm_cac, tip_pos, Vector((0, 0, 1)), scale=sc, m_petal=3, m_center=4, m_calyx=5)
        _append_puff_to_bm(
            bm_cac,
            radius=0.075 * sc,
            scale=(0.85, 0.85, 1.35),
            location=(tip_pos.x + 0.11 * sc, tip_pos.y - 0.08 * sc, tip_pos.z - 0.03 * sc),
            rotation=(0.25, 0.25, 0),
            mat_index=5,
            subdivisions=1,
            lumpiness=0.10,
            flat_bottom=0.0,
            seed=412,
        )

    finalize_bm(
        bm_cac,
        "Saguaro_PleatedBody",
        [rib_ridge, rib_groove, woody_base, petal_mat, center_mat, calyx_mat],
        root,
        smooth=False,
    )

    # Sculpted Sonoran red-sandstone boulder cluster beside root collar (rooted to -0.44)
    bm_rock = bmesh.new()
    _append_puff_to_bm(
        bm_rock,
        radius=0.42,
        scale=(1.28, 0.98, 0.82),
        location=(0.44, -0.26, -0.05),
        rotation=(0.08, -0.12, 0.45),
        mat_index=0,
        subdivisions=2,
        lumpiness=0.28,
        flat_bottom=0.2,
        seed=440,
    )
    _append_puff_to_bm(
        bm_rock,
        radius=0.28,
        scale=(1.15, 0.90, 0.78),
        location=(-0.32, 0.34, -0.10),
        rotation=(-0.10, 0.14, 1.25),
        mat_index=0,
        subdivisions=2,
        lumpiness=0.28,
        flat_bottom=0.2,
        seed=441,
    )
    finalize_bm(bm_rock, "Saguaro_DesertRocks", [rock_mat], root, smooth=False)

    return _export_tree(root, "tree_saguaro_cactus", target_max_z=6.00, skirt_z=SKIRT_Z)


# ---------------------------------------------------------------------------
# 5. tree_mediterranean_cypress.glb
# ---------------------------------------------------------------------------


def build_tree_mediterranean_cypress() -> dict:
    """11.8m soft layered Tuscan flame cypress with asymmetric organic foliage tufts + bark + cones."""
    reset_scene()
    root = create_empty("tree_mediterranean_cypress")

    bark = mat_hex("CypressBark", "#594537", roughness=0.88, specular=0.10)
    f_shadow = mat_hex("CypressFoliageShadow", "#17301D", roughness=0.88, specular=0.09)
    f_dark = mat_hex("CypressFoliageDark", "#224428", roughness=0.86, specular=0.10)
    f_mid = mat_hex("CypressFoliageMid", "#325C33", roughness=0.84, specular=0.10)
    f_sun = mat_hex("CypressFoliageSun", "#49733B", roughness=0.82, specular=0.11)
    cone_brown = mat_hex("CypressConeBrown", "#6E543B", roughness=0.86, specular=0.12)

    trunk_spine = [
        (0.00, 0.00, SKIRT_Z, 0.34),
        (0.00, 0.00, 0.00, 0.29),
        (0.02, -0.01, 0.65, 0.22),
        (0.04, -0.02, 1.45, 0.19),
        (0.07, 0.02, 3.60, 0.16),
        (0.03, 0.05, 6.20, 0.12),
        (-0.04, 0.04, 8.80, 0.07),
        (-0.09, 0.03, 10.40, 0.035),
    ]
    build_organic_trunk(
        "Cypress_FlutedTrunk",
        spine=trunk_spine,
        materials=[bark],
        parent=root,
        sides=10,
        root_lobes=5,
        root_flare=0.45,
        root_top_z=0.58,
        bark_jitter=0.07,
        twist_rate=0.10,
        smooth_subdivide=2,
        seed=505,
    )

    bm_fol = bmesh.new()
    rng = random.Random(555)

    def _spine_xy(z_val: float) -> tuple[float, float]:
        t = max(0.0, min(1.0, z_val / 11.2))
        return (0.08 * math.sin(t * math.pi * 1.35) - 0.10 * (t ** 2), 0.05 * math.sin(t * math.pi))

    # Inner dense core of upward-stretched organic foliar cushions (16 tiers)
    for k in range(16):
        t = k / 15.0
        z_c = 1.65 + t * 8.65
        sx, sy = _spine_xy(z_c)
        env = math.sin(math.pi * (0.14 + 0.84 * (1.0 - t * 0.72)))
        rad = 0.62 * (0.44 + 0.68 * env) * (1.0 - 0.56 * t)
        _append_puff_to_bm(
            bm_fol,
            radius=rad,
            scale=(0.88, 0.88, 1.55),
            location=(sx + rng.uniform(-0.06, 0.06), sy + rng.uniform(-0.06, 0.06), z_c),
            rotation=(0.06 * math.sin(k), 0.06 * math.cos(k), k * GOLDEN_ANGLE),
            mat_index=0 if t < 0.45 else 1,
            subdivisions=2,
            lumpiness=0.25,
            flat_bottom=0.15,
            seed=510 + k,
        )

    # 58 outer spiral soft upward-tufted foliar flame cushions forming ruffled Tuscan cypress silhouette
    n_outer = 58
    for i in range(n_outer):
        t = i / (n_outer - 1)
        z_c = 1.45 + (t ** 0.94) * 9.35
        sx, sy = _spine_xy(z_c)
        ang = i * GOLDEN_ANGLE + rng.uniform(-0.20, 0.20)
        waist = math.sin(math.pi * min(1.0, (t + 0.10) / 1.10)) ** 0.75
        taper = (1.0 - t * 0.72)
        radial_off = (0.14 + 0.46 * waist) * taper * rng.uniform(0.84, 1.16)
        tuft_r = (0.20 + 0.28 * waist) * taper * rng.uniform(0.86, 1.18)

        # Tilt slightly inward at top like cypress branchlets hugging the flame silhouette
        tilt_x = math.sin(ang) * 0.18
        tilt_y = -math.cos(ang) * 0.18
        loc = (sx + math.cos(ang) * radial_off, sy + math.sin(ang) * radial_off, z_c)

        if t > 0.70 or (rng.random() < 0.34 and math.cos(ang - 0.6) > 0.1):
            m_idx = 3  # Sun
        elif t > 0.28 and rng.random() < 0.62:
            m_idx = 2  # Mid
        else:
            m_idx = 1  # Dark

        _append_puff_to_bm(
            bm_fol,
            radius=tuft_r,
            scale=(0.76, 0.76, 1.82 + 0.28 * (1.0 - t)),
            location=loc,
            rotation=(tilt_x, tilt_y, ang),
            mat_index=m_idx,
            subdivisions=2,
            lumpiness=0.28,
            flat_bottom=0.18,
            seed=535 + i,
        )

    # Slender gently curved flame apex tuft nested cleanly into upper spire reaching z ~ 11.8m
    sx_top, sy_top = _spine_xy(10.8)
    _append_puff_to_bm(
        bm_fol,
        radius=0.22,
        scale=(0.74, 0.74, 2.05),
        location=(sx_top - 0.03, sy_top + 0.02, 10.65),
        rotation=(0.04, -0.09, 0.4),
        mat_index=2,
        subdivisions=2,
        lumpiness=0.24,
        flat_bottom=0.1,
        seed=598,
    )
    _append_puff_to_bm(
        bm_fol,
        radius=0.17,
        scale=(0.68, 0.68, 2.25),
        location=(sx_top - 0.06, sy_top + 0.03, 11.02),
        rotation=(0.05, -0.13, 0.3),
        mat_index=3,
        subdivisions=2,
        lumpiness=0.22,
        flat_bottom=0.1,
        seed=599,
    )

    # Small woody cypress cones tucked into middle foliage gaps
    for c_i in range(10):
        t_c = 0.22 + (c_i / 10.0) * 0.50
        z_c = 1.6 + t_c * 8.4
        ang_c = c_i * GOLDEN_ANGLE + 1.1
        sx_c, sy_c = _spine_xy(z_c)
        r_c = 0.56 * (1.0 - t_c * 0.55)
        _append_puff_to_bm(
            bm_fol,
            radius=0.075,
            scale=(0.95, 0.95, 1.18),
            location=(sx_c + math.cos(ang_c) * r_c, sy_c + math.sin(ang_c) * r_c, z_c),
            rotation=(0.2, 0.3, ang_c),
            mat_index=4,
            subdivisions=1,
            lumpiness=0.14,
            flat_bottom=0.0,
            seed=620 + c_i,
        )

    finalize_bm(
        bm_fol,
        "Cypress_FlameFoliage",
        [f_shadow, f_dark, f_mid, f_sun, cone_brown],
        root,
        smooth=False,
    )

    return _export_tree(root, "tree_mediterranean_cypress", target_max_z=11.80, skirt_z=SKIRT_Z)


# ---------------------------------------------------------------------------
# 6. tree_andes_cloud_canopy.glb (NEW Peru/Andes Cloud-Forest Tree)
# ---------------------------------------------------------------------------


def build_tree_andes_cloud_canopy() -> dict:
    """9.4m Peru Yungas cloud-forest canopy tree with buttressed trunk, moss, lianas & bromeliads."""
    reset_scene()
    root = create_empty("tree_andes_cloud_canopy")

    bark = mat_hex("AndesCloudBark", "#4A3A2E", roughness=0.90, specular=0.10)
    trunk_moss = mat_hex("AndesTrunkMoss", "#3B5E34", roughness=0.92, specular=0.08)
    liana_mat = mat_hex("AndesLianaVine", "#486B36", roughness=0.86, specular=0.10)
    bromeliad_red = mat_hex("AndesEpiphyteOrchid", "#C96B43", roughness=0.78, specular=0.14)
    c_shadow = mat_hex("AndesCanopyShadow", "#183B23", roughness=0.86, specular=0.09)
    c_deep = mat_hex("AndesCanopyDeep", "#26542E", roughness=0.84, specular=0.10)
    c_mid = mat_hex("AndesCanopyMid", "#3C7338", roughness=0.82, specular=0.10)
    c_sun = mat_hex("AndesCanopySun", "#67943E", roughness=0.79, specular=0.11)

    trunk_spine = [
        (0.00, 0.00, SKIRT_Z, 0.56),
        (0.00, 0.00, 0.00, 0.50),
        (0.04, -0.03, 0.85, 0.36),
        (0.08, 0.02, 1.95, 0.31),
        (0.03, 0.08, 3.10, 0.28),
        (-0.04, 0.06, 4.15, 0.22),
    ]
    build_organic_trunk(
        "AndesCloud_ButtressTrunk",
        spine=trunk_spine,
        materials=[bark, trunk_moss],
        parent=root,
        sides=12,
        root_lobes=6,
        root_flare=0.74,
        root_top_z=1.08,
        bark_jitter=0.08,
        flute_depth=0.08,
        flute_count=6,
        smooth_subdivide=2,
        seed=601,
        ring_mat_fn=lambda r, z, s: 1 if (z < 2.6 and noise3(s * 0.8, z * 1.4, r * 0.4, 61) > 0.18) else 0,
    )

    bough_spines = [
        ([(0.02, 0.05, 3.25, 0.21), (-1.10, 0.60, 4.40, 0.15), (-2.15, 1.05, 5.25, 0.095), (-2.75, 1.25, 5.65, 0.048)], 8, 610),
        ([(0.04, 0.05, 3.45, 0.20), (1.15, 0.50, 4.55, 0.14), (2.25, 0.92, 5.45, 0.090), (2.85, 1.15, 5.85, 0.046)], 8, 611),
        ([(0.00, 0.08, 3.60, 0.19), (0.35, -1.15, 4.65, 0.14), (0.58, -2.15, 5.55, 0.088), (0.72, -2.65, 5.95, 0.045)], 8, 612),
        ([(-0.02, 0.08, 3.55, 0.19), (-0.62, -1.08, 4.55, 0.14), (-1.35, -1.95, 5.35, 0.086), (-1.85, -2.45, 5.75, 0.044)], 8, 613),
        ([(-0.03, 0.07, 3.85, 0.18), (-0.22, 1.25, 5.00, 0.13), (-0.40, 2.25, 5.95, 0.082), (-0.48, 2.75, 6.35, 0.042)], 8, 614),
        ([(-0.04, 0.06, 4.05, 0.17), (0.88, -0.32, 5.35, 0.12), (1.65, -0.65, 6.40, 0.075), (2.15, -0.88, 6.95, 0.040)], 8, 615),
        ([(-1.55, 0.78, 4.75, 0.10), (-2.15, -0.25, 5.75, 0.062), (-2.55, -0.72, 6.25, 0.032)], 6, 620),
        ([(1.65, 0.68, 4.88, 0.10), (1.98, -0.45, 5.88, 0.060), (2.35, -1.05, 6.38, 0.030)], 6, 621),
        ([(0.42, -1.65, 5.05, 0.095), (1.25, -1.98, 5.95, 0.058), (1.72, -2.18, 6.45, 0.030)], 6, 622),
        ([(-0.30, 1.65, 5.38, 0.095), (0.78, 2.15, 6.28, 0.058), (1.22, 2.45, 6.75, 0.030)], 6, 623),
        ([(-0.15, 0.15, 4.10, 0.14), (-0.42, 0.22, 5.75, 0.095), (-0.22, -0.12, 7.15, 0.055), (0.12, 0.08, 7.95, 0.030)], 7, 624),
    ]
    for idx, (sp, sides, sd) in enumerate(bough_spines):
        build_organic_trunk(
            f"AndesCloud_Bough_{idx + 1:02d}",
            spine=sp,
            materials=[bark, trunk_moss],
            parent=root,
            sides=sides,
            root_lobes=0,
            bark_jitter=0.06,
            smooth_subdivide=2,
            seed=sd,
            ring_mat_fn=lambda r, _z, s: 1 if (r + s) % 5 == 0 else 0,
        )

    liana_anchors = [
        (-1.85, 0.95, 4.75, 1.85),
        (1.95, 0.82, 4.90, 2.05),
        (0.55, -2.05, 5.10, 1.75),
        (-1.25, -1.85, 4.95, 1.65),
        (-0.35, 2.05, 5.45, 1.80),
        (1.45, -0.55, 5.85, 1.70),
    ]
    for li, (lx, ly, lz, l_len) in enumerate(liana_anchors):
        sp_l = [
            (lx, ly, lz, 0.032),
            (lx + 0.08 * math.sin(li), ly + 0.08 * math.cos(li), lz - l_len * 0.45, 0.024),
            (lx - 0.06 * math.cos(li), ly + 0.07 * math.sin(li), lz - l_len * 0.80, 0.018),
            (lx, ly, lz - l_len, 0.010),
        ]
        build_organic_trunk(f"AndesCloud_Liana_{li + 1:02d}", sp_l, [liana_mat], root, sides=5, root_lobes=0, bark_jitter=0.05, seed=640 + li)

    bm_brom = bmesh.new()
    for bi, (bx, by, bz) in enumerate([(-0.85, 0.48, 4.25), (0.95, 0.42, 4.38), (0.28, -1.05, 4.48), (-0.22, 1.15, 4.82)]):
        b_loc = Vector((bx, by, bz + 0.12))
        for k in range(7):
            ang = k * (math.tau / 7.0) + bi
            fwd = Vector((math.cos(ang) * 0.65, math.sin(ang) * 0.65, 0.75)).normalized()
            side = fwd.cross(Vector((0, 0, 1))).normalized()
            up_b = side.cross(fwd).normalized()
            _append_prism_blade(bm_brom, b_loc, fwd, side, up_b, 0.36, 0.12, 0.08, -0.015, 0.014, mat_index=0 if k < 4 else 1)
    finalize_bm(bm_brom, "AndesCloud_Bromeliads", [bromeliad_red, liana_mat], root, smooth=False)

    # Organic broken-silhouette multi-tiered cloud-forest canopy (48 varied cushions)
    bm_canopy = bmesh.new()
    canopy_cushions = []
    rng_c = random.Random(666)
    for k in range(14):
        ang = k * (math.tau / 14.0) + rng_c.uniform(-0.15, 0.15)
        r_d = 2.55 + 0.85 * math.sin(k * 2.3) + rng_c.uniform(-0.25, 0.25)
        z_c = 5.35 + 0.55 * math.cos(k * 1.7) + rng_c.uniform(-0.22, 0.22)
        rad = 1.25 + rng_c.uniform(-0.18, 0.24)
        canopy_cushions.append(((math.cos(ang) * r_d, math.sin(ang) * r_d, z_c), rad, (1.22, 1.14, 0.62), 0 if k % 2 == 0 else 1))
    for k in range(18):
        ang = k * GOLDEN_ANGLE
        r_d = 1.25 + 1.65 * (k / 17.0)
        z_c = 6.50 + 0.65 * (1.0 - r_d / 3.4) + 0.35 * math.sin(k * 1.9)
        rad = 1.22 + rng_c.uniform(-0.18, 0.22)
        canopy_cushions.append(((math.cos(ang) * r_d, math.sin(ang) * r_d, z_c), rad, (1.24, 1.16, 0.66), 1 if k % 3 == 0 else 2))
    for k in range(16):
        ang = k * GOLDEN_ANGLE + 0.8
        r_d = 0.20 + 2.05 * math.sqrt(k / 15.0)
        z_c = 7.75 + 0.95 * (1.0 - r_d / 2.6) + 0.28 * math.cos(k * 2.1)
        rad = 1.12 + rng_c.uniform(-0.16, 0.20)
        canopy_cushions.append(((math.cos(ang) * r_d, math.sin(ang) * r_d, z_c), rad, (1.20, 1.14, 0.68), 2 if k % 3 == 0 else 3))

    for idx, (loc, rad, scl, m_idx) in enumerate(canopy_cushions):
        _append_puff_to_bm(
            bm_canopy,
            radius=rad,
            scale=scl,
            location=loc,
            rotation=(0.09 * math.sin(idx), 0.09 * math.cos(idx), idx * GOLDEN_ANGLE),
            mat_index=m_idx,
            subdivisions=2,
            lumpiness=0.26,
            flat_bottom=0.28,
            seed=650 + idx,
        )
    finalize_bm(bm_canopy, "AndesCloud_Canopy", [c_shadow, c_deep, c_mid, c_sun], root, smooth=False)

    return _export_tree(root, "tree_andes_cloud_canopy", target_max_z=9.40, skirt_z=SKIRT_Z)


# ---------------------------------------------------------------------------
# 7. tree_andes_polylepis.glb (NEW High-Andean Queñua Twisted Bark Tree)
# ---------------------------------------------------------------------------


def build_tree_andes_polylepis() -> dict:
    """6.8m high-Andean Queñua (Polylepis) with corkscrew cinnamon-red peeling bark & highland clumps."""
    reset_scene()
    root = create_empty("tree_andes_polylepis")

    bark_old = mat_hex("PolylepisBarkOld", "#4E3428", roughness=0.90, specular=0.10)
    bark_inner = mat_hex("PolylepisBarkInner", "#924428", roughness=0.84, specular=0.12)
    bark_peel = mat_hex("PolylepisBarkPeel", "#BA6E44", roughness=0.86, specular=0.12)
    bark_lichen = mat_hex("PolylepisMossLichen", "#6D7E4A", roughness=0.91, specular=0.09)
    leaf_deep = mat_hex("PolylepisLeafDeep", "#243E2B", roughness=0.86, specular=0.10)
    leaf_mid = mat_hex("PolylepisLeafMid", "#3D5D3B", roughness=0.83, specular=0.11)
    leaf_sun = mat_hex("PolylepisLeafSilverSun", "#607F4F", roughness=0.80, specular=0.12)

    def _poly_bark_slot(r_idx: int, z_mid: float, s_idx: int) -> int:
        if z_mid < 0.38 and noise3(s_idx * 0.9, z_mid * 2.5, r_idx * 0.4, 77) > 0.15:
            return 3
        stripe = (r_idx + s_idx * 2) % 6
        if stripe in (0, 1):
            return 1  # warm cinnamon-red inner bark
        if stripe == 2:
            return 2  # papery ochre peeling layer
        return 0

    trunk_a = [
        (0.00, 0.00, SKIRT_Z, 0.34),
        (0.00, 0.00, 0.00, 0.30),
        (-0.18, 0.12, 0.72, 0.22),
        (-0.48, 0.32, 1.55, 0.19),
        (-0.35, 0.65, 2.45, 0.16),
        (-0.78, 0.85, 3.35, 0.13),
        (-1.35, 0.92, 4.15, 0.095),
        (-1.82, 0.84, 4.88, 0.060),
    ]
    trunk_b = [
        (0.06, -0.04, SKIRT_Z, 0.30),
        (0.08, -0.04, 0.00, 0.26),
        (0.28, -0.18, 0.78, 0.19),
        (0.62, -0.10, 1.65, 0.17),
        (0.85, 0.22, 2.55, 0.14),
        (1.22, -0.18, 3.45, 0.115),
        (1.65, -0.45, 4.25, 0.085),
        (2.02, -0.58, 4.95, 0.055),
    ]
    trunk_c = [
        (-0.04, -0.06, SKIRT_Z, 0.26),
        (-0.05, -0.08, 0.00, 0.22),
        (0.05, -0.35, 0.85, 0.16),
        (-0.15, -0.78, 1.75, 0.14),
        (0.12, -1.15, 2.65, 0.115),
        (0.25, -1.55, 3.50, 0.085),
        (0.20, -1.82, 4.25, 0.052),
    ]

    for t_i, t_sp in enumerate([trunk_a, trunk_b, trunk_c]):
        build_organic_trunk(
            f"Polylepis_TwistedTrunk_{t_i + 1:02d}",
            spine=t_sp,
            materials=[bark_old, bark_inner, bark_peel, bark_lichen],
            parent=root,
            sides=10,
            root_lobes=4,
            root_flare=0.45,
            root_top_z=0.58,
            bark_jitter=0.075,
            twist_rate=0.35,
            flute_depth=0.10,
            flute_count=3,
            smooth_subdivide=2,
            seed=700 + t_i,
            ring_mat_fn=_poly_bark_slot,
        )

    # 7 gnarled crooked upper limbs ending deeply inside foliage pads (no bare needle tips!)
    limbs = [
        [(-0.42, 0.55, 2.25, 0.12), (-0.15, 1.25, 3.35, 0.085), (0.24, 1.62, 4.35, 0.052)],
        [(-0.95, 0.88, 3.55, 0.095), (-0.75, 0.15, 4.65, 0.068), (-0.52, -0.22, 5.55, 0.042)],
        [(0.78, 0.12, 2.45, 0.115), (0.38, 0.85, 3.65, 0.082), (0.15, 1.32, 4.65, 0.050)],
        [(1.15, -0.10, 3.35, 0.095), (1.05, 0.65, 4.45, 0.065), (0.85, 0.92, 5.35, 0.042)],
        [(0.08, -1.05, 2.55, 0.095), (-0.65, -1.35, 3.55, 0.066), (-1.12, -1.42, 4.38, 0.042)],
        [(-0.48, 0.35, 1.60, 0.10), (-1.25, -0.15, 2.55, 0.070), (-1.72, -0.42, 3.45, 0.044)],
        [(0.65, -0.05, 1.75, 0.095), (1.35, -0.65, 2.75, 0.065), (1.82, -1.02, 3.55, 0.042)],
    ]
    for l_i, l_sp in enumerate(limbs):
        build_organic_trunk(
            f"Polylepis_GnarledLimb_{l_i + 1:02d}",
            spine=l_sp,
            materials=[bark_old, bark_inner, bark_peel],
            parent=root,
            sides=8,
            root_lobes=0,
            bark_jitter=0.07,
            twist_rate=0.30,
            flute_depth=0.08,
            flute_count=3,
            smooth_subdivide=2,
            seed=720 + l_i,
            ring_mat_fn=lambda r, _z, s: (r + s) % 3,
        )

    # Tightly attached curling papery bark strips seated flush on the trunk surface
    bm_peel = bmesh.new()
    peel_spots = [
        (Vector((-0.34, 0.22, 1.12)), 0.34, 0.19, 0.25),
        (Vector((-0.44, 0.48, 2.02)), 0.32, 0.16, 1.85),
        (Vector((0.46, -0.14, 1.24)), 0.36, 0.17, -0.65),
        (Vector((0.74, 0.10, 2.22)), 0.32, 0.14, 0.95),
        (Vector((-0.08, -0.58, 1.35)), 0.30, 0.14, 3.45),
        (Vector((-1.05, 0.85, 3.65)), 0.26, 0.11, 2.40),
        (Vector((1.35, -0.28, 3.68)), 0.26, 0.10, -1.35),
    ]
    for p_i, (p_loc, p_h, p_r, p_yaw) in enumerate(peel_spots):
        rows = []
        for row_i in range(4):
            t_r = row_i / 3.0
            r_row = []
            for col_i in range(4):
                t_c = col_i / 3.0
                ang = p_yaw + (t_c - 0.5) * 1.15
                # Attached tightly at bottom/inner edge (p_r*0.92), peeling out gently at top edge (+0.05m)
                curl = (t_r ** 1.6) * (0.048 + 0.018 * math.sin(t_c * math.pi))
                rad_c = p_r * 0.92 + curl
                x = p_loc.x + math.cos(ang) * rad_c
                y = p_loc.y + math.sin(ang) * rad_c
                z = p_loc.z + t_r * p_h - 0.04 * (t_c - 0.5) * t_r
                r_row.append(bm_peel.verts.new(Vector((x, y, z))))
            rows.append(r_row)

        back_rows = []
        for row_i in range(4):
            b_row = []
            for col_i in range(4):
                v_f = rows[row_i][col_i].co
                ang = p_yaw + (col_i / 3.0 - 0.5) * 1.15
                inward = Vector((-math.cos(ang), -math.sin(ang), 0.0)) * 0.014
                b_row.append(bm_peel.verts.new(v_f + inward))
            back_rows.append(b_row)

        m_idx = 0 if p_i % 2 == 0 else 1
        for ri in range(3):
            for ci in range(3):
                bm_peel.faces.new((rows[ri][ci], rows[ri][ci + 1], rows[ri + 1][ci + 1], rows[ri + 1][ci])).material_index = m_idx
                bm_peel.faces.new((back_rows[ri][ci + 1], back_rows[ri][ci], back_rows[ri + 1][ci], back_rows[ri + 1][ci + 1])).material_index = 1
        for ci in range(3):
            bm_peel.faces.new((rows[3][ci], rows[3][ci + 1], back_rows[3][ci + 1], back_rows[3][ci])).material_index = m_idx
            bm_peel.faces.new((back_rows[0][ci], back_rows[0][ci + 1], rows[0][ci + 1], rows[0][ci])).material_index = m_idx
        for ri in range(3):
            bm_peel.faces.new((back_rows[ri][0], rows[ri][0], rows[ri + 1][0], back_rows[ri + 1][0])).material_index = m_idx
            bm_peel.faces.new((rows[ri][3], back_rows[ri][3], back_rows[ri + 1][3], rows[ri + 1][3])).material_index = m_idx

    finalize_bm(bm_peel, "Polylepis_PeelingBarkCurls", [bark_peel, bark_inner], root, smooth=False)

    # Compact, varied organic highland foliage clusters (32 faceted tufts exposing twisted trunks!)
    clump_pads = [
        ((-1.82, 0.84, 5.05), 0.72, (1.18, 1.08, 0.66), 1),
        ((-2.22, 1.05, 5.25), 0.58, (1.14, 1.06, 0.62), 2),
        ((-1.45, 0.65, 4.78), 0.64, (1.16, 1.04, 0.60), 0),
        ((2.02, -0.58, 5.15), 0.74, (1.18, 1.08, 0.66), 1),
        ((2.35, -0.78, 5.32), 0.60, (1.14, 1.06, 0.62), 2),
        ((1.65, -0.45, 4.84), 0.64, (1.14, 1.04, 0.60), 0),
        ((0.24, 1.62, 4.52), 0.68, (1.16, 1.06, 0.64), 1),
        ((0.46, 1.86, 4.76), 0.55, (1.12, 1.04, 0.60), 2),
        ((-0.52, -0.22, 5.75), 0.80, (1.20, 1.12, 0.68), 2),
        ((-0.82, -0.04, 5.45), 0.68, (1.14, 1.06, 0.62), 0),
        ((0.15, 1.32, 4.82), 0.66, (1.16, 1.06, 0.62), 1),
        ((0.85, 0.92, 5.55), 0.76, (1.18, 1.08, 0.66), 2),
        ((1.05, 0.65, 5.24), 0.64, (1.14, 1.04, 0.60), 0),
        ((0.20, -1.82, 4.45), 0.70, (1.18, 1.08, 0.64), 1),
        ((0.38, -2.08, 4.65), 0.56, (1.14, 1.04, 0.60), 2),
        ((-1.12, -1.42, 4.55), 0.68, (1.16, 1.06, 0.64), 1),
        ((-1.38, -1.55, 4.76), 0.54, (1.12, 1.04, 0.60), 2),
        ((-1.72, -0.42, 3.60), 0.66, (1.16, 1.06, 0.62), 0),
        ((-2.02, -0.58, 3.80), 0.52, (1.12, 1.02, 0.58), 1),
        ((1.82, -1.02, 3.68), 0.66, (1.16, 1.06, 0.62), 0),
        ((2.08, -1.18, 3.88), 0.52, (1.12, 1.04, 0.58), 1),
        ((1.55, -0.82, 3.48), 0.50, (1.12, 1.04, 0.58), 0),
        ((-0.15, 0.35, 6.22), 0.82, (1.22, 1.12, 0.68), 2),
        ((0.38, 0.15, 6.02), 0.68, (1.16, 1.08, 0.64), 1),
        ((-0.45, 0.55, 5.95), 0.64, (1.16, 1.06, 0.62), 0),
        ((0.12, -0.15, 6.46), 0.60, (1.14, 1.06, 0.62), 2),
    ]
    bm_fol = bmesh.new()
    for idx, (loc, rad, scl, m_idx) in enumerate(clump_pads):
        _append_puff_to_bm(
            bm_fol,
            radius=rad,
            scale=scl,
            location=loc,
            rotation=(0.08 * math.sin(idx), 0.08 * math.cos(idx), idx * GOLDEN_ANGLE),
            mat_index=m_idx,
            subdivisions=2,
            lumpiness=0.26,
            flat_bottom=0.28,
            seed=750 + idx,
        )
    finalize_bm(bm_fol, "Polylepis_FoliageClumps", [leaf_deep, leaf_mid, leaf_sun], root, smooth=False)

    return _export_tree(root, "tree_andes_polylepis", target_max_z=6.80, skirt_z=SKIRT_Z)


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------


def main() -> list[dict]:
    results = [
        build_tree_sakura_blossom(),
        build_tree_tropical_palm(),
        build_tree_bamboo_grove(),
        build_tree_saguaro_cactus(),
        build_tree_mediterranean_cypress(),
        build_tree_andes_cloud_canopy(),
        build_tree_andes_polylepis(),
    ]
    print(f"[world_flora] Completed export of {len(results)} regional/Andes flora GLB models.")
    return results


if __name__ == "__main__":
    main()
