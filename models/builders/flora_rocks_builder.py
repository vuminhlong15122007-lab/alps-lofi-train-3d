"""Artisanal Low-Poly Alpine Botanical & Geological Asset Builder (Blender 4.0).

Builds and exports 16 distinct, hand-crafted procedural low-poly alpine flora and
rock formations (both glTF 2.0 `.glb` in `models/glb/` and native `.blend` in
`models/blend/`) using `models/bpy_core.py`.

Coordinate convention (Blender metric):
- `+Z` is up.
- Ground soil contact is `z = 0.0`, with trunk bases, root flares, turf skirts,
  and rock skirts extending down to `z = -0.45 m` so assets never float when
  seated on sloped mountain terrain.

Run via:
    blender -b --factory-startup -P models/builders/flora_rocks_builder.py
"""
from __future__ import annotations

import math
import random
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
    make_cone,
    make_cylinder,
    make_icosphere,
    make_material,
    reset_scene,
    set_shading,
)

GLB_DIR = MODELS_DIR / "glb"
BLEND_DIR = MODELS_DIR / "blend"
SKIRT_Z = -0.45
GOLDEN_ANGLE = math.radians(137.507764)


# ---------------------------------------------------------------------------
# Color & Deterministic Noise Utilities
# ---------------------------------------------------------------------------


def _srgb_channel_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear(hex_color: str) -> tuple[float, float, float]:
    """Convert `#RRGGBB` sRGB hex color to Blender scene-linear RGB."""
    h = hex_color.lstrip("#")
    r = int(h[0:2], 16) / 255.0
    g = int(h[2:4], 16) / 255.0
    b = int(h[4:6], 16) / 255.0
    return (
        _srgb_channel_to_linear(r),
        _srgb_channel_to_linear(g),
        _srgb_channel_to_linear(b),
    )


def mat_hex(
    name: str,
    hex_color: str,
    roughness: float = 0.78,
    metallic: float = 0.0,
) -> bpy.types.Material:
    """Create or reuse a Principled BSDF material from an sRGB hex string."""
    return make_material(
        name=name,
        color=hex_to_linear(hex_color),
        roughness=roughness,
        metallic=metallic,
    )


def noise3(x: float, y: float, z: float, seed: int = 0) -> float:
    """Smooth coherent 3D trigonometric noise in [-1.0, 1.0] (deterministic)."""
    s = float(seed) * 17.137
    v1 = math.sin(x * 1.73 + y * 1.31 + z * 1.97 + s)
    v2 = math.cos(x * 2.91 - y * 2.47 + z * 1.43 - s * 0.71)
    v3 = math.sin(-x * 1.19 + y * 3.37 - z * 2.63 + s * 1.33)
    return (v1 * 0.48 + v2 * 0.32 + v3 * 0.20)


def finalize_bmesh_object(
    bm: bmesh.types.BMesh,
    name: str,
    materials: list[bpy.types.Material],
    parent: bpy.types.Object | None = None,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    smooth: bool = False,
) -> bpy.types.Object:
    """Convert a BMesh into a flat-shaded low-poly Blender Mesh Object."""
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = Euler(rotation, "XYZ")
    bpy.context.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    for mat in materials:
        obj.data.materials.append(mat)
    set_shading(obj, smooth=smooth)
    return obj


# ---------------------------------------------------------------------------
# Shared Botanical & Geological Procedural BMesh Generators
# ---------------------------------------------------------------------------


def build_organic_trunk(
    name: str,
    spine: list[tuple[float, float, float, float]],
    materials: list[bpy.types.Material],
    parent: bpy.types.Object,
    sides: int = 8,
    root_lobes: int = 5,
    root_flare: float = 0.42,
    root_top_z: float = 0.65,
    bark_jitter: float = 0.07,
    seed: int = 1,
    ring_mat_fn=None,
) -> bpy.types.Object:
    """Create a tapered, subtly fluted rough-bark trunk with flared root buttresses.

    `spine` is an ordered list of `(x, y, z, radius)` control rings from bottom
    (`z = -0.45`) to apex. `ring_mat_fn(ring_idx, z_val, side_idx)` optionally
    returns a material slot index per quad face (e.g. for Scots Pine two-tone
    bark or Silver Birch horizontal lenticel bands).
    """
    bm = bmesh.new()
    rings: list[list[bmesh.types.BMVert]] = []
    phase = (seed * 1.6180339) % (2.0 * math.pi)

    for r_idx, (cx, cy, cz, rad) in enumerate(spine):
        ring_verts: list[bmesh.types.BMVert] = []
        # Compute local tangent for oriented cross-section rings
        if r_idx == 0:
            tx = spine[1][0] - cx
            ty = spine[1][1] - cy
            tz = spine[1][2] - cz
        elif r_idx == len(spine) - 1:
            tx = cx - spine[r_idx - 1][0]
            ty = cy - spine[r_idx - 1][1]
            tz = cz - spine[r_idx - 1][2]
        else:
            tx = spine[r_idx + 1][0] - spine[r_idx - 1][0]
            ty = spine[r_idx + 1][1] - spine[r_idx - 1][1]
            tz = spine[r_idx + 1][2] - spine[r_idx - 1][2]
        tangent = Vector((tx, ty, tz))
        if tangent.length < 1e-6:
            tangent = Vector((0.0, 0.0, 1.0))
        else:
            tangent.normalize()

        up_ref = Vector((0.0, 1.0, 0.0)) if abs(tangent.z) > 0.92 else Vector((0.0, 0.0, 1.0))
        u_axis = tangent.cross(up_ref).normalized()
        v_axis = tangent.cross(u_axis).normalized()

        twist = r_idx * 0.11 + seed * 0.37
        for s_idx in range(sides):
            ang = (2.0 * math.pi * s_idx) / sides + twist
            local_r = rad
            # Flared root buttresses near ground & underground skirt
            if root_lobes > 0 and cz < root_top_z:
                t_root = max(0.0, min(1.0, (root_top_z - cz) / (root_top_z - SKIRT_Z)))
                lobe_wave = max(0.0, math.cos(ang * root_lobes + phase))
                # Taper inward slightly right at -0.45 skirt bottom for neat seating
                skirt_taper = 0.88 if cz <= SKIRT_Z + 0.03 else 1.0
                local_r *= (1.0 + root_flare * (t_root ** 1.35) * (0.35 + 0.95 * lobe_wave)) * skirt_taper

            if bark_jitter > 0.0:
                n = noise3(math.cos(ang) * 1.8, math.sin(ang) * 1.8, cz * 0.9, seed)
                local_r *= 1.0 + n * bark_jitter

            offset = (u_axis * math.cos(ang) + v_axis * math.sin(ang)) * local_r
            pt = Vector((cx, cy, cz)) + offset
            # Guarantee exact z = SKIRT_Z floor on bottom ring if spine starts at SKIRT_Z
            if r_idx == 0 and abs(cz - SKIRT_Z) < 1e-3:
                pt.z = SKIRT_Z
            ring_verts.append(bm.verts.new(pt))
        rings.append(ring_verts)

    # Connect rings with quad faces
    for r_idx in range(len(rings) - 1):
        r0 = rings[r_idx]
        r1 = rings[r_idx + 1]
        z_mid = 0.5 * (spine[r_idx][2] + spine[r_idx + 1][2])
        for s_idx in range(sides):
            s_next = (s_idx + 1) % sides
            f = bm.faces.new((r0[s_idx], r0[s_next], r1[s_next], r1[s_idx]))
            if ring_mat_fn is not None:
                f.material_index = ring_mat_fn(r_idx, z_mid, s_idx)

    # Cap bottom and top
    bot_center = bm.verts.new(Vector((spine[0][0], spine[0][1], spine[0][2])))
    for s_idx in range(sides):
        s_next = (s_idx + 1) % sides
        f = bm.faces.new((rings[0][s_next], rings[0][s_idx], bot_center))
        if ring_mat_fn is not None:
            f.material_index = ring_mat_fn(0, spine[0][2], s_idx)

    top_center = bm.verts.new(Vector((spine[-1][0], spine[-1][1], spine[-1][2])))
    top_r = rings[-1]
    for s_idx in range(sides):
        s_next = (s_idx + 1) % sides
        f = bm.faces.new((top_r[s_idx], top_r[s_next], top_center))
        if ring_mat_fn is not None:
            f.material_index = ring_mat_fn(len(rings) - 1, spine[-1][2], s_idx)

    return finalize_bmesh_object(bm, name, materials, parent=parent, smooth=False)


def build_spruce_bough_tier(
    name: str,
    radius: float,
    height: float,
    lobes: int,
    droop: float,
    material: bpy.types.Material,
    parent: bpy.types.Object,
    location: tuple[float, float, float],
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    jitter: float = 0.14,
    notch_ratio: float = 0.68,
    seed: int = 0,
) -> tuple[bpy.types.Object, dict]:
    """Create a multi-faceted scalloped drooping conifer bough tier.

    Returns `(tier_obj, profile_data)` so optional snow pillows can drape
    cleanly over the exact star-lobed geometry of that tier without z-fighting.
    """
    bm = bmesh.new()
    n_seg = lobes * 2
    rng = random.Random(seed * 977 + lobes * 31)

    v_top = bm.verts.new(Vector((0.0, 0.0, height)))
    v_bot = bm.verts.new(Vector((0.0, 0.0, height * 0.14)))

    ring_shoulder: list[bmesh.types.BMVert] = []
    ring_mid: list[bmesh.types.BMVert] = []
    ring_rim: list[bmesh.types.BMVert] = []
    ring_under: list[bmesh.types.BMVert] = []

    radial_factors: list[float] = []
    rim_coords: list[Vector] = []
    mid_coords: list[Vector] = []
    shoulder_coords: list[Vector] = []

    for i in range(n_seg):
        is_lobe = (i % 2 == 0)
        ang = (2.0 * math.pi * i) / n_seg + rng.uniform(-0.045, 0.045)
        r_jit = 1.0 + rng.uniform(-jitter, jitter)
        z_jit = rng.uniform(-jitter * 0.4, jitter * 0.4) * height
        radial_factors.append(r_jit)

        ca, sa = math.cos(ang), math.sin(ang)

        # Upper shoulder ring (convex arch near trunk)
        r_sh = radius * (0.38 if is_lobe else 0.33) * (0.94 + 0.12 * r_jit)
        z_sh = height * (0.62 if is_lobe else 0.57) + z_jit * 0.25
        co_sh = Vector((ca * r_sh, sa * r_sh, z_sh))
        shoulder_coords.append(co_sh.copy())
        ring_shoulder.append(bm.verts.new(co_sh))

        # Mid bough sweep ring
        r_md = radius * (0.74 if is_lobe else 0.72 * notch_ratio + 0.12) * r_jit
        z_md = height * (0.24 if is_lobe else 0.27) - droop * (0.28 if is_lobe else 0.12) + z_jit * 0.5
        co_md = Vector((ca * r_md, sa * r_md, z_md))
        mid_coords.append(co_md.copy())
        ring_mid.append(bm.verts.new(co_md))

        # Outer drooping scalloped branch tips & inter-bough notches
        r_rm = radius * (1.0 if is_lobe else notch_ratio) * r_jit
        z_rm = (-droop * (1.0 if is_lobe else 0.28)) + z_jit * 0.65
        co_rm = Vector((ca * r_rm, sa * r_rm, z_rm))
        rim_coords.append(co_rm.copy())
        ring_rim.append(bm.verts.new(co_rm))

        # Tucked shaded underside collar
        r_un = radius * 0.28
        z_un = height * 0.05 - droop * 0.12
        ring_under.append(bm.verts.new(Vector((ca * r_un, sa * r_un, z_un))))

    for i in range(n_seg):
        nxt = (i + 1) % n_seg
        bm.faces.new((v_top, ring_shoulder[i], ring_shoulder[nxt]))
        bm.faces.new((ring_shoulder[i], ring_mid[i], ring_mid[nxt], ring_shoulder[nxt]))
        bm.faces.new((ring_mid[i], ring_rim[i], ring_rim[nxt], ring_mid[nxt]))
        bm.faces.new((ring_rim[i], ring_under[i], ring_under[nxt], ring_rim[nxt]))
        bm.faces.new((ring_under[nxt], ring_under[i], v_bot))

    obj = finalize_bmesh_object(
        bm,
        name=name,
        materials=[material],
        parent=parent,
        location=location,
        rotation=rotation,
        smooth=False,
    )
    profile = {
        "height": height,
        "radius": radius,
        "droop": droop,
        "n_seg": n_seg,
        "shoulder_coords": shoulder_coords,
        "mid_coords": mid_coords,
        "rim_coords": rim_coords,
        "location": location,
        "rotation": rotation,
    }
    return obj, profile


def build_snow_pillow_for_tier(
    name: str,
    profile: dict,
    material: bpy.types.Material,
    parent: bpy.types.Object,
    thickness: float = 0.20,
    coverage: float = 0.88,
    seed: int = 0,
) -> bpy.types.Object:
    """Drape a sculpted crisp white snow pillow atop a spruce bough tier profile."""
    bm = bmesh.new()
    rng = random.Random(seed * 613 + 19)
    n_seg = profile["n_seg"]
    h = profile["height"]
    sh_list: list[Vector] = profile["shoulder_coords"]
    md_list: list[Vector] = profile["mid_coords"]
    rm_list: list[Vector] = profile["rim_coords"]

    v_top = bm.verts.new(Vector((0.0, 0.0, h + thickness * 1.15)))
    v_bot = bm.verts.new(Vector((0.0, 0.0, h * 0.42)))

    ring_sh: list[bmesh.types.BMVert] = []
    ring_md: list[bmesh.types.BMVert] = []
    ring_lip: list[bmesh.types.BMVert] = []
    ring_tuck: list[bmesh.types.BMVert] = []

    for i in range(n_seg):
        is_lobe = (i % 2 == 0)
        puff = thickness * rng.uniform(0.88, 1.18)

        co_sh = sh_list[i].copy()
        co_sh.x *= 1.03
        co_sh.y *= 1.03
        co_sh.z += puff * 1.08
        ring_sh.append(bm.verts.new(co_sh))

        co_md = md_list[i].copy()
        co_md.x *= 0.98
        co_md.y *= 0.98
        co_md.z += puff * 0.96
        ring_md.append(bm.verts.new(co_md))

        # Plump rounded snowdrift lip stopping slightly short of green drooping tips
        cov = coverage * (0.94 if is_lobe else 0.87)
        co_lip = md_list[i].lerp(rm_list[i], cov)
        co_lip.z += puff * (0.48 if is_lobe else 0.58)
        ring_lip.append(bm.verts.new(co_lip))

        # Underside tuck seated cleanly inside the green bough volume (no z-fighting)
        co_tuck = md_list[i].lerp(rm_list[i], cov * 0.78)
        co_tuck.z -= thickness * 0.22
        ring_tuck.append(bm.verts.new(co_tuck))

    for i in range(n_seg):
        nxt = (i + 1) % n_seg
        bm.faces.new((v_top, ring_sh[i], ring_sh[nxt]))
        bm.faces.new((ring_sh[i], ring_md[i], ring_md[nxt], ring_sh[nxt]))
        bm.faces.new((ring_md[i], ring_lip[i], ring_lip[nxt], ring_md[nxt]))
        bm.faces.new((ring_lip[i], ring_tuck[i], ring_tuck[nxt], ring_lip[nxt]))
        bm.faces.new((ring_tuck[nxt], ring_tuck[i], v_bot))

    return finalize_bmesh_object(
        bm,
        name=name,
        materials=[material],
        parent=parent,
        location=profile["location"],
        rotation=profile["rotation"],
        smooth=False,
    )


def build_foliage_puff(
    name: str,
    radius: float,
    scale: tuple[float, float, float],
    location: tuple[float, float, float],
    material: bpy.types.Material,
    parent: bpy.types.Object,
    subdivisions: int = 2,
    lumpiness: float = 0.22,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    flat_bottom: float = 0.35,
    seed: int = 0,
) -> bpy.types.Object:
    """Create a hand-sculpted multi-faceted organic foliage puff / shrub cushion."""
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdivisions, radius=radius)

    for v in bm.verts:
        nx = v.co.x / max(radius, 1e-4)
        ny = v.co.y / max(radius, 1e-4)
        nz = v.co.z / max(radius, 1e-4)
        n1 = noise3(nx * 1.4, ny * 1.4, nz * 1.4, seed)
        n2 = noise3(nx * 2.9 + 3.1, ny * 2.9 - 1.7, nz * 2.9, seed + 17)
        disp = 1.0 + (n1 * 0.72 + n2 * 0.28) * lumpiness
        v.co.x *= scale[0] * disp
        v.co.y *= scale[1] * disp
        v.co.z *= scale[2] * disp
        if v.co.z < 0.0 and flat_bottom > 0.0:
            v.co.z *= (1.0 - flat_bottom)

    return finalize_bmesh_object(
        bm,
        name=name,
        materials=[material],
        parent=parent,
        location=location,
        rotation=rotation,
        smooth=False,
    )


def build_larch_feathery_tier(
    name: str,
    radius: float,
    height: float,
    lobes: int,
    material: bpy.types.Material,
    parent: bpy.types.Object,
    location: tuple[float, float, float],
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    seed: int = 0,
) -> bpy.types.Object:
    """Create a lacy, feathery Alpine Larch bough spray with upturned tips."""
    bm = bmesh.new()
    n_seg = lobes * 2
    rng = random.Random(seed * 433 + lobes * 17)

    v_top = bm.verts.new(Vector((0.0, 0.0, height)))
    v_bot = bm.verts.new(Vector((0.0, 0.0, -height * 0.12)))

    ring_mid: list[bmesh.types.BMVert] = []
    ring_rim: list[bmesh.types.BMVert] = []
    ring_under: list[bmesh.types.BMVert] = []

    for i in range(n_seg):
        is_plume = (i % 2 == 0)
        ang = (2.0 * math.pi * i) / n_seg + rng.uniform(-0.06, 0.06)
        ca, sa = math.cos(ang), math.sin(ang)
        r_jit = rng.uniform(0.86, 1.14)

        r_md = radius * (0.56 if is_plume else 0.36) * r_jit
        z_md = height * (0.34 if is_plume else 0.42) + rng.uniform(-0.04, 0.05)
        ring_mid.append(bm.verts.new(Vector((ca * r_md, sa * r_md, z_md))))

        # Larch boughs sweep out gracefully and flick slightly UP at feathery tips
        r_rm = radius * (1.04 if is_plume else 0.50) * r_jit
        z_rm = height * (0.12 if is_plume else 0.02) + rng.uniform(-0.06, 0.08)
        ring_rim.append(bm.verts.new(Vector((ca * r_rm, sa * r_rm, z_rm))))

        r_un = radius * (0.42 if is_plume else 0.25)
        z_un = -height * 0.14
        ring_under.append(bm.verts.new(Vector((ca * r_un, sa * r_un, z_un))))

    for i in range(n_seg):
        nxt = (i + 1) % n_seg
        bm.faces.new((v_top, ring_mid[i], ring_mid[nxt]))
        bm.faces.new((ring_mid[i], ring_rim[i], ring_rim[nxt], ring_mid[nxt]))
        bm.faces.new((ring_rim[i], ring_under[i], ring_under[nxt], ring_rim[nxt]))
        bm.faces.new((ring_under[nxt], ring_under[i], v_bot))

    return finalize_bmesh_object(
        bm,
        name=name,
        materials=[material],
        parent=parent,
        location=location,
        rotation=rotation,
        smooth=False,
    )


def build_chiseled_rock(
    name: str,
    size_xyz: tuple[float, float, float],
    material: bpy.types.Material,
    parent: bpy.types.Object,
    location_xy: tuple[float, float] = (0.0, 0.0),
    skirt_z: float = SKIRT_Z,
    subdivisions: int = 2,
    cleavage_cuts: int = 7,
    strata_steps: int = 0,
    roundness: float = 0.0,
    tilt_z_rad: float = 0.0,
    seed: int = 1,
) -> bpy.types.Object:
    """Build a watertight faceted low-poly rock seated down to `z = skirt_z`.

    `size_xyz = (width_x, depth_y, height_above_ground)`:
    - Upper hemisphere spans `z = 0.0 .. height_above_ground`.
    - Lower skirt tapers cleanly down to `z = skirt_z` (`-0.45 m`) so boulders,
      cliffs, and crags never float on steep alpine terrain.
    - Planar cleavage projections create crisp angular granite/limestone facets,
      while `roundness` blends toward water-worn river boulders.
    """
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdivisions, radius=1.0)
    rng = random.Random(seed * 1301 + 73)

    rx = size_xyz[0] * 0.5
    ry = size_xyz[1] * 0.5
    hz = size_xyz[2]

    # Pre-generate deterministic planar cleavage planes on unit sphere
    planes: list[tuple[Vector, float]] = []
    for _ in range(cleavage_cuts):
        theta = rng.uniform(0.0, 2.0 * math.pi)
        vz = rng.uniform(-0.25, 0.92)
        r_xy = math.sqrt(max(0.0, 1.0 - vz * vz))
        normal = Vector((r_xy * math.cos(theta), r_xy * math.sin(theta), vz)).normalized()
        dist = rng.uniform(0.56, 0.82)
        planes.append((normal, dist))

    cs, sn = math.cos(tilt_z_rad), math.sin(tilt_z_rad)

    for v in bm.verts:
        p = v.co.copy()
        # Coherent low-frequency geological asymmetry
        n_low = noise3(p.x * 1.35, p.y * 1.35, p.z * 1.35, seed)
        n_hi = noise3(p.x * 3.1, p.y * 3.1, p.z * 3.1, seed + 29)
        warp = 1.0 + n_low * (0.24 - 0.10 * roundness) + n_hi * (0.09 - 0.06 * roundness)
        p *= warp

        # Planar cleavage projections for sharp geological facets & ridges
        flatten_strength = 0.90 * (1.0 - 0.72 * roundness)
        for nrm, dist in planes:
            d = p.dot(nrm)
            if d > dist:
                p -= nrm * ((d - dist) * flatten_strength)

        # Optional stratified limestone/granite horizontal terrace stepping
        if strata_steps > 0 and p.z > 0.05:
            step_val = p.z * strata_steps
            terraced = (math.floor(step_val) + 0.35 * (step_val - math.floor(step_val))) / strata_steps
            ridge_push = 1.0 + 0.08 * math.sin(step_val * math.pi * 2.0)
            p.z = p.z * 0.52 + terraced * 0.48
            p.x *= ridge_push
            p.y *= ridge_push

        # Map unit-space coordinates to exact metric rock envelope + underground skirt
        wx = p.x * rx
        wy = p.y * ry
        if p.z >= 0.0:
            wz = min(hz * 1.15, p.z * hz)
        else:
            # Smoothly map negative Z hemisphere down to `skirt_z` (-0.45 m)
            t_under = min(1.0, abs(p.z))
            skirt_flare = 1.0 + 0.06 * math.sin(t_under * math.pi) - 0.14 * (t_under ** 2)
            wx *= skirt_flare
            wy *= skirt_flare
            wz = skirt_z * t_under

        # Apply yaw rotation around Z
        rx_final = wx * cs - wy * sn + location_xy[0]
        ry_final = wx * sn + wy * cs + location_xy[1]
        v.co = Vector((rx_final, ry_final, wz))

    # Normalize exact peak height (when standalone primary boulder) and skirt floor
    min_vz = min(v.co.z for v in bm.verts)
    if min_vz > skirt_z + 0.02 or min_vz < skirt_z - 0.02:
        under_verts = [v for v in bm.verts if v.co.z < 0.0]
        if under_verts and min_vz < -1e-4:
            scale_under = skirt_z / min_vz
            for v in under_verts:
                v.co.z *= scale_under

    return finalize_bmesh_object(bm, name, [material], parent=parent, smooth=False)


def normalize_hierarchy_height_and_skirt(
    root: bpy.types.Object,
    target_max_z: float | None = None,
    target_skirt_z: float = SKIRT_Z,
    target_span_x: float | None = None,
    uniform_xy_from_x: bool = True,
) -> None:
    """Ensure exact metric `max_z`, `min_z = -0.45 m` skirt, and optional XY spread."""
    bpy.context.view_layer.update()
    mesh_objs: list[bpy.types.Object] = []

    def _gather(o: bpy.types.Object):
        if o.type == "MESH":
            mesh_objs.append(o)
        for ch in o.children:
            _gather(ch)

    _gather(root)
    if not mesh_objs:
        return

    min_x = float("inf")
    max_x = float("-inf")
    min_z = float("inf")
    max_z = float("-inf")
    for obj in mesh_objs:
        mw = obj.matrix_world
        for v in obj.data.vertices:
            w = mw @ v.co
            if w.x < min_x:
                min_x = w.x
            if w.x > max_x:
                max_x = w.x
            if w.z < min_z:
                min_z = w.z
            if w.z > max_z:
                max_z = w.z

    span_x = max_x - min_x
    center_x = 0.5 * (min_x + max_x)
    scale_xy = (target_span_x / span_x) if (target_span_x is not None and span_x > 1e-5) else 1.0
    scale_above = (target_max_z / max_z) if (target_max_z is not None and max_z > 1e-5) else 1.0
    scale_below = (target_skirt_z / min_z) if (min_z < -1e-5) else 1.0

    for obj in mesh_objs:
        mw = obj.matrix_world
        mw_inv = mw.inverted()
        for v in obj.data.vertices:
            wco = mw @ v.co
            if target_span_x is not None:
                wco.x = (wco.x - center_x) * scale_xy
                if uniform_xy_from_x:
                    wco.y *= scale_xy
            if wco.z >= 0.0:
                wco.z *= scale_above
            else:
                wco.z *= scale_below
            v.co = mw_inv @ wco
        obj.data.update()


# ---------------------------------------------------------------------------
# 1. tree_spruce_tall (14m mature Norway Spruce)
# ---------------------------------------------------------------------------


def build_tree_spruce_tall() -> bpy.types.Object:
    """14m mature Norway Spruce: tapered rough-bark trunk, flared roots,
    8 irregular drooping multi-faceted bough tiers with organic jitter,
    slight tilt/rotation per tier, and 3 subtle deep-fir green tones.
    """
    root = create_empty("tree_spruce_tall")
    mat_bark = mat_hex("spruce_bark_rough", "#4A372B", roughness=0.88)
    mat_stub = mat_hex("spruce_deadwood_stub", "#3B2C22", roughness=0.90)
    fir_mats = [
        mat_hex("spruce_fir_deep", "#193524", roughness=0.80),
        mat_hex("spruce_fir_mid", "#22462F", roughness=0.78),
        mat_hex("spruce_fir_sun", "#2D593B", roughness=0.75),
    ]

    spine = [
        (0.00, 0.00, SKIRT_Z, 0.42),
        (0.00, 0.00, 0.00, 0.39),
        (0.02, -0.01, 0.70, 0.32),
        (0.05, 0.02, 2.40, 0.26),
        (0.09, 0.04, 4.80, 0.21),
        (0.12, 0.03, 7.40, 0.16),
        (0.10, 0.00, 10.20, 0.11),
        (0.06, -0.02, 12.60, 0.06),
        (0.04, -0.01, 13.55, 0.025),
    ]
    build_organic_trunk(
        "Trunk",
        spine=spine,
        materials=[mat_bark],
        parent=root,
        sides=8,
        root_lobes=5,
        root_flare=0.58,
        root_top_z=0.85,
        bark_jitter=0.07,
        seed=101,
    )

    # Lower weathered bare-trunk branch stubs
    for idx, (z_st, ang, length) in enumerate([(1.35, 0.6, 0.55), (1.75, 2.7, 0.62), (2.05, 4.6, 0.48)]):
        make_cone(
            f"LowerStub_{idx + 1:02d}",
            radius1=0.055,
            radius2=0.018,
            depth=length,
            vertices=6,
            location=(math.cos(ang) * 0.34, math.sin(ang) * 0.34, z_st),
            rotation=(math.sin(ang) * -1.25, math.cos(ang) * 1.25, 0.0),
            material=mat_stub,
            parent=root,
        )

    # 8 irregular drooping multi-faceted bough tiers
    tier_specs = [
        # (z_base, radius, height, lobes, droop, mat_idx)
        (2.45, 2.58, 2.05, 9, 0.52, 0),
        (3.85, 2.38, 1.95, 9, 0.48, 0),
        (5.25, 2.12, 1.85, 8, 0.43, 1),
        (6.60, 1.86, 1.72, 8, 0.38, 1),
        (7.90, 1.58, 1.60, 8, 0.33, 1),
        (9.15, 1.30, 1.48, 7, 0.27, 2),
        (10.35, 1.02, 1.35, 7, 0.21, 2),
        (11.45, 0.74, 1.25, 6, 0.16, 2),
    ]
    rng = random.Random(1010)
    for t_idx, (zb, rad, h, lobes, droop, m_idx) in enumerate(tier_specs):
        # Interpolate slight trunk drift
        drift_t = zb / 13.5
        tx = 0.09 * math.sin(drift_t * math.pi)
        ty = 0.03 * math.sin(drift_t * math.pi * 1.3)
        tilt_x = rng.uniform(-0.065, 0.065)
        tilt_y = rng.uniform(-0.065, 0.065)
        yaw = t_idx * GOLDEN_ANGLE + rng.uniform(-0.18, 0.18)
        build_spruce_bough_tier(
            f"BoughTier_{t_idx + 1:02d}",
            radius=rad,
            height=h,
            lobes=lobes,
            droop=droop,
            material=fir_mats[m_idx],
            parent=root,
            location=(tx, ty, zb),
            rotation=(tilt_x, tilt_y, yaw),
            jitter=0.14,
            seed=110 + t_idx,
        )

    # Crown leader spire reaching exact 14.0 m
    build_spruce_bough_tier(
        "CrownSpire",
        radius=0.44,
        height=1.55,
        lobes=6,
        droop=0.10,
        material=fir_mats[2],
        parent=root,
        location=(0.04, -0.01, 12.45),
        rotation=(0.02, -0.02, 0.8),
        jitter=0.10,
        seed=199,
    )
    normalize_hierarchy_height_and_skirt(root, target_max_z=14.00, target_skirt_z=SKIRT_Z)
    return root


# ---------------------------------------------------------------------------
# 2. tree_spruce_full (10.5m lush valley spruce with 7 broad irregular tiers)
# ---------------------------------------------------------------------------


def build_tree_spruce_full() -> bpy.types.Object:
    """10.5m lush valley spruce with 7 broad irregular tiers."""
    root = create_empty("tree_spruce_full")
    mat_bark = mat_hex("valley_spruce_bark", "#4D392C", roughness=0.87)
    fir_mats = [
        mat_hex("valley_spruce_deep", "#1D3D28", roughness=0.79),
        mat_hex("valley_spruce_lush", "#275234", roughness=0.76),
        mat_hex("valley_spruce_bright", "#346842", roughness=0.74),
    ]

    spine = [
        (0.00, 0.00, SKIRT_Z, 0.36),
        (0.00, 0.00, 0.00, 0.34),
        (-0.02, 0.01, 0.65, 0.28),
        (-0.04, 0.03, 2.80, 0.22),
        (-0.03, 0.04, 5.60, 0.15),
        (-0.01, 0.02, 8.20, 0.09),
        (0.00, 0.01, 9.95, 0.025),
    ]
    build_organic_trunk(
        "Trunk",
        spine=spine,
        materials=[mat_bark],
        parent=root,
        sides=8,
        root_lobes=5,
        root_flare=0.52,
        root_top_z=0.75,
        bark_jitter=0.06,
        seed=202,
    )

    # 7 broad, full meadow-hugging valley tiers
    tier_specs = [
        (1.15, 2.52, 1.85, 9, 0.44, 0),
        (2.35, 2.36, 1.78, 9, 0.42, 0),
        (3.55, 2.12, 1.68, 8, 0.38, 1),
        (4.75, 1.82, 1.56, 8, 0.33, 1),
        (5.95, 1.48, 1.44, 7, 0.27, 1),
        (7.10, 1.12, 1.32, 7, 0.21, 2),
        (8.15, 0.78, 1.20, 6, 0.16, 2),
    ]
    rng = random.Random(2020)
    for t_idx, (zb, rad, h, lobes, droop, m_idx) in enumerate(tier_specs):
        tilt_x = rng.uniform(-0.055, 0.055)
        tilt_y = rng.uniform(-0.055, 0.055)
        yaw = t_idx * GOLDEN_ANGLE + rng.uniform(-0.15, 0.15)
        build_spruce_bough_tier(
            f"BoughTier_{t_idx + 1:02d}",
            radius=rad,
            height=h,
            lobes=lobes,
            droop=droop,
            material=fir_mats[m_idx],
            parent=root,
            location=(-0.02, 0.02, zb),
            rotation=(tilt_x, tilt_y, yaw),
            jitter=0.15,
            notch_ratio=0.73,
            seed=220 + t_idx,
        )

    build_spruce_bough_tier(
        "CrownSpire",
        radius=0.45,
        height=1.35,
        lobes=6,
        droop=0.10,
        material=fir_mats[2],
        parent=root,
        location=(0.0, 0.01, 9.15),
        rotation=(0.02, 0.01, 1.2),
        jitter=0.11,
        seed=299,
    )
    normalize_hierarchy_height_and_skirt(root, target_max_z=10.50, target_skirt_z=SKIRT_Z)
    return root


# ---------------------------------------------------------------------------
# 3. tree_spruce_young (5.5m young meadow spruce sapling)
# ---------------------------------------------------------------------------


def build_tree_spruce_young() -> bpy.types.Object:
    """5.5m young meadow spruce sapling."""
    root = create_empty("tree_spruce_young")
    mat_bark = mat_hex("sapling_spruce_bark", "#594131", roughness=0.85)
    fir_mats = [
        mat_hex("sapling_fir_base", "#244D32", roughness=0.76),
        mat_hex("sapling_fir_mid", "#2F653F", roughness=0.74),
        mat_hex("sapling_fir_shoot", "#40804E", roughness=0.72),
    ]

    spine = [
        (0.00, 0.00, SKIRT_Z, 0.19),
        (0.00, 0.00, 0.00, 0.17),
        (0.01, 0.01, 0.50, 0.13),
        (0.02, 0.02, 2.20, 0.09),
        (0.01, 0.01, 4.10, 0.05),
        (0.00, 0.00, 5.15, 0.018),
    ]
    build_organic_trunk(
        "Trunk",
        spine=spine,
        materials=[mat_bark],
        parent=root,
        sides=7,
        root_lobes=4,
        root_flare=0.40,
        root_top_z=0.48,
        bark_jitter=0.05,
        seed=303,
    )

    tier_specs = [
        (0.62, 1.38, 1.12, 8, 0.22, 0),
        (1.38, 1.20, 1.04, 7, 0.19, 0),
        (2.14, 1.00, 0.96, 7, 0.16, 1),
        (2.88, 0.78, 0.88, 6, 0.13, 1),
        (3.60, 0.56, 0.82, 6, 0.09, 2),
    ]
    rng = random.Random(3030)
    for t_idx, (zb, rad, h, lobes, droop, m_idx) in enumerate(tier_specs):
        build_spruce_bough_tier(
            f"BoughTier_{t_idx + 1:02d}",
            radius=rad,
            height=h,
            lobes=lobes,
            droop=droop,
            material=fir_mats[m_idx],
            parent=root,
            location=(0.01, 0.01, zb),
            rotation=(rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), t_idx * GOLDEN_ANGLE),
            jitter=0.13,
            seed=330 + t_idx,
        )

    build_spruce_bough_tier(
        "LeaderShoot",
        radius=0.33,
        height=1.22,
        lobes=5,
        droop=0.05,
        material=fir_mats[2],
        parent=root,
        location=(0.0, 0.0, 4.28),
        rotation=(0.01, -0.02, 2.1),
        jitter=0.10,
        seed=399,
    )
    normalize_hierarchy_height_and_skirt(root, target_max_z=5.50, target_skirt_z=SKIRT_Z)
    return root


# ---------------------------------------------------------------------------
# 4. tree_spruce_snowy (12.5m high-pass spruce with sculpted snow pillows)
# ---------------------------------------------------------------------------


def build_tree_spruce_snowy() -> bpy.types.Object:
    """12.5m high-pass spruce with sculpted crisp white snow pillows draped
    atop each dark-green bough tier.
    """
    root = create_empty("tree_spruce_snowy")
    mat_bark = mat_hex("snow_spruce_bark", "#423127", roughness=0.88)
    fir_mats = [
        mat_hex("snow_spruce_fir_dark", "#152E1F", roughness=0.80),
        mat_hex("snow_spruce_fir_mid", "#1D3E2A", roughness=0.78),
    ]
    mat_snow = mat_hex("alpine_snow_crisp", "#F1F6FA", roughness=0.70)
    mat_snow_shade = mat_hex("alpine_snow_drift", "#E1ECF5", roughness=0.74)

    spine = [
        (0.00, 0.00, SKIRT_Z, 0.39),
        (0.00, 0.00, 0.00, 0.36),
        (0.02, 0.01, 0.75, 0.29),
        (0.05, 0.02, 3.40, 0.23),
        (0.06, 0.01, 6.80, 0.16),
        (0.04, -0.01, 9.80, 0.10),
        (0.02, -0.01, 11.85, 0.03),
    ]
    build_organic_trunk(
        "Trunk",
        spine=spine,
        materials=[mat_bark],
        parent=root,
        sides=8,
        root_lobes=5,
        root_flare=0.50,
        root_top_z=0.78,
        bark_jitter=0.07,
        seed=404,
    )

    # Snow drift collar hugging the trunk base & underground skirt
    build_chiseled_rock(
        "BaseSnowDrift",
        size_xyz=(1.65, 1.55, 0.36),
        material=mat_snow_shade,
        parent=root,
        location_xy=(0.04, -0.02),
        skirt_z=SKIRT_Z,
        subdivisions=2,
        cleavage_cuts=3,
        roundness=0.82,
        seed=405,
    )

    # 7 heavy snow-weighted dark-fir bough tiers + draped white snow pillows
    tier_specs = [
        (1.85, 2.35, 1.82, 8, 0.54, 0, 0.23),
        (3.20, 2.15, 1.74, 8, 0.50, 0, 0.22),
        (4.55, 1.92, 1.64, 8, 0.45, 0, 0.21),
        (5.88, 1.66, 1.54, 7, 0.40, 1, 0.19),
        (7.18, 1.38, 1.42, 7, 0.34, 1, 0.18),
        (8.42, 1.08, 1.32, 6, 0.28, 1, 0.16),
        (9.60, 0.78, 1.22, 6, 0.21, 1, 0.15),
    ]
    rng = random.Random(4040)
    for t_idx, (zb, rad, h, lobes, droop, m_idx, snow_thick) in enumerate(tier_specs):
        tilt_x = rng.uniform(-0.05, 0.05)
        tilt_y = rng.uniform(-0.05, 0.05)
        yaw = t_idx * GOLDEN_ANGLE + rng.uniform(-0.14, 0.14)
        _, profile = build_spruce_bough_tier(
            f"BoughTier_{t_idx + 1:02d}",
            radius=rad,
            height=h,
            lobes=lobes,
            droop=droop,
            material=fir_mats[m_idx],
            parent=root,
            location=(0.04, 0.0, zb),
            rotation=(tilt_x, tilt_y, yaw),
            jitter=0.13,
            seed=440 + t_idx,
        )
        build_snow_pillow_for_tier(
            f"SnowPillow_{t_idx + 1:02d}",
            profile=profile,
            material=mat_snow if t_idx >= 2 else mat_snow_shade,
            parent=root,
            thickness=snow_thick,
            coverage=0.86,
            seed=460 + t_idx,
        )

    _, crown_prof = build_spruce_bough_tier(
        "CrownSpire",
        radius=0.46,
        height=1.65,
        lobes=6,
        droop=0.14,
        material=fir_mats[1],
        parent=root,
        location=(0.02, -0.01, 10.72),
        rotation=(0.02, 0.01, 0.9),
        jitter=0.10,
        seed=498,
    )
    build_snow_pillow_for_tier(
        "CrownSnowCap",
        profile=crown_prof,
        material=mat_snow,
        parent=root,
        thickness=0.14,
        coverage=0.80,
        seed=499,
    )
    normalize_hierarchy_height_and_skirt(root, target_max_z=12.50, target_skirt_z=SKIRT_Z)
    return root


# ---------------------------------------------------------------------------
# 5 & 6. Swiss Engadin Golden Larch (12m) & Summer Green Alpine Larch (11m)
# ---------------------------------------------------------------------------


def _build_larch_variant(
    asset_name: str,
    target_height: float,
    foliage_hexes: tuple[str, str, str],
    seed_base: int,
) -> bpy.types.Object:
    """Shared artisanal builder for Swiss Engadin Autumn Golden & Summer Green Larch."""
    root = create_empty(asset_name)
    mat_bark = mat_hex(f"{asset_name}_bark", "#63584F", roughness=0.86)
    mat_limb = mat_hex(f"{asset_name}_limb", "#4F453D", roughness=0.88)
    mat_primary = mat_hex(f"{asset_name}_foliage_a", foliage_hexes[0], roughness=0.74)
    mat_secondary = mat_hex(f"{asset_name}_foliage_b", foliage_hexes[1], roughness=0.72)
    mat_accent = mat_hex(f"{asset_name}_foliage_c", foliage_hexes[2], roughness=0.76)
    fol_mats = [mat_primary, mat_secondary, mat_accent]

    h_scale = target_height / 12.0
    spine = [
        (0.00, 0.00, SKIRT_Z, 0.30 * h_scale),
        (0.00, 0.00, 0.00, 0.27 * h_scale),
        (0.03, 0.01, 0.70 * h_scale, 0.21 * h_scale),
        (0.10, 0.04, 2.80 * h_scale, 0.16 * h_scale),
        (0.16, 0.02, 5.40 * h_scale, 0.12 * h_scale),
        (0.11, -0.04, 8.10 * h_scale, 0.08 * h_scale),
        (0.05, -0.03, 10.40 * h_scale, 0.045 * h_scale),
        (0.02, -0.01, 11.45 * h_scale, 0.018 * h_scale),
    ]
    build_organic_trunk(
        "Trunk",
        spine=spine,
        materials=[mat_bark],
        parent=root,
        sides=8,
        root_lobes=4,
        root_flare=0.46,
        root_top_z=0.68,
        bark_jitter=0.06,
        seed=seed_base,
    )

    # 7 feathery tiers + airy peripheral needle-tuft clusters
    tier_defs = [
        (2.40, 2.22, 0.95, 7, 5),
        (3.65, 2.08, 0.92, 7, 5),
        (4.90, 1.88, 0.88, 7, 5),
        (6.15, 1.64, 0.84, 6, 4),
        (7.35, 1.38, 0.80, 6, 4),
        (8.52, 1.08, 0.75, 5, 4),
        (9.65, 0.78, 0.70, 5, 3),
    ]
    rng = random.Random(seed_base * 37)
    bm_branchlets = bmesh.new()
    bm_tufts = bmesh.new()

    for t_idx, (z_raw, r_raw, h_raw, lobes, n_tufts) in enumerate(tier_defs):
        zb = z_raw * h_scale
        rad = r_raw * h_scale
        th = h_raw * h_scale
        # Interpolate trunk lean
        t_norm = z_raw / 11.5
        cx = 0.15 * math.sin(t_norm * math.pi)
        cy = 0.04 * math.cos(t_norm * math.pi * 1.4)
        yaw = t_idx * GOLDEN_ANGLE + rng.uniform(-0.2, 0.2)

        tier_mat = fol_mats[0 if t_idx % 2 == 0 else 1]
        build_larch_feathery_tier(
            f"FeatheryTier_{t_idx + 1:02d}",
            radius=rad,
            height=th,
            lobes=lobes,
            material=tier_mat,
            parent=root,
            location=(cx, cy, zb),
            rotation=(rng.uniform(-0.07, 0.07), rng.uniform(-0.07, 0.07), yaw),
            seed=seed_base + t_idx * 11,
        )

        # Delicate woody branchlets + airy peripheral larch needle tufts (merged cleanly)
        for k in range(n_tufts):
            ang = yaw + (2.0 * math.pi * k) / n_tufts + rng.uniform(-0.22, 0.22)
            reach = rad * rng.uniform(0.68, 0.96)
            bx = cx + math.cos(ang) * (reach * 0.50)
            by = cy + math.sin(ang) * (reach * 0.50)

            res_b = bmesh.ops.create_cone(
                bm_branchlets,
                cap_ends=True,
                cap_tris=True,
                segments=5,
                radius1=0.036 * h_scale,
                radius2=0.012 * h_scale,
                depth=reach * 0.85,
            )
            rot_b = Euler((math.sin(ang) * -1.35, math.cos(ang) * 1.35, 0.0), "XYZ").to_matrix()
            bmesh.ops.rotate(bm_branchlets, cent=Vector((0.0, 0.0, 0.0)), matrix=rot_b, verts=res_b["verts"])
            bmesh.ops.translate(
                bm_branchlets,
                vec=Vector((bx, by, zb + th * 0.10)),
                verts=res_b["verts"],
            )

            px = cx + math.cos(ang) * reach
            py = cy + math.sin(ang) * reach
            pz = zb + th * rng.uniform(0.08, 0.30)
            tuft_rad = rad * rng.uniform(0.32, 0.42)
            tuft_seed = seed_base + t_idx * 50 + k
            mat_slot = (t_idx + k) % 3

            bm_part = bmesh.new()
            bmesh.ops.create_icosphere(bm_part, subdivisions=1, radius=tuft_rad)
            for v in bm_part.verts:
                nx = v.co.x / max(tuft_rad, 1e-4)
                ny = v.co.y / max(tuft_rad, 1e-4)
                nz = v.co.z / max(tuft_rad, 1e-4)
                n1 = noise3(nx * 1.4, ny * 1.4, nz * 1.4, tuft_seed)
                n2 = noise3(nx * 2.9 + 3.1, ny * 2.9 - 1.7, nz * 2.9, tuft_seed + 17)
                disp = 1.0 + (n1 * 0.72 + n2 * 0.28) * 0.22
                v.co.x *= 1.22 * disp
                v.co.y *= 0.95 * disp
                v.co.z *= 0.52 * disp
                if v.co.z < 0.0:
                    v.co.z *= 0.75
            rot_t = Euler((rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12), ang), "XYZ").to_matrix()
            bmesh.ops.rotate(bm_part, cent=Vector((0.0, 0.0, 0.0)), matrix=rot_t, verts=bm_part.verts)
            bmesh.ops.translate(bm_part, vec=Vector((px, py, pz)), verts=bm_part.verts)

            v_map = {v.index: bm_tufts.verts.new(v.co) for v in bm_part.verts}
            for f in bm_part.faces:
                nf = bm_tufts.faces.new([v_map[v.index] for v in f.verts])
                nf.material_index = mat_slot
            bm_part.free()

    finalize_bmesh_object(bm_branchlets, "WoodyBranchlets", [mat_limb], parent=root, smooth=False)
    finalize_bmesh_object(bm_tufts, "NeedleClusters", fol_mats, parent=root, smooth=False)

    # Airy feathery crown plume reaching exact target height
    build_larch_feathery_tier(
        "CrownPlume",
        radius=0.50 * h_scale,
        height=1.35 * h_scale,
        lobes=5,
        material=mat_secondary,
        parent=root,
        location=(0.03, -0.01, 10.65 * h_scale),
        rotation=(0.03, -0.02, 0.7),
        seed=seed_base + 99,
    )
    normalize_hierarchy_height_and_skirt(root, target_max_z=target_height, target_skirt_z=SKIRT_Z)
    return root


def build_tree_larch_golden() -> bpy.types.Object:
    """12m Swiss Engadin Autumn Golden Larch: slender grey-brown trunk +
    7 feathery tiers/clusters in glowing golden-amber `#D99126` & honey-ochre `#E8B649`.
    """
    return _build_larch_variant(
        asset_name="tree_larch_golden",
        target_height=12.00,
        foliage_hexes=("#D99126", "#E8B649", "#C2781A"),
        seed_base=505,
    )


def build_tree_larch_green() -> bpy.types.Object:
    """11m fresh emerald summer Alpine Larch."""
    return _build_larch_variant(
        asset_name="tree_larch_green",
        target_height=11.00,
        foliage_hexes=("#3B7D3B", "#559E4B", "#6DB85B"),
        seed_base=606,
    )


# ---------------------------------------------------------------------------
# 7. tree_pine_scots (9.5m wind-bent Scots Mountain Pine)
# ---------------------------------------------------------------------------


def build_tree_pine_scots() -> bpy.types.Object:
    """9.5m wind-bent Scots Mountain Pine: warm orange-red upper bark, crooked
    main trunk + branching limbs holding 5 organic pine-needle canopy puffs.
    """
    root = create_empty("tree_pine_scots")
    mat_bark_low = mat_hex("scots_bark_lower_dark", "#47372E", roughness=0.89)
    mat_bark_upper = mat_hex("scots_bark_upper_orange", "#C85D34", roughness=0.77)
    needle_mats = [
        mat_hex("scots_pine_needle_deep", "#254C3A", roughness=0.79),
        mat_hex("scots_pine_needle_mid", "#306049", roughness=0.76),
        mat_hex("scots_pine_needle_sun", "#3E7358", roughness=0.74),
    ]

    # Dramatic wind-bent crooked trunk spine leaning leeward (+X/+Y)
    main_spine = [
        (0.00, 0.00, SKIRT_Z, 0.34),
        (0.00, 0.00, 0.00, 0.31),
        (0.08, 0.03, 0.85, 0.25),
        (0.32, 0.10, 2.20, 0.22),
        (0.22, -0.05, 3.65, 0.19),
        (0.55, 0.14, 5.10, 0.16),
        (0.95, 0.32, 6.55, 0.12),
        (1.22, 0.42, 7.75, 0.085),
        (1.10, 0.36, 8.45, 0.05),
    ]

    def _scots_bark_slot(r_idx: int, z_mid: float, s_idx: int) -> int:
        if z_mid < 3.15:
            return 0
        if z_mid > 4.25:
            return 1
        # Organic diagonal plate transition from fissured grey-brown to warm orange-red
        return 1 if ((r_idx + s_idx) % 2 == 0 or z_mid > 3.75) else 0

    build_organic_trunk(
        "Trunk_CrookedMain",
        spine=main_spine,
        materials=[mat_bark_low, mat_bark_upper],
        parent=root,
        sides=8,
        root_lobes=5,
        root_flare=0.55,
        root_top_z=0.75,
        bark_jitter=0.08,
        seed=707,
        ring_mat_fn=_scots_bark_slot,
    )

    # 4 branching crooked orange-red limbs reaching out to hold the 5 canopy puffs
    limbs = [
        [
            (0.30, 0.02, 4.15, 0.13),
            (-0.48, -0.45, 5.05, 0.095),
            (-1.18, -0.78, 5.75, 0.055),
        ],
        [
            (0.58, 0.15, 5.20, 0.12),
            (0.15, 0.92, 6.10, 0.085),
            (-0.25, 1.48, 6.72, 0.048),
        ],
        [
            (0.84, 0.26, 6.15, 0.105),
            (1.65, -0.35, 6.95, 0.072),
            (2.15, -0.72, 7.42, 0.042),
        ],
        [
            (1.05, 0.35, 7.05, 0.09),
            (0.35, -0.35, 7.85, 0.062),
            (-0.15, -0.52, 8.28, 0.038),
        ],
    ]
    for l_idx, l_spine in enumerate(limbs):
        build_organic_trunk(
            f"Limb_{l_idx + 1:02d}",
            spine=l_spine,
            materials=[mat_bark_upper],
            parent=root,
            sides=6,
            root_lobes=0,
            bark_jitter=0.06,
            seed=720 + l_idx,
        )

    # 5 wind-sculpted organic pine-needle canopy puffs (with secondary sub-pad detail)
    canopy_specs = [
        ("CanopyPuff_01", (-1.22, -0.82, 6.02), 1.38, (1.25, 1.05, 0.56), (0.06, -0.08, 0.4), 0),
        ("CanopyPuff_02", (-0.28, 1.50, 6.98), 1.45, (1.18, 1.22, 0.55), (-0.05, 0.07, 1.3), 1),
        ("CanopyPuff_03", (2.18, -0.74, 7.68), 1.42, (1.30, 1.02, 0.54), (0.04, 0.09, 2.2), 1),
        ("CanopyPuff_04", (-0.16, -0.50, 8.52), 1.36, (1.20, 1.12, 0.56), (-0.04, -0.06, 0.9), 2),
        ("CanopyPuff_05", (1.08, 0.36, 8.82), 1.62, (1.28, 1.14, 0.58), (0.03, 0.08, 1.8), 2),
    ]
    for p_idx, (pname, loc, rad, scl, rot, m_idx) in enumerate(canopy_specs):
        build_foliage_puff(
            pname,
            radius=rad,
            scale=scl,
            location=loc,
            rotation=rot,
            material=needle_mats[m_idx],
            parent=root,
            subdivisions=2,
            lumpiness=0.21,
            flat_bottom=0.42,
            seed=750 + p_idx,
        )

    normalize_hierarchy_height_and_skirt(root, target_max_z=9.50, target_skirt_z=SKIRT_Z)
    return root


# ---------------------------------------------------------------------------
# 8. tree_birch_silver (8.5m twin-trunk Silver Birch)
# ---------------------------------------------------------------------------


def build_tree_birch_silver() -> bpy.types.Object:
    """8.5m twin-trunk Silver Birch: chalk-white bark with dark horizontal
    lenticel bands + airy golden-green foliage clusters.
    """
    root = create_empty("tree_birch_silver")
    mat_basal_dark = mat_hex("birch_bark_basal_dark", "#2B2826", roughness=0.90)
    mat_white = mat_hex("birch_bark_chalk_white", "#ECEAE2", roughness=0.72)
    mat_lenticel = mat_hex("birch_bark_lenticel_dark", "#262422", roughness=0.86)
    mat_twig = mat_hex("birch_twig_dark", "#46382E", roughness=0.84)
    leaf_mats = [
        mat_hex("birch_leaf_emerald", "#669B3D", roughness=0.74),
        mat_hex("birch_leaf_golden_green", "#87B646", roughness=0.72),
        mat_hex("birch_leaf_sunlit", "#A8C850", roughness=0.70),
    ]

    def _birch_bark_slot(r_idx: int, z_mid: float, s_idx: int) -> int:
        if z_mid < 0.62:
            return 0  # Rough dark fissured basal collar
        # Horizontal dark lenticel bands & diamond knots across chalk-white bark
        if r_idx % 3 == 1:
            return 2 if ((s_idx + r_idx) % 3 != 0) else 1
        if r_idx % 5 == 0 and (s_idx % 4 == 0):
            return 2
        return 1

    # Twin trunks emerging from shared rootstock skirt at z = -0.45 m
    trunk_a_spine = [
        (0.00, 0.00, SKIRT_Z, 0.24),
        (-0.02, 0.01, 0.00, 0.21),
        (-0.08, 0.03, 0.55, 0.155),
        (-0.20, 0.08, 1.35, 0.135),
        (-0.32, 0.14, 2.25, 0.12),
        (-0.40, 0.18, 3.15, 0.105),
        (-0.45, 0.20, 3.42, 0.10),
        (-0.50, 0.19, 4.35, 0.088),
        (-0.54, 0.16, 4.58, 0.084),
        (-0.56, 0.12, 5.55, 0.068),
        (-0.53, 0.09, 5.75, 0.064),
        (-0.46, 0.06, 6.75, 0.044),
        (-0.42, 0.04, 7.55, 0.022),
    ]
    trunk_b_spine = [
        (0.04, -0.02, SKIRT_Z, 0.20),
        (0.05, -0.02, 0.00, 0.175),
        (0.14, -0.06, 0.58, 0.135),
        (0.32, -0.14, 1.40, 0.118),
        (0.50, -0.22, 2.30, 0.104),
        (0.66, -0.28, 3.15, 0.092),
        (0.72, -0.30, 3.38, 0.088),
        (0.84, -0.27, 4.30, 0.075),
        (0.90, -0.24, 4.52, 0.070),
        (0.96, -0.18, 5.50, 0.052),
        (0.92, -0.12, 6.45, 0.024),
    ]

    build_organic_trunk(
        "Trunk_TwinMain",
        spine=trunk_a_spine,
        materials=[mat_basal_dark, mat_white, mat_lenticel],
        parent=root,
        sides=8,
        root_lobes=4,
        root_flare=0.45,
        root_top_z=0.58,
        bark_jitter=0.04,
        seed=808,
        ring_mat_fn=_birch_bark_slot,
    )
    build_organic_trunk(
        "Trunk_TwinSecondary",
        spine=trunk_b_spine,
        materials=[mat_basal_dark, mat_white, mat_lenticel],
        parent=root,
        sides=7,
        root_lobes=4,
        root_flare=0.38,
        root_top_z=0.52,
        bark_jitter=0.04,
        seed=809,
        ring_mat_fn=_birch_bark_slot,
    )

    # Slender upper branches
    branches = [
        [(-0.48, 0.18, 4.40, 0.055), (-1.05, 0.55, 5.25, 0.032), (-1.38, 0.72, 5.75, 0.016)],
        [(-0.52, 0.12, 5.50, 0.048), (-0.12, -0.58, 6.35, 0.026), (0.08, -0.88, 6.80, 0.014)],
        [(0.78, -0.28, 3.85, 0.052), (1.35, -0.62, 4.65, 0.030), (1.68, -0.78, 5.05, 0.015)],
        [(0.92, -0.22, 4.95, 0.045), (0.72, 0.48, 5.80, 0.025), (0.58, 0.82, 6.22, 0.014)],
    ]
    for b_idx, b_spine in enumerate(branches):
        build_organic_trunk(
            f"Branch_{b_idx + 1:02d}",
            spine=b_spine,
            materials=[mat_twig],
            parent=root,
            sides=5,
            root_lobes=0,
            bark_jitter=0.03,
            seed=820 + b_idx,
        )

    # Airy golden-green foliage clusters
    clusters = [
        ((-1.38, 0.74, 5.88), 0.92, (1.10, 0.98, 0.78), 0),
        ((-0.78, 0.42, 6.68), 1.02, (1.08, 1.02, 0.82), 1),
        ((-0.42, 0.05, 7.72), 1.05, (1.05, 0.96, 0.86), 2),
        ((0.08, -0.86, 6.92), 0.88, (1.06, 1.00, 0.76), 1),
        ((-0.18, 0.35, 7.22), 0.86, (0.98, 1.12, 0.80), 2),
        ((1.66, -0.76, 5.18), 0.88, (1.12, 0.96, 0.74), 0),
        ((1.08, -0.20, 6.08), 0.98, (1.05, 1.05, 0.80), 1),
        ((0.90, -0.10, 6.82), 0.92, (1.02, 0.96, 0.82), 2),
        ((0.58, 0.84, 6.32), 0.85, (1.08, 0.98, 0.76), 1),
        ((0.28, -0.12, 5.58), 0.80, (1.04, 1.00, 0.72), 0),
    ]
    for c_idx, (loc, rad, scl, m_idx) in enumerate(clusters):
        build_foliage_puff(
            f"FoliageCluster_{c_idx + 1:02d}",
            radius=rad,
            scale=scl,
            location=loc,
            rotation=(0.08 * math.sin(c_idx), 0.08 * math.cos(c_idx), c_idx * GOLDEN_ANGLE),
            material=leaf_mats[m_idx],
            parent=root,
            subdivisions=2,
            lumpiness=0.24,
            flat_bottom=0.18,
            seed=850 + c_idx,
        )

    normalize_hierarchy_height_and_skirt(root, target_max_z=8.50, target_skirt_z=SKIRT_Z)
    return root


# ---------------------------------------------------------------------------
# 9. bush_juniper_cluster (1.6m spreading multi-lobe alpine juniper & shrub)
# ---------------------------------------------------------------------------


def build_bush_juniper_cluster() -> bpy.types.Object:
    """1.6m spreading multi-lobe alpine juniper & shrub cluster."""
    root = create_empty("bush_juniper_cluster")
    mat_stem = mat_hex("juniper_wood_stem", "#544134", roughness=0.88)
    mat_turf = mat_hex("juniper_root_moss", "#2B4A2B", roughness=0.88)
    juniper_mats = [
        mat_hex("juniper_deep_green", "#264B34", roughness=0.80),
        mat_hex("juniper_alpine_olive", "#366341", roughness=0.77),
        mat_hex("juniper_blue_sage", "#3E6F57", roughness=0.75),
    ]
    mat_berry = mat_hex("juniper_slate_berry", "#3F536E", roughness=0.58)

    # Rootstock & mossy soil anchor extending cleanly down to z = -0.45 m
    build_chiseled_rock(
        "RootstockSkirt",
        size_xyz=(1.22, 1.14, 0.18),
        material=mat_turf,
        parent=root,
        location_xy=(0.0, 0.0),
        skirt_z=SKIRT_Z,
        subdivisions=2,
        cleavage_cuts=3,
        roundness=0.78,
        seed=901,
    )

    # Twisted prostrate woody juniper stems radiating outward
    stem_dirs = [0.2, 1.35, 2.55, 3.85, 5.10]
    for s_idx, ang in enumerate(stem_dirs):
        ca, sa = math.cos(ang), math.sin(ang)
        stem_spine = [
            (0.0, 0.0, SKIRT_Z * 0.6, 0.085),
            (ca * 0.16, sa * 0.16, 0.08, 0.065),
            (ca * 0.45, sa * 0.45, 0.24, 0.045),
            (ca * 0.66, sa * 0.66, 0.36, 0.025),
        ]
        build_organic_trunk(
            f"WoodyStem_{s_idx + 1:02d}",
            spine=stem_spine,
            materials=[mat_stem],
            parent=root,
            sides=6,
            root_lobes=0,
            bark_jitter=0.06,
            seed=910 + s_idx,
        )

    # 7 spreading multi-lobe evergreen juniper cushions (~1.62m total horizontal spread)
    lobes = [
        ((0.02, -0.02, 0.44), 0.56, (1.18, 1.08, 0.68), 1),
        ((0.44, 0.14, 0.30), 0.44, (1.15, 0.95, 0.62), 0),
        ((-0.42, 0.20, 0.32), 0.45, (1.12, 1.02, 0.64), 2),
        ((0.12, 0.44, 0.28), 0.42, (1.05, 1.12, 0.60), 0),
        ((-0.18, -0.42, 0.27), 0.43, (1.16, 0.96, 0.58), 1),
        ((0.34, -0.30, 0.25), 0.38, (1.10, 0.98, 0.56), 2),
        ((-0.34, -0.18, 0.36), 0.40, (1.06, 1.04, 0.65), 1),
    ]
    for l_idx, (loc, rad, scl, m_idx) in enumerate(lobes):
        build_foliage_puff(
            f"JuniperLobe_{l_idx + 1:02d}",
            radius=rad,
            scale=scl,
            location=loc,
            rotation=(0.06 * math.cos(l_idx), 0.06 * math.sin(l_idx), l_idx * GOLDEN_ANGLE),
            material=juniper_mats[m_idx],
            parent=root,
            subdivisions=2,
            lumpiness=0.20,
            flat_bottom=0.38,
            seed=930 + l_idx,
        )

    # Dusty slate-blue juniper berry accents merged into one clean mesh
    bm_berries = bmesh.new()
    berry_pts = [
        (0.32, 0.18, 0.58),
        (-0.28, 0.26, 0.60),
        (0.08, -0.34, 0.54),
        (-0.14, 0.06, 0.78),
        (0.46, -0.12, 0.48),
        (-0.45, -0.10, 0.52),
    ]
    for bx, by, bz in berry_pts:
        res = bmesh.ops.create_icosphere(bm_berries, subdivisions=1, radius=0.042)
        bmesh.ops.translate(bm_berries, vec=Vector((bx, by, bz)), verts=res["verts"])
    finalize_bmesh_object(bm_berries, "JuniperBerries", [mat_berry], parent=root, smooth=False)

    normalize_hierarchy_height_and_skirt(
        root,
        target_max_z=0.92,
        target_skirt_z=SKIRT_Z,
        target_span_x=1.60,
    )
    return root


# ---------------------------------------------------------------------------
# 10. meadow_wildflowers (2.2m patch of grass blades + yellow/violet/white blossoms)
# ---------------------------------------------------------------------------


def _append_grass_blade_prism(
    bm: bmesh.types.BMesh,
    base_pt: Vector,
    height: float,
    width: float,
    lean_angle: float,
    yaw: float,
    curve: float,
    mat_idx: int = 0,
) -> None:
    """Append a closed 3D curved triangular-prism grass blade into `bm`."""
    ca, sa = math.cos(yaw), math.sin(yaw)
    fwd = Vector((ca, sa, 0.0))
    side = Vector((-sa, ca, 0.0))

    # Base triangle embedded slightly below turf surface
    hw = width * 0.5
    thick = width * 0.32
    b0 = bm.verts.new(base_pt - side * hw - fwd * (thick * 0.4))
    b1 = bm.verts.new(base_pt + side * hw - fwd * (thick * 0.4))
    b2 = bm.verts.new(base_pt + fwd * (thick * 0.6))

    # Mid-blade curved triangle
    mid_disp = math.sin(lean_angle) * (height * 0.45)
    mid_pt = base_pt + fwd * mid_disp + Vector((0.0, 0.0, height * 0.52))
    m0 = bm.verts.new(mid_pt - side * (hw * 0.62) - fwd * (thick * 0.25))
    m1 = bm.verts.new(mid_pt + side * (hw * 0.62) - fwd * (thick * 0.25))
    m2 = bm.verts.new(mid_pt + fwd * (thick * 0.35))

    # Tapered arching tip apex
    tip_disp = math.sin(lean_angle) * height + curve * height
    tip = bm.verts.new(base_pt + fwd * tip_disp + Vector((0.0, 0.0, height * math.cos(lean_angle * 0.7))))

    faces = [
        bm.faces.new((b1, b0, b2)),
        bm.faces.new((b0, b1, m1, m0)),
        bm.faces.new((b1, b2, m2, m1)),
        bm.faces.new((b2, b0, m0, m2)),
        bm.faces.new((m0, m1, tip)),
        bm.faces.new((m1, m2, tip)),
        bm.faces.new((m2, m0, tip)),
    ]
    for f in faces:
        f.material_index = mat_idx


def _append_wildflower(
    bm_stems: bmesh.types.BMesh,
    bm_blossoms: bmesh.types.BMesh,
    base_pt: Vector,
    height: float,
    yaw: float,
    lean: float,
    petals: int,
    petal_radius: float,
    petal_mat_idx: int,
    center_mat_idx: int,
) -> None:
    """Append a slender angled stem and a low-poly star/cup wildflower blossom."""
    ca, sa = math.cos(yaw), math.sin(yaw)
    fwd = Vector((ca, sa, 0.0))
    side = Vector((-sa, ca, 0.0))

    head_pt = base_pt + fwd * (height * math.sin(lean)) + Vector((0.0, 0.0, height * math.cos(lean)))

    # 3-sided prism stem
    sr = 0.012
    sb = [
        bm_stems.verts.new(base_pt + ( fwd * math.cos(a) + side * math.sin(a) ) * sr)
        for a in (0.0, 2.094, 4.188)
    ]
    st = [
        bm_stems.verts.new(head_pt + ( fwd * math.cos(a) + side * math.sin(a) ) * (sr * 0.65))
        for a in (0.0, 2.094, 4.188)
    ]
    bm_stems.faces.new((sb[2], sb[1], sb[0]))
    bm_stems.faces.new((st[0], st[1], st[2]))
    for i in range(3):
        ni = (i + 1) % 3
        bm_stems.faces.new((sb[i], sb[ni], st[ni], st[i]))

    # Blossom orientation slightly tilted toward light
    up_n = (Vector((0.0, 0.0, 1.0)) + fwd * (math.sin(lean) * 0.55)).normalized()
    u_ax = up_n.cross(side).normalized()
    v_ax = up_n.cross(u_ax).normalized()

    # Flower center button (closed double-cone jewel)
    cr = petal_radius * 0.34
    c_top = bm_blossoms.verts.new(head_pt + up_n * (cr * 0.75))
    c_bot = bm_blossoms.verts.new(head_pt - up_n * (cr * 0.55))
    c_ring = []
    n_seg = petals * 2
    for i in range(n_seg):
        ang = (2.0 * math.pi * i) / n_seg
        pt = head_pt + (u_ax * math.cos(ang) + v_ax * math.sin(ang)) * cr + up_n * (cr * 0.12)
        c_ring.append(bm_blossoms.verts.new(pt))
    for i in range(n_seg):
        ni = (i + 1) % n_seg
        f1 = bm_blossoms.faces.new((c_top, c_ring[i], c_ring[ni]))
        f2 = bm_blossoms.faces.new((c_ring[ni], c_ring[i], c_bot))
        f1.material_index = center_mat_idx
        f2.material_index = center_mat_idx

    # Low-poly star/cup petals around the center ring
    p_ring = []
    u_ring = []
    for i in range(n_seg):
        is_tip = (i % 2 == 0)
        ang = (2.0 * math.pi * i) / n_seg
        rad = petal_radius * (1.0 if is_tip else 0.52)
        cup_lift = petal_radius * (0.24 if is_tip else 0.08)
        radial = u_ax * math.cos(ang) + v_ax * math.sin(ang)
        p_ring.append(bm_blossoms.verts.new(head_pt + radial * rad + up_n * cup_lift))
        u_ring.append(bm_blossoms.verts.new(head_pt + radial * (rad * 0.82) - up_n * (petal_radius * 0.10)))

    for i in range(n_seg):
        ni = (i + 1) % n_seg
        ft = bm_blossoms.faces.new((c_ring[i], p_ring[i], p_ring[ni], c_ring[ni]))
        fb = bm_blossoms.faces.new((p_ring[i], u_ring[i], u_ring[ni], p_ring[ni]))
        fc = bm_blossoms.faces.new((u_ring[i], c_bot, u_ring[ni]))
        ft.material_index = petal_mat_idx
        fb.material_index = petal_mat_idx
        fc.material_index = petal_mat_idx


def build_meadow_wildflowers() -> bpy.types.Object:
    """2.2m patch of angled alpine grass blades + tiny yellow, violet, and
    white low-poly wildflower blossoms.
    """
    root = create_empty("meadow_wildflowers")
    mat_turf = mat_hex("meadow_mossy_turf", "#386832", roughness=0.88)
    mat_grass_dark = mat_hex("alpine_grass_rich", "#3F7835", roughness=0.76)
    mat_grass_bright = mat_hex("alpine_grass_fresh", "#5B9A45", roughness=0.74)
    mat_stem = mat_hex("wildflower_stem_green", "#49833C", roughness=0.76)

    mat_yellow = mat_hex("blossom_buttercup_yellow", "#F2C529", roughness=0.62)
    mat_violet = mat_hex("blossom_gentian_violet", "#7D4FE0", roughness=0.64)
    mat_white = mat_hex("blossom_edelweiss_white", "#F5F6EE", roughness=0.66)
    mat_center_gold = mat_hex("blossom_pollen_amber", "#DF8A19", roughness=0.68)

    # Low-profile 2.2m organic meadow turf hummock (flush around z = 0.0 .. +0.05m,
    # tapering underground to z = -0.45m so the patch never floats on steep slopes)
    build_chiseled_rock(
        "MeadowTurfSkirt",
        size_xyz=(2.20, 2.08, 0.055),
        material=mat_turf,
        parent=root,
        location_xy=(0.0, 0.0),
        skirt_z=SKIRT_Z,
        subdivisions=2,
        cleavage_cuts=2,
        roundness=0.88,
        seed=1001,
    )

    rng = random.Random(10101)
    bm_grass = bmesh.new()
    # 13 natural tussock clumps (~44 curved 3D grass blades across 2.1m diameter)
    for c_idx in range(13):
        r_clump = 0.92 * math.sqrt((c_idx + 0.35) / 13.35)
        ang_clump = c_idx * GOLDEN_ANGLE + rng.uniform(-0.15, 0.15)
        cx = math.cos(ang_clump) * r_clump
        cy = math.sin(ang_clump) * r_clump
        # Subtle dome curve matching turf cushion
        cz = 0.035 * (1.0 - (r_clump / 1.08) ** 2) - 0.02

        n_blades = 4 if c_idx < 7 else 3
        for b_idx in range(n_blades):
            b_yaw = (2.0 * math.pi * b_idx) / n_blades + rng.uniform(-0.45, 0.45)
            bx = cx + math.cos(b_yaw) * rng.uniform(0.02, 0.07)
            by = cy + math.sin(b_yaw) * rng.uniform(0.02, 0.07)
            _append_grass_blade_prism(
                bm_grass,
                base_pt=Vector((bx, by, cz)),
                height=rng.uniform(0.24, 0.50),
                width=rng.uniform(0.038, 0.062),
                lean_angle=rng.uniform(0.24, 0.58),
                yaw=b_yaw,
                curve=rng.uniform(0.10, 0.25),
                mat_idx=(c_idx + b_idx) % 2,
            )

    finalize_bmesh_object(
        bm_grass,
        "AlpineGrassBlades",
        [mat_grass_dark, mat_grass_bright],
        parent=root,
        smooth=False,
    )

    # 21 tiny yellow, violet, and white low-poly wildflower blossoms
    bm_stems = bmesh.new()
    bm_blossoms = bmesh.new()
    blossom_mats = [mat_yellow, mat_violet, mat_white, mat_center_gold]

    for f_idx in range(21):
        r_fl = 0.94 * math.sqrt((f_idx + 0.5) / 21.5)
        ang_fl = f_idx * GOLDEN_ANGLE + 0.85 + rng.uniform(-0.18, 0.18)
        fx = math.cos(ang_fl) * r_fl
        fy = math.sin(ang_fl) * r_fl
        fz = 0.035 * (1.0 - (r_fl / 1.08) ** 2) - 0.015

        color_slot = f_idx % 3  # 0=Yellow, 1=Violet, 2=White
        petals = 5 if color_slot == 0 else (5 if color_slot == 1 else 6)
        p_rad = rng.uniform(0.062, 0.092)
        _append_wildflower(
            bm_stems=bm_stems,
            bm_blossoms=bm_blossoms,
            base_pt=Vector((fx, fy, fz)),
            height=rng.uniform(0.28, 0.54),
            yaw=rng.uniform(0.0, 2.0 * math.pi),
            lean=rng.uniform(0.10, 0.32),
            petals=petals,
            petal_radius=p_rad,
            petal_mat_idx=color_slot,
            center_mat_idx=3,
        )

    finalize_bmesh_object(bm_stems, "WildflowerStems", [mat_stem], parent=root, smooth=False)
    finalize_bmesh_object(bm_blossoms, "WildflowerBlossoms", blossom_mats, parent=root, smooth=False)
    normalize_hierarchy_height_and_skirt(
        root,
        target_max_z=None,
        target_skirt_z=SKIRT_Z,
        target_span_x=2.20,
    )
    return root


# ---------------------------------------------------------------------------
# 11. log_fallen_mossy (4.8m fallen weathered pine trunk with stubs & moss)
# ---------------------------------------------------------------------------


def build_log_fallen_mossy() -> bpy.types.Object:
    """4.8m fallen weathered pine trunk lying horizontally with broken stubs
    & emerald moss cushions.
    """
    root = create_empty("log_fallen_mossy")
    mat_bark = mat_hex("fallen_log_bark_weathered", "#5B483A", roughness=0.89)
    mat_heartwood = mat_hex("fallen_log_heartwood", "#B7986E", roughness=0.82)
    mat_humus = mat_hex("forest_floor_humus", "#3D3226", roughness=0.92)
    mat_moss_deep = mat_hex("emerald_moss_deep", "#2A6B34", roughness=0.82)
    mat_moss_bright = mat_hex("emerald_moss_lush", "#448E41", roughness=0.79)
    mat_fungus = mat_hex("shelf_fungus_ochre", "#C79C63", roughness=0.74)

    # Settled forest-humus & mossy earth cradle beneath the log extending to z = -0.45 m
    for h_idx, (hx, hy, sx, sy) in enumerate([
        (-1.45, -0.05, 1.85, 0.86),
        (0.10, 0.04, 1.95, 0.78),
        (1.52, 0.12, 1.65, 0.70),
    ]):
        build_chiseled_rock(
            f"ForestHumusBed_{h_idx + 1:02d}",
            size_xyz=(sx, sy, 0.08),
            material=mat_humus,
            parent=root,
            location_xy=(hx, hy),
            skirt_z=SKIRT_Z,
            subdivisions=2,
            cleavage_cuts=3,
            roundness=0.75,
            seed=1101 + h_idx,
        )

    # 4.8m horizontal weathered pine trunk (x from -2.40m to +2.40m)
    log_spine = [
        (-2.40, -0.14, 0.25, 0.34),
        (-2.05, -0.12, 0.24, 0.31),
        (-1.25, -0.05, 0.23, 0.28),
        (-0.30, 0.03, 0.24, 0.26),
        (0.65, 0.09, 0.22, 0.24),
        (1.55, 0.13, 0.20, 0.21),
        (2.18, 0.16, 0.19, 0.19),
        (2.40, 0.17, 0.19, 0.17),
    ]

    def _log_mat_slot(r_idx: int, _z_mid: float, _s_idx: int) -> int:
        # Expose pale splintered heartwood on both broken end caps
        if r_idx in (0, len(log_spine) - 1):
            return 1
        return 0

    build_organic_trunk(
        "FallenPineTrunk",
        spine=log_spine,
        materials=[mat_bark, mat_heartwood],
        parent=root,
        sides=9,
        root_lobes=4,
        root_flare=0.22,
        root_top_z=0.30,
        bark_jitter=0.07,
        seed=1111,
        ring_mat_fn=_log_mat_slot,
    )

    # Weathered butt-end root flare lobes reaching into ground skirt
    for r_idx, (dy, dz, ang_y) in enumerate([(-0.28, 0.06, -0.45), (0.14, 0.08, 0.42), (-0.08, 0.42, 0.15)]):
        stub_spine = [
            (-2.12, -0.12 + dy * 0.5, 0.20, 0.14),
            (-2.34, -0.14 + dy, dz, 0.08),
            (-2.42, -0.15 + dy * 1.15, dz - 0.12, 0.035),
        ]
        build_organic_trunk(
            f"RootFlareStub_{r_idx + 1:02d}",
            spine=stub_spine,
            materials=[mat_bark],
            parent=root,
            sides=6,
            root_lobes=0,
            bark_jitter=0.08,
            seed=1120 + r_idx,
        )

    # 4 broken upward/angled branch stubs with splintered heartwood tips
    stubs = [
        [(-1.35, -0.06, 0.36, 0.095), (-1.48, -0.24, 0.68, 0.065), (-1.54, -0.32, 0.86, 0.042)],
        [(-0.22, 0.06, 0.38, 0.085), (-0.12, 0.34, 0.66, 0.055), (-0.06, 0.46, 0.78, 0.035)],
        [(0.82, 0.08, 0.32, 0.078), (0.96, -0.26, 0.58, 0.050), (1.04, -0.38, 0.68, 0.032)],
        [(1.72, 0.15, 0.28, 0.068), (1.88, 0.36, 0.50, 0.042), (1.96, 0.44, 0.58, 0.026)],
    ]
    for s_idx, s_spine in enumerate(stubs):
        build_organic_trunk(
            f"BrokenStub_{s_idx + 1:02d}",
            spine=s_spine,
            materials=[mat_bark, mat_heartwood],
            parent=root,
            sides=6,
            root_lobes=0,
            bark_jitter=0.06,
            seed=1130 + s_idx,
            ring_mat_fn=lambda r_i, _z, _s, last=len(s_spine) - 1: 1 if r_i == last else 0,
        )

    # 6 plush emerald moss cushions draped snugly atop and beside the fallen pine trunk
    moss_pads = [
        ((-1.72, -0.09, 0.47), 0.33, (1.42, 0.80, 0.40), mat_moss_deep),
        ((-0.82, -0.02, 0.45), 0.36, (1.50, 0.78, 0.38), mat_moss_bright),
        ((0.18, 0.05, 0.43), 0.34, (1.46, 0.76, 0.37), mat_moss_deep),
        ((1.18, 0.12, 0.38), 0.30, (1.42, 0.72, 0.36), mat_moss_bright),
        ((-0.45, -0.24, 0.16), 0.28, (1.30, 0.88, 0.42), mat_moss_deep),
        ((0.72, 0.30, 0.14), 0.26, (1.28, 0.85, 0.40), mat_moss_bright),
    ]
    for m_idx, (loc, rad, scl, m_mat) in enumerate(moss_pads):
        build_foliage_puff(
            f"MossCushion_{m_idx + 1:02d}",
            radius=rad,
            scale=scl,
            location=loc,
            rotation=(0.04, -0.03, 0.07),
            material=m_mat,
            parent=root,
            subdivisions=2,
            lumpiness=0.18,
            flat_bottom=0.26,
            seed=1150 + m_idx,
        )

    # Small shelf-fungus brackets on the shaded flank
    for f_idx, (fx, fy, fz) in enumerate([(-0.95, -0.32, 0.28), (-0.82, -0.30, 0.24)]):
        make_cylinder(
            f"ShelfFungus_{f_idx + 1:02d}",
            radius=0.095 - f_idx * 0.018,
            depth=0.028,
            vertices=9,
            location=(fx, fy, fz),
            rotation=(0.12, 0.05, 0.3),
            material=mat_fungus,
            parent=root,
            bevel=0.006,
        )

    normalize_hierarchy_height_and_skirt(
        root,
        target_max_z=None,
        target_skirt_z=SKIRT_Z,
        target_span_x=4.80,
        uniform_xy_from_x=False,
    )
    return root


# ---------------------------------------------------------------------------
# 12. rock_cliff_outcrop (6.5m tall faceted angular cliff buttress + ledges)
# ---------------------------------------------------------------------------


def build_rock_cliff_outcrop() -> bpy.types.Object:
    """6.5m tall faceted angular limestone/granite cliff buttress with stratified ledges."""
    root = create_empty("rock_cliff_outcrop")
    mat_granite_mid = mat_hex("cliff_limestone_mid", "#777D85", roughness=0.82)
    mat_granite_light = mat_hex("cliff_limestone_light", "#9298A0", roughness=0.79)
    mat_granite_dark = mat_hex("cliff_granite_shadow", "#565C64", roughness=0.85)
    mat_ledge_moss = mat_hex("cliff_ledge_moss", "#466F3B", roughness=0.83)

    # Primary 6.5m stratified cliff buttress tower
    build_chiseled_rock(
        "MainCliffButtress",
        size_xyz=(3.10, 2.55, 6.50),
        material=mat_granite_mid,
        parent=root,
        location_xy=(-0.15, 0.10),
        skirt_z=SKIRT_Z,
        subdivisions=3,
        cleavage_cuts=10,
        strata_steps=5,
        roundness=0.0,
        tilt_z_rad=0.18,
        seed=1201,
    )

    # Secondary flanking crag shoulder
    build_chiseled_rock(
        "FlankingSpur",
        size_xyz=(2.40, 2.05, 4.65),
        material=mat_granite_dark,
        parent=root,
        location_xy=(1.15, -0.35),
        skirt_z=SKIRT_Z,
        subdivisions=2,
        cleavage_cuts=8,
        strata_steps=4,
        roundness=0.0,
        tilt_z_rad=-0.35,
        seed=1202,
    )

    # Stepped stratified limestone ledges projecting from the cliff face
    build_chiseled_rock(
        "StrataLedge_Mid",
        size_xyz=(2.85, 1.95, 3.15),
        material=mat_granite_light,
        parent=root,
        location_xy=(-0.85, -0.55),
        skirt_z=SKIRT_Z,
        subdivisions=2,
        cleavage_cuts=8,
        strata_steps=3,
        roundness=0.0,
        tilt_z_rad=0.42,
        seed=1203,
    )
    build_chiseled_rock(
        "StrataLedge_Lower",
        size_xyz=(2.35, 1.75, 1.68),
        material=mat_granite_mid,
        parent=root,
        location_xy=(0.45, -1.05),
        skirt_z=SKIRT_Z,
        subdivisions=2,
        cleavage_cuts=7,
        strata_steps=2,
        roundness=0.0,
        tilt_z_rad=0.12,
        seed=1204,
    )

    # Subtle alpine turf/moss caps perched on two horizontal stratified shelves
    for idx, (loc, rad, scl) in enumerate([
        ((-0.82, -0.58, 2.86), 0.56, (1.35, 0.92, 0.24)),
        ((0.46, -1.02, 1.52), 0.52, (1.28, 0.88, 0.22)),
    ]):
        build_foliage_puff(
            f"LedgeMossCap_{idx + 1:02d}",
            radius=rad,
            scale=scl,
            location=loc,
            material=mat_ledge_moss,
            parent=root,
            subdivisions=1,
            lumpiness=0.16,
            flat_bottom=0.60,
            seed=1210 + idx,
        )

    normalize_hierarchy_height_and_skirt(root, target_max_z=6.50, target_skirt_z=SKIRT_Z)
    return root


# ---------------------------------------------------------------------------
# 13. rock_talus_scree (3.5m cluster of 7 sharp broken alpine scree boulders)
# ---------------------------------------------------------------------------


def build_rock_talus_scree() -> bpy.types.Object:
    """3.5m cluster of 7 sharp broken alpine scree boulders."""
    root = create_empty("rock_talus_scree")
    scree_mats = [
        mat_hex("talus_scree_slate", "#595F68", roughness=0.84),
        mat_hex("talus_scree_granite", "#747A82", roughness=0.81),
        mat_hex("talus_scree_pale", "#8A9098", roughness=0.78),
    ]

    # 7 sharp angular broken boulders arranged across a ~3.5m talus fan
    boulder_specs = [
        # (xy, size_xyz, yaw, mat_idx)
        ((-0.25, 0.15), (1.58, 1.32, 1.46), 0.28, 1),
        ((0.88, -0.18), (1.32, 1.08, 1.14), -0.52, 0),
        ((-1.06, -0.36), (1.22, 0.98, 0.96), 0.85, 2),
        ((0.18, -0.92), (1.06, 0.88, 0.78), 1.34, 1),
        ((-0.58, 0.96), (0.98, 0.84, 0.82), -1.10, 0),
        ((1.24, 0.58), (0.92, 0.76, 0.66), 0.46, 2),
        ((-1.32, 0.42), (0.82, 0.68, 0.58), 2.05, 1),
    ]
    for b_idx, (xy, s_xyz, yaw, m_idx) in enumerate(boulder_specs):
        build_chiseled_rock(
            f"ScreeBoulder_{b_idx + 1:02d}",
            size_xyz=s_xyz,
            material=scree_mats[m_idx],
            parent=root,
            location_xy=xy,
            skirt_z=SKIRT_Z,
            subdivisions=2,
            cleavage_cuts=9,
            strata_steps=0,
            roundness=0.0,
            tilt_z_rad=yaw,
            seed=1301 + b_idx * 13,
        )

    normalize_hierarchy_height_and_skirt(
        root,
        target_max_z=None,
        target_skirt_z=SKIRT_Z,
        target_span_x=3.50,
    )
    return root


# ---------------------------------------------------------------------------
# 14. rock_river_boulders (3.2m cluster of rounded wet dark-slate river boulders)
# ---------------------------------------------------------------------------


def build_rock_river_boulders() -> bpy.types.Object:
    """3.2m cluster of rounded wet dark-slate & moss-flecked river boulders
    for canyon rapids.
    """
    root = create_empty("rock_river_boulders")
    # Lower roughness (0.25-0.34) evokes wet glistening river-washed dark slate
    slate_mats = [
        mat_hex("river_slate_wet_dark", "#29313A", roughness=0.26),
        mat_hex("river_slate_wet_mid", "#38434E", roughness=0.32),
        mat_hex("river_slate_bluegrey", "#485562", roughness=0.36),
    ]
    mat_moss = mat_hex("river_moss_wet_emerald", "#2C6E36", roughness=0.62)

    river_specs = [
        ((-0.18, 0.08), (1.56, 1.26, 1.12), 0.22, 0),
        ((0.86, -0.22), (1.28, 1.04, 0.86), -0.35, 1),
        ((-0.98, -0.32), (1.16, 0.94, 0.74), 0.64, 2),
        ((0.24, 0.78), (1.02, 0.84, 0.64), 1.12, 0),
        ((-0.36, -0.82), (0.94, 0.78, 0.54), -0.88, 1),
        ((1.12, 0.44), (0.82, 0.70, 0.48), 0.48, 2),
    ]
    for r_idx, (xy, s_xyz, yaw, m_idx) in enumerate(river_specs):
        build_chiseled_rock(
            f"RiverBoulder_{r_idx + 1:02d}",
            size_xyz=s_xyz,
            material=slate_mats[m_idx],
            parent=root,
            location_xy=xy,
            skirt_z=SKIRT_Z,
            subdivisions=2,
            cleavage_cuts=4,
            strata_steps=0,
            roundness=0.84,
            tilt_z_rad=yaw,
            seed=1401 + r_idx * 17,
        )

    # Wet moss-flecked cushions clinging to upper river-boulder shoulders
    moss_spots = [
        ((-0.22, 0.14, 0.98), 0.42, (1.25, 0.95, 0.30)),
        ((0.84, -0.18, 0.75), 0.34, (1.15, 0.88, 0.28)),
        ((-0.96, -0.28, 0.64), 0.28, (1.10, 0.85, 0.26)),
        ((0.24, 0.76, 0.56), 0.26, (1.05, 0.90, 0.25)),
    ]
    for m_idx, (loc, rad, scl) in enumerate(moss_spots):
        build_foliage_puff(
            f"WetMossFleck_{m_idx + 1:02d}",
            radius=rad,
            scale=scl,
            location=loc,
            rotation=(0.08, -0.06, m_idx * 1.1),
            material=mat_moss,
            parent=root,
            subdivisions=2,
            lumpiness=0.16,
            flat_bottom=0.58,
            seed=1450 + m_idx,
        )

    normalize_hierarchy_height_and_skirt(
        root,
        target_max_z=None,
        target_skirt_z=SKIRT_Z,
        target_span_x=3.20,
    )
    return root


# ---------------------------------------------------------------------------
# 15. rock_alpine_boulder (2.6m meadow granite boulder with moss cap)
# ---------------------------------------------------------------------------


def build_rock_alpine_boulder() -> bpy.types.Object:
    """2.6m meadow granite boulder with moss cap."""
    root = create_empty("rock_alpine_boulder")
    mat_granite = mat_hex("meadow_granite_warmgrey", "#7E827F", roughness=0.80)
    mat_granite_dark = mat_hex("meadow_granite_flank", "#656967", roughness=0.83)
    mat_moss_rich = mat_hex("boulder_moss_cap_deep", "#357338", roughness=0.80)
    mat_moss_sun = mat_hex("boulder_moss_cap_fresh", "#4F9345", roughness=0.77)

    # Main 2.6m glacial-erratic meadow granite boulder + small companion toe stone
    main_boulder = build_chiseled_rock(
        "MainGraniteBoulder",
        size_xyz=(2.60, 2.08, 1.88),
        material=mat_granite,
        parent=root,
        location_xy=(0.0, 0.0),
        skirt_z=SKIRT_Z,
        subdivisions=2,
        cleavage_cuts=8,
        strata_steps=0,
        roundness=0.22,
        tilt_z_rad=0.14,
        seed=1501,
    )
    build_chiseled_rock(
        "ToeShoulderStone",
        size_xyz=(1.05, 0.88, 0.72),
        material=mat_granite_dark,
        parent=root,
        location_xy=(0.86, -0.58),
        skirt_z=SKIRT_Z,
        subdivisions=2,
        cleavage_cuts=7,
        strata_steps=0,
        roundness=0.18,
        tilt_z_rad=-0.42,
        seed=1502,
    )

    # Measure actual chiseled granite crown height so the moss cap hugs it seamlessly
    crown_verts = sorted(main_boulder.data.vertices, key=lambda v: v.co.z, reverse=True)[:6]
    crown_center = sum((v.co for v in crown_verts), Vector((0.0, 0.0, 0.0))) / float(len(crown_verts))

    build_foliage_puff(
        "MossCap_Main",
        radius=0.60,
        scale=(1.12, 0.88, 0.36),
        location=(crown_center.x - 0.05, crown_center.y + 0.02, crown_center.z - 0.04),
        rotation=(0.11, -0.07, 0.25),
        material=mat_moss_rich,
        parent=root,
        subdivisions=2,
        lumpiness=0.18,
        flat_bottom=0.22,
        seed=1510,
    )
    build_foliage_puff(
        "MossCap_CrownAccent",
        radius=0.40,
        scale=(1.08, 0.86, 0.32),
        location=(crown_center.x + 0.18, crown_center.y + 0.08, crown_center.z + 0.04),
        rotation=(-0.08, 0.10, 1.15),
        material=mat_moss_sun,
        parent=root,
        subdivisions=2,
        lumpiness=0.16,
        flat_bottom=0.24,
        seed=1511,
    )

    normalize_hierarchy_height_and_skirt(
        root,
        target_max_z=1.78,
        target_skirt_z=SKIRT_Z,
        target_span_x=2.60,
    )
    return root


# ---------------------------------------------------------------------------
# 16. rock_snow_crag (9.0m jagged dark alpine horn spire + snow/ice ridge cap)
# ---------------------------------------------------------------------------


def _build_jagged_horn_spire(
    name: str,
    base_rx: float,
    base_ry: float,
    peak_z: float,
    lean_xy: tuple[float, float],
    location_xy: tuple[float, float],
    material: bpy.types.Material,
    parent: bpy.types.Object,
    sides: int = 7,
    rings_n: int = 8,
    seed: int = 1601,
) -> tuple[bpy.types.Object, list[list[Vector]]]:
    """Construct a sharp twisting pyramidal alpine horn spire with arête ridges."""
    bm = bmesh.new()
    rng = random.Random(seed * 709)

    z_levels = [SKIRT_Z, 0.0] + [peak_z * (i / (rings_n - 1)) ** 0.92 for i in range(1, rings_n)]
    ring_verts: list[list[bmesh.types.BMVert]] = []
    world_rings: list[list[Vector]] = []

    for r_idx, z_val in enumerate(z_levels[:-1]):
        t = 0.0 if z_val <= 0.0 else (z_val / peak_z)
        # Sharp concave alpine horn taper
        taper = (1.0 - t) ** 0.82
        if z_val < 0.0:
            taper = 0.90
        cx = location_xy[0] + lean_xy[0] * (t ** 1.45)
        cy = location_xy[1] + lean_xy[1] * (t ** 1.45)
        twist = t * 0.42 + seed * 0.21

        v_ring: list[bmesh.types.BMVert] = []
        co_ring: list[Vector] = []
        for s_idx in range(sides):
            ang = (2.0 * math.pi * s_idx) / sides + twist
            # Alternate sharp protruding arête ribs with recessed couloir faces
            arete = 1.18 if (s_idx % 2 == 0) else 0.78
            jit = rng.uniform(0.88, 1.12)
            px = cx + math.cos(ang) * base_rx * taper * arete * jit
            py = cy + math.sin(ang) * base_ry * taper * arete * jit
            pz = SKIRT_Z if r_idx == 0 else (z_val + rng.uniform(-0.14, 0.14) * (1.0 - t) * (0.0 if r_idx == 1 else 1.0))
            co = Vector((px, py, pz))
            v_ring.append(bm.verts.new(co))
            co_ring.append(co.copy())
        ring_verts.append(v_ring)
        world_rings.append(co_ring)

    # Razor horn summit apex
    apex_co = Vector((location_xy[0] + lean_xy[0], location_xy[1] + lean_xy[1], peak_z))
    v_apex = bm.verts.new(apex_co)
    world_rings.append([apex_co.copy()])

    for r_idx in range(len(ring_verts) - 1):
        r0 = ring_verts[r_idx]
        r1 = ring_verts[r_idx + 1]
        for s_idx in range(sides):
            nxt = (s_idx + 1) % sides
            bm.faces.new((r0[s_idx], r0[nxt], r1[nxt], r1[s_idx]))

    top_ring = ring_verts[-1]
    for s_idx in range(sides):
        nxt = (s_idx + 1) % sides
        bm.faces.new((top_ring[s_idx], top_ring[nxt], v_apex))

    bot_center = bm.verts.new(Vector((location_xy[0], location_xy[1], SKIRT_Z)))
    for s_idx in range(sides):
        nxt = (s_idx + 1) % sides
        bm.faces.new((ring_verts[0][nxt], ring_verts[0][s_idx], bot_center))

    obj = finalize_bmesh_object(bm, name, [material], parent=parent, smooth=False)
    return obj, world_rings


def _build_horn_snow_ridge_cap(
    name: str,
    world_rings: list[list[Vector]],
    materials: list[bpy.types.Material],
    parent: bpy.types.Object,
) -> bpy.types.Object:
    """Sculpt an asymmetric jagged Matterhorn-style snow & glacial-ice ridge cap."""
    bm = bmesh.new()
    apex = world_rings[-1][0]
    upper_rings = world_rings[-4:-1]  # Upper 3 rings below summit (~5.1m .. 8.1m)
    lower_ref = world_rings[-5]       # Mid-horn ring (~3.9m) for plunging couloir snow tongues
    sides = len(upper_rings[0])

    # Jagged per-sector snowline profile: deep snow couloir tongues on windward arêtes,
    # high exposed sheer dark rock face on steep leeward cliff sectors
    sector_plunge = [0.85, 0.30, -0.55, -0.75, 0.15, 0.95, 0.45]

    outer_shells: list[list[bmesh.types.BMVert]] = []
    inner_shells: list[list[bmesh.types.BMVert]] = []

    for r_i, ring_cos in enumerate(upper_rings):
        center = sum(ring_cos, Vector((0.0, 0.0, 0.0))) / float(sides)
        o_ring: list[bmesh.types.BMVert] = []
        i_ring: list[bmesh.types.BMVert] = []
        for s_idx, co in enumerate(ring_cos):
            plunge = sector_plunge[s_idx % len(sector_plunge)]
            base_co = co.copy()
            if r_i == 0:
                if plunge > 0.0:
                    # Plunge snow tongue down along this arête rib toward mid-horn ring
                    base_co = co.lerp(lower_ref[s_idx], plunge * 0.85)
                else:
                    # Pull snowline sharply up on sheer dark cliff face
                    base_co = co.lerp(upper_rings[1][s_idx], min(0.82, abs(plunge)))
            elif r_i == 1 and plunge < -0.4:
                base_co = co.lerp(upper_rings[2][s_idx], 0.35)

            radial = base_co - Vector((center.x, center.y, base_co.z))
            rad_dir = radial.normalized() if radial.length > 1e-4 else Vector((1.0, 0.0, 0.0))
            wind_weight = max(0.0, plunge)
            slab_out = 0.07 + 0.18 * wind_weight
            lift_z = 0.10 + 0.16 * wind_weight
            o_co = base_co + rad_dir * slab_out + Vector((0.0, 0.0, lift_z))
            i_co = Vector((center.x, center.y, base_co.z)).lerp(base_co, 0.68)
            o_ring.append(bm.verts.new(o_co))
            i_ring.append(bm.verts.new(i_co))
        outer_shells.append(o_ring)
        inner_shells.append(i_ring)

    v_snow_apex = bm.verts.new(apex + Vector((0.06, 0.04, 0.14)))
    v_inner_top = bm.verts.new(apex - Vector((0.0, 0.0, 0.35)))

    # Outer snow faces & blue-ice cornice faces
    for r_i in range(len(outer_shells) - 1):
        r0 = outer_shells[r_i]
        r1 = outer_shells[r_i + 1]
        for s_idx in range(sides):
            nxt = (s_idx + 1) % sides
            f = bm.faces.new((r0[s_idx], r0[nxt], r1[nxt], r1[s_idx]))
            f.material_index = 1 if (r_i == 0 and s_idx in (2, 3, 4)) else 0

    for s_idx in range(sides):
        nxt = (s_idx + 1) % sides
        f = bm.faces.new((outer_shells[-1][s_idx], outer_shells[-1][nxt], v_snow_apex))
        f.material_index = 0

    # Close bottom lip and inner core cleanly
    for s_idx in range(sides):
        nxt = (s_idx + 1) % sides
        f_lip = bm.faces.new((inner_shells[0][s_idx], inner_shells[0][nxt], outer_shells[0][nxt], outer_shells[0][s_idx]))
        f_lip.material_index = 1 if s_idx in (2, 3, 4) else 0

    for r_i in range(len(inner_shells) - 1):
        r0 = inner_shells[r_i]
        r1 = inner_shells[r_i + 1]
        for s_idx in range(sides):
            nxt = (s_idx + 1) % sides
            bm.faces.new((r0[nxt], r0[s_idx], r1[s_idx], r1[nxt]))

    for s_idx in range(sides):
        nxt = (s_idx + 1) % sides
        bm.faces.new((inner_shells[-1][nxt], inner_shells[-1][s_idx], v_inner_top))

    return finalize_bmesh_object(bm, name, materials, parent=parent, smooth=False)


def build_rock_snow_crag() -> bpy.types.Object:
    """9.0m jagged dark alpine horn spire with white snow/ice ridge cap."""
    root = create_empty("rock_snow_crag")
    mat_gneiss_dark = mat_hex("crag_horn_dark_gneiss", "#333840", roughness=0.80)
    mat_gneiss_flank = mat_hex("crag_horn_slate_flank", "#464D57", roughness=0.78)
    mat_snow = mat_hex("crag_summit_snow", "#F0F6FB", roughness=0.68)
    mat_ice = mat_hex("crag_glacial_ice", "#C6DEF0", roughness=0.30)

    # Primary 8.86m dark jagged alpine horn spire (+ 0.14m snow cornice reaching 9.00m)
    _, horn_rings = _build_jagged_horn_spire(
        "DarkAlpineHornSpire",
        base_rx=2.05,
        base_ry=1.78,
        peak_z=8.86,
        lean_xy=(0.48, 0.22),
        location_xy=(0.0, 0.0),
        material=mat_gneiss_dark,
        parent=root,
        sides=7,
        rings_n=8,
        seed=1601,
    )

    # Sculpted crisp white snow & pale glacial-ice summit ridge cap
    _build_horn_snow_ridge_cap(
        "SummitSnowIceRidgeCap",
        world_rings=horn_rings,
        materials=[mat_snow, mat_ice],
        parent=root,
    )

    # Secondary jagged flanking gendarme spires + snow ridge caps on their saddles
    _, east_rings = _build_jagged_horn_spire(
        "FlankingGendarme_East",
        base_rx=1.35,
        base_ry=1.18,
        peak_z=5.15,
        lean_xy=(0.35, -0.25),
        location_xy=(1.32, -0.45),
        material=mat_gneiss_flank,
        parent=root,
        sides=6,
        rings_n=6,
        seed=1602,
    )
    _build_jagged_horn_spire(
        "FlankingGendarme_West",
        base_rx=1.22,
        base_ry=1.08,
        peak_z=3.65,
        lean_xy=(-0.28, 0.20),
        location_xy=(-1.28, 0.42),
        material=mat_gneiss_dark,
        parent=root,
        sides=6,
        rings_n=5,
        seed=1603,
    )

    # Crisp snow cornice cap on the East Gendarme shoulder + West saddle snowdrift
    east_peak = east_rings[-1][0]
    for s_idx, (loc, rad, scl, rot_z) in enumerate([
        ((east_peak.x - 0.12, east_peak.y + 0.06, east_peak.z - 0.22), 0.52, (1.18, 0.82, 0.55), -0.35),
        ((-0.98, 0.22, 2.85), 0.56, (1.22, 0.78, 0.44), 0.42),
    ]):
        build_foliage_puff(
            f"ColSnowDrift_{s_idx + 1:02d}",
            radius=rad,
            scale=scl,
            location=loc,
            rotation=(0.22, -0.14, rot_z),
            material=mat_snow,
            parent=root,
            subdivisions=2,
            lumpiness=0.18,
            flat_bottom=0.30,
            seed=1620 + s_idx,
        )

    normalize_hierarchy_height_and_skirt(root, target_max_z=9.00, target_skirt_z=SKIRT_Z)
    return root


# ---------------------------------------------------------------------------
# Master Registry & Batch Exporter
# ---------------------------------------------------------------------------


ASSET_BUILDERS = [
    ("tree_spruce_tall", build_tree_spruce_tall),
    ("tree_spruce_full", build_tree_spruce_full),
    ("tree_spruce_young", build_tree_spruce_young),
    ("tree_spruce_snowy", build_tree_spruce_snowy),
    ("tree_larch_golden", build_tree_larch_golden),
    ("tree_larch_green", build_tree_larch_green),
    ("tree_pine_scots", build_tree_pine_scots),
    ("tree_birch_silver", build_tree_birch_silver),
    ("bush_juniper_cluster", build_bush_juniper_cluster),
    ("meadow_wildflowers", build_meadow_wildflowers),
    ("log_fallen_mossy", build_log_fallen_mossy),
    ("rock_cliff_outcrop", build_rock_cliff_outcrop),
    ("rock_talus_scree", build_rock_talus_scree),
    ("rock_river_boulders", build_rock_river_boulders),
    ("rock_alpine_boulder", build_rock_alpine_boulder),
    ("rock_snow_crag", build_rock_snow_crag),
]


def compute_world_bounds(root: bpy.types.Object) -> tuple[Vector, Vector]:
    """Compute world-space AABB `(min_v, max_v)` across all mesh descendants."""
    bpy.context.view_layer.update()
    min_v = Vector((float("inf"), float("inf"), float("inf")))
    max_v = Vector((float("-inf"), float("-inf"), float("-inf")))

    def _visit(obj: bpy.types.Object):
        if obj.type == "MESH":
            mw = obj.matrix_world
            for v in obj.data.vertices:
                w = mw @ v.co
                min_v.x = min(min_v.x, w.x)
                min_v.y = min(min_v.y, w.y)
                min_v.z = min(min_v.z, w.z)
                max_v.x = max(max_v.x, w.x)
                max_v.y = max(max_v.y, w.y)
                max_v.z = max(max_v.z, w.z)
        for ch in obj.children:
            _visit(ch)

    _visit(root)
    return min_v, max_v


def build_all() -> list[dict]:
    """Build and export all 16 alpine flora & geological assets."""
    GLB_DIR.mkdir(parents=True, exist_ok=True)
    BLEND_DIR.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    print("\n" + "=" * 94)
    print(" BUILDING 16 ARTISANAL LOW-POLY ALPINE FLORA & GEOLOGICAL ASSETS")
    print("=" * 94)

    for idx, (asset_name, builder_fn) in enumerate(ASSET_BUILDERS, start=1):
        reset_scene()
        root_obj = builder_fn()
        min_v, max_v = compute_world_bounds(root_obj)

        glb_path = GLB_DIR / f"{asset_name}.glb"
        blend_path = BLEND_DIR / f"{asset_name}.blend"
        stats = export_asset(root_obj, glb_path=glb_path, blend_path=blend_path)
        stats["span_x"] = round(max_v.x - min_v.x, 2)
        stats["span_y"] = round(max_v.y - min_v.y, 2)
        stats["min_z"] = round(min_v.z, 3)
        stats["max_z"] = round(max_v.z, 3)
        results.append(stats)

        print(
            f"[{idx:02d}/16] {asset_name:<22} | "
            f"meshes={stats['meshes']:2d} | "
            f"verts={stats['vertices']:4d} | "
            f"polys={stats['polygons']:4d} | "
            f"XY={stats['span_x']:4.2f}x{stats['span_y']:4.2f}m | "
            f"Z=[{stats['min_z']:6.3f}, {stats['max_z']:6.3f}]m"
        )

    total_verts = sum(r["vertices"] for r in results)
    total_polys = sum(r["polygons"] for r in results)
    print("-" * 94)
    print(
        f"COMPLETED 16/16 ASSETS | Total vertices: {total_verts} | Total polygons: {total_polys}"
    )
    print("=" * 94 + "\n")
    return results


if __name__ == "__main__":
    build_all()
