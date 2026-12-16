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
# Core v5.0 Painterly / Ghibli Organic Botanical Helpers
# ---------------------------------------------------------------------------


def _interp_spine(
    spine: list[tuple[float, float, float, float]],
    z_val: float,
) -> tuple[float, float, float]:
    """Linearly interpolate `(x, y, radius)` along a trunk spine at height `z_val`."""
    if z_val <= spine[0][2]:
        return (spine[0][0], spine[0][1], spine[0][3])
    if z_val >= spine[-1][2]:
        return (spine[-1][0], spine[-1][1], spine[-1][3])
    for idx in range(len(spine) - 1):
        x0, y0, z0, r0 = spine[idx]
        x1, y1, z1, r1 = spine[idx + 1]
        if z0 <= z_val <= z1:
            t = (z_val - z0) / max(z1 - z0, 1e-6)
            return (
                x0 + (x1 - x0) * t,
                y0 + (y1 - y0) * t,
                r0 + (r1 - r0) * t,
            )
    return (spine[-1][0], spine[-1][1], spine[-1][3])


def _append_pt_tube(
    bm: bmesh.types.BMesh,
    spine: list[tuple[float, float, float, float]],
    sides: int = 8,
    bark_jitter: float = 0.05,
    seed: int = 1,
    mat_idx: int = 0,
    ring_mat_fn=None,
    root_lobes: int = 0,
    root_flare: float = 0.0,
    root_top_z: float = 0.60,
    clamp_skirt_z: bool = False,
) -> None:
    """Append a parallel-transport tapered organic tube along `spine` into `bm`."""
    rings: list[list[bmesh.types.BMVert]] = []
    phase = (seed * 1.6180339) % (2.0 * math.pi)
    u_axis = Vector((1.0, 0.0, 0.0))

    for r_idx, (cx, cy, cz, rad) in enumerate(spine):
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

        if r_idx == 0:
            up_ref = Vector((0.0, 1.0, 0.0)) if abs(tangent.z) > 0.90 else Vector((0.0, 0.0, 1.0))
            u_axis = tangent.cross(up_ref).normalized()
        else:
            u_proj = u_axis - tangent * u_axis.dot(tangent)
            if u_proj.length < 1e-5:
                up_ref = Vector((0.0, 1.0, 0.0)) if abs(tangent.z) > 0.90 else Vector((0.0, 0.0, 1.0))
                u_axis = tangent.cross(up_ref).normalized()
            else:
                u_axis = u_proj.normalized()
        v_axis = tangent.cross(u_axis).normalized()

        ring_verts: list[bmesh.types.BMVert] = []
        twist = r_idx * 0.06 + seed * 0.29
        for s_idx in range(sides):
            ang = (2.0 * math.pi * s_idx) / sides + twist
            local_r = rad
            if root_lobes > 0 and cz < root_top_z:
                t_root = max(0.0, min(1.0, (root_top_z - cz) / max(root_top_z - SKIRT_Z, 0.1)))
                lobe_wave = max(0.0, math.cos(ang * root_lobes + phase))
                skirt_taper = 0.86 if (clamp_skirt_z and cz <= SKIRT_Z + 0.03) else 1.0
                local_r *= (1.0 + root_flare * (t_root ** 1.3) * (0.30 + 0.90 * lobe_wave)) * skirt_taper

            if bark_jitter > 0.0:
                n = noise3(math.cos(ang) * 1.9, math.sin(ang) * 1.9, cz * 1.1, seed)
                local_r *= 1.0 + n * bark_jitter

            offset = (u_axis * math.cos(ang) + v_axis * math.sin(ang)) * local_r
            pt = Vector((cx, cy, cz)) + offset
            if clamp_skirt_z:
                if r_idx == 0 and abs(cz - SKIRT_Z) < 1e-3:
                    pt.z = SKIRT_Z
                elif pt.z < SKIRT_Z:
                    pt.z = SKIRT_Z
            ring_verts.append(bm.verts.new(pt))
        rings.append(ring_verts)

    for r_idx in range(len(rings) - 1):
        r0 = rings[r_idx]
        r1 = rings[r_idx + 1]
        z_mid = 0.5 * (spine[r_idx][2] + spine[r_idx + 1][2])
        for s_idx in range(sides):
            s_next = (s_idx + 1) % sides
            f = bm.faces.new((r0[s_idx], r0[s_next], r1[s_next], r1[s_idx]))
            f.material_index = ring_mat_fn(r_idx, z_mid, s_idx) if ring_mat_fn is not None else mat_idx

    bot_center = bm.verts.new(Vector((spine[0][0], spine[0][1], spine[0][2])))
    for s_idx in range(sides):
        s_next = (s_idx + 1) % sides
        f = bm.faces.new((rings[0][s_next], rings[0][s_idx], bot_center))
        f.material_index = ring_mat_fn(0, spine[0][2], s_idx) if ring_mat_fn is not None else mat_idx

    top_center = bm.verts.new(Vector((spine[-1][0], spine[-1][1], spine[-1][2])))
    top_r = rings[-1]
    for s_idx in range(sides):
        s_next = (s_idx + 1) % sides
        f = bm.faces.new((top_r[s_idx], top_r[s_next], top_center))
        f.material_index = ring_mat_fn(len(rings) - 1, spine[-1][2], s_idx) if ring_mat_fn is not None else mat_idx


def build_painterly_trunk_with_roots(
    name: str,
    spine: list[tuple[float, float, float, float]],
    materials: list[bpy.types.Material],
    parent: bpy.types.Object,
    sides: int = 10,
    root_count: int = 5,
    root_reach: float = 0.65,
    root_height: float = 0.55,
    root_lobes: int = 5,
    root_flare: float = 0.34,
    bark_jitter: float = 0.06,
    seed: int = 1,
    ring_mat_fn=None,
    root_origin_xy: tuple[float, float] | None = None,
) -> bpy.types.Object:
    """Build a smooth organic curved trunk with sculpted exposed 3D surface root claws."""
    bm = bmesh.new()
    _append_pt_tube(
        bm,
        spine=spine,
        sides=sides,
        bark_jitter=bark_jitter,
        seed=seed,
        mat_idx=0,
        ring_mat_fn=ring_mat_fn,
        root_lobes=root_lobes,
        root_flare=root_flare,
        root_top_z=root_height + 0.15,
        clamp_skirt_z=True,
    )

    if root_count > 0:
        rng = random.Random(seed * 7919 + 41)
        tx_g, ty_g, r_g = _interp_spine(spine, 0.0)
        if root_origin_xy is not None:
            tx_g, ty_g = root_origin_xy
        base_ang = rng.uniform(0.0, 2.0 * math.pi)
        for k in range(root_count):
            ang = base_ang + (2.0 * math.pi * k) / root_count + rng.uniform(-0.28, 0.28)
            ca, sa = math.cos(ang), math.sin(ang)
            px_d, py_d = -sa, ca
            reach = root_reach * rng.uniform(0.80, 1.22)
            z_start = root_height * rng.uniform(0.68, 1.04)
            tx0, ty0, r0 = _interp_spine(spine, z_start)
            crook = rng.uniform(-0.10, 0.10) * reach
            knuckle_z = 0.06 + root_height * rng.uniform(0.10, 0.18)

            root_spine = [
                (tx0 + ca * r0 * 0.20, ty0 + sa * r0 * 0.20, z_start, max(0.05, r0 * 0.45)),
                (tx_g + ca * (r_g * 0.78), ty_g + sa * (r_g * 0.78), z_start * 0.44, max(0.045, r_g * 0.36)),
                (
                    tx_g + ca * (r_g * 0.85 + reach * 0.42) + px_d * crook,
                    ty_g + sa * (r_g * 0.85 + reach * 0.42) + py_d * crook,
                    knuckle_z,
                    max(0.036, r_g * 0.25),
                ),
                (
                    tx_g + ca * (r_g * 0.85 + reach * 0.74) - px_d * crook * 0.5,
                    ty_g + sa * (r_g * 0.85 + reach * 0.74) - py_d * crook * 0.5,
                    0.015,
                    max(0.026, r_g * 0.16),
                ),
                (
                    tx_g + ca * (r_g * 0.85 + reach * 0.90),
                    ty_g + sa * (r_g * 0.85 + reach * 0.90),
                    -0.22,
                    max(0.020, r_g * 0.10),
                ),
                (
                    tx_g + ca * (r_g * 0.85 + reach),
                    ty_g + sa * (r_g * 0.85 + reach),
                    SKIRT_Z,
                    0.020,
                ),
            ]
            _append_pt_tube(
                bm,
                spine=root_spine,
                sides=6,
                bark_jitter=0.06,
                seed=seed + 100 + k,
                mat_idx=0,
                clamp_skirt_z=True,
            )

    return finalize_bmesh_object(bm, name, materials, parent=parent, smooth=True)


def _append_painterly_frond_lobe(
    bm: bmesh.types.BMesh,
    center: tuple[float, float, float],
    forward_dir: tuple[float, float, float],
    length: float,
    width: float,
    thickness: float,
    droop_tip: float = 0.22,
    arch_up: float = 0.12,
    lumpiness: float = 0.18,
    flat_bottom: float = 0.32,
    scallop_amp: float = 0.05,
    subdivisions: int = 2,
    mat_idx: int = 0,
    seed: int = 0,
) -> None:
    """Append a sculpted directional painterly foliage cloud / swept bough spray into `bm`."""
    bm_part = bmesh.new()
    bmesh.ops.create_icosphere(bm_part, subdivisions=subdivisions, radius=1.0)

    fwd = Vector(forward_dir)
    if fwd.length < 1e-6:
        fwd = Vector((1.0, 0.0, 0.0))
    else:
        fwd.normalize()
    world_up = Vector((0.0, 1.0, 0.0)) if abs(fwd.z) > 0.92 else Vector((0.0, 0.0, 1.0))
    side = world_up.cross(fwd).normalized()
    up = fwd.cross(side).normalized()
    ctr = Vector(center)

    for v in bm_part.verts:
        ux, uy, uz = v.co.x, v.co.y, v.co.z
        n1 = noise3(ux * 1.15, uy * 1.15, uz * 1.15, seed)
        n2 = noise3(ux * 2.15 + 1.9, uy * 2.15 - 1.3, uz * 2.15, seed + 17)
        billow = 1.0 + (n1 * 0.72 + n2 * 0.28) * lumpiness

        t_01 = 0.5 * (ux + 1.0)  # 0 at trunk-facing base, 1 at outer spray tip
        w_prof = 0.86 + 0.22 * math.sin(math.pi * max(0.0, min(1.0, t_01))) - 0.07 * max(0.0, ux)
        th_prof = 0.98 - 0.22 * max(0.0, ux)
        scallop = 1.0 + scallop_amp * math.sin(ux * 1.65 + uy * 2.15 + seed * 0.7)

        lx = ux * (length * 0.5) * billow * (0.98 + 0.04 * scallop)
        ly = uy * (width * 0.5) * w_prof * billow * scallop
        lz = uz * (thickness * 0.5) * th_prof * billow
        if lz < 0.0 and flat_bottom > 0.0:
            # Smooth C1 underside flattening so no sharp equatorial ridge appears
            s_flat = min(1.0, abs(uz) ** 0.75)
            lz *= (1.0 - flat_bottom * s_flat)

        lz += arch_up * math.sin(math.pi * max(0.0, min(1.0, t_01)))
        lz -= droop_tip * (max(0.0, t_01) ** 1.55)
        v.co = ctr + fwd * lx + side * ly + up * lz

    v_map = {v.index: bm.verts.new(v.co) for v in bm_part.verts}
    for f in bm_part.faces:
        nf = bm.faces.new([v_map[v.index] for v in f.verts])
        nf.material_index = mat_idx
    bm_part.free()


def _append_snow_drape_lobe(
    bm_snow: bmesh.types.BMesh,
    center: tuple[float, float, float],
    forward_dir: tuple[float, float, float],
    length: float,
    width: float,
    thickness: float,
    droop_tip: float = 0.24,
    arch_up: float = 0.14,
    snow_thick: float = 0.20,
    mat_idx: int = 0,
    seed: int = 0,
) -> None:
    """Drape a billowing organic snow pillow cleanly atop a conifer bough lobe."""
    fwd = Vector(forward_dir)
    if fwd.length < 1e-6:
        fwd = Vector((1.0, 0.0, 0.0))
    else:
        fwd.normalize()
    world_up = Vector((0.0, 1.0, 0.0)) if abs(fwd.z) > 0.92 else Vector((0.0, 0.0, 1.0))
    side = world_up.cross(fwd).normalized()
    up = fwd.cross(side).normalized()

    # Lift snow volume neatly above the foliage midplane & slightly inset from needle tips
    offset_ctr = Vector(center) + up * (thickness * 0.28) + Vector((0.0, 0.0, snow_thick * 0.44)) - fwd * (length * 0.04)
    _append_painterly_frond_lobe(
        bm_snow,
        center=(offset_ctr.x, offset_ctr.y, offset_ctr.z),
        forward_dir=forward_dir,
        length=length * 0.85,
        width=width * 0.84,
        thickness=snow_thick * 1.25,
        droop_tip=droop_tip * 0.82,
        arch_up=arch_up * 1.06,
        lumpiness=0.18,
        flat_bottom=0.52,
        scallop_amp=0.04,
        subdivisions=2,
        mat_idx=mat_idx,
        seed=seed + 503,
    )


def _build_conifer_cluster_crown(
    root: bpy.types.Object,
    spine: list[tuple[float, float, float, float]],
    bark_mat: bpy.types.Material,
    fol_mats: list[bpy.types.Material],
    target_max_z: float,
    z_start: float,
    bough_count: int,
    max_reach: float,
    min_reach: float,
    bough_droop: float,
    lobe_thickness: float,
    tip_curl_up: float = 0.0,
    inner_bridge_prob: float = 1.0,
    snow_mats: list[bpy.types.Material] | None = None,
    snow_thick: float = 0.20,
    seed: int = 101,
) -> tuple[bmesh.types.BMesh, bmesh.types.BMesh, bmesh.types.BMesh | None]:
    """Populate a continuous golden-angle asymmetric bough spiral + irregular crown apex."""
    rng = random.Random(seed * 313 + 7)
    bm_branches = bmesh.new()
    bm_fol = bmesh.new()
    bm_snow = bmesh.new() if snow_mats is not None else None

    z_end = target_max_z * 0.90
    phase = rng.uniform(0.0, 2.0 * math.pi)
    crown_center_x, crown_center_y, _ = _interp_spine(spine, z_end)

    for b_idx in range(bough_count):
        t_raw = (b_idx + 0.35) / max(bough_count, 1)
        t_h = max(0.0, min(1.0, t_raw + rng.uniform(-0.022, 0.022)))
        zb = z_start + (z_end - z_start) * (t_h ** 0.90)
        tx, ty, tr = _interp_spine(spine, zb)

        ang = phase + b_idx * GOLDEN_ANGLE + rng.uniform(-0.24, 0.24)
        ca, sa = math.cos(ang), math.sin(ang)

        # Asymmetric silhouette modulation so the tree breathes organically from every angle
        asym = 1.0 + 0.14 * math.sin(ang * 2.0 + seed * 0.31) + 0.09 * math.cos(ang * 3.0 - seed * 0.5)
        reach = (max_reach * ((1.0 - t_h) ** 0.80) + min_reach * (t_h ** 0.80)) * asym * rng.uniform(0.88, 1.12)
        pitch = (-0.20 + 0.44 * (t_h ** 1.10)) + rng.uniform(-0.07, 0.07)

        # Curved dark woody branch from trunk spine out under foliage
        limb_len = reach * 0.78
        mid_z = zb + limb_len * 0.48 * math.sin(pitch) - bough_droop * 0.14 * (1.0 - t_h)
        tip_z = zb + limb_len * math.sin(pitch) - bough_droop * 0.26 * (1.0 - t_h) + tip_curl_up * 0.35
        limb_pts = [
            (tx + ca * (tr * 0.35), ty + sa * (tr * 0.35), zb, max(0.024, tr * 0.28)),
            (tx + ca * (tr * 0.65 + limb_len * 0.48), ty + sa * (tr * 0.65 + limb_len * 0.48), mid_z, max(0.018, tr * 0.17)),
            (tx + ca * (tr * 0.65 + limb_len), ty + sa * (tr * 0.65 + limb_len), tip_z, max(0.010, tr * 0.08)),
        ]
        _append_pt_tube(bm_branches, limb_pts, sides=5, bark_jitter=0.05, seed=seed + b_idx, mat_idx=0)

        fwd_dir = (ca * math.cos(pitch), sa * math.cos(pitch), math.sin(pitch))
        # Inner core shoulder bridging trunk so the interior never looks bare/hollow
        if t_h < 0.96 and rng.random() < inner_bridge_prob:
            in_r = reach * rng.uniform(0.28, 0.38)
            in_z = zb + in_r * math.sin(pitch) + 0.08
            in_ctr = (tx + ca * in_r, ty + sa * in_r, in_z)
            in_len = max(0.48, reach * 0.56)
            in_w = max(0.48, reach * 0.60)
            in_th = max(0.32, lobe_thickness * (1.10 - 0.30 * t_h))
            _append_painterly_frond_lobe(
                bm_fol,
                center=in_ctr,
                forward_dir=fwd_dir,
                length=in_len,
                width=in_w,
                thickness=in_th,
                droop_tip=bough_droop * 0.30 * (1.0 - 0.5 * t_h),
                arch_up=0.09,
                lumpiness=0.18,
                flat_bottom=0.30,
                scallop_amp=0.05,
                subdivisions=2,
                mat_idx=0,
                seed=seed * 19 + b_idx * 3,
            )
            if bm_snow is not None and t_h > 0.35 and rng.random() < 0.60:
                _append_snow_drape_lobe(
                    bm_snow,
                    center=in_ctr,
                    forward_dir=fwd_dir,
                    length=in_len * 0.90,
                    width=in_w * 0.90,
                    thickness=in_th,
                    droop_tip=bough_droop * 0.28,
                    arch_up=0.09,
                    snow_thick=snow_thick * (0.95 - 0.22 * t_h),
                    mat_idx=0 if t_h > 0.45 else 1,
                    seed=seed * 19 + b_idx * 3,
                )

        # Primary sweeping frond body
        main_r = reach * rng.uniform(0.54, 0.68)
        main_z = zb + main_r * math.sin(pitch) - bough_droop * 0.14 * (1.0 - t_h)
        main_ctr = (tx + ca * main_r, ty + sa * main_r, main_z)
        main_len = max(0.50, reach * rng.uniform(0.70, 0.84))
        main_w = max(0.48, reach * rng.uniform(0.64, 0.80))
        main_th = max(0.28, lobe_thickness * (1.06 - 0.38 * t_h))
        main_droop = bough_droop * (1.0 - 0.62 * t_h) - tip_curl_up * (0.65 + 0.35 * t_h)
        main_mat = 0 if (t_h < 0.22 and len(fol_mats) > 1) else (1 if t_h < 0.72 else min(2, len(fol_mats) - 1))

        _append_painterly_frond_lobe(
            bm_fol,
            center=main_ctr,
            forward_dir=fwd_dir,
            length=main_len,
            width=main_w,
            thickness=main_th,
            droop_tip=main_droop,
            arch_up=0.14 * (1.0 - 0.3 * t_h),
            lumpiness=0.19,
            flat_bottom=0.34,
            scallop_amp=0.05,
            subdivisions=2,
            mat_idx=main_mat,
            seed=seed * 23 + b_idx * 5 + 1,
        )
        if bm_snow is not None:
            _append_snow_drape_lobe(
                bm_snow,
                center=main_ctr,
                forward_dir=fwd_dir,
                length=main_len,
                width=main_w,
                thickness=main_th,
                droop_tip=main_droop,
                arch_up=0.14 * (1.0 - 0.3 * t_h),
                snow_thick=snow_thick * (1.04 - 0.25 * t_h),
                mat_idx=0 if t_h > 0.35 else 1,
                seed=seed * 23 + b_idx * 5 + 1,
            )

        # Asymmetric outer / side spray tufts overlapping main body for rich cluster edges
        n_tips = 2 if t_h < 0.86 else 1
        for k_tip in range(n_tips):
            side_sign = -1.0 if k_tip == 0 else 1.0
            t_ang = ang + side_sign * rng.uniform(0.18, 0.34) + rng.uniform(-0.07, 0.07)
            tca, tsa = math.cos(t_ang), math.sin(t_ang)
            t_pitch = pitch + rng.uniform(-0.08, 0.12)
            t_reach = reach * rng.uniform(0.74, 0.94)
            t_z = zb + t_reach * math.sin(t_pitch) - bough_droop * 0.20 * (1.0 - t_h) + rng.uniform(-0.12, 0.16)
            t_ctr = (tx + tca * t_reach, ty + tsa * t_reach, t_z)
            t_len = max(0.40, reach * rng.uniform(0.44, 0.58))
            t_w = max(0.38, reach * rng.uniform(0.42, 0.56))
            t_th = max(0.24, lobe_thickness * rng.uniform(0.62, 0.82) * (1.0 - 0.30 * t_h))
            t_droop = main_droop * rng.uniform(0.72, 1.06)
            t_fwd = (tca * math.cos(t_pitch), tsa * math.cos(t_pitch), math.sin(t_pitch))
            t_mat = min(len(fol_mats) - 1, 2 if (t_h < 0.55 and len(fol_mats) > 2) else len(fol_mats) - 1)
            if t_h > 0.65 and len(fol_mats) >= 4:
                t_mat = 3

            _append_painterly_frond_lobe(
                bm_fol,
                center=t_ctr,
                forward_dir=t_fwd,
                length=t_len,
                width=t_w,
                thickness=t_th,
                droop_tip=t_droop,
                arch_up=0.10,
                lumpiness=0.20,
                flat_bottom=0.32,
                scallop_amp=0.05,
                subdivisions=2,
                mat_idx=t_mat,
                seed=seed * 29 + b_idx * 7 + k_tip + 2,
            )
            if bm_snow is not None and (k_tip == 0 or rng.random() < 0.72):
                _append_snow_drape_lobe(
                    bm_snow,
                    center=t_ctr,
                    forward_dir=t_fwd,
                    length=t_len * 0.88,
                    width=t_w * 0.86,
                    thickness=t_th,
                    droop_tip=t_droop,
                    arch_up=0.10,
                    snow_thick=snow_thick * 0.82 * (1.0 - 0.22 * t_h),
                    mat_idx=0 if t_h > 0.25 else 1,
                    seed=seed * 29 + b_idx * 7 + k_tip + 2,
                )

    # Organic asymmetric multi-tuft tapered crown apex (feathered spire hiding top shaft cleanly)
    top_x, top_y, _ = _interp_spine(spine, target_max_z * 0.96)
    crown_tufts = 9
    for c_idx in range(crown_tufts):
        tc = c_idx / max(crown_tufts - 1, 1)
        cz = target_max_z * (0.835 + 0.145 * tc)
        c_ang = phase + c_idx * GOLDEN_ANGLE + 0.4
        c_off = min_reach * (0.50 * (1.0 - tc * 0.92))
        cx = crown_center_x + (top_x - crown_center_x) * tc + math.cos(c_ang) * c_off
        cy = crown_center_y + (top_y - crown_center_y) * tc + math.sin(c_ang) * c_off
        c_pitch = 0.36 + 0.72 * (tc ** 1.15)
        c_fwd = (math.cos(c_ang) * math.cos(c_pitch), math.sin(c_ang) * math.cos(c_pitch), math.sin(c_pitch))
        c_len = max(0.38, min_reach * (1.22 - 0.64 * tc))
        c_w = max(0.24, min_reach * (1.02 - 0.66 * tc))
        c_th = max(0.20, lobe_thickness * (0.76 - 0.34 * tc))
        c_mat = len(fol_mats) - 1 if tc > 0.35 else max(0, len(fol_mats) - 2)
        _append_painterly_frond_lobe(
            bm_fol,
            center=(cx, cy, cz),
            forward_dir=c_fwd,
            length=c_len,
            width=c_w,
            thickness=c_th,
            droop_tip=-0.03 if tip_curl_up > 0 else 0.06 * (1.0 - tc),
            arch_up=0.05,
            lumpiness=0.17,
            flat_bottom=0.20,
            scallop_amp=0.04,
            subdivisions=2,
            mat_idx=c_mat,
            seed=seed * 41 + c_idx,
        )
        if bm_snow is not None and c_idx < crown_tufts - 1:
            _append_snow_drape_lobe(
                bm_snow,
                center=(cx, cy, cz),
                forward_dir=c_fwd,
                length=c_len * 0.84,
                width=c_w * 0.84,
                thickness=c_th,
                droop_tip=0.05,
                arch_up=0.06,
                snow_thick=snow_thick * 0.65 * (1.0 - 0.35 * tc),
                mat_idx=0,
                seed=seed * 41 + c_idx,
            )

    finalize_bmesh_object(bm_branches, "Branches", [bark_mat], parent=root, smooth=True)
    finalize_bmesh_object(bm_fol, "FoliageCrown", fol_mats, parent=root, smooth=True)
    if bm_snow is not None and snow_mats is not None:
        finalize_bmesh_object(bm_snow, "SnowPillows", snow_mats, parent=root, smooth=True)
    return bm_branches, bm_fol, bm_snow


# ---------------------------------------------------------------------------
# 1. tree_spruce_tall (14m mature Norway Spruce)
# ---------------------------------------------------------------------------


def build_tree_spruce_tall() -> bpy.types.Object:
    """14m mature Norway Spruce: gently curved trunk with exposed surface roots,
    dark woody limbs, and staggered asymmetric painterly drooping bough clusters.
    """
    root = create_empty("tree_spruce_tall")
    mat_bark = mat_hex("spruce_bark_rough", "#4A372B", roughness=0.88)
    mat_limb = mat_hex("spruce_limb_dark", "#3C2D23", roughness=0.89)
    fir_mats = [
        mat_hex("spruce_fir_deep", "#163222", roughness=0.82),
        mat_hex("spruce_fir_mid", "#1F462E", roughness=0.79),
        mat_hex("spruce_fir_sun", "#2B5B3B", roughness=0.76),
        mat_hex("spruce_fir_shoot", "#396E46", roughness=0.74),
    ]

    spine = [
        (0.00, 0.00, SKIRT_Z, 0.43),
        (0.00, 0.00, 0.00, 0.39),
        (0.03, -0.01, 0.75, 0.32),
        (0.09, 0.03, 2.50, 0.26),
        (0.18, 0.07, 5.10, 0.21),
        (0.22, 0.04, 7.80, 0.16),
        (0.17, -0.02, 10.50, 0.11),
        (0.09, -0.04, 12.70, 0.06),
        (0.05, -0.02, 13.55, 0.025),
    ]
    build_painterly_trunk_with_roots(
        "TrunkAndRoots",
        spine=spine,
        materials=[mat_bark],
        parent=root,
        sides=10,
        root_count=5,
        root_reach=0.82,
        root_height=0.78,
        root_lobes=5,
        root_flare=0.38,
        bark_jitter=0.06,
        seed=101,
    )

    # Lower weathered bare-trunk deadwood stubs
    bm_stubs = bmesh.new()
    for idx, (z_st, ang, length) in enumerate([
        (1.05, 0.65, 0.56),
        (1.38, 2.55, 0.62),
        (1.72, 4.45, 0.50),
        (1.92, 5.65, 0.44),
    ]):
        tx, ty, tr = _interp_spine(spine, z_st)
        ca, sa = math.cos(ang), math.sin(ang)
        stub_pts = [
            (tx + ca * tr * 0.4, ty + sa * tr * 0.4, z_st, 0.052),
            (tx + ca * (tr + length * 0.5), ty + sa * (tr + length * 0.5), z_st - 0.04, 0.032),
            (tx + ca * (tr + length), ty + sa * (tr + length), z_st - 0.10, 0.015),
        ]
        _append_pt_tube(bm_stubs, stub_pts, sides=5, bark_jitter=0.06, seed=140 + idx, mat_idx=0)
    finalize_bmesh_object(bm_stubs, "LowerStubs", [mat_limb], parent=root, smooth=True)

    _build_conifer_cluster_crown(
        root=root,
        spine=spine,
        bark_mat=mat_limb,
        fol_mats=fir_mats,
        target_max_z=14.00,
        z_start=2.05,
        bough_count=46,
        max_reach=2.05,
        min_reach=0.56,
        bough_droop=0.42,
        lobe_thickness=0.84,
        tip_curl_up=0.0,
        inner_bridge_prob=1.0,
        seed=1101,
    )
    normalize_hierarchy_height_and_skirt(root, target_max_z=14.00, target_skirt_z=SKIRT_Z)
    return root


# ---------------------------------------------------------------------------
# 2. tree_spruce_full (10.5m lush valley spruce)
# ---------------------------------------------------------------------------


def build_tree_spruce_full() -> bpy.types.Object:
    """10.5m lush valley spruce: low-hugging broad organic conifer clusters."""
    root = create_empty("tree_spruce_full")
    mat_bark = mat_hex("valley_spruce_bark", "#4D392C", roughness=0.87)
    mat_limb = mat_hex("valley_spruce_limb", "#3D2E23", roughness=0.88)
    fir_mats = [
        mat_hex("valley_spruce_deep", "#1B3D27", roughness=0.81),
        mat_hex("valley_spruce_lush", "#255334", roughness=0.78),
        mat_hex("valley_spruce_bright", "#336C43", roughness=0.75),
        mat_hex("valley_spruce_tip", "#468250", roughness=0.73),
    ]

    spine = [
        (0.00, 0.00, SKIRT_Z, 0.37),
        (0.00, 0.00, 0.00, 0.34),
        (-0.03, 0.02, 0.70, 0.28),
        (-0.08, 0.06, 2.80, 0.22),
        (-0.09, 0.08, 5.50, 0.16),
        (-0.05, 0.04, 8.10, 0.095),
        (-0.01, 0.01, 9.95, 0.025),
    ]
    build_painterly_trunk_with_roots(
        "TrunkAndRoots",
        spine=spine,
        materials=[mat_bark],
        parent=root,
        sides=10,
        root_count=5,
        root_reach=0.72,
        root_height=0.68,
        root_lobes=5,
        root_flare=0.35,
        bark_jitter=0.06,
        seed=202,
    )

    _build_conifer_cluster_crown(
        root=root,
        spine=spine,
        bark_mat=mat_limb,
        fol_mats=fir_mats,
        target_max_z=10.50,
        z_start=0.82,
        bough_count=44,
        max_reach=2.02,
        min_reach=0.56,
        bough_droop=0.32,
        lobe_thickness=0.82,
        tip_curl_up=0.0,
        inner_bridge_prob=1.0,
        seed=2202,
    )
    normalize_hierarchy_height_and_skirt(root, target_max_z=10.50, target_skirt_z=SKIRT_Z)
    return root


# ---------------------------------------------------------------------------
# 3. tree_spruce_young (5.5m young meadow spruce sapling)
# ---------------------------------------------------------------------------


def build_tree_spruce_young() -> bpy.types.Object:
    """5.5m young meadow spruce sapling: lively asymmetric perky conifer sprays."""
    root = create_empty("tree_spruce_young")
    mat_bark = mat_hex("sapling_spruce_bark", "#594131", roughness=0.85)
    mat_limb = mat_hex("sapling_spruce_limb", "#4A3628", roughness=0.86)
    fir_mats = [
        mat_hex("sapling_fir_base", "#214B2F", roughness=0.78),
        mat_hex("sapling_fir_mid", "#2F663E", roughness=0.75),
        mat_hex("sapling_fir_bright", "#42844F", roughness=0.73),
        mat_hex("sapling_fir_shoot", "#589C5C", roughness=0.71),
    ]

    spine = [
        (0.00, 0.00, SKIRT_Z, 0.19),
        (0.00, 0.00, 0.00, 0.17),
        (0.02, 0.01, 0.55, 0.13),
        (0.06, 0.04, 2.20, 0.095),
        (0.04, 0.05, 4.05, 0.052),
        (0.01, 0.02, 5.15, 0.018),
    ]
    build_painterly_trunk_with_roots(
        "TrunkAndRoots",
        spine=spine,
        materials=[mat_bark],
        parent=root,
        sides=8,
        root_count=4,
        root_reach=0.38,
        root_height=0.42,
        root_lobes=4,
        root_flare=0.28,
        bark_jitter=0.05,
        seed=303,
    )

    _build_conifer_cluster_crown(
        root=root,
        spine=spine,
        bark_mat=mat_limb,
        fol_mats=fir_mats,
        target_max_z=5.50,
        z_start=0.50,
        bough_count=28,
        max_reach=1.14,
        min_reach=0.35,
        bough_droop=0.14,
        lobe_thickness=0.50,
        tip_curl_up=0.05,
        inner_bridge_prob=1.0,
        seed=3303,
    )
    normalize_hierarchy_height_and_skirt(root, target_max_z=5.50, target_skirt_z=SKIRT_Z)
    return root


# ---------------------------------------------------------------------------
# 4. tree_spruce_snowy (12.5m high-pass spruce with sculpted snow pillows)
# ---------------------------------------------------------------------------


def build_tree_spruce_snowy() -> bpy.types.Object:
    """12.5m high-pass spruce with weighted drooping evergreen boughs and
    billowing organic white snow pillows leaving dark needles visible underneath.
    """
    root = create_empty("tree_spruce_snowy")
    mat_bark = mat_hex("snow_spruce_bark", "#423127", roughness=0.88)
    mat_limb = mat_hex("snow_spruce_limb", "#35271F", roughness=0.89)
    fir_mats = [
        mat_hex("snow_spruce_fir_dark", "#142D1E", roughness=0.82),
        mat_hex("snow_spruce_fir_mid", "#1D3F2A", roughness=0.79),
        mat_hex("snow_spruce_fir_tip", "#275035", roughness=0.77),
    ]
    mat_snow = mat_hex("alpine_snow_crisp", "#F2F7FB", roughness=0.68)
    mat_snow_shade = mat_hex("alpine_snow_drift", "#D6E5F2", roughness=0.73)

    spine = [
        (0.00, 0.00, SKIRT_Z, 0.39),
        (0.00, 0.00, 0.00, 0.36),
        (0.04, 0.02, 0.78, 0.29),
        (0.11, 0.05, 3.40, 0.23),
        (0.14, 0.03, 6.75, 0.16),
        (0.09, -0.02, 9.75, 0.10),
        (0.04, -0.02, 11.85, 0.03),
    ]
    build_painterly_trunk_with_roots(
        "TrunkAndRoots",
        spine=spine,
        materials=[mat_bark],
        parent=root,
        sides=10,
        root_count=5,
        root_reach=0.74,
        root_height=0.72,
        root_lobes=5,
        root_flare=0.35,
        bark_jitter=0.06,
        seed=404,
    )

    # Smooth sculpted snowdrift collar nestled around the trunk roots
    bm_drift = bmesh.new()
    bmesh.ops.create_icosphere(bm_drift, subdivisions=2, radius=1.0)
    for v in bm_drift.verts:
        p = v.co
        n = noise3(p.x * 1.6, p.y * 1.6, p.z * 1.6, 405)
        w = 1.0 + n * 0.22
        wx = p.x * 0.85 * w + 0.05
        wy = p.y * 0.78 * w - 0.02
        if p.z >= 0.0:
            wz = p.z * 0.34 * (1.0 + n * 0.18)
        else:
            wz = max(SKIRT_Z, p.z * abs(SKIRT_Z))
        v.co = Vector((wx, wy, wz))
    finalize_bmesh_object(bm_drift, "BaseSnowDrift", [mat_snow_shade], parent=root, smooth=True)

    _build_conifer_cluster_crown(
        root=root,
        spine=spine,
        bark_mat=mat_limb,
        fol_mats=fir_mats,
        target_max_z=12.50,
        z_start=1.50,
        bough_count=42,
        max_reach=1.95,
        min_reach=0.52,
        bough_droop=0.45,
        lobe_thickness=0.74,
        tip_curl_up=0.0,
        inner_bridge_prob=1.0,
        snow_mats=[mat_snow, mat_snow_shade],
        snow_thick=0.20,
        seed=4404,
    )
    normalize_hierarchy_height_and_skirt(root, target_max_z=12.50, target_skirt_z=SKIRT_Z)
    return root


# ---------------------------------------------------------------------------
# 5 & 6. Swiss Engadin Golden Larch (12m) & Summer Green Alpine Larch (11m)
# ---------------------------------------------------------------------------


def _build_larch_variant(
    asset_name: str,
    target_height: float,
    foliage_hexes: tuple[str, str, str, str],
    spine_lean: tuple[float, float],
    bough_count: int,
    seed_base: int,
) -> bpy.types.Object:
    """Painterly feathery Alpine Larch with gracefully curving limbs & airy 3D needle clouds."""
    root = create_empty(asset_name)
    mat_bark = mat_hex(f"{asset_name}_bark", "#63584F", roughness=0.86)
    mat_limb = mat_hex(f"{asset_name}_limb", "#4D423A", roughness=0.88)
    fol_mats = [
        mat_hex(f"{asset_name}_foliage_deep", foliage_hexes[0], roughness=0.77),
        mat_hex(f"{asset_name}_foliage_mid", foliage_hexes[1], roughness=0.74),
        mat_hex(f"{asset_name}_foliage_sun", foliage_hexes[2], roughness=0.72),
        mat_hex(f"{asset_name}_foliage_tip", foliage_hexes[3], roughness=0.71),
    ]

    h_scale = target_height / 12.0
    lx, ly = spine_lean
    spine = [
        (0.00, 0.00, SKIRT_Z, 0.30 * h_scale),
        (0.00, 0.00, 0.00, 0.27 * h_scale),
        (0.06 * lx, 0.03 * ly, 0.75 * h_scale, 0.21 * h_scale),
        (0.22 * lx, 0.11 * ly, 2.85 * h_scale, 0.16 * h_scale),
        (0.36 * lx, 0.06 * ly, 5.45 * h_scale, 0.12 * h_scale),
        (0.26 * lx, -0.09 * ly, 8.15 * h_scale, 0.08 * h_scale),
        (0.12 * lx, -0.06 * ly, 10.45 * h_scale, 0.045 * h_scale),
        (0.04 * lx, -0.02 * ly, 11.45 * h_scale, 0.018 * h_scale),
    ]
    build_painterly_trunk_with_roots(
        "TrunkAndRoots",
        spine=spine,
        materials=[mat_bark],
        parent=root,
        sides=10,
        root_count=4,
        root_reach=0.62 * h_scale,
        root_height=0.64 * h_scale,
        root_lobes=4,
        root_flare=0.34,
        bark_jitter=0.055,
        seed=seed_base,
    )

    rng = random.Random(seed_base * 197 + 13)
    bm_branches = bmesh.new()
    bm_fol = bmesh.new()
    z_start = 1.90 * h_scale
    z_end = target_height * 0.895
    phase = rng.uniform(0.0, 2.0 * math.pi)
    max_reach = 1.92 * h_scale
    min_reach = 0.52 * h_scale

    for b_idx in range(bough_count):
        t_h = max(0.0, min(1.0, (b_idx + 0.35) / max(bough_count, 1) + rng.uniform(-0.032, 0.032)))
        zb = z_start + (z_end - z_start) * (t_h ** 0.90)
        tx, ty, tr = _interp_spine(spine, zb)
        ang = phase + b_idx * GOLDEN_ANGLE + rng.uniform(-0.34, 0.34)
        ca, sa = math.cos(ang), math.sin(ang)

        asym = 1.0 + 0.18 * math.sin(ang * 2.0 + seed_base * 0.4) + 0.11 * math.cos(ang * 3.0)
        reach = (max_reach * ((1.0 - t_h) ** 0.76) + min_reach * (t_h ** 0.76)) * asym * rng.uniform(0.82, 1.18)
        pitch = (-0.08 + 0.38 * t_h) + rng.uniform(-0.10, 0.10)

        # Graceful drooping-then-upturned woody larch limb reaching inside outer needle clouds
        limb_len = reach * 0.92
        mid_z = zb + limb_len * 0.45 * math.sin(pitch) - 0.16 * (1.0 - t_h)
        tip_z = zb + limb_len * math.sin(pitch) + 0.14 * h_scale
        limb_pts = [
            (tx + ca * (tr * 0.35), ty + sa * (tr * 0.35), zb, max(0.020, tr * 0.28)),
            (tx + ca * (tr * 0.5 + limb_len * 0.50), ty + sa * (tr * 0.5 + limb_len * 0.50), mid_z, max(0.014, tr * 0.16)),
            (tx + ca * (tr * 0.5 + limb_len), ty + sa * (tr * 0.5 + limb_len), tip_z, max(0.008, tr * 0.07)),
        ]
        _append_pt_tube(bm_branches, limb_pts, sides=5, bark_jitter=0.05, seed=seed_base + b_idx, mat_idx=0)

        fwd_dir = (ca * math.cos(pitch), sa * math.cos(pitch), math.sin(pitch))

        # Inner airy plume bridging toward trunk (varied elevation for painterly volume)
        if t_h < 0.92 and (b_idx % 2 == 0 or t_h > 0.48):
            in_r = reach * rng.uniform(0.24, 0.36)
            in_z = zb + in_r * math.sin(pitch) + rng.uniform(-0.08, 0.14) * h_scale
            _append_painterly_frond_lobe(
                bm_fol,
                center=(tx + ca * in_r, ty + sa * in_r, in_z),
                forward_dir=fwd_dir,
                length=max(0.46, reach * 0.52),
                width=max(0.46, reach * 0.54),
                thickness=0.44 * h_scale,
                droop_tip=-0.04 * h_scale,
                arch_up=0.08,
                lumpiness=0.22,
                flat_bottom=0.20,
                scallop_amp=0.04,
                subdivisions=2,
                mat_idx=0,
                seed=seed_base * 17 + b_idx * 3,
            )

        # Primary 3D billowy feathery larch plume (subdivisions=3, deeper vertical volume)
        mid_r = reach * rng.uniform(0.48, 0.62)
        mid_z_off = rng.uniform(-0.14, 0.10) * h_scale
        _append_painterly_frond_lobe(
            bm_fol,
            center=(tx + ca * mid_r, ty + sa * mid_r, zb + mid_r * math.sin(pitch) + mid_z_off),
            forward_dir=fwd_dir,
            length=max(0.54, reach * rng.uniform(0.66, 0.82)),
            width=max(0.50, reach * rng.uniform(0.60, 0.78)),
            thickness=max(0.32, 0.58 * h_scale * (1.0 - 0.28 * t_h)),
            droop_tip=-0.12 * h_scale,
            arch_up=0.08,
            lumpiness=0.22,
            flat_bottom=0.20,
            scallop_amp=0.04,
            subdivisions=3,
            mat_idx=1 if t_h < 0.65 else 2,
            seed=seed_base * 23 + b_idx * 5 + 1,
        )

        # Compound hanging + upturned peripheral clusters (breaks any horizontal disc rhythm)
        for k_tip in range(2 if t_h < 0.86 else 1):
            t_ang = ang + (-1.0 if k_tip == 0 else 1.0) * rng.uniform(0.20, 0.36)
            tca, tsa = math.cos(t_ang), math.sin(t_ang)
            t_reach = reach * rng.uniform(0.70, 0.88)
            tz_var = rng.uniform(-0.18, 0.16) * h_scale if k_tip == 1 else rng.uniform(-0.08, 0.18) * h_scale
            t_z = zb + t_reach * math.sin(pitch) + tz_var
            t_pitch = pitch + (0.14 if k_tip == 0 else -0.06)
            _append_painterly_frond_lobe(
                bm_fol,
                center=(tx + tca * t_reach, ty + tsa * t_reach, t_z),
                forward_dir=(tca * math.cos(t_pitch), tsa * math.cos(t_pitch), math.sin(t_pitch)),
                length=max(0.42, reach * rng.uniform(0.46, 0.60)),
                width=max(0.40, reach * rng.uniform(0.44, 0.56)),
                thickness=max(0.26, 0.44 * h_scale * (1.0 - 0.22 * t_h)),
                droop_tip=(-0.14 if k_tip == 0 else 0.08) * h_scale,
                arch_up=0.06,
                lumpiness=0.22,
                flat_bottom=0.18,
                scallop_amp=0.04,
                subdivisions=2,
                mat_idx=2 if k_tip == 0 else 3,
                seed=seed_base * 31 + b_idx * 7 + k_tip + 2,
            )

    # Airy feathered asymmetric crown plume reaching exact target height
    cx_top, cy_top, _ = _interp_spine(spine, target_height * 0.94)
    for c_idx in range(8):
        tc = c_idx / 7.0
        cz = target_height * (0.835 + 0.142 * tc)
        c_ang = phase + c_idx * GOLDEN_ANGLE + 0.6
        c_pitch = 0.42 + 0.68 * (tc ** 1.1)
        _append_painterly_frond_lobe(
            bm_fol,
            center=(cx_top + math.cos(c_ang) * 0.24 * (1.0 - tc * 0.9), cy_top + math.sin(c_ang) * 0.24 * (1.0 - tc * 0.9), cz),
            forward_dir=(math.cos(c_ang) * math.cos(c_pitch), math.sin(c_ang) * math.cos(c_pitch), math.sin(c_pitch)),
            length=max(0.36, 0.72 * h_scale * (1.0 - 0.52 * tc)),
            width=max(0.24, 0.58 * h_scale * (1.0 - 0.58 * tc)),
            thickness=max(0.20, 0.36 * h_scale * (1.0 - 0.40 * tc)),
            droop_tip=-0.06 * h_scale,
            arch_up=0.04,
            lumpiness=0.20,
            flat_bottom=0.18,
            scallop_amp=0.04,
            subdivisions=2,
            mat_idx=3 if tc > 0.35 else 2,
            seed=seed_base * 43 + c_idx,
        )

    finalize_bmesh_object(bm_branches, "WoodyBranchlets", [mat_limb], parent=root, smooth=True)
    finalize_bmesh_object(bm_fol, "NeedleClouds", fol_mats, parent=root, smooth=True)
    normalize_hierarchy_height_and_skirt(root, target_max_z=target_height, target_skirt_z=SKIRT_Z)
    return root


def build_tree_larch_golden() -> bpy.types.Object:
    """12m Swiss Engadin Autumn Golden Larch with glowing amber feathery needle clouds."""
    return _build_larch_variant(
        asset_name="tree_larch_golden",
        target_height=12.00,
        foliage_hexes=("#B86F1B", "#DC9629", "#EFC04E", "#F4CE65"),
        spine_lean=(1.0, 1.0),
        bough_count=34,
        seed_base=505,
    )


def build_tree_larch_green() -> bpy.types.Object:
    """11m fresh emerald summer Alpine Larch with distinct asymmetrical silhouette."""
    return _build_larch_variant(
        asset_name="tree_larch_green",
        target_height=11.00,
        foliage_hexes=("#327034", "#489043", "#64AF54", "#7EC464"),
        spine_lean=(-0.85, 0.90),
        bough_count=32,
        seed_base=606,
    )


# ---------------------------------------------------------------------------
# 7. tree_pine_scots (9.5m wind-bent Scots Mountain Pine)
# ---------------------------------------------------------------------------


def build_tree_pine_scots() -> bpy.types.Object:
    """9.5m wind-sculpted Scots Mountain Pine: mottled fissured-to-terracotta
    peeling bark, gnarled root claws, forked spreading limbs, and 7 lush Miyazaki pine clouds.
    """
    root = create_empty("tree_pine_scots")
    mat_bark_0 = mat_hex("scots_bark_fissured", "#4A382F", roughness=0.90)
    mat_bark_1 = mat_hex("scots_bark_deep_russet", "#6C4332", roughness=0.86)
    mat_bark_2 = mat_hex("scots_bark_warm_cedar", "#984F33", roughness=0.82)
    mat_bark_3 = mat_hex("scots_bark_upper_orange", "#C66037", roughness=0.77)
    needle_mats = [
        mat_hex("scots_pine_needle_deep", "#1E4435", roughness=0.81),
        mat_hex("scots_pine_needle_mid", "#2A5A46", roughness=0.78),
        mat_hex("scots_pine_needle_sun", "#397157", roughness=0.75),
        mat_hex("scots_pine_needle_bright", "#4B8667", roughness=0.73),
    ]

    main_spine = [
        (0.00, 0.00, SKIRT_Z, 0.35),
        (0.00, 0.00, 0.00, 0.32),
        (0.07, 0.02, 0.75, 0.25),
        (0.18, 0.06, 1.55, 0.232),
        (0.26, 0.09, 2.05, 0.222),
        (0.28, 0.08, 2.50, 0.214),
        (0.25, 0.03, 2.95, 0.205),
        (0.22, -0.02, 3.40, 0.195),
        (0.25, -0.01, 3.85, 0.184),
        (0.35, 0.04, 4.30, 0.174),
        (0.45, 0.09, 4.78, 0.165),
        (0.56, 0.15, 5.35, 0.152),
        (0.84, 0.26, 6.45, 0.12),
        (1.02, 0.32, 7.65, 0.085),
        (0.92, 0.28, 8.35, 0.05),
    ]

    def _scots_bark_slot(r_idx: int, z_mid: float, s_idx: int) -> int:
        # Interlocking longitudinal bark fissures & peeling terracotta plates (no horizontal ring bands)
        ang = (2.0 * math.pi * s_idx) / 12.0
        n_plate = noise3(math.cos(ang) * 1.8, math.sin(ang) * 1.8, z_mid * 0.45, 707)
        plate_tongue = 1.15 * math.sin(ang * 3.0 + 0.4 * math.cos(r_idx * 0.35)) + 0.85 * n_plate
        ze = z_mid + plate_tongue
        if ze < 2.25:
            return 0
        if ze < 3.45:
            return 1
        if ze < 4.55:
            return 2
        return 3

    build_painterly_trunk_with_roots(
        "TrunkAndRoots",
        spine=main_spine,
        materials=[mat_bark_0, mat_bark_1, mat_bark_2, mat_bark_3],
        parent=root,
        sides=12,
        root_count=5,
        root_reach=0.78,
        root_height=0.74,
        root_lobes=5,
        root_flare=0.38,
        bark_jitter=0.065,
        seed=707,
        ring_mat_fn=_scots_bark_slot,
    )

    # Crooked upper terracotta limbs + 2 subtle compact gnarled lower branch-knuckles + forked twigs
    bm_limbs = bmesh.new()
    for s_idx, (z_st, ang, ln) in enumerate([(2.15, 2.35, 0.22), (3.05, -0.75, 0.20)]):
        tx, ty, tr = _interp_spine(main_spine, z_st)
        ca, sa = math.cos(ang), math.sin(ang)
        _append_pt_tube(
            bm_limbs,
            [
                (tx + ca * tr * 0.35, ty + sa * tr * 0.35, z_st, 0.058),
                (tx + ca * (tr + ln * 0.55), ty + sa * (tr + ln * 0.55), z_st + 0.06, 0.036),
                (tx + ca * (tr + ln), ty + sa * (tr + ln), z_st + 0.11, 0.018),
            ],
            sides=5,
            seed=710 + s_idx,
            mat_idx=1,
        )

    limbs = [
        [(0.32, 0.02, 4.10, 0.13), (-0.34, -0.38, 4.78, 0.095), (-0.98, -0.68, 5.22, 0.055)],
        [(0.52, 0.13, 4.95, 0.12), (0.14, 0.78, 5.75, 0.085), (-0.22, 1.28, 6.28, 0.048)],
        [(0.74, 0.22, 5.85, 0.105), (1.38, -0.30, 6.58, 0.072), (1.82, -0.62, 7.05, 0.042)],
        [(0.90, 0.28, 6.75, 0.092), (0.34, -0.32, 7.45, 0.062), (-0.16, -0.46, 7.88, 0.038)],
        [(0.60, 0.18, 5.30, 0.095), (1.18, 0.68, 6.02, 0.065), (1.58, 1.02, 6.48, 0.036)],
        [(0.96, 0.30, 7.35, 0.080), (1.38, 0.54, 7.85, 0.052), (1.58, 0.64, 8.15, 0.030)],
    ]
    for l_idx, l_spine in enumerate(limbs):
        _append_pt_tube(bm_limbs, l_spine, sides=6, bark_jitter=0.06, seed=720 + l_idx, mat_idx=3)
        mx, my, mz, mr = l_spine[1]
        tx, ty, tz, _ = l_spine[2]
        dx, dy = tx - mx, ty - my
        perp_x, perp_y = -dy * 0.55, dx * 0.55
        _append_pt_tube(
            bm_limbs,
            [
                (mx, my, mz, mr * 0.72),
                (mx + dx * 0.45 + perp_x, my + dy * 0.45 + perp_y, mz + 0.28, mr * 0.45),
                (mx + dx * 0.85 + perp_x * 1.35, my + dy * 0.85 + perp_y * 1.35, tz + 0.16, 0.022),
            ],
            sides=5,
            seed=740 + l_idx,
            mat_idx=3,
        )
    finalize_bmesh_object(bm_limbs, "Branches", [mat_bark_0, mat_bark_1, mat_bark_2, mat_bark_3], parent=root, smooth=True)

    # 7 lush layered Miyazaki multi-cloud pine needle pads
    pad_centers = [
        ((-0.96, -0.66, 5.45), 1.30, 0.0),
        ((-0.20, 1.24, 6.48), 1.34, 1.2),
        ((1.76, -0.60, 7.22), 1.32, 2.3),
        ((1.52, 0.98, 6.66), 1.22, 0.7),
        ((-0.16, -0.44, 8.05), 1.28, 1.9),
        ((1.42, 0.58, 8.32), 1.24, 2.9),
        ((0.76, 0.22, 8.68), 1.54, 0.4),
    ]
    rng = random.Random(757)
    bm_canopy = bmesh.new()
    for p_idx, (p_ctr, p_rad, p_yaw) in enumerate(pad_centers):
        px, py, pz = p_ctr
        _append_painterly_frond_lobe(
            bm_canopy,
            center=(px, py, pz),
            forward_dir=(math.cos(p_yaw), math.sin(p_yaw), 0.06),
            length=p_rad * 1.54,
            width=p_rad * 1.40,
            thickness=p_rad * 0.72,
            droop_tip=0.05,
            arch_up=0.16,
            lumpiness=0.18,
            flat_bottom=0.34,
            scallop_amp=0.04,
            subdivisions=3,
            mat_idx=1 if p_idx < 4 else 2,
            seed=760 + p_idx * 10,
        )
        for s_idx in range(6):
            sa = p_yaw + (2.0 * math.pi * s_idx) / 6.0 + rng.uniform(-0.22, 0.22)
            sr = p_rad * rng.uniform(0.42, 0.62)
            sz_off = rng.uniform(-0.20, 0.24)
            _append_painterly_frond_lobe(
                bm_canopy,
                center=(px + math.cos(sa) * sr, py + math.sin(sa) * sr, pz + sz_off),
                forward_dir=(math.cos(sa), math.sin(sa), 0.08),
                length=p_rad * rng.uniform(0.92, 1.18),
                width=p_rad * rng.uniform(0.86, 1.12),
                thickness=p_rad * rng.uniform(0.50, 0.62),
                droop_tip=0.04,
                arch_up=0.12,
                lumpiness=0.18,
                flat_bottom=0.32,
                scallop_amp=0.04,
                subdivisions=2,
                mat_idx=0 if sz_off < -0.05 else (2 if p_idx < 4 else 3),
                seed=770 + p_idx * 13 + s_idx,
            )

    finalize_bmesh_object(bm_canopy, "CanopyClouds", needle_mats, parent=root, smooth=True)
    normalize_hierarchy_height_and_skirt(root, target_max_z=9.50, target_skirt_z=SKIRT_Z)
    return root


# ---------------------------------------------------------------------------
# 8. tree_birch_silver (8.5m twin-trunk Silver Birch)
# ---------------------------------------------------------------------------


def build_tree_birch_silver() -> bpy.types.Object:
    """8.5m twin-trunk Silver Birch: chalk-white bark with subtle horizontal
    charcoal lenticel flecks, sculpted shared roots, dark twigs, and silky leaf tresses.
    """
    root = create_empty("tree_birch_silver")
    mat_basal_dark = mat_hex("birch_bark_basal_dark", "#2B2826", roughness=0.90)
    mat_white = mat_hex("birch_bark_chalk_white", "#EDEBE3", roughness=0.72)
    mat_lenticel = mat_hex("birch_bark_lenticel_dark", "#262422", roughness=0.86)
    mat_twig = mat_hex("birch_twig_dark", "#46382E", roughness=0.84)
    leaf_mats = [
        mat_hex("birch_leaf_deep", "#548935", roughness=0.76),
        mat_hex("birch_leaf_emerald", "#75AC40", roughness=0.74),
        mat_hex("birch_leaf_golden", "#99C34B", roughness=0.71),
        mat_hex("birch_leaf_sunlit", "#BBD55B", roughness=0.69),
    ]

    def _make_birch_bark_slot(spine_pts: list[tuple[float, float, float, float]], seed_off: int):
        def _slot(r_idx: int, z_mid: float, s_idx: int) -> int:
            # Irregular dark fissured basal collar flaring unevenly up the trunk base
            collar_h = 0.34 + 0.28 * (0.5 + 0.5 * math.sin(s_idx * 2.1 + seed_off * 0.7))
            if z_mid < collar_h:
                return 0
            # Horizontal charcoal lenticels strictly on thin band rings (<0.10m tall, never vertical streaks)
            if 0 <= r_idx < len(spine_pts) - 1:
                dz = abs(spine_pts[r_idx + 1][2] - spine_pts[r_idx][2])
                if dz < 0.10 and ((s_idx * 5 + r_idx * 3 + seed_off) % 8) in (0, 1):
                    return 2
            return 1
        return _slot

    # Twin trunks diverging in both X and Y for balanced 3D silhouette
    trunk_a_spine = [
        (-0.04, 0.03, SKIRT_Z, 0.25),
        (-0.05, 0.03, 0.00, 0.22),
        (-0.08, 0.05, 0.26, 0.185),
        (-0.11, 0.07, 0.44, 0.168),
        (-0.13, 0.09, 0.62, 0.156),
        (-0.16, 0.11, 0.80, 0.148),
        (-0.22, 0.16, 1.28, 0.138),
        (-0.23, 0.17, 1.335, 0.136),  # thin 5.5cm lenticel band ring
        (-0.31, 0.24, 2.08, 0.123),
        (-0.32, 0.25, 2.135, 0.121),  # thin 5.5cm lenticel band ring
        (-0.39, 0.31, 2.96, 0.108),
        (-0.40, 0.32, 3.015, 0.106),  # thin 5.5cm lenticel band ring
        (-0.45, 0.34, 3.92, 0.091),
        (-0.46, 0.34, 3.975, 0.089),  # thin 5.5cm lenticel band ring
        (-0.48, 0.31, 5.02, 0.073),
        (-0.48, 0.30, 5.075, 0.071),  # thin 5.5cm lenticel band ring
        (-0.44, 0.23, 6.25, 0.050),
        (-0.34, 0.14, 7.55, 0.022),
    ]
    trunk_b_spine = [
        (0.05, -0.03, SKIRT_Z, 0.21),
        (0.06, -0.03, 0.00, 0.185),
        (0.10, -0.06, 0.26, 0.160),
        (0.14, -0.09, 0.45, 0.145),
        (0.17, -0.12, 0.64, 0.136),
        (0.28, -0.20, 1.28, 0.122),
        (0.29, -0.21, 1.335, 0.120),  # thin 5.5cm lenticel band ring
        (0.45, -0.33, 2.18, 0.106),
        (0.46, -0.34, 2.235, 0.104),  # thin 5.5cm lenticel band ring
        (0.59, -0.43, 3.12, 0.092),
        (0.60, -0.44, 3.175, 0.090),  # thin 5.5cm lenticel band ring
        (0.71, -0.46, 4.18, 0.076),
        (0.72, -0.45, 4.235, 0.074),  # thin 5.5cm lenticel band ring
        (0.78, -0.38, 5.45, 0.052),
        (0.74, -0.28, 6.50, 0.024),
    ]

    build_painterly_trunk_with_roots(
        "Trunk_TwinMain",
        spine=trunk_a_spine,
        materials=[mat_basal_dark, mat_white, mat_lenticel],
        parent=root,
        sides=12,
        root_count=4,
        root_reach=0.66,
        root_height=0.56,
        root_lobes=4,
        root_flare=0.36,
        bark_jitter=0.04,
        seed=808,
        ring_mat_fn=_make_birch_bark_slot(trunk_a_spine, seed_off=1),
        root_origin_xy=(0.0, 0.0),
    )
    build_painterly_trunk_with_roots(
        "Trunk_TwinSecondary",
        spine=trunk_b_spine,
        materials=[mat_basal_dark, mat_white, mat_lenticel],
        parent=root,
        sides=10,
        root_count=3,
        root_reach=0.56,
        root_height=0.50,
        root_lobes=3,
        root_flare=0.32,
        bark_jitter=0.04,
        seed=809,
        ring_mat_fn=_make_birch_bark_slot(trunk_b_spine, seed_off=4),
        root_origin_xy=(0.04, -0.02),
    )

    # Slender arching dark upper branches spanning balanced 3D XY volume
    bm_twigs = bmesh.new()
    branches = [
        [(-0.46, 0.34, 4.10, 0.055), (-1.05, 0.78, 5.05, 0.032), (-1.38, 1.05, 5.45, 0.014)],
        [(-0.48, 0.30, 5.20, 0.048), (-0.08, -0.68, 6.18, 0.026), (0.14, -1.08, 6.55, 0.012)],
        [(-0.44, 0.25, 5.90, 0.042), (-0.98, -0.38, 6.75, 0.024), (-1.22, -0.65, 7.05, 0.012)],
        [(-0.38, 0.18, 6.45, 0.036), (-0.12, 0.92, 7.28, 0.020), (0.04, 1.24, 7.52, 0.011)],
        [(0.68, -0.45, 3.70, 0.052), (1.28, -0.92, 4.55, 0.030), (1.62, -1.18, 4.88, 0.014)],
        [(0.74, -0.42, 4.75, 0.045), (0.58, 0.56, 5.65, 0.024), (0.48, 0.96, 5.95, 0.012)],
        [(0.78, -0.36, 5.25, 0.040), (1.32, 0.32, 6.08, 0.022), (1.56, 0.56, 6.32, 0.011)],
        [(0.74, -0.28, 5.85, 0.034), (0.28, -0.78, 6.62, 0.018), (0.08, -1.02, 6.84, 0.010)],
    ]
    for b_idx, b_spine in enumerate(branches):
        _append_pt_tube(bm_twigs, b_spine, sides=5, bark_jitter=0.03, seed=820 + b_idx, mat_idx=0)
    finalize_bmesh_object(bm_twigs, "Branches", [mat_twig], parent=root, smooth=True)

    # 18 cascading silky silver-birch foliage clouds (smooth high-subdiv soft clusters)
    clusters = [
        ((-1.36, 1.04, 5.50), 0.96, 2.5, 0),
        ((-0.88, 0.62, 6.35), 1.04, 2.1, 1),
        ((-0.36, 0.16, 7.62), 1.10, 0.8, 2),
        ((-0.30, 0.10, 8.15), 0.88, 1.8, 3),
        ((0.12, -1.06, 6.58), 0.94, 4.9, 1),
        ((-1.18, -0.62, 7.05), 0.90, 3.6, 2),
        ((0.02, 1.22, 7.50), 0.90, 1.4, 3),
        ((-0.20, 0.30, 6.95), 0.96, 0.3, 1),
        ((1.58, -1.14, 4.92), 0.94, 5.7, 0),
        ((1.02, -0.35, 5.88), 1.04, 0.2, 1),
        ((0.76, -0.18, 6.68), 0.98, 2.9, 2),
        ((0.48, 0.94, 5.98), 0.88, 1.1, 1),
        ((1.52, 0.54, 6.34), 0.88, 0.6, 2),
        ((0.10, -0.96, 6.84), 0.86, 4.4, 3),
        ((0.28, -0.05, 5.35), 0.88, 3.2, 0),
        ((0.68, -0.40, 4.42), 0.84, 5.2, 0),
        ((-0.46, 0.28, 4.78), 0.84, 2.7, 0),
        ((0.20, 0.42, 6.42), 0.88, 1.6, 2),
    ]
    rng = random.Random(858)
    bm_leaves = bmesh.new()
    for c_idx, (loc, rad, yaw, m_base) in enumerate(clusters):
        lx, ly, lz = loc
        for sub_i in range(4):
            ang = yaw + sub_i * 1.57 + rng.uniform(-0.22, 0.22)
            off = rad * (0.28 if sub_i > 0 else 0.06)
            sz = lz + (0.14 if sub_i == 0 else rng.uniform(-0.20, 0.08))
            _append_painterly_frond_lobe(
                bm_leaves,
                center=(lx + math.cos(ang) * off, ly + math.sin(ang) * off, sz),
                forward_dir=(math.cos(ang), math.sin(ang), -0.10),
                length=rad * rng.uniform(0.92, 1.15),
                width=rad * rng.uniform(0.84, 1.04),
                thickness=rad * rng.uniform(0.58, 0.74),
                droop_tip=0.12 * rad,
                arch_up=0.06 * rad,
                lumpiness=0.14,
                flat_bottom=0.18,
                scallop_amp=0.03,
                subdivisions=3 if sub_i < 2 else 2,
                mat_idx=min(3, m_base + (1 if sub_i >= 2 and sz > 6.0 else 0)),
                seed=860 + c_idx * 7 + sub_i,
            )

    finalize_bmesh_object(bm_leaves, "FoliageClusters", leaf_mats, parent=root, smooth=True)
    normalize_hierarchy_height_and_skirt(root, target_max_z=8.50, target_skirt_z=SKIRT_Z)
    return root


# ---------------------------------------------------------------------------
# 9. bush_juniper_cluster (1.6m spreading multi-lobe alpine juniper & shrub)
# ---------------------------------------------------------------------------


def build_bush_juniper_cluster() -> bpy.types.Object:
    """1.6m spreading compound alpine juniper mound with gnarled hidden stems,
    organic billowing evergreen bough clusters resting cleanly on soil, and subtle slate berries.
    """
    root = create_empty("bush_juniper_cluster")
    mat_stem = mat_hex("juniper_wood_stem", "#544134", roughness=0.88)
    mat_turf = mat_hex("juniper_root_soil", "#382F26", roughness=0.92)
    juniper_mats = [
        mat_hex("juniper_deep_green", "#21442F", roughness=0.81),
        mat_hex("juniper_alpine_olive", "#2F5D3D", roughness=0.78),
        mat_hex("juniper_blue_sage", "#3C7154", roughness=0.75),
        mat_hex("juniper_sun_tip", "#4B8160", roughness=0.73),
    ]
    mat_berry = mat_hex("juniper_slate_berry", "#3F536E", roughness=0.58)

    # Tight subsurface root plug nestled cleanly inside central clump (zero visible saucer)
    bm_turf = bmesh.new()
    bmesh.ops.create_icosphere(bm_turf, subdivisions=2, radius=1.0)
    for v in bm_turf.verts:
        p = v.co
        n = noise3(p.x * 1.8, p.y * 1.8, p.z * 1.8, 901)
        w = 1.0 + n * 0.12
        wx = p.x * 0.13 * w
        wy = p.y * 0.12 * w
        wz = (p.z * 0.025) if p.z >= 0.0 else max(SKIRT_Z, p.z * abs(SKIRT_Z))
        v.co = Vector((wx, wy, wz))
    finalize_bmesh_object(bm_turf, "RootstockSkirt", [mat_turf], parent=root, smooth=True)

    # 7 gnarled low prostrate juniper stems tucked inside foliage pillows
    bm_stems = bmesh.new()
    for s_idx in range(7):
        ang = s_idx * (2.0 * math.pi / 7.0) + 0.18
        ca, sa = math.cos(ang), math.sin(ang)
        stem_spine = [
            (0.0, 0.0, SKIRT_Z * 0.72, 0.058),
            (ca * 0.10, sa * 0.10, 0.06, 0.042),
            (ca * 0.28, sa * 0.28, 0.14, 0.028),
            (ca * 0.44, sa * 0.44, 0.20, 0.015),
        ]
        _append_pt_tube(bm_stems, stem_spine, sides=5, bark_jitter=0.05, seed=910 + s_idx, mat_idx=0)
    finalize_bmesh_object(bm_stems, "WoodyStems", [mat_stem], parent=root, smooth=True)

    # Compound multi-puff billowing juniper foliage mound (zero smooth lotus petals)
    rng = random.Random(939)
    bm_fol = bmesh.new()
    for f_idx in range(10):
        ang = f_idx * (2.0 * math.pi / 10.0) + rng.uniform(-0.24, 0.24)
        ca, sa = math.cos(ang), math.sin(ang)
        px_dir, py_dir = -sa, ca
        reach = rng.uniform(0.24, 0.40)
        cx, cy = ca * reach, sa * reach
        cz = rng.uniform(0.11, 0.18)
        pitch = rng.uniform(0.04, 0.18)
        _append_painterly_frond_lobe(
            bm_fol,
            center=(cx, cy, cz),
            forward_dir=(ca * math.cos(pitch), sa * math.cos(pitch), math.sin(pitch)),
            length=rng.uniform(0.42, 0.56),
            width=rng.uniform(0.36, 0.46),
            thickness=rng.uniform(0.22, 0.30),
            droop_tip=rng.uniform(0.02, 0.06),
            arch_up=0.07,
            lumpiness=0.23,
            flat_bottom=0.24,
            scallop_amp=0.06,
            subdivisions=3,
            mat_idx=f_idx % 2,
            seed=930 + f_idx,
        )
        # 2 layered child conifer billows around each spreading bough
        for k_sub in range(2):
            side_sign = -1.0 if k_sub == 0 else 1.0
            s_ang = ang + side_sign * rng.uniform(0.25, 0.50)
            sca, ssa = math.cos(s_ang), math.sin(s_ang)
            off_fwd = rng.uniform(0.06, 0.22)
            off_lat = side_sign * rng.uniform(0.10, 0.18)
            _append_painterly_frond_lobe(
                bm_fol,
                center=(cx + ca * off_fwd + px_dir * off_lat, cy + sa * off_fwd + py_dir * off_lat, cz + rng.uniform(0.00, 0.10)),
                forward_dir=(sca * math.cos(pitch + 0.08), ssa * math.cos(pitch + 0.08), math.sin(pitch + 0.08)),
                length=rng.uniform(0.26, 0.38),
                width=rng.uniform(0.24, 0.34),
                thickness=rng.uniform(0.16, 0.24),
                droop_tip=0.03,
                arch_up=0.05,
                lumpiness=0.22,
                flat_bottom=0.22,
                scallop_amp=0.06,
                subdivisions=2,
                mat_idx=(f_idx + k_sub) % 3,
                seed=945 + f_idx * 3 + k_sub,
            )

    berry_anchors: list[tuple[float, float, float]] = []
    # Asymmetrical mounding mid & crest cushions (skewed slightly off-center for organic flow)
    for c_idx in range(8):
        ang = c_idx * GOLDEN_ANGLE + 0.4
        ca, sa = math.cos(ang), math.sin(ang)
        reach = rng.uniform(0.06, 0.26)
        pitch = rng.uniform(0.18, 0.48)
        cx = 0.06 + ca * reach
        cy = -0.04 + sa * reach
        cz = rng.uniform(0.28, 0.56)
        th = rng.uniform(0.22, 0.32)
        _append_painterly_frond_lobe(
            bm_fol,
            center=(cx, cy, cz),
            forward_dir=(ca * math.cos(pitch), sa * math.cos(pitch), math.sin(pitch)),
            length=rng.uniform(0.36, 0.50),
            width=rng.uniform(0.32, 0.44),
            thickness=th,
            droop_tip=0.02,
            arch_up=0.06,
            lumpiness=0.23,
            flat_bottom=0.22,
            scallop_amp=0.06,
            subdivisions=3,
            mat_idx=2 if c_idx < 4 else 3,
            seed=970 + c_idx * 4,
        )
        # Upper companion tuft
        _append_painterly_frond_lobe(
            bm_fol,
            center=(cx + ca * 0.12, cy + sa * 0.12, cz + rng.uniform(0.06, 0.16)),
            forward_dir=(ca * math.cos(pitch + 0.12), sa * math.cos(pitch + 0.12), math.sin(pitch + 0.12)),
            length=rng.uniform(0.24, 0.34),
            width=rng.uniform(0.22, 0.32),
            thickness=rng.uniform(0.18, 0.26),
            droop_tip=0.02,
            arch_up=0.04,
            lumpiness=0.22,
            flat_bottom=0.20,
            scallop_amp=0.05,
            subdivisions=2,
            mat_idx=3 if cz > 0.42 else 2,
            seed=990 + c_idx * 4 + 1,
        )
        if c_idx in (1, 3, 4, 6):
            berry_anchors.append((cx + ca * 0.10, cy + sa * 0.10, cz + th * 0.30))
            if c_idx in (3, 6):
                berry_anchors.append((cx + ca * 0.14 - sa * 0.04, cy + sa * 0.14 + ca * 0.04, cz + th * 0.28))

    finalize_bmesh_object(bm_fol, "JuniperSprays", juniper_mats, parent=root, smooth=True)

    # Small dusty slate-blue juniper berry accents nestled organically among sprays
    bm_berries = bmesh.new()
    for bx, by, bz in berry_anchors:
        res = bmesh.ops.create_icosphere(bm_berries, subdivisions=1, radius=0.015)
        bmesh.ops.translate(bm_berries, vec=Vector((bx, by, bz)), verts=res["verts"])
    finalize_bmesh_object(bm_berries, "JuniperBerries", [mat_berry], parent=root, smooth=True)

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
