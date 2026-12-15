"""Artisanal Low-Poly 3D Builder for Swiss RhB G 4/5 Steam Locomotive & Tender.

Builds and exports two hero rolling-stock assets:
  1. ``loco_steam_rhb``  -> ``models/glb/loco_steam_rhb.glb``  & ``models/blend/loco_steam_rhb.blend``
  2. ``tender_coal_rhb`` -> ``models/glb/tender_coal_rhb.glb`` & ``models/blend/tender_coal_rhb.blend``

Coordinate convention (Blender metric before glTF Y-up export):
  - +X is forward along track
  -  Y is left (+Y) / right (-Y), meter-gauge rails at y = ±0.52 m
  - +Z is up, z = 0.0 is exact bottom of wheel tread resting on rail head
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import bpy
import bmesh
from mathutils import Euler, Vector

MODELS_DIR = Path(__file__).resolve().parents[1]
if str(MODELS_DIR) not in sys.path:
    sys.path.insert(0, str(MODELS_DIR))

import bpy_core as core


# ---------------------------------------------------------------------------
# Color & Composite BMesh Helpers
# ---------------------------------------------------------------------------


def srgb_hex(hex_str: str) -> tuple[float, float, float]:
    """Convert an sRGB hex string (e.g. '#B82924') to Blender scene-linear RGB."""
    h = hex_str.lstrip("#")
    sr = int(h[0:2], 16) / 255.0
    sg = int(h[2:4], 16) / 255.0
    sb = int(h[4:6], 16) / 255.0

    def _to_lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return (_to_lin(sr), _to_lin(sg), _to_lin(sb))


def create_palette() -> dict[str, bpy.types.Material]:
    """Create shared PBR Principled BSDF materials for RhB G 4/5 locomotive & tender."""
    mats = {
        "crimson": core.make_material(
            "Mat_RhB_Crimson",
            srgb_hex("#B82924"),
            roughness=0.42,
            metallic=0.06,
        ),
        "crimson_dark": core.make_material(
            "Mat_RhB_CrimsonDark",
            srgb_hex("#7E1916"),
            roughness=0.48,
            metallic=0.08,
        ),
        "smokebox": core.make_material(
            "Mat_RhB_SmokeboxIron",
            srgb_hex("#1E2227"),
            roughness=0.62,
            metallic=0.38,
        ),
        "roof_iron": core.make_material(
            "Mat_RhB_RoofCharcoal",
            srgb_hex("#272C33"),
            roughness=0.58,
            metallic=0.32,
        ),
        "cast_iron": core.make_material(
            "Mat_RhB_CastIron",
            srgb_hex("#16191D"),
            roughness=0.68,
            metallic=0.45,
        ),
        "steel_polished": core.make_material(
            "Mat_RhB_PolishedSteel",
            srgb_hex("#CED6DF"),
            roughness=0.20,
            metallic=0.92,
        ),
        "steel_brushed": core.make_material(
            "Mat_RhB_BrushedSteel",
            srgb_hex("#7C8590"),
            roughness=0.34,
            metallic=0.84,
        ),
        "brass": core.make_material(
            "Mat_RhB_Brass",
            srgb_hex("#C99A3B"),
            roughness=0.28,
            metallic=0.82,
        ),
        "copper": core.make_material(
            "Mat_RhB_Copper",
            srgb_hex("#C96B41"),
            roughness=0.30,
            metallic=0.85,
        ),
        "cream": core.make_material(
            "Mat_RhB_Cream",
            srgb_hex("#F2E8D5"),
            roughness=0.44,
            metallic=0.0,
        ),
        "cab_wood": core.make_material(
            "Mat_RhB_CabWood",
            srgb_hex("#5A3923"),
            roughness=0.70,
            metallic=0.0,
        ),
        "coal": core.make_material(
            "Mat_RhB_AnthraciteCoal",
            srgb_hex("#131519"),
            roughness=0.36,
            metallic=0.18,
        ),
        "headlamp_glow": core.make_material(
            "Mat_RhB_HeadlampLens",
            srgb_hex("#FFF4D2"),
            roughness=0.10,
            metallic=0.0,
            emission_color=srgb_hex("#FFE49E"),
            emission_strength=6.5,
        ),
        "firebox_glow": core.make_material(
            "Mat_RhB_FireboxGlow",
            srgb_hex("#FF6E1A"),
            roughness=0.35,
            metallic=0.0,
            emission_color=srgb_hex("#FF6A14"),
            emission_strength=4.5,
        ),
        "ember_bed": core.make_material(
            "Mat_RhB_EmberCore",
            srgb_hex("#FF9E38"),
            roughness=0.40,
            metallic=0.0,
            emission_color=srgb_hex("#FF8524"),
            emission_strength=4.5,
        ),
        "taillight_glow": core.make_material(
            "Mat_RhB_TaillightRed",
            srgb_hex("#FF241C"),
            roughness=0.12,
            metallic=0.0,
            emission_color=srgb_hex("#FF1C14"),
            emission_strength=5.5,
        ),
        "glass": core.make_material(
            "Mat_RhB_CabGlass",
            srgb_hex("#DCEAF5"),
            roughness=0.10,
            metallic=0.05,
            emission_color=srgb_hex("#FFA44A"),
            emission_strength=0.45,
            alpha=0.38,
        ),
    }
    for mat in mats.values():
        if mat.use_nodes and mat.node_tree:
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf:
                em_s = bsdf.inputs["Emission Strength"].default_value if "Emission Strength" in bsdf.inputs else 0.0
                if em_s > 1.0 and "Emission Color" in bsdf.inputs:
                    ec = bsdf.inputs["Emission Color"].default_value
                    mat.diffuse_color = (min(1.0, ec[0] * 1.25), min(1.0, ec[1] * 1.25), min(1.0, ec[2] * 1.25), 1.0)
                else:
                    bc = bsdf.inputs["Base Color"].default_value
                    mat.diffuse_color = (bc[0], bc[1], bc[2], bc[3])
                mat.metallic = bsdf.inputs["Metallic"].default_value
                mat.roughness = bsdf.inputs["Roughness"].default_value
    return mats


class PartCollector:
    """Accumulates (bmesh, Material) sub-parts and bakes a single multi-material Mesh object."""

    def __init__(self) -> None:
        self.parts: list[tuple[bmesh.types.BMesh, bpy.types.Material]] = []

    def add_bm(self, bm: bmesh.types.BMesh, mat: bpy.types.Material) -> None:
        self.parts.append((bm, mat))

    def add_box(
        self,
        size: tuple[float, float, float],
        center: tuple[float, float, float],
        mat: bpy.types.Material,
        rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
        bevel: float = 0.008,
    ) -> None:
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
        if bevel > 0.0:
            bmesh.ops.bevel(
                bm,
                geom=list(bm.edges),
                offset=min(bevel, min(size) * 0.22),
                segments=1,
                affect="EDGES",
            )
        if any(abs(a) > 1e-6 for a in rotation):
            rot = Euler(rotation, "XYZ").to_matrix()
            bmesh.ops.rotate(bm, cent=Vector((0.0, 0.0, 0.0)), matrix=rot, verts=bm.verts)
        bmesh.ops.translate(bm, vec=Vector(center), verts=bm.verts)
        self.add_bm(bm, mat)

    def add_cyl(
        self,
        radius: float,
        depth: float,
        center: tuple[float, float, float],
        mat: bpy.types.Material,
        axis: str = "Z",
        segments: int = 20,
        rotation: tuple[float, float, float] | None = None,
        bevel: float = 0.005,
        radius2: float | None = None,
        cap_ends: bool = True,
    ) -> None:
        r2 = radius if radius2 is None else radius2
        bm = bmesh.new()
        bmesh.ops.create_cone(
            bm,
            cap_ends=cap_ends,
            cap_tris=False,
            segments=segments,
            radius1=radius,
            radius2=r2,
            depth=depth,
        )
        if bevel > 0.0 and cap_ends:
            cap_edges = [e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-4]
            if cap_edges:
                bmesh.ops.bevel(
                    bm,
                    geom=cap_edges,
                    offset=min(bevel, min(radius, r2) * 0.24, depth * 0.24),
                    segments=1,
                    affect="EDGES",
                )
        if rotation is not None:
            rot = Euler(rotation, "XYZ").to_matrix()
            bmesh.ops.rotate(bm, cent=Vector((0.0, 0.0, 0.0)), matrix=rot, verts=bm.verts)
        elif axis == "X":
            rot = Euler((0.0, math.pi * 0.5, 0.0), "XYZ").to_matrix()
            bmesh.ops.rotate(bm, cent=Vector((0.0, 0.0, 0.0)), matrix=rot, verts=bm.verts)
        elif axis == "Y":
            rot = Euler((-math.pi * 0.5, 0.0, 0.0), "XYZ").to_matrix()
            bmesh.ops.rotate(bm, cent=Vector((0.0, 0.0, 0.0)), matrix=rot, verts=bm.verts)
        bmesh.ops.translate(bm, vec=Vector(center), verts=bm.verts)
        self.add_bm(bm, mat)

    def add_lathe(
        self,
        profile_ra: list[tuple[float, float]],
        center: tuple[float, float, float],
        mat: bpy.types.Material,
        axis: str = "Z",
        segments: int = 24,
        cap_start: bool = True,
        cap_end: bool = True,
        closed_profile: bool = False,
    ) -> None:
        """Revolve (radius, axial_coord) profile points around local X, Y, or Z axis.

        When ``closed_profile=True``, the last profile ring wraps back to the first ring
        to form an open-centered watertight annular ring (e.g., railway wheel tires!).
        """
        bm = bmesh.new()
        rings: list[list[bmesh.types.BMVert]] = []
        for r, axial in profile_ra:
            ring: list[bmesh.types.BMVert] = []
            rr = max(r, 1e-5)
            for i in range(segments):
                ang = (2.0 * math.pi * i) / segments
                ca = math.cos(ang)
                sa = math.sin(ang)
                if axis == "Z":
                    co = Vector((rr * ca, rr * sa, axial))
                elif axis == "Y":
                    # i = segments * 3/4 -> ang = 3*pi/2 -> sa = -1, ca = 0 -> exact bottom -R!
                    co = Vector((rr * ca, axial, rr * sa))
                else:  # axis == "X"
                    co = Vector((axial, rr * ca, rr * sa))
                ring.append(bm.verts.new(co))
            rings.append(ring)

        num_links = len(rings) if closed_profile else (len(rings) - 1)
        for r_idx in range(num_links):
            r0 = rings[r_idx]
            r1 = rings[(r_idx + 1) % len(rings)]
            for i in range(segments):
                ni = (i + 1) % segments
                bm.faces.new([r0[i], r0[ni], r1[ni], r1[i]])

        if not closed_profile:
            if cap_start and len(rings) >= 1 and profile_ra[0][0] > 1e-4:
                bm.faces.new(list(reversed(rings[0])))
            if cap_end and len(rings) >= 1 and profile_ra[-1][0] > 1e-4:
                bm.faces.new(rings[-1])

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bmesh.ops.translate(bm, vec=Vector(center), verts=bm.verts)
        self.add_bm(bm, mat)

    def add_pipe(
        self,
        points: list[tuple[float, float, float]],
        radius: float,
        mat: bpy.types.Material,
        segments: int = 10,
        cap_ends: bool = True,
    ) -> None:
        """Sweep a circular cross-section cleanly along a 3D polyline."""
        if len(points) < 2:
            return
        bm = bmesh.new()
        pts = [Vector(p) for p in points]
        rings: list[list[bmesh.types.BMVert]] = []

        prev_up = Vector((0.0, 0.0, 1.0))
        for idx, p in enumerate(pts):
            if idx == 0:
                tangent = (pts[1] - pts[0]).normalized()
            elif idx == len(pts) - 1:
                tangent = (pts[-1] - pts[-2]).normalized()
            else:
                t1 = (pts[idx] - pts[idx - 1]).normalized()
                t2 = (pts[idx + 1] - pts[idx]).normalized()
                tangent = (t1 + t2).normalized()
                if tangent.length < 1e-5:
                    tangent = t1

            up = prev_up - tangent * prev_up.dot(tangent)
            if up.length < 1e-4:
                alt = Vector((0.0, 1.0, 0.0)) if abs(tangent.y) < 0.9 else Vector((1.0, 0.0, 0.0))
                up = alt - tangent * alt.dot(tangent)
            up.normalize()
            prev_up = up
            side = tangent.cross(up).normalized()

            ring = []
            for s in range(segments):
                ang = (2.0 * math.pi * s) / segments
                offset = (side * math.cos(ang) + up * math.sin(ang)) * radius
                ring.append(bm.verts.new(p + offset))
            rings.append(ring)

        for r_idx in range(len(rings) - 1):
            r0 = rings[r_idx]
            r1 = rings[r_idx + 1]
            for s in range(segments):
                ns = (s + 1) % segments
                bm.faces.new([r0[s], r0[ns], r1[ns], r1[s]])

        if cap_ends:
            bm.faces.new(list(reversed(rings[0])))
            bm.faces.new(rings[-1])

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        self.add_bm(bm, mat)

    def build(
        self,
        name: str,
        location: tuple[float, float, float] = (0.0, 0.0, 0.0),
        parent: bpy.types.Object | None = None,
        smooth: bool = False,
    ) -> bpy.types.Object:
        """Merge all collected sub-bmeshes into a single multi-material Blender Mesh Object."""
        merged = bmesh.new()
        materials: list[bpy.types.Material] = []
        mat_to_slot: dict[str, int] = {}

        for bm_part, mat in self.parts:
            if mat.name not in mat_to_slot:
                mat_to_slot[mat.name] = len(materials)
                materials.append(mat)
            slot = mat_to_slot[mat.name]

            bmesh.ops.recalc_face_normals(bm_part, faces=bm_part.faces)
            vmap: dict[int, bmesh.types.BMVert] = {}
            for v in bm_part.verts:
                vmap[v.index] = merged.verts.new(v.co)
            for f in bm_part.faces:
                try:
                    nf = merged.faces.new([vmap[v.index] for v in f.verts])
                    nf.material_index = slot
                except ValueError:
                    pass
            bm_part.free()

        self.parts.clear()
        bmesh.ops.recalc_face_normals(merged, faces=merged.faces)

        mesh = bpy.data.meshes.new(f"{name}_mesh")
        for m in materials:
            mesh.materials.append(m)
        merged.to_mesh(mesh)
        merged.free()

        obj = bpy.data.objects.new(name, mesh)
        obj.location = location
        bpy.context.collection.objects.link(obj)
        if parent is not None:
            obj.parent = parent
        core.set_shading(obj, smooth=smooth)
        return obj


# ---------------------------------------------------------------------------
# Reusable Artisanal Sub-Assemblies (Open Spoked Wheels, Buffers, Lanterns)
# ---------------------------------------------------------------------------


def build_spoked_wheel_axle(
    name: str,
    ax_x: float,
    radius: float,
    num_spokes: int,
    pal: dict[str, bpy.types.Material],
    parent: bpy.types.Object,
    has_counterweight: bool = False,
    crank_radius: float = 0.0,
    crank_pin_outer_y: float = 0.68,
) -> bpy.types.Object:
    """Build a complete open-spoked railway wheelset centered at (ax_x, 0.0, radius).

    All mesh vertices live in local space around (0, 0, 0) with rotation_euler=(0,0,0),
    so rotating the object around its local Y axle (or glTF Z axle) visibly spins
    the spokes, crankpins, and crescent counterweights without wobble.
    Segments=32 guarantees bottom tread vertices lie at exact local z = -radius (world z = 0.0)
    right over the meter-gauge rails at y = ±0.52 m.
    """
    pc = PartCollector()

    # Central steel axle shaft spanning between left and right wheel hubs
    axle_rad = 0.074 if radius >= 0.55 else (0.060 if radius >= 0.40 else 0.050)
    pc.add_cyl(
        radius=axle_rad,
        depth=1.18,
        center=(0.0, 0.0, 0.0),
        mat=pal["cast_iron"],
        axis="Y",
        segments=16,
        bevel=0.006,
    )

    flange_r = radius + 0.018
    rim_outer_r = radius - 0.038
    rim_inner_r = radius - 0.088 if radius >= 0.50 else radius - 0.066
    hub_r = 0.155 if radius >= 0.55 else (0.122 if radius >= 0.40 else 0.102)
    spoke_thick = 0.036 if radius >= 0.55 else 0.028
    spoke_depth_y = 0.050 if radius >= 0.55 else 0.040

    for side in (-1.0, 1.0):
        # Closed annular tire & flange cross-section along Y (rail head center at |y| = 0.520)
        # Completely open in the center so all radial spokes & counterweights show clearly!
        tire_loop = [
            (rim_outer_r, side * 0.454),
            (rim_outer_r, side * 0.576),
            (radius - 0.005, side * 0.576),
            (radius, side * 0.570),
            (radius, side * 0.520),  # Exact rail-head centerline at radius -> world z = 0.000!
            (radius, side * 0.474),
            (flange_r, side * 0.463),
            (flange_r - 0.005, side * 0.454),
        ]
        pc.add_lathe(
            profile_ra=tire_loop,
            center=(0.0, 0.0, 0.0),
            mat=pal["steel_polished"],
            axis="Y",
            segments=32,
            closed_profile=True,
        )

        # Open annular cast-iron inner wheel rim ring (between rim_inner_r and rim_outer_r)
        rim_loop = [
            (rim_inner_r, side * 0.476),
            (rim_inner_r, side * 0.568),
            (rim_outer_r + 0.002, side * 0.568),
            (rim_outer_r + 0.002, side * 0.476),
        ]
        pc.add_lathe(
            profile_ra=rim_loop,
            center=(0.0, 0.0, 0.0),
            mat=pal["cast_iron"],
            axis="Y",
            segments=32,
            closed_profile=True,
        )

        # Sculpted wheel hub + crimson center cap
        pc.add_cyl(
            radius=hub_r,
            depth=0.122,
            center=(0.0, side * 0.524, 0.0),
            mat=pal["cast_iron"],
            axis="Y",
            segments=18,
            bevel=0.008,
        )
        pc.add_cyl(
            radius=hub_r * 0.58,
            depth=0.024,
            center=(0.0, side * 0.590, 0.0),
            mat=pal["crimson"],
            axis="Y",
            segments=16,
            bevel=0.005,
        )

        # Radial spokes around 360 deg in X-Z plane
        spoke_r_start = hub_r * 0.80
        spoke_r_end = rim_inner_r + 0.014
        spoke_len = spoke_r_end - spoke_r_start
        spoke_mid = 0.5 * (spoke_r_start + spoke_r_end)
        for k in range(num_spokes):
            ang = (2.0 * math.pi * k) / num_spokes
            cx = spoke_mid * math.cos(ang)
            cz = spoke_mid * math.sin(ang)
            rot_y = (math.pi * 0.5) - ang
            pc.add_box(
                size=(spoke_thick, spoke_depth_y, spoke_len),
                center=(cx, side * 0.522, cz),
                mat=pal["cast_iron"],
                rotation=(0.0, rot_y, 0.0),
                bevel=0.005,
            )

        # Crescent counterweight opposite crankpin (crankpin at -Z, crescent centered at +Z)
        if has_counterweight:
            cw_segs = 12
            ang_start = math.radians(24.0)
            ang_end = math.radians(156.0)
            bm_cw = bmesh.new()
            cy0 = min(side * 0.478, side * 0.568)
            cy1 = max(side * 0.478, side * 0.568)
            cw_outer = rim_inner_r + 0.012
            cw_rings = []
            for idx in range(cw_segs + 1):
                t = idx / cw_segs
                ang = ang_start + (ang_end - ang_start) * t
                crescent_depth = math.sin(math.pi * t) ** 0.78
                cw_inner = cw_outer - crescent_depth * (cw_outer - hub_r * 1.48)
                ca, sa = math.cos(ang), math.sin(ang)
                vi0 = bm_cw.verts.new(Vector((cw_inner * ca, cy0, cw_inner * sa)))
                vo0 = bm_cw.verts.new(Vector((cw_outer * ca, cy0, cw_outer * sa)))
                vo1 = bm_cw.verts.new(Vector((cw_outer * ca, cy1, cw_outer * sa)))
                vi1 = bm_cw.verts.new(Vector((cw_inner * ca, cy1, cw_inner * sa)))
                cw_rings.append((vi0, vo0, vo1, vi1))
            for idx in range(cw_segs):
                a0, a1, a2, a3 = cw_rings[idx]
                b0, b1, b2, b3 = cw_rings[idx + 1]
                bm_cw.faces.new([a0, b0, b1, a1])
                bm_cw.faces.new([a1, b1, b2, a2])
                bm_cw.faces.new([a2, b2, b3, a3])
                bm_cw.faces.new([a3, b3, b0, a0])
            s0, s1, s2, s3 = cw_rings[0]
            e0, e1, e2, e3 = cw_rings[-1]
            bm_cw.faces.new([s0, s1, s2, s3])
            bm_cw.faces.new([e3, e2, e1, e0])
            bmesh.ops.recalc_face_normals(bm_cw, faces=bm_cw.faces)
            pc.add_bm(bm_cw, pal["cast_iron"])

        # Eccentric crank boss & polished steel crankpin at (0, side*y, -crank_radius)
        if crank_radius > 0.0:
            pc.add_box(
                size=(0.16, 0.10, crank_radius + 0.07),
                center=(0.0, side * 0.542, -crank_radius * 0.5),
                mat=pal["cast_iron"],
                bevel=0.012,
            )
            pc.add_cyl(
                radius=0.086,
                depth=0.112,
                center=(0.0, side * 0.546, -crank_radius),
                mat=pal["cast_iron"],
                axis="Y",
                segments=16,
                bevel=0.008,
            )
            pin_len = crank_pin_outer_y - 0.57
            pc.add_cyl(
                radius=0.048,
                depth=pin_len,
                center=(0.0, side * (0.57 + pin_len * 0.5), -crank_radius),
                mat=pal["steel_polished"],
                axis="Y",
                segments=14,
                bevel=0.005,
            )
            pc.add_cyl(
                radius=0.056,
                depth=0.018,
                center=(0.0, side * (crank_pin_outer_y + 0.009), -crank_radius),
                mat=pal["brass"],
                axis="Y",
                segments=14,
                bevel=0.004,
            )

    return pc.build(name=name, location=(ax_x, 0.0, radius), parent=parent, smooth=False)


def add_buffer_and_coupler_set(
    pc: PartCollector,
    beam_face_x: float,
    direction_x: float,
    buffer_reach: float,
    pal: dict[str, bpy.types.Material],
) -> None:
    """Add twin spring buffers at y = ±0.65, z = 0.95 plus central coupler hook & shackle.

    Buffer heads project to exact ``beam_face_x + direction_x * buffer_reach``, while the
    central coupler hook stays recessed inside ``buffer_reach`` so total vehicle length is exact.
    """
    d = direction_x
    housing_len = buffer_reach * 0.55
    plunger_len = buffer_reach * 0.33
    head_thick = buffer_reach * 0.12

    for side in (-1.0, 1.0):
        by = side * 0.65
        bz = 0.95
        pc.add_box(
            size=(0.024, 0.24, 0.24),
            center=(beam_face_x + d * 0.012, by, bz),
            mat=pal["smokebox"],
            bevel=0.005,
        )
        r_base = 0.105
        r_neck = 0.072
        pc.add_cyl(
            radius=r_base if d > 0 else r_neck,
            radius2=r_neck if d > 0 else r_base,
            depth=housing_len,
            center=(beam_face_x + d * (0.016 + housing_len * 0.5), by, bz),
            mat=pal["smokebox"],
            axis="X",
            segments=16,
            bevel=0.005,
        )
        plunger_cx = beam_face_x + d * (0.016 + housing_len + plunger_len * 0.5)
        pc.add_cyl(
            radius=0.052,
            depth=plunger_len,
            center=(plunger_cx, by, bz),
            mat=pal["steel_polished"],
            axis="X",
            segments=14,
            bevel=0.003,
        )
        head_x0 = beam_face_x + d * (buffer_reach - head_thick)
        head_x1 = beam_face_x + d * buffer_reach
        prof = [
            (0.06, head_x0),
            (0.175, head_x0 + d * head_thick * 0.28),
            (0.175, head_x0 + d * head_thick * 0.70),
            (0.08, head_x1),
            (0.001, head_x1),
        ]
        if d < 0:
            prof = list(reversed(prof))
        pc.add_lathe(
            profile_ra=prof,
            center=(0.0, by, bz),
            mat=pal["steel_brushed"],
            axis="X",
            segments=18,
        )

    # Central drawbar socket, coupler hook, and screw-link shackle scaled cleanly within buffer_reach
    hk = min(buffer_reach * 0.84, 0.30)
    pc.add_box(
        size=(0.04, 0.22, 0.20),
        center=(beam_face_x + d * 0.02, 0.0, 0.92),
        mat=pal["smokebox"],
        bevel=0.006,
    )
    pc.add_box(
        size=(hk * 0.58, 0.052, 0.105),
        center=(beam_face_x + d * (hk * 0.32), 0.0, 0.92),
        mat=pal["steel_brushed"],
        bevel=0.006,
    )
    hook_pts = [
        (beam_face_x + d * (hk * 0.55), 0.0, 0.92),
        (beam_face_x + d * (hk * 0.85), 0.0, 0.94),
        (beam_face_x + d * (hk * 0.96), 0.0, 1.00),
        (beam_face_x + d * (hk * 0.80), 0.0, 1.05),
        (beam_face_x + d * (hk * 0.62), 0.0, 1.02),
    ]
    pc.add_pipe(hook_pts, radius=0.022, mat=pal["steel_brushed"], segments=8)
    shackle_pts = [
        (beam_face_x + d * (hk * 0.58), -0.052, 0.90),
        (beam_face_x + d * (hk * 0.72), -0.058, 0.75),
        (beam_face_x + d * (hk * 0.76), 0.0, 0.71),
        (beam_face_x + d * (hk * 0.72), 0.058, 0.75),
        (beam_face_x + d * (hk * 0.58), 0.052, 0.90),
    ]
    pc.add_pipe(shackle_pts, radius=0.015, mat=pal["steel_polished"], segments=8)


def add_swiss_lantern(
    pc: PartCollector,
    center: tuple[float, float, float],
    direction_x: float,
    scale: float,
    body_mat: bpy.types.Material,
    trim_mat: bpy.types.Material,
    lens_mat: bpy.types.Material,
) -> None:
    """Add an ornate Swiss railway brass/iron headlamp or tail lantern with glowing lens."""
    cx, cy, cz = center
    d = direction_x
    w = 0.22 * scale
    h = 0.25 * scale
    dep = 0.20 * scale

    pc.add_box(
        size=(0.08 * scale, 0.10 * scale, 0.05 * scale),
        center=(cx - d * 0.04 * scale, cy, cz - h * 0.58),
        mat=trim_mat,
        bevel=0.004,
    )
    pc.add_box(
        size=(dep, w, h),
        center=(cx, cy, cz),
        mat=body_mat,
        bevel=0.015 * scale,
    )
    pc.add_box(
        size=(dep * 1.08, w * 1.12, 0.035 * scale),
        center=(cx, cy, cz + h * 0.54),
        mat=trim_mat,
        bevel=0.006 * scale,
    )
    pc.add_cyl(
        radius=0.050 * scale,
        depth=0.065 * scale,
        center=(cx, cy, cz + h * 0.70),
        mat=trim_mat,
        axis="Z",
        segments=14,
        bevel=0.004,
    )
    pc.add_cyl(
        radius=0.072 * scale,
        depth=0.022 * scale,
        center=(cx, cy, cz + h * 0.80),
        mat=trim_mat,
        axis="Z",
        segments=14,
        bevel=0.004,
    )
    lens_x = cx + d * (dep * 0.52)
    pc.add_cyl(
        radius=0.102 * scale,
        depth=0.032 * scale,
        center=(lens_x, cy, cz),
        mat=trim_mat,
        axis="X",
        segments=18,
        bevel=0.005 * scale,
    )
    pc.add_cyl(
        radius=0.084 * scale,
        depth=0.024 * scale,
        center=(lens_x + d * 0.012 * scale, cy, cz),
        mat=lens_mat,
        axis="X",
        segments=18,
        bevel=0.006 * scale,
    )


# ---------------------------------------------------------------------------
# ASSET 1: Swiss RhB G 4/5 Mountain Steam Locomotive (`loco_steam_rhb`)
# ---------------------------------------------------------------------------


def build_loco_steam_rhb() -> dict:
    """Build and export `loco_steam_rhb` (.glb and .blend).

    Exact envelope: X in [-4.60, +5.00] (9.60 m), Y in [-1.275, +1.275] (2.55 m), Z height 3.95 m.
    """
    core.reset_scene()
    pal = create_palette()

    root = core.create_empty("loco_steam_rhb", location=(0.0, 0.0, 0.0))

    # Named effect sockets required by scene runtime
    core.create_empty("Socket_Chimney", location=(3.10, 0.0, 3.98), parent=root)
    core.create_empty("Socket_Headlight", location=(4.26, 0.0, 2.32), parent=root)

    driver_xs = [-2.15, -0.80, 0.55, 1.90]
    crank_r = 0.21

    # 1. Mechanical Wheelsets (each as a single joined mesh object at exact axle center!)
    build_spoked_wheel_axle(
        name="Wheel_Pony_0",
        ax_x=3.75,
        radius=0.36,
        num_spokes=8,
        pal=pal,
        parent=root,
        has_counterweight=False,
        crank_radius=0.0,
    )

    for idx, ax_x in enumerate(driver_xs):
        pin_y = 0.78 if idx == 2 else 0.68
        build_spoked_wheel_axle(
            name=f"Wheel_Driver_{idx}",
            ax_x=ax_x,
            radius=0.62,
            num_spokes=10,
            pal=pal,
            parent=root,
            has_counterweight=True,
            crank_radius=crank_r,
            crank_pin_outer_y=pin_y,
        )

    # 2. Main Plate Frame, Undergear, Brake Rigging, Pony Truck & Buffer Beams
    chassis = PartCollector()
    for side in (-1.0, 1.0):
        # Twin longitudinal steel main frame plates (inside wheels at y = ±0.40)
        chassis.add_box(
            size=(8.52, 0.055, 0.60),
            center=(0.08, side * 0.40, 0.86),
            mat=pal["smokebox"],
            bevel=0.008,
        )
        # Pony truck swing frame & outside journal boxes at x = +3.75, z = 0.36
        chassis.add_box(
            size=(0.82, 0.05, 0.18),
            center=(3.60, side * 0.61, 0.42),
            mat=pal["cast_iron"],
            bevel=0.008,
        )
        chassis.add_box(
            size=(0.20, 0.09, 0.22),
            center=(3.75, side * 0.62, 0.36),
            mat=pal["cast_iron"],
            bevel=0.008,
        )
        # Driving axleboxes, leaf springs & brake shoes
        for ax_x in driver_xs:
            chassis.add_box(
                size=(0.24, 0.08, 0.26),
                center=(ax_x, side * 0.40, 0.62),
                mat=pal["cast_iron"],
                bevel=0.008,
            )
            chassis.add_box(
                size=(0.68, 0.065, 0.075),
                center=(ax_x, side * 0.40, 1.02),
                mat=pal["cast_iron"],
                bevel=0.006,
            )
            chassis.add_box(
                size=(0.44, 0.068, 0.055),
                center=(ax_x, side * 0.40, 1.07),
                mat=pal["steel_brushed"],
                bevel=0.005,
            )
            # Brake hanger & cast-iron brake shoe gripping ahead of each driving wheel tread
            chassis.add_box(
                size=(0.08, 0.08, 0.28),
                center=(ax_x + 0.59, side * 0.52, 0.50),
                mat=pal["cast_iron"],
                rotation=(0.0, -0.18, 0.0),
                bevel=0.006,
            )

    for sx in (-3.5, -2.65, -1.45, -0.12, 1.22, 2.55, 4.02):
        chassis.add_box(
            size=(0.14, 0.76, 0.44),
            center=(sx, 0.0, 0.88),
            mat=pal["cast_iron"],
            bevel=0.008,
        )
    # Firebox ashpan slung between rear drivers
    chassis.add_box(
        size=(1.40, 0.68, 0.32),
        center=(-1.48, 0.0, 0.42),
        mat=pal["cast_iron"],
        bevel=0.012,
    )

    # Front Crimson Buffer Beam at x = +4.28..+4.44 (buffers reach +4.96)
    chassis.add_box(
        size=(0.16, 2.42, 0.44),
        center=(4.36, 0.0, 0.94),
        mat=pal["crimson"],
        bevel=0.012,
    )
    chassis.add_box(
        size=(0.17, 2.46, 0.05),
        center=(4.36, 0.0, 1.15),
        mat=pal["smokebox"],
        bevel=0.006,
    )
    chassis.add_box(
        size=(0.17, 2.46, 0.05),
        center=(4.36, 0.0, 0.73),
        mat=pal["smokebox"],
        bevel=0.006,
    )
    add_buffer_and_coupler_set(chassis, beam_face_x=4.44, direction_x=1.0, buffer_reach=0.52, pal=pal)

    # Rear Crimson Buffer Beam at x = -4.28..-4.12 (buffers reach exact x = -4.60!)
    chassis.add_box(
        size=(0.16, 2.44, 0.44),
        center=(-4.20, 0.0, 0.94),
        mat=pal["crimson"],
        bevel=0.012,
    )
    chassis.add_box(
        size=(0.17, 2.48, 0.05),
        center=(-4.20, 0.0, 1.15),
        mat=pal["smokebox"],
        bevel=0.006,
    )
    add_buffer_and_coupler_set(chassis, beam_face_x=-4.28, direction_x=-1.0, buffer_reach=0.32, pal=pal)

    chassis.build("Chassis_Frame", parent=root)

    # 3. Steel Front Cowcatcher / Pilot (x = +4.35 .. +5.00 exact prow tip!)
    pilot = PartCollector()
    prow_x = 4.965  # + radius 0.035 = exact +5.000!
    pilot_top_pts = [
        (4.35, -1.04, 0.70),
        (prow_x, 0.0, 0.64),
        (4.35, 1.04, 0.70),
    ]
    pilot_bot_pts = [
        (4.37, -1.08, 0.17),
        (prow_x, 0.0, 0.14),
        (4.37, 1.08, 0.17),
    ]
    pilot.add_pipe(pilot_top_pts, radius=0.034, mat=pal["steel_brushed"], segments=8)
    pilot.add_pipe(pilot_bot_pts, radius=0.035, mat=pal["steel_brushed"], segments=8)
    pilot.add_pipe(
        [(prow_x, 0.0, 0.14), (prow_x, 0.0, 0.64), (4.42, 0.0, 0.74)],
        radius=0.035,
        mat=pal["steel_brushed"],
        segments=8,
    )
    for side in (-1.0, 1.0):
        pilot.add_box(
            size=(0.06, 0.06, 0.56),
            center=(4.37, side * 0.92, 0.45),
            mat=pal["smokebox"],
            bevel=0.006,
        )
        for i in range(1, 8):
            t = i / 8.0
            tx = prow_x - t * 0.615
            ty = side * (t * 1.02)
            tz_top = 0.64 + t * 0.06
            bx = prow_x - t * 0.595
            by = side * (t * 1.06)
            bz_bot = 0.14 + t * 0.03
            pilot.add_pipe(
                [(bx, by, bz_bot), (tx, ty, tz_top)],
                radius=0.020,
                mat=pal["steel_brushed"],
                segments=8,
            )
    pilot.build("Cowcatcher_Pilot", parent=root)

    # 4. Side Running Boards with Swiss Crimson Trim & Upper Splasher Arches
    #    (Leaves full lower half & spokes of all 4 driving wheels completely unobstructed!)
    rb = PartCollector()
    for side in (-1.0, 1.0):
        # Main elevated running board alongside boiler (x = -2.05 .. +2.55, z = 1.37)
        rb.add_box(
            size=(4.62, 0.58, 0.045),
            center=(0.25, side * 0.95, 1.37),
            mat=pal["smokebox"],
            bevel=0.006,
        )
        rb.add_box(
            size=(4.64, 0.032, 0.095),
            center=(0.25, side * 1.235, 1.345),
            mat=pal["crimson"],
            bevel=0.005,
        )
        # Forward stepped deck over outside cylinders (x = +2.55 .. +4.34, z = 1.22)
        rb.add_box(
            size=(1.80, 0.56, 0.042),
            center=(3.44, side * 0.94, 1.22),
            mat=pal["smokebox"],
            bevel=0.006,
        )
        rb.add_box(
            size=(1.82, 0.032, 0.088),
            center=(3.44, side * 1.215, 1.198),
            mat=pal["crimson"],
            bevel=0.005,
        )
        rb.add_box(
            size=(0.22, 0.54, 0.04),
            center=(2.55, side * 0.94, 1.295),
            mat=pal["crimson"],
            rotation=(0.0, 0.65, 0.0),
            bevel=0.005,
        )
        rb.add_box(
            size=(0.18, 0.28, 0.03),
            center=(4.28, side * 1.08, 0.62),
            mat=pal["smokebox"],
            bevel=0.004,
        )
        # Authentic upper-only wheel splasher boxes sitting ABOVE running board (z = 1.37..1.54)
        for ax_x in driver_xs[1:]:
            bm_sp = bmesh.new()
            sy0 = min(side * 0.48, side * 0.68)
            sy1 = max(side * 0.48, side * 0.68)
            sp_segs = 10
            sp_rings = []
            for s_i in range(sp_segs + 1):
                ang = math.radians(32.0 + (116.0 * s_i) / sp_segs)
                px = ax_x + 0.56 * math.cos(ang)
                pz = max(1.37, 1.02 + 0.52 * math.sin(ang))
                v0 = bm_sp.verts.new(Vector((px, sy0, 1.37)))
                v1 = bm_sp.verts.new(Vector((px, sy0, pz)))
                v2 = bm_sp.verts.new(Vector((px, sy1, pz)))
                v3 = bm_sp.verts.new(Vector((px, sy1, 1.37)))
                sp_rings.append((v0, v1, v2, v3))
            for s_i in range(sp_segs):
                a0, a1, a2, a3 = sp_rings[s_i]
                b0, b1, b2, b3 = sp_rings[s_i + 1]
                bm_sp.faces.new([a0, b0, b1, a1])
                bm_sp.faces.new([a1, b1, b2, a2])
                bm_sp.faces.new([a2, b2, b3, a3])
                bm_sp.faces.new([a3, b3, b0, a0])
            bmesh.ops.recalc_face_normals(bm_sp, faces=bm_sp.faces)
            rb.add_bm(bm_sp, pal["crimson"])

    rb.add_box(
        size=(0.68, 2.40, 0.045),
        center=(4.04, 0.0, 1.18),
        mat=pal["smokebox"],
        bevel=0.006,
    )
    rb.build("Running_Boards", parent=root)

    # 5. Twin Outside Steam Cylinders (x=+3.3, y=±0.88, z=0.68), Guide Bars, Crossheads & Rods
    cyl_pc = PartCollector()
    for side in (-1.0, 1.0):
        cy = side * 0.88
        cyl_pc.add_cyl(
            radius=0.265,
            depth=0.86,
            center=(3.30, cy, 0.68),
            mat=pal["smokebox"],
            axis="X",
            segments=22,
            bevel=0.014,
        )
        cyl_pc.add_cyl(
            radius=0.270,
            depth=0.66,
            center=(3.30, cy, 0.68),
            mat=pal["crimson"],
            axis="X",
            segments=22,
            bevel=0.006,
        )
        for bx in (2.96, 3.64):
            cyl_pc.add_cyl(
                radius=0.274,
                depth=0.032,
                center=(bx, cy, 0.68),
                mat=pal["brass"],
                axis="X",
                segments=22,
                bevel=0.004,
            )
        cyl_pc.add_cyl(
            radius=0.22,
            radius2=0.11,
            depth=0.10,
            center=(3.78, cy, 0.68),
            mat=pal["smokebox"],
            axis="X",
            segments=18,
            bevel=0.008,
        )
        for dx in (3.04, 3.56):
            cyl_pc.add_cyl(
                radius=0.024,
                depth=0.09,
                center=(dx, cy, 0.38),
                mat=pal["brass"],
                axis="Z",
                segments=10,
                bevel=0.003,
            )
        cyl_pc.add_cyl(
            radius=0.145,
            depth=0.80,
            center=(3.30, side * 0.83, 1.01),
            mat=pal["smokebox"],
            axis="X",
            segments=18,
            bevel=0.010,
        )
        cyl_pc.add_box(
            size=(0.68, 0.36, 0.34),
            center=(3.30, side * 0.60, 0.92),
            mat=pal["cast_iron"],
            bevel=0.012,
        )

        # Polished steel piston rod, twin horizontal slide guide bars & crosshead
        cyl_pc.add_cyl(
            radius=0.036,
            depth=0.72,
            center=(2.53, cy, 0.68),
            mat=pal["steel_polished"],
            axis="X",
            segments=12,
            bevel=0.003,
        )
        for gz in (0.57, 0.79):
            cyl_pc.add_box(
                size=(0.98, 0.048, 0.036),
                center=(2.40, cy, gz),
                mat=pal["steel_polished"],
                bevel=0.004,
            )
        cyl_pc.add_box(
            size=(0.08, 0.44, 0.68),
            center=(1.93, side * 0.74, 0.88),
            mat=pal["cast_iron"],
            bevel=0.008,
        )
        cyl_pc.add_box(
            size=(0.24, 0.11, 0.26),
            center=(2.22, cy, 0.68),
            mat=pal["cast_iron"],
            bevel=0.008,
        )
        cyl_pc.add_cyl(
            radius=0.042,
            depth=0.15,
            center=(2.22, cy, 0.68),
            mat=pal["brass"],
            axis="Y",
            segments=12,
            bevel=0.004,
        )
        # Walschaerts valve spindle, combination lever & expansion link
        cyl_pc.add_cyl(
            radius=0.022,
            depth=0.92,
            center=(2.46, side * 0.83, 1.01),
            mat=pal["steel_polished"],
            axis="X",
            segments=10,
            bevel=0.002,
        )
        cyl_pc.add_box(
            size=(0.045, 0.028, 0.44),
            center=(2.18, side * 0.84, 0.82),
            mat=pal["steel_polished"],
            rotation=(0.0, 0.12, 0.0),
            bevel=0.004,
        )
        cyl_pc.add_box(
            size=(0.07, 0.035, 0.34),
            center=(1.93, side * 0.82, 0.98),
            mat=pal["steel_polished"],
            rotation=(0.0, -0.18, 0.0),
            bevel=0.004,
        )
    cyl_pc.build("Steam_Cylinders_ValveGear", parent=root)

    # Polished Steel Coupling & Connecting Rods (`Rod_Side_L`, `Rod_Side_R`)
    crank_z = 0.62 - crank_r
    for side_label, side in (("L", 1.0), ("R", -1.0)):
        rod_pc = PartCollector()
        piv_x = 0.55
        piv_y = side * 0.64
        piv_z = crank_z

        coup_len = driver_xs[-1] - driver_xs[0] + 0.22
        coup_mid_x = 0.5 * (driver_xs[0] + driver_xs[-1]) - piv_x
        rod_pc.add_box(
            size=(coup_len, 0.036, 0.082),
            center=(coup_mid_x, 0.0, 0.0),
            mat=pal["steel_polished"],
            bevel=0.006,
        )
        rod_pc.add_box(
            size=(coup_len - 0.32, 0.042, 0.034),
            center=(coup_mid_x, 0.0, 0.0),
            mat=pal["crimson"],
            bevel=0.003,
        )
        for ax_x in driver_xs:
            lx = ax_x - piv_x
            rod_pc.add_box(
                size=(0.17, 0.058, 0.145),
                center=(lx, 0.0, 0.0),
                mat=pal["steel_polished"],
                bevel=0.008,
            )
            rod_pc.add_box(
                size=(0.11, 0.064, 0.11),
                center=(lx, 0.0, 0.0),
                mat=pal["brass"],
                bevel=0.005,
            )
            rod_pc.add_cyl(
                radius=0.022,
                depth=0.04,
                center=(lx, 0.0, 0.09),
                mat=pal["brass"],
                axis="Z",
                segments=10,
                bevel=0.003,
            )

        p_big = Vector((0.0, side * 0.11, 0.0))
        p_small = Vector((2.22 - piv_x, side * 0.22, 0.68 - piv_z))
        rod_pc.add_pipe(
            [tuple(p_big), tuple(p_small)],
            radius=0.042,
            mat=pal["steel_polished"],
            segments=8,
        )
        rod_pc.add_box(
            size=(0.22, 0.075, 0.17),
            center=tuple(p_big),
            mat=pal["brass"],
            bevel=0.008,
        )
        rod_pc.add_box(
            size=(0.26, 0.062, 0.19),
            center=tuple(p_big),
            mat=pal["steel_polished"],
            bevel=0.008,
        )

        rod_pc.build(f"Rod_Side_{side_label}", location=(piv_x, piv_y, piv_z), parent=root)

    # 6. Swiss Crimson Boiler, Firebox Cladding, 5 Brass Bands, Domes, Whistle & Safety Valves
    #    Centerline at z = 2.13 so central smokebox locking handles sit cleanly below headlamp (z=2.32)!
    boiler_z = 2.13
    boiler_r = 0.73
    boiler_pc = PartCollector()

    boiler_pc.add_cyl(
        radius=boiler_r,
        depth=2.98,
        center=(0.82, 0.0, boiler_z),
        mat=pal["crimson"],
        axis="X",
        segments=28,
        bevel=0.012,
    )
    boiler_pc.add_cyl(
        radius=0.755,
        depth=1.46,
        center=(-1.34, 0.0, boiler_z + 0.015),
        mat=pal["crimson"],
        axis="X",
        segments=28,
        bevel=0.016,
    )
    boiler_pc.add_box(
        size=(1.44, 1.48, 0.80),
        center=(-1.34, 0.0, 1.77),
        mat=pal["crimson"],
        bevel=0.025,
    )

    # 5 Brass Boiler Bands (#C99A3B, metallic=0.82, roughness=0.28)
    band_xs = [-1.55, -0.70, 0.20, 1.10, 2.00]
    for bx in band_xs:
        br = 0.768 if bx < -0.62 else (boiler_r + 0.014)
        bz = boiler_z + 0.015 if bx < -0.62 else boiler_z
        boiler_pc.add_cyl(
            radius=br,
            depth=0.044,
            center=(bx, 0.0, bz),
            mat=pal["brass"],
            axis="X",
            segments=28,
            bevel=0.004,
        )

    # Sculpted Sand Dome (forward at x = +1.42) + copper sand pipes
    sand_prof = [
        (0.35, 2.78),
        (0.28, 2.88),
        (0.26, 3.28),
        (0.22, 3.39),
        (0.13, 3.45),
        (0.001, 3.47),
    ]
    boiler_pc.add_lathe(sand_prof, center=(1.42, 0.0, 0.0), mat=pal["crimson"], axis="Z", segments=22)
    boiler_pc.add_cyl(
        radius=0.30,
        depth=0.04,
        center=(1.42, 0.0, 2.87),
        mat=pal["brass"],
        axis="Z",
        segments=22,
        bevel=0.005,
    )
    boiler_pc.add_cyl(
        radius=0.14,
        depth=0.035,
        center=(1.42, 0.0, 3.46),
        mat=pal["brass"],
        axis="Z",
        segments=16,
        bevel=0.005,
    )
    for side in (-1.0, 1.0):
        sand_pipe_pts = [
            (1.42, side * 0.24, 2.86),
            (1.42, side * 0.61, 2.66),
            (1.38, side * 0.77, 2.18),
            (1.30, side * 0.75, 1.44),
        ]
        boiler_pc.add_pipe(sand_pipe_pts, radius=0.022, mat=pal["copper"], segments=8)

    # Sculpted Steam Dome (aft at x = -0.15)
    steam_prof = [
        (0.38, 2.78),
        (0.30, 2.90),
        (0.29, 3.33),
        (0.25, 3.46),
        (0.16, 3.53),
        (0.001, 3.56),
    ]
    boiler_pc.add_lathe(steam_prof, center=(-0.15, 0.0, 0.0), mat=pal["crimson"], axis="Z", segments=24)
    boiler_pc.add_cyl(
        radius=0.32,
        depth=0.045,
        center=(-0.15, 0.0, 2.89),
        mat=pal["brass"],
        axis="Z",
        segments=24,
        bevel=0.006,
    )
    boiler_pc.add_cyl(
        radius=0.298,
        depth=0.032,
        center=(-0.15, 0.0, 3.35),
        mat=pal["brass"],
        axis="Z",
        segments=24,
        bevel=0.004,
    )

    # Twin Brass Pop Safety Valves on Firebox Turret (x = -1.32)
    boiler_pc.add_cyl(
        radius=0.20,
        depth=0.12,
        center=(-1.32, 0.0, 2.90),
        mat=pal["brass"],
        axis="Z",
        segments=18,
        bevel=0.008,
    )
    for side in (-1.0, 1.0):
        boiler_pc.add_cyl(
            radius=0.055,
            depth=0.38,
            center=(-1.32, side * 0.09, 3.14),
            mat=pal["brass"],
            axis="Z",
            segments=14,
            bevel=0.005,
        )
        boiler_pc.add_cyl(
            radius=0.070,
            depth=0.06,
            center=(-1.32, side * 0.09, 3.34),
            mat=pal["brass"],
            axis="Z",
            segments=14,
            bevel=0.005,
        )
    boiler_pc.add_box(
        size=(0.24, 0.28, 0.025),
        center=(-1.38, 0.0, 3.28),
        mat=pal["steel_polished"],
        bevel=0.004,
    )

    # Polished Brass Steam Whistle ahead of Cab (x = -1.80, y = +0.18)
    boiler_pc.add_cyl(
        radius=0.032,
        depth=0.16,
        center=(-1.80, 0.18, 2.98),
        mat=pal["brass"],
        axis="Z",
        segments=12,
        bevel=0.003,
    )
    boiler_pc.add_cyl(
        radius=0.058,
        depth=0.28,
        center=(-1.80, 0.18, 3.20),
        mat=pal["brass"],
        axis="Z",
        segments=16,
        bevel=0.006,
    )
    boiler_pc.add_cyl(
        radius=0.038,
        depth=0.04,
        center=(-1.80, 0.18, 3.36),
        mat=pal["brass"],
        axis="Z",
        segments=14,
        bevel=0.004,
    )

    # Side Boiler Handrails & Brass Stanchions
    for side in (-1.0, 1.0):
        hr_pts = [
            (-1.98, side * 0.80, 2.44),
            (2.30, side * 0.78, 2.44),
            (3.72, side * 0.79, 2.44),
            (3.84, side * 0.62, 2.44),
        ]
        boiler_pc.add_pipe(hr_pts, radius=0.016, mat=pal["steel_polished"], segments=8)
        for sx in (-1.75, -0.45, 0.85, 2.15, 3.35):
            boiler_pc.add_cyl(
                radius=0.014,
                depth=0.08,
                center=(sx, side * 0.75, 2.44),
                mat=pal["brass"],
                axis="Y",
                segments=8,
                bevel=0.002,
            )

    boiler_pc.build("Boiler_Assembly", parent=root)

    # 7. Matte Charcoal-Iron Smokebox (x = +2.30 .. +3.85), Convex Door & Flared Chimney
    sb_pc = PartCollector()
    sb_pc.add_cyl(
        radius=0.758,
        depth=1.55,
        center=(3.075, 0.0, boiler_z),
        mat=pal["smokebox"],
        axis="X",
        segments=28,
        bevel=0.012,
    )
    sb_pc.add_box(
        size=(0.98, 1.06, 0.52),
        center=(3.24, 0.0, 1.42),
        mat=pal["smokebox"],
        bevel=0.025,
    )
    for ring_x in (2.35, 3.80):
        for r_i in range(20):
            ang = (2.0 * math.pi * r_i) / 20
            if math.sin(ang) < -0.78:
                continue
            ry = 0.762 * math.cos(ang)
            rz = boiler_z + 0.762 * math.sin(ang)
            sb_pc.add_cyl(
                radius=0.016,
                depth=0.022,
                center=(ring_x, ry, rz),
                mat=pal["steel_brushed"],
                axis="Y" if abs(math.cos(ang)) > 0.7 else "Z",
                segments=8,
                bevel=0.003,
            )

    # Convex Smokebox Door at x = +3.85 bulging forward to +4.02
    door_prof = [
        (0.62, 3.84),
        (0.59, 3.88),
        (0.46, 3.94),
        (0.28, 3.99),
        (0.11, 4.015),
        (0.001, 4.022),
    ]
    sb_pc.add_lathe(
        door_prof,
        center=(0.0, 0.0, boiler_z),
        mat=pal["smokebox"],
        axis="X",
        segments=24,
    )
    # 12 perimeter clamping dogs / rivets around smokebox door ring
    for d_i in range(12):
        ang = (2.0 * math.pi * d_i) / 12
        dy = 0.625 * math.cos(ang)
        dz = boiler_z + 0.625 * math.sin(ang)
        sb_pc.add_box(
            size=(0.04, 0.036, 0.036),
            center=(3.865, dy, dz),
            mat=pal["steel_brushed"],
            bevel=0.005,
        )
    # Heavy horizontal iron hinge straps on left side (+Y) + hinge pin
    sb_pc.add_cyl(
        radius=0.024,
        depth=0.66,
        center=(3.87, 0.62, boiler_z),
        mat=pal["steel_brushed"],
        axis="Z",
        segments=10,
        bevel=0.003,
    )
    for hz in (boiler_z - 0.24, boiler_z + 0.16):
        sb_pc.add_box(
            size=(0.045, 0.56, 0.062),
            center=(3.95, 0.33, hz),
            mat=pal["steel_brushed"],
            rotation=(0.0, 0.0, -0.18),
            bevel=0.006,
        )
    # Central brass locking wheel/collar + twin angled brass dart handles (cleanly below headlamp!)
    sb_pc.add_cyl(
        radius=0.068,
        depth=0.045,
        center=(4.03, 0.0, boiler_z - 0.04),
        mat=pal["brass"],
        axis="X",
        segments=16,
        bevel=0.006,
    )
    sb_pc.add_box(
        size=(0.024, 0.28, 0.030),
        center=(4.06, -0.11, boiler_z - 0.10),
        mat=pal["brass"],
        rotation=(0.45, 0.0, 0.0),
        bevel=0.004,
    )
    sb_pc.add_box(
        size=(0.024, 0.24, 0.028),
        center=(4.08, 0.09, boiler_z - 0.13),
        mat=pal["brass"],
        rotation=(-0.68, 0.0, 0.0),
        bevel=0.004,
    )

    # Flared Chimney Stack at x = +3.10 peaking at exact z = 3.95 with Copper Rim!
    chimney_prof = [
        (0.38, 2.82),
        (0.26, 2.98),
        (0.21, 3.22),
        (0.22, 3.55),
        (0.28, 3.83),
        (0.25, 3.86),
    ]
    sb_pc.add_lathe(
        chimney_prof,
        center=(3.10, 0.0, 0.0),
        mat=pal["smokebox"],
        axis="Z",
        segments=24,
    )
    copper_rim_prof = [
        (0.27, 3.84),
        (0.325, 3.90),
        (0.315, 3.95),
        (0.23, 3.95),
        (0.19, 3.86),
    ]
    sb_pc.add_lathe(
        copper_rim_prof,
        center=(3.10, 0.0, 0.0),
        mat=pal["copper"],
        axis="Z",
        segments=24,
        closed_profile=True,
    )
    sb_pc.add_cyl(
        radius=0.195,
        depth=0.12,
        center=(3.10, 0.0, 3.84),
        mat=pal["cast_iron"],
        axis="Z",
        segments=20,
        bevel=0.0,
    )
    sb_pc.build("Smokebox_And_Chimney", parent=root)

    # 8. Ornate Brass Front Headlamp (x = +4.12, z = 2.32) & Twin Lower Buffer Lanterns
    lamp_pc = PartCollector()
    lamp_pc.add_box(
        size=(0.24, 0.16, 0.038),
        center=(4.02, 0.0, 2.15),
        mat=pal["brass"],
        bevel=0.006,
    )
    add_swiss_lantern(
        lamp_pc,
        center=(4.12, 0.0, 2.32),
        direction_x=1.0,
        scale=1.12,
        body_mat=pal["brass"],
        trim_mat=pal["brass"],
        lens_mat=pal["headlamp_glow"],
    )
    for side in (-1.0, 1.0):
        add_swiss_lantern(
            lamp_pc,
            center=(4.32, side * 0.92, 1.35),
            direction_x=1.0,
            scale=0.88,
            body_mat=pal["smokebox"],
            trim_mat=pal["brass"],
            lens_mat=pal["headlamp_glow"],
        )
    lamp_pc.build("Headlamps_Front", parent=root)

    # 9. Detailed Engineer Cab (x = -4.55 .. -2.05) with Arched Roof, Cream Window Frames,
    #    Brass Grab Rails, and Warm Glowing Orange-Amber Firebox / Cabin Core (emission=4.5)
    cab_pc = PartCollector()

    # Cab wood floor deck & lower skirt
    cab_pc.add_box(
        size=(2.24, 2.46, 0.07),
        center=(-3.17, 0.0, 1.37),
        mat=pal["cab_wood"],
        bevel=0.008,
    )
    cab_pc.add_box(
        size=(2.22, 2.44, 0.18),
        center=(-3.16, 0.0, 1.26),
        mat=pal["crimson_dark"],
        bevel=0.008,
    )

    for side in (-1.0, 1.0):
        wy = side * 1.20
        # Lower solid crimson panel forward of doorway (x = -3.72 .. -2.05, z = 1.40 .. 2.44)
        cab_pc.add_box(
            size=(1.68, 0.065, 1.04),
            center=(-2.885, wy, 1.92),
            mat=pal["crimson"],
            bevel=0.008,
        )
        cab_pc.add_box(
            size=(0.16, 0.065, 2.00),
            center=(-4.18, wy, 2.40),
            mat=pal["crimson"],
            bevel=0.008,
        )
        cab_pc.add_box(
            size=(0.20, 0.065, 0.96),
            center=(-3.62, wy, 2.92),
            mat=pal["crimson"],
            bevel=0.008,
        )
        cab_pc.add_box(
            size=(0.14, 0.065, 0.96),
            center=(-2.85, wy, 2.92),
            mat=pal["crimson"],
            bevel=0.008,
        )
        cab_pc.add_box(
            size=(0.18, 0.065, 0.96),
            center=(-2.135, wy, 2.92),
            mat=pal["crimson"],
            bevel=0.008,
        )
        cab_pc.add_box(
            size=(2.22, 0.068, 0.22),
            center=(-3.15, wy, 3.32),
            mat=pal["crimson"],
            bevel=0.008,
        )

        # Cream Window Frames (#F2E8D5) around both side windows + translucent warm-lit glass
        for win_cx, win_w in ((-3.22, 0.58), (-2.50, 0.56)):
            win_cz = 2.83
            win_h = 0.74
            cab_pc.add_box(
                size=(win_w + 0.08, 0.086, 0.055),
                center=(win_cx, wy, win_cz + win_h * 0.5),
                mat=pal["cream"],
                bevel=0.006,
            )
            cab_pc.add_box(
                size=(win_w + 0.08, 0.086, 0.055),
                center=(win_cx, wy, win_cz - win_h * 0.5),
                mat=pal["cream"],
                bevel=0.006,
            )
            for sx in (-1.0, 1.0):
                cab_pc.add_box(
                    size=(0.055, 0.086, win_h + 0.05),
                    center=(win_cx + sx * win_w * 0.5, wy, win_cz),
                    mat=pal["cream"],
                    bevel=0.006,
                )
            cab_pc.add_box(
                size=(win_w - 0.03, 0.018, win_h - 0.03),
                center=(win_cx, wy, win_cz),
                mat=pal["glass"],
                bevel=0.0,
            )

        # Cream decorative pinstripe & brass number plaque on lower cab side sheet
        cab_pc.add_box(
            size=(1.50, 0.074, 0.030),
            center=(-2.88, wy, 2.34),
            mat=pal["cream"],
            bevel=0.004,
        )
        cab_pc.add_box(
            size=(0.42, 0.082, 0.22),
            center=(-2.88, wy, 1.92),
            mat=pal["brass"],
            bevel=0.006,
        )

        # Brass Grab Rails & Cab Boarding Steps at rear doorway (staying inside |y| <= 1.275)
        for gx in (-4.14, -3.66):
            grab_pts = [
                (gx, side * 1.20, 1.38),
                (gx, side * 1.255, 1.44),
                (gx, side * 1.255, 2.86),
                (gx, side * 1.20, 2.92),
            ]
            cab_pc.add_pipe(grab_pts, radius=0.017, mat=pal["brass"], segments=8)
        for step_z in (0.68, 1.02):
            cab_pc.add_box(
                size=(0.38, 0.13, 0.03),
                center=(-3.90, side * 1.20, step_z),
                mat=pal["smokebox"],
                bevel=0.004,
            )
        for st_x in (-4.08, -3.72):
            cab_pc.add_box(
                size=(0.04, 0.04, 0.72),
                center=(st_x, side * 1.19, 1.00),
                mat=pal["smokebox"],
                bevel=0.004,
            )

        # Cab interior wooden engineer/fireman folding seats
        cab_pc.add_box(
            size=(0.38, 0.34, 0.06),
            center=(-3.25, side * 0.98, 1.92),
            mat=pal["cab_wood"],
            bevel=0.008,
        )
        cab_pc.add_cyl(
            radius=0.035,
            depth=0.52,
            center=(-3.25, side * 1.02, 1.65),
            mat=pal["cast_iron"],
            axis="Z",
            segments=10,
            bevel=0.003,
        )

    # Full-height Cab Front Spectacle Bulkhead at x = -2.06 (sealing down to running boards!)
    for side in (-1.0, 1.0):
        cab_pc.add_box(
            size=(0.07, 0.56, 2.04),
            center=(-2.06, side * 0.94, 2.42),
            mat=pal["crimson"],
            bevel=0.008,
        )
        cab_pc.add_cyl(
            radius=0.19,
            depth=0.09,
            center=(-2.06, side * 0.92, 2.88),
            mat=pal["cream"],
            axis="X",
            segments=18,
            bevel=0.006,
        )
        cab_pc.add_cyl(
            radius=0.15,
            depth=0.10,
            center=(-2.06, side * 0.92, 2.88),
            mat=pal["glass"],
            axis="X",
            segments=18,
            bevel=0.003,
        )
    cab_pc.add_box(
        size=(0.07, 1.40, 0.88),
        center=(-2.06, 0.0, 3.19),
        mat=pal["crimson"],
        bevel=0.008,
    )

    # Rear cab half-bulkhead sheets framing tender gangway (x = -4.22)
    for side in (-1.0, 1.0):
        cab_pc.add_box(
            size=(0.07, 0.55, 1.98),
            center=(-4.22, side * 0.94, 2.38),
            mat=pal["crimson"],
            bevel=0.008,
        )
    cab_pc.add_box(
        size=(0.07, 2.40, 0.32),
        center=(-4.22, 0.0, 3.36),
        mat=pal["crimson"],
        bevel=0.008,
    )

    # Arched Cab Roof spanning x = -4.55 .. -1.96, exact width = 2.55 m (y = -1.275 .. +1.275)
    roof_segs = 16
    half_w = 1.275
    arch_rise = 0.34
    eave_z = 3.38
    roof_thick = 0.075
    bm_roof = bmesh.new()
    x_rear, x_front = -4.55, -1.96
    outer_rear, outer_front, inner_rear, inner_front = [], [], [], []
    for i in range(roof_segs + 1):
        u = (i / roof_segs) * 2.0 - 1.0
        y = u * half_w
        z_out = eave_z + arch_rise * (1.0 - u * u) + roof_thick
        z_in = z_out - roof_thick
        outer_rear.append(bm_roof.verts.new(Vector((x_rear, y, z_out))))
        outer_front.append(bm_roof.verts.new(Vector((x_front, y, z_out))))
        inner_rear.append(bm_roof.verts.new(Vector((x_rear, y, z_in))))
        inner_front.append(bm_roof.verts.new(Vector((x_front, y, z_in))))

    for i in range(roof_segs):
        bm_roof.faces.new([outer_rear[i], outer_rear[i + 1], outer_front[i + 1], outer_front[i]])
        bm_roof.faces.new([inner_front[i], inner_front[i + 1], inner_rear[i + 1], inner_rear[i]])
        bm_roof.faces.new([inner_rear[i], inner_rear[i + 1], outer_rear[i + 1], outer_rear[i]])
        bm_roof.faces.new([outer_front[i], outer_front[i + 1], inner_front[i + 1], inner_front[i]])

    bm_roof.faces.new([inner_rear[0], outer_rear[0], outer_front[0], inner_front[0]])
    bm_roof.faces.new([inner_front[-1], outer_front[-1], outer_rear[-1], inner_rear[-1]])
    bmesh.ops.recalc_face_normals(bm_roof, faces=bm_roof.faces)
    cab_pc.add_bm(bm_roof, pal["roof_iron"])

    # Raised sliding roof ventilator hatch
    cab_pc.add_box(
        size=(0.95, 0.72, 0.08),
        center=(-3.10, 0.0, 3.79),
        mat=pal["roof_iron"],
        bevel=0.012,
    )

    # Firebox Backhead Controls & Sculpted Glowing Orange-Amber Firebox / Cabin Core (emission = 4.5)
    cab_pc.add_box(
        size=(0.34, 1.30, 1.38),
        center=(-2.22, 0.0, 2.08),
        mat=pal["cast_iron"],
        bevel=0.02,
    )
    for gy in (-0.28, 0.0, 0.28):
        cab_pc.add_cyl(
            radius=0.072,
            depth=0.05,
            center=(-2.41, gy, 2.54),
            mat=pal["brass"],
            axis="X",
            segments=14,
            bevel=0.005,
        )
    cab_pc.add_box(
        size=(0.04, 0.36, 0.04),
        center=(-2.44, 0.14, 2.30),
        mat=pal["brass"],
        rotation=(0.35, 0.0, 0.0),
        bevel=0.004,
    )
    # Reversing handwheel stand on right cab side
    cab_pc.add_cyl(
        radius=0.032,
        depth=0.68,
        center=(-2.62, -0.82, 1.74),
        mat=pal["cast_iron"],
        axis="Z",
        segments=10,
        bevel=0.003,
    )
    cab_pc.add_cyl(
        radius=0.14,
        depth=0.03,
        center=(-2.62, -0.78, 2.08),
        mat=pal["brass"],
        axis="Y",
        segments=16,
        bevel=0.004,
    )

    # Open cast-iron firebox furnace ring + blazing orange-amber coal hearth & warm cabin lantern core!
    cab_pc.add_cyl(
        radius=0.31,
        depth=0.09,
        center=(-2.40, 0.0, 1.88),
        mat=pal["cast_iron"],
        axis="X",
        segments=20,
        bevel=0.008,
    )
    # Glowing furnace throat disk + faceted burning ember mound + warm ceiling/backhead glow core
    cab_pc.add_cyl(
        radius=0.25,
        depth=0.10,
        center=(-2.43, 0.0, 1.88),
        mat=pal["firebox_glow"],
        axis="X",
        segments=20,
        bevel=0.012,
    )
    for e_idx, (ex, ey, ez, er) in enumerate(
        [
            (-2.48, 0.00, 1.84, 0.22),
            (-2.50, -0.13, 1.90, 0.16),
            (-2.50, 0.13, 1.90, 0.16),
            (-2.44, 0.00, 2.78, 0.26),  # Warm cabin core glow visible directly through side windows
        ]
    ):
        bm_em = bmesh.new()
        bmesh.ops.create_icosphere(bm_em, subdivisions=1, radius=er)
        bmesh.ops.scale(bm_em, vec=Vector((0.75, 1.35, 0.95)), verts=bm_em.verts)
        bmesh.ops.translate(bm_em, vec=Vector((ex, ey, ez)), verts=bm_em.verts)
        cab_pc.add_bm(bm_em, pal["ember_bed" if e_idx == 3 else "firebox_glow"])

    cab_pc.build("Engineer_Cab", parent=root)

    # Export both .blend and .glb
    glb_path = MODELS_DIR / "glb" / "loco_steam_rhb.glb"
    blend_path = MODELS_DIR / "blend" / "loco_steam_rhb.blend"
    stats = core.export_asset(root, glb_path=glb_path, blend_path=blend_path)
    stats["nodes"] = [root.name] + [ch.name for ch in root.children]
    return stats


# ---------------------------------------------------------------------------
# ASSET 2: Matching 5.8m Swiss Coal & Water Tender (`tender_coal_rhb`)
# ---------------------------------------------------------------------------


def make_coal_chunk_bmesh(
    center: tuple[float, float, float],
    radius: float,
    scale: tuple[float, float, float],
    seed: int,
) -> bmesh.types.BMesh:
    """Create a crisp faceted low-poly anthracite coal lump."""
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=1, radius=radius)
    rot = Euler(
        (
            math.sin(seed * 3.17) * 1.4,
            math.cos(seed * 5.23) * 1.4,
            math.sin(seed * 7.91) * 3.1,
        ),
        "XYZ",
    ).to_matrix()
    for idx, v in enumerate(bm.verts):
        n = math.sin(v.co.x * 17.3 + v.co.y * 31.7 + v.co.z * 43.9 + seed * 23.1 + idx) * 43758.5453
        frac = n - math.floor(n)
        jitter = 0.78 + frac * 0.42
        v.co.x *= scale[0] * jitter
        v.co.y *= scale[1] * jitter
        v.co.z *= scale[2] * jitter
    bmesh.ops.rotate(bm, cent=Vector((0.0, 0.0, 0.0)), matrix=rot, verts=bm.verts)
    bmesh.ops.translate(bm, vec=Vector(center), verts=bm.verts)
    return bm


def build_tender_coal_rhb() -> dict:
    """Build and export `tender_coal_rhb` (.glb and .blend), exact 5.80m long (x = -2.90 .. +2.90)."""
    core.reset_scene()
    pal = create_palette()

    root = core.create_empty("tender_coal_rhb", location=(0.0, 0.0, 0.0))
    core.create_empty("Socket_Taillight", location=(-2.58, 0.0, 1.54), parent=root)

    tender_axles = [-1.65, 0.00, 1.65]

    # 1. 3 Open-Spoked Wheel Axles (`Wheel_Tender_0..2` centered at (ax_x, 0.0, 0.42))
    for idx, ax_x in enumerate(tender_axles):
        build_spoked_wheel_axle(
            name=f"Wheel_Tender_{idx}",
            ax_x=ax_x,
            radius=0.42,
            num_spokes=10,
            pal=pal,
            parent=root,
            has_counterweight=False,
            crank_radius=0.0,
        )

    # 2. Riveted Charcoal Chassis, Outside Pedestal Hornblocks, Leaf Springs & Buffers
    #    Exact X span: -2.90 (rear buffer heads) to +2.90 (front rubbing buffers & fallplate)!
    chassis = PartCollector()
    for side in (-1.0, 1.0):
        chassis.add_box(
            size=(5.08, 0.06, 0.42),
            center=(0.02, side * 0.68, 0.97),
            mat=pal["smokebox"],
            bevel=0.008,
        )
        chassis.add_box(
            size=(5.12, 0.08, 0.12),
            center=(0.02, side * 1.18, 1.20),
            mat=pal["smokebox"],
            bevel=0.006,
        )
        for r_idx in range(18):
            rx = -2.35 + (4.70 * r_idx) / 17.0
            chassis.add_cyl(
                radius=0.015,
                depth=0.022,
                center=(rx, side * 0.715, 1.08),
                mat=pal["steel_brushed"],
                axis="Y",
                segments=8,
                bevel=0.003,
            )
            chassis.add_cyl(
                radius=0.014,
                depth=0.022,
                center=(rx, side * 1.225, 1.20),
                mat=pal["steel_brushed"],
                axis="Y",
                segments=8,
                bevel=0.003,
            )

        for ax_x in tender_axles:
            chassis.add_box(
                size=(0.44, 0.07, 0.44),
                center=(ax_x, side * 0.68, 0.56),
                mat=pal["smokebox"],
                bevel=0.008,
            )
            chassis.add_box(
                size=(0.24, 0.13, 0.25),
                center=(ax_x, side * 0.72, 0.42),
                mat=pal["cast_iron"],
                bevel=0.008,
            )
            chassis.add_box(
                size=(0.76, 0.08, 0.08),
                center=(ax_x, side * 0.72, 0.76),
                mat=pal["cast_iron"],
                bevel=0.006,
            )
            chassis.add_box(
                size=(0.48, 0.084, 0.06),
                center=(ax_x, side * 0.72, 0.82),
                mat=pal["steel_brushed"],
                bevel=0.005,
            )
            for hx in (-0.36, 0.36):
                chassis.add_box(
                    size=(0.04, 0.05, 0.18),
                    center=(ax_x + hx, side * 0.72, 0.84),
                    mat=pal["steel_brushed"],
                    bevel=0.004,
                )
            chassis.add_box(
                size=(0.08, 0.08, 0.24),
                center=(ax_x + 0.40, side * 0.52, 0.38),
                mat=pal["cast_iron"],
                rotation=(0.0, -0.15, 0.0),
                bevel=0.005,
            )

    chassis.add_box(
        size=(5.14, 2.42, 0.08),
        center=(0.02, 0.0, 1.24),
        mat=pal["smokebox"],
        bevel=0.008,
    )
    for cx in (-2.2, -0.82, 0.82, 2.2):
        chassis.add_box(
            size=(0.16, 1.30, 0.34),
            center=(cx, 0.0, 0.94),
            mat=pal["cast_iron"],
            bevel=0.008,
        )

    # Rear Crimson Buffer Beam at x = -2.58..-2.42 + Spring Buffers reaching exact x = -2.90!
    chassis.add_box(
        size=(0.16, 2.40, 0.44),
        center=(-2.50, 0.0, 0.94),
        mat=pal["crimson"],
        bevel=0.010,
    )
    chassis.add_box(
        size=(0.17, 2.44, 0.05),
        center=(-2.50, 0.0, 1.15),
        mat=pal["smokebox"],
        bevel=0.006,
    )
    add_buffer_and_coupler_set(
        chassis,
        beam_face_x=-2.58,
        direction_x=-1.0,
        buffer_reach=0.32,
        pal=pal,
    )

    # Front Drawbar Beam at x = +2.42..+2.58 + Rubbing Buffers & Gangway Fallplate reaching exact x = +2.90!
    chassis.add_box(
        size=(0.16, 2.38, 0.42),
        center=(2.50, 0.0, 0.94),
        mat=pal["smokebox"],
        bevel=0.010,
    )
    add_buffer_and_coupler_set(
        chassis,
        beam_face_x=2.58,
        direction_x=1.0,
        buffer_reach=0.32,
        pal=pal,
    )
    chassis.add_box(
        size=(0.34, 1.68, 0.035),
        center=(2.73, 0.0, 1.30),
        mat=pal["smokebox"],
        bevel=0.005,
    )
    chassis.build("Tender_Chassis", parent=root)

    # 3. Crimson Side Water Tanks with Cream Pinstripe (#F2E8D5) & Rear Filler Deck
    tanks = PartCollector()
    tanks.add_box(
        size=(4.84, 2.32, 0.94),
        center=(0.02, 0.0, 1.75),
        mat=pal["crimson"],
        bevel=0.018,
    )
    for side in (-1.0, 1.0):
        tanks.add_box(
            size=(4.84, 0.44, 0.24),
            center=(0.02, side * 0.94, 2.32),
            mat=pal["crimson"],
            bevel=0.012,
        )
        tanks.add_box(
            size=(4.88, 0.06, 0.045),
            center=(0.02, side * 1.165, 2.42),
            mat=pal["smokebox"],
            bevel=0.006,
        )
        wy = side * 1.162
        tanks.add_box(
            size=(4.46, 0.018, 0.032),
            center=(0.02, wy, 2.26),
            mat=pal["cream"],
            bevel=0.003,
        )
        tanks.add_box(
            size=(4.46, 0.018, 0.032),
            center=(0.02, wy, 1.42),
            mat=pal["cream"],
            bevel=0.003,
        )
        for px in (-2.20, 0.02, 2.24):
            tanks.add_box(
                size=(0.032, 0.018, 0.87),
                center=(px, wy, 1.84),
                mat=pal["cream"],
                bevel=0.003,
            )
        tanks.add_box(
            size=(0.36, 0.026, 0.16),
            center=(1.13, wy, 1.86),
            mat=pal["brass"],
            bevel=0.004,
        )
        for gx in (-2.38, 2.42):
            tanks.add_pipe(
                [
                    (gx, side * 1.16, 1.30),
                    (gx, side * 1.22, 1.36),
                    (gx, side * 1.22, 2.34),
                    (gx, side * 1.16, 2.40),
                ],
                radius=0.017,
                mat=pal["brass"],
                segments=8,
            )

    tanks.add_box(
        size=(0.94, 2.32, 0.24),
        center=(-1.93, 0.0, 2.32),
        mat=pal["crimson"],
        bevel=0.012,
    )
    for pz in (1.42, 2.26):
        tanks.add_box(
            size=(0.018, 2.04, 0.032),
            center=(-2.402, 0.0, pz),
            mat=pal["cream"],
            bevel=0.003,
        )
    for py in (-1.01, 1.01):
        tanks.add_box(
            size=(0.018, 0.032, 0.87),
            center=(-2.402, py, 1.84),
            mat=pal["cream"],
            bevel=0.003,
        )

    tanks.add_cyl(
        radius=0.28,
        depth=0.16,
        center=(-1.96, 0.0, 2.50),
        mat=pal["smokebox"],
        axis="Z",
        segments=20,
        bevel=0.008,
    )
    tanks.add_cyl(
        radius=0.31,
        depth=0.045,
        center=(-1.96, 0.0, 2.60),
        mat=pal["brass"],
        axis="Z",
        segments=20,
        bevel=0.008,
    )
    for side in (-1.0, 1.0):
        tanks.add_box(
            size=(0.68, 0.34, 0.24),
            center=(-1.94, side * 0.88, 2.54),
            mat=pal["smokebox"],
            bevel=0.010,
        )

    for ly in (0.58, 0.88):
        tanks.add_pipe(
            [(-2.46, ly, 1.24), (-2.46, ly, 2.52), (-2.34, ly, 2.58)],
            radius=0.016,
            mat=pal["steel_brushed"],
            segments=8,
        )
    for rz in (1.46, 1.72, 1.98, 2.24, 2.48):
        tanks.add_cyl(
            radius=0.013,
            depth=0.30,
            center=(-2.46, 0.73, rz),
            mat=pal["steel_brushed"],
            axis="Y",
            segments=8,
            bevel=0.002,
        )

    for side in (-1.0, 1.0):
        tanks.add_box(
            size=(0.12, 0.68, 0.62),
            center=(2.36, side * 0.82, 2.54),
            mat=pal["smokebox"],
            bevel=0.008,
        )
    tanks.add_box(
        size=(0.10, 0.96, 0.34),
        center=(2.32, 0.0, 2.38),
        mat=pal["cast_iron"],
        bevel=0.006,
    )
    tanks.build("Tender_WaterTanks", parent=root)

    # 4. Flared Coal Bunker + 28 Faceted Dark Anthracite Coal Chunks
    bunker = PartCollector()
    for side in (-1.0, 1.0):
        bunker.add_box(
            size=(3.80, 0.055, 0.54),
            center=(0.44, side * 0.98, 2.63),
            mat=pal["smokebox"],
            rotation=(-side * 0.34, 0.0, 0.0),
            bevel=0.008,
        )
        bunker.add_cyl(
            radius=0.028,
            depth=3.82,
            center=(0.44, side * 1.07, 2.88),
            mat=pal["smokebox"],
            axis="X",
            segments=12,
            bevel=0.004,
        )
        for gx in (-1.10, -0.35, 0.40, 1.15, 1.90):
            bunker.add_box(
                size=(0.05, 0.16, 0.46),
                center=(gx, side * 1.03, 2.62),
                mat=pal["smokebox"],
                rotation=(-side * 0.30, 0.0, 0.0),
                bevel=0.004,
            )

    bunker.add_box(
        size=(0.06, 2.02, 0.56),
        center=(-1.46, 0.0, 2.64),
        mat=pal["smokebox"],
        rotation=(0.0, -0.26, 0.0),
        bevel=0.008,
    )

    bm_mound = bmesh.new()
    bmesh.ops.create_icosphere(bm_mound, subdivisions=2, radius=1.0)
    for v in bm_mound.verts:
        v.co.x *= 1.80
        v.co.y *= 0.90
        v.co.z = max(v.co.z * 0.44, -0.25)
    bmesh.ops.translate(bm_mound, vec=Vector((0.42, 0.0, 2.52)), verts=bm_mound.verts)
    bunker.add_bm(bm_mound, pal["coal"])
    bunker.build("Coal_Bunker", parent=root)

    # 28 Compact Faceted Dark Anthracite Coal Chunks mounded organically in the bunker
    coal_layout = [
        # Central ridge chunks (peaking z ~ 2.95 .. 3.08)
        (-1.05, 0.00, 2.74, 0.19, (1.12, 0.95, 0.78)),
        (-0.65, -0.14, 2.82, 0.20, (1.18, 1.00, 0.80)),
        (-0.25, 0.16, 2.88, 0.21, (1.10, 1.12, 0.82)),
        (0.18, -0.08, 2.92, 0.22, (1.20, 1.02, 0.80)),
        (0.58, 0.12, 2.91, 0.21, (1.14, 1.08, 0.82)),
        (0.98, -0.10, 2.87, 0.20, (1.18, 0.95, 0.78)),
        (1.38, 0.08, 2.82, 0.19, (1.15, 1.00, 0.76)),
        (1.78, -0.05, 2.75, 0.18, (1.10, 0.94, 0.74)),
        (2.06, 0.02, 2.65, 0.17, (1.05, 0.90, 0.72)),
        # Left slope (+Y) anthracite chunks
        (-0.92, 0.46, 2.69, 0.18, (1.08, 0.92, 0.74)),
        (-0.48, 0.54, 2.76, 0.19, (1.15, 0.95, 0.78)),
        (-0.04, 0.60, 2.79, 0.19, (1.05, 1.08, 0.76)),
        (0.42, 0.56, 2.81, 0.20, (1.16, 0.98, 0.78)),
        (0.86, 0.58, 2.78, 0.19, (1.10, 1.02, 0.75)),
        (1.28, 0.53, 2.75, 0.18, (1.12, 0.90, 0.78)),
        (1.68, 0.44, 2.70, 0.17, (1.06, 0.95, 0.74)),
        (0.18, 0.78, 2.72, 0.16, (1.10, 0.88, 0.72)),
        (1.05, 0.76, 2.70, 0.16, (1.05, 0.90, 0.70)),
        # Right slope (-Y) anthracite chunks
        (-0.88, -0.44, 2.70, 0.18, (1.12, 0.94, 0.76)),
        (-0.42, -0.56, 2.77, 0.19, (1.08, 1.04, 0.78)),
        (0.02, -0.58, 2.80, 0.19, (1.16, 0.96, 0.78)),
        (0.46, -0.54, 2.82, 0.20, (1.12, 1.00, 0.80)),
        (0.90, -0.58, 2.78, 0.19, (1.16, 0.92, 0.76)),
        (1.32, -0.52, 2.74, 0.18, (1.08, 0.98, 0.76)),
        (1.72, -0.42, 2.69, 0.17, (1.10, 0.94, 0.74)),
        (-0.18, -0.76, 2.71, 0.16, (1.06, 0.88, 0.72)),
        (0.72, -0.78, 2.72, 0.17, (1.12, 0.88, 0.72)),
        (1.52, -0.74, 2.67, 0.16, (1.04, 0.90, 0.70)),
    ]
    coal_pc = PartCollector()
    for idx, (cx, cy, cz, rad, sc) in enumerate(coal_layout):
        bm_chunk = make_coal_chunk_bmesh(center=(cx, cy, cz), radius=rad, scale=sc, seed=101 + idx * 17)
        coal_pc.add_bm(bm_chunk, pal["coal"])
    coal_pc.build("Coal_Load_Chunks", parent=root)

    # 5. Glowing Red Rear Tail Lantern (`Tail_Lantern_Rear`)
    tail_pc = PartCollector()
    add_swiss_lantern(
        tail_pc,
        center=(-2.47, 0.0, 1.54),
        direction_x=-1.0,
        scale=0.95,
        body_mat=pal["crimson"],
        trim_mat=pal["brass"],
        lens_mat=pal["taillight_glow"],
    )
    tail_pc.build("Tail_Lantern_Rear", parent=root)

    # Export both .blend and .glb
    glb_path = MODELS_DIR / "glb" / "tender_coal_rhb.glb"
    blend_path = MODELS_DIR / "blend" / "tender_coal_rhb.blend"
    stats = core.export_asset(root, glb_path=glb_path, blend_path=blend_path)
    stats["nodes"] = [root.name] + [ch.name for ch in root.children]
    stats["coal_chunks"] = len(coal_layout)
    return stats


def main() -> None:
    loco_stats = build_loco_steam_rhb()
    tender_stats = build_tender_coal_rhb()
    summary = {
        "loco_steam_rhb": loco_stats,
        "tender_coal_rhb": tender_stats,
    }
    print("LOCOMOTIVE_BUILDER_SUMMARY=" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
