#!/usr/bin/env python3
"""High-Detail Blender 4.2 LTS (bpy + bmesh) Builder for 5 East Asia & Vietnam Core v5.0 Assets.

Constructs and exports 5 hero landmarks & props directly into `models/glb/` while
leaving `models/builders/world_landmarks_builder.py` untouched:
  1. landmark_torii_gate.glb        (Shinto Torii with basalt kamebara pedestals,
                                     curved kasagi/shimaki lintels, gakuzuka plaque,
                                     kusabi wedges & twin glowing stone ishidoro lanterns)
  2. landmark_japanese_pagoda.glb   (5-tier Japanese pagoda with stone ishigaki base,
                                     granite steps, curved upturned roofs, kawara tile ribs,
                                     tokyō brackets, exposed taruki rafters, mawari-en balconies,
                                     warm kumiko shoji windows & ornate bronze sōrin spire)
  3. landmark_vietnam_stilt_house.glb (Wooden stilt house with cross-braced stilts &
                                     deep stone piers, grounded 9-step wooden stair,
                                     drying veranda hiên phơi, warm glowing lattice windows,
                                     5-layer overlapping thatch/tile roof, rafters & khau cút)
  4. landmark_chinese_pavilion.glb  (Octagonal 2-tier Chinese pavilion with stepped granite
                                     plinth, 8 vermilion columns, patterned lattice railings,
                                     2-tier curved flying-eave jade roofs, dougong/rafters,
                                     golden hip ridges, glowing clerestory drum & silk lanterns)
  5. prop_wooden_sampan_boat.glb    (Curved hollow planked sampan with waterline at z=0.0,
                                     interior ribs/floorboards/thwarts, woven bamboo tunnel
                                     canopy with exterior hoop arches, steering oar & bow oil lamp)

Coordinate & Grounding Rules:
  - +Z is up; z = 0.0 is ground/water level.
  - All 4 land/shallows structures extend solid foundations down to z = -3.0.
  - `prop_wooden_sampan_boat` straddles waterline z = 0.0 (keel at z ~ -0.32).
  - Target exported `.glb` file size: 150–450 KB per asset.

Usage:
  /home/antigravity/tools/blender42/blender -b --factory-startup -P models/builders/landmarks_asia_builder.py
"""
from __future__ import annotations

import glob
import json
import math
import sys
from pathlib import Path


def _ensure_python_deps() -> None:
    """Allow Blender's embedded Python to locate numpy/bpy_core if needed."""
    repo_root = str(Path(__file__).resolve().parents[2])
    models_dir = str(Path(__file__).resolve().parents[1])
    for p in (repo_root, models_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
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

REPO_ROOT = Path(__file__).resolve().parents[2]
GLB_DIR = REPO_ROOT / "models" / "glb"


# ---------------------------------------------------------------------------
# Color & Material Helpers (compatible with cycles_shaders.harmonize_imported_materials)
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
    roughness: float = 0.86,
    metallic: float = 0.0,
    emission_hex: str | None = None,
    emission_strength: float = 0.0,
    specular_ior: float = 0.08,
) -> bpy.types.Material:
    em = hex_col(emission_hex) if emission_hex else None
    mat = core.make_material(
        name=name,
        color=hex_col(hex_str),
        roughness=roughness,
        metallic=metallic,
        emission_color=em,
        emission_strength=emission_strength,
    )
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is not None and metallic < 0.25 and "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(specular_ior)
    return mat


# ---------------------------------------------------------------------------
# Precision Procedural bmesh MeshBuilder
# ---------------------------------------------------------------------------


class MeshBuilder:
    """Accumulates clean bmesh architectural parts per material into one named mesh object."""

    def __init__(self, name: str, material: bpy.types.Material, parent: bpy.types.Object | None = None):
        self.name = name
        self.material = material
        self.parent = parent
        self.bm = bmesh.new()

    def _merge(self, part_bm: bmesh.types.BMesh, xform: Matrix | None = None) -> None:
        if xform is not None:
            bmesh.ops.transform(part_bm, matrix=xform, verts=part_bm.verts)
        part_bm.verts.ensure_lookup_table()
        vert_map: dict[bmesh.types.BMVert, bmesh.types.BMVert] = {}
        for v in part_bm.verts:
            vert_map[v] = self.bm.verts.new(v.co)
        for f in part_bm.faces:
            try:
                self.bm.faces.new([vert_map[v] for v in f.verts])
            except ValueError:
                pass
        part_bm.free()

    @staticmethod
    def _matrix_loc_rot(center: tuple[float, float, float], rot: tuple[float, float, float]) -> Matrix:
        return Matrix.Translation(Vector(center)) @ Euler(rot, "XYZ").to_matrix().to_4x4()

    @staticmethod
    def _basis_between(p0: Vector, p1: Vector) -> tuple[Vector, Matrix]:
        diff = p1 - p0
        length = diff.length
        if length < 1e-6:
            return Vector((0, 0, 1)), Matrix.Identity(4)
        z_ax = diff / length
        ref = Vector((0.0, 1.0, 0.0)) if abs(z_ax.z) > 0.92 else Vector((0.0, 0.0, 1.0))
        x_ax = ref.cross(z_ax).normalized()
        y_ax = z_ax.cross(x_ax).normalized()
        rot_m = Matrix((x_ax, y_ax, z_ax)).transposed().to_4x4()
        mid = (p0 + p1) * 0.5
        return diff, Matrix.Translation(mid) @ rot_m

    def add_box(
        self,
        size: tuple[float, float, float],
        center: tuple[float, float, float],
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        bevel: float = 0.0,
        bevel_segs: int = 1,
    ) -> None:
        sx, sy, sz = (max(1e-4, abs(v)) for v in size)
        part = bmesh.new()
        bmesh.ops.create_cube(part, size=1.0)
        bmesh.ops.scale(part, vec=Vector((sx, sy, sz)), verts=part.verts)
        if bevel > 0.0:
            off = min(bevel, min(sx, sy, sz) * 0.24)
            if off > 1e-4:
                bmesh.ops.bevel(part, geom=list(part.edges), offset=off, segments=bevel_segs, affect="EDGES")
        self._merge(part, self._matrix_loc_rot(center, rot))

    def add_box_z(
        self,
        sx: float,
        sy: float,
        z0: float,
        z1: float,
        x: float = 0.0,
        y: float = 0.0,
        rot_z: float = 0.0,
        bevel: float = 0.012,
        bevel_segs: int = 1,
    ) -> None:
        h = max(0.005, z1 - z0)
        self.add_box((sx, sy, h), (x, y, 0.5 * (z0 + z1)), (0.0, 0.0, rot_z), bevel=bevel, bevel_segs=bevel_segs)

    def add_frustum(
        self,
        r1: float,
        r2: float,
        depth: float,
        center: tuple[float, float, float],
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        segs: int = 16,
        bevel_caps: float = 0.0,
        bevel_segs: int = 1,
    ) -> None:
        part = bmesh.new()
        bmesh.ops.create_cone(
            part,
            cap_ends=True,
            cap_tris=(r1 < 1e-3 or r2 < 1e-3),
            segments=segs,
            radius1=max(0.0, r1),
            radius2=max(0.0, r2),
            depth=max(1e-3, depth),
        )
        if bevel_caps > 0.0 and r1 > 0.01 and r2 > 0.01:
            cap_edges = [e for e in part.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-4]
            off = min(bevel_caps, min(r1, r2) * 0.22, depth * 0.22)
            if cap_edges and off > 1e-4:
                bmesh.ops.bevel(part, geom=cap_edges, offset=off, segments=bevel_segs, affect="EDGES")
        self._merge(part, self._matrix_loc_rot(center, rot))

    def add_cylinder(
        self,
        radius: float,
        depth: float,
        center: tuple[float, float, float],
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        segs: int = 16,
        bevel_caps: float = 0.0,
    ) -> None:
        self.add_frustum(radius, radius, depth, center, rot=rot, segs=segs, bevel_caps=bevel_caps)

    def add_prism(
        self,
        poly_xy: list[tuple[float, float]],
        z0: float,
        z1: float,
        bevel: float = 0.0,
    ) -> None:
        if len(poly_xy) < 3:
            return
        part = bmesh.new()
        bot = [part.verts.new((px, py, z0)) for (px, py) in poly_xy]
        top = [part.verts.new((px, py, z1)) for (px, py) in poly_xy]
        n = len(poly_xy)
        part.faces.new(list(reversed(bot)))
        part.faces.new(top)
        for i in range(n):
            ni = (i + 1) % n
            part.faces.new([bot[i], bot[ni], top[ni], top[i]])
        bmesh.ops.recalc_face_normals(part, faces=part.faces)
        if bevel > 0.0:
            off = min(bevel, abs(z1 - z0) * 0.22)
            if off > 1e-4:
                bmesh.ops.bevel(part, geom=list(part.edges), offset=off, segments=1, affect="EDGES")
        self._merge(part)

    def add_beam_between(
        self,
        p0: tuple[float, float, float] | Vector,
        p1: tuple[float, float, float] | Vector,
        w: float,
        h: float,
        bevel: float = 0.008,
    ) -> None:
        v0 = Vector(p0)
        v1 = Vector(p1)
        diff, xform = self._basis_between(v0, v1)
        length = diff.length
        if length < 1e-4:
            return
        part = bmesh.new()
        bmesh.ops.create_cube(part, size=1.0)
        bmesh.ops.scale(part, vec=Vector((w, h, length)), verts=part.verts)
        if bevel > 0.0:
            off = min(bevel, min(w, h, length) * 0.22)
            if off > 1e-4:
                bmesh.ops.bevel(part, geom=list(part.edges), offset=off, segments=1, affect="EDGES")
        self._merge(part, xform)

    def add_rod_between(
        self,
        p0: tuple[float, float, float] | Vector,
        p1: tuple[float, float, float] | Vector,
        r0: float,
        r1: float,
        segs: int = 12,
        bevel_caps: float = 0.0,
    ) -> None:
        v0 = Vector(p0)
        v1 = Vector(p1)
        diff, xform = self._basis_between(v0, v1)
        length = diff.length
        if length < 1e-4:
            return
        part = bmesh.new()
        bmesh.ops.create_cone(
            part,
            cap_ends=True,
            cap_tris=(r0 < 1e-3 or r1 < 1e-3),
            segments=segs,
            radius1=max(0.0, r0),
            radius2=max(0.0, r1),
            depth=length,
        )
        if bevel_caps > 0.0 and r0 > 0.01 and r1 > 0.01:
            cap_edges = [e for e in part.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-4]
            off = min(bevel_caps, min(r0, r1) * 0.22, length * 0.20)
            if cap_edges and off > 1e-4:
                bmesh.ops.bevel(part, geom=cap_edges, offset=off, segments=1, affect="EDGES")
        self._merge(part, xform)

    def add_loft(
        self,
        rings: list[list[Vector]],
        closed_u: bool = True,
        cap_start: bool = False,
        cap_end: bool = False,
    ) -> None:
        if len(rings) < 2 or len(rings[0]) < 3:
            return
        part = bmesh.new()
        n = len(rings[0])
        bm_rings = [[part.verts.new(pt) for pt in ring] for ring in rings]
        limit_u = n if closed_u else (n - 1)
        for i in range(len(bm_rings) - 1):
            r0 = bm_rings[i]
            r1 = bm_rings[i + 1]
            for j in range(limit_u):
                nj = (j + 1) % n
                try:
                    part.faces.new((r0[j], r0[nj], r1[nj], r1[j]))
                except ValueError:
                    pass
        if cap_start:
            try:
                part.faces.new(list(reversed(bm_rings[0])))
            except ValueError:
                pass
        if cap_end:
            try:
                part.faces.new(bm_rings[-1])
            except ValueError:
                pass
        bmesh.ops.recalc_face_normals(part, faces=part.faces)
        self._merge(part)

    def add_lathe(
        self,
        profile_rz: list[tuple[float, float]],
        center: tuple[float, float, float] = (0.0, 0.0, 0.0),
        segs: int = 16,
        rot_z: float = 0.0,
        cap_ends: bool = True,
    ) -> None:
        """Revolve a (radius, z) profile around +Z, cleanly collapsing r <= 1e-4 poles."""
        if len(profile_rz) < 2:
            return
        part = bmesh.new()
        rings: list[tuple[bool, list[bmesh.types.BMVert]]] = []
        for r, z in profile_rz:
            if r <= 1e-4:
                v = part.verts.new((0.0, 0.0, z))
                rings.append((True, [v]))
            else:
                pts = []
                for k in range(segs):
                    ang = rot_z + k * (math.tau / segs)
                    pts.append(part.verts.new((math.cos(ang) * r, math.sin(ang) * r, z)))
                rings.append((False, pts))

        for i in range(len(rings) - 1):
            pole0, r0 = rings[i]
            pole1, r1 = rings[i + 1]
            if pole0 and pole1:
                continue
            elif pole0 and not pole1:
                p = r0[0]
                for k in range(segs):
                    nk = (k + 1) % segs
                    part.faces.new((p, r1[k], r1[nk]))
            elif not pole0 and pole1:
                p = r1[0]
                for k in range(segs):
                    nk = (k + 1) % segs
                    part.faces.new((r0[k], p, r0[nk]))
            else:
                for k in range(segs):
                    nk = (k + 1) % segs
                    part.faces.new((r0[k], r0[nk], r1[nk], r1[k]))

        if cap_ends:
            if not rings[0][0]:
                part.faces.new(list(reversed(rings[0][1])))
            if not rings[-1][0]:
                part.faces.new(rings[-1][1])

        bmesh.ops.recalc_face_normals(part, faces=part.faces)
        self._merge(part, Matrix.Translation(Vector(center)))

    def add_sphere(
        self,
        radius: float,
        center: tuple[float, float, float],
        scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
        subdivisions: int = 2,
    ) -> None:
        part = bmesh.new()
        bmesh.ops.create_icosphere(part, subdivisions=subdivisions, radius=radius)
        bmesh.ops.scale(part, vec=Vector(scale), verts=part.verts)
        self._merge(part, Matrix.Translation(Vector(center)))

    def add_torus(
        self,
        major_r: float,
        minor_r: float,
        center: tuple[float, float, float],
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        major_segs: int = 24,
        minor_segs: int = 10,
    ) -> None:
        rings: list[list[Vector]] = []
        xform = self._matrix_loc_rot(center, rot)
        for i in range(major_segs + 1):
            theta = (i % major_segs) * (math.tau / major_segs)
            ct, st = math.cos(theta), math.sin(theta)
            ring: list[Vector] = []
            for j in range(minor_segs):
                phi = j * (math.tau / minor_segs)
                r = major_r + math.cos(phi) * minor_r
                z = math.sin(phi) * minor_r
                ring.append(xform @ Vector((ct * r, st * r, z)))
            rings.append(ring)
        # Connect ring 0..major_segs-1 cleanly without overlap
        part = bmesh.new()
        bm_rings = [[part.verts.new(pt) for pt in ring] for ring in rings[:-1]]
        for i in range(major_segs):
            ni = (i + 1) % major_segs
            r0 = bm_rings[i]
            r1 = bm_rings[ni]
            for j in range(minor_segs):
                nj = (j + 1) % minor_segs
                part.faces.new((r0[j], r0[nj], r1[nj], r1[j]))
        bmesh.ops.recalc_face_normals(part, faces=part.faces)
        self._merge(part)

    def finalize(self, smooth: bool = True, auto_smooth_deg: float = 38.0) -> bpy.types.Object | None:
        if len(self.bm.verts) == 0 or len(self.bm.faces) == 0:
            self.bm.free()
            return None
        bmesh.ops.recalc_face_normals(self.bm, faces=self.bm.faces)
        if smooth:
            thresh = math.radians(auto_smooth_deg)
            sharp = [
                e
                for e in self.bm.edges
                if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > thresh
            ]
            if sharp:
                bmesh.ops.split_edges(self.bm, edges=sharp)
        mesh = bpy.data.meshes.new(f"{self.name}_mesh")
        self.bm.to_mesh(mesh)
        self.bm.free()
        for poly in mesh.polygons:
            poly.use_smooth = smooth
        obj = bpy.data.objects.new(self.name, mesh)
        bpy.context.collection.objects.link(obj)
        if self.parent is not None:
            obj.parent = self.parent
        core.assign_material(obj, self.material)
        return obj


def compute_bounds(root_obj: bpy.types.Object) -> tuple[list[float], list[float]]:
    bpy.context.view_layer.update()
    mins = [float("inf"), float("inf"), float("inf")]
    maxs = [float("-inf"), float("-inf"), float("-inf")]

    def _walk(obj: bpy.types.Object) -> None:
        if obj.type == "MESH":
            mw = obj.matrix_world
            for corner in obj.bound_box:
                p = mw @ Vector(corner)
                for ax in range(3):
                    mins[ax] = min(mins[ax], p[ax])
                    maxs[ax] = max(maxs[ax], p[ax])
        for ch in obj.children:
            _walk(ch)

    _walk(root_obj)
    return ([round(v, 3) for v in mins], [round(v, 3) for v in maxs])


def _export_glb(root: bpy.types.Object, builders: list[MeshBuilder], slug: str, smooth_flags: dict[str, bool] | None = None) -> dict:
    for mb in builders:
        use_smooth = True if smooth_flags is None else smooth_flags.get(mb.name, True)
        mb.finalize(smooth=use_smooth, auto_smooth_deg=38.0)

    GLB_DIR.mkdir(parents=True, exist_ok=True)
    glb_path = GLB_DIR / f"{slug}.glb"
    meta = core.export_asset(root, glb_path=glb_path, blend_path=None)
    bbox_min, bbox_max = compute_bounds(root)
    size_bytes = glb_path.stat().st_size
    meta["slug"] = slug
    meta["size_kb"] = round(size_bytes / 1024.0, 2)
    meta["bbox_min"] = bbox_min
    meta["bbox_max"] = bbox_max
    return meta


# ---------------------------------------------------------------------------
# 1. landmark_torii_gate.glb
# ---------------------------------------------------------------------------


def build_landmark_torii_gate() -> dict:
    core.reset_scene()
    root = core.create_empty("landmark_torii_gate")

    m_vermilion = mat_hex("ToriiMineralCinnabar", "#9E3022", roughness=0.84)
    m_lacquer = mat_hex("ToriiSumiCharcoal", "#23252A", roughness=0.82)
    m_basalt = mat_hex("ToriiMossyBasalt", "#3C3E40", roughness=0.92)
    m_granite = mat_hex("ToriiWeatheredGranite", "#7B776B", roughness=0.90)
    m_moss = mat_hex("ToriiMossRock", "#4D5E3C", roughness=0.94)
    m_straw = mat_hex("ToriiShimenawaStraw", "#B89B62", roughness=0.92)
    m_paper = mat_hex("ToriiShidePaper", "#EAE4D2", roughness=0.88)
    m_gold = mat_hex("ToriiAntiqueBronze", "#A8843E", roughness=0.55, metallic=0.45)
    m_glow = mat_hex(
        "ToriiLanternWarmGlow",
        "#FFB84E",
        roughness=0.35,
        emission_hex="#FFBA52",
        emission_strength=2.2,
    )

    mb_vermilion = MeshBuilder("Torii_VermilionTimber", m_vermilion, root)
    mb_lacquer = MeshBuilder("Torii_BlackLacquer", m_lacquer, root)
    mb_basalt = MeshBuilder("Torii_BasaltStone", m_basalt, root)
    mb_granite = MeshBuilder("Torii_GraniteStone", m_granite, root)
    mb_moss = MeshBuilder("Torii_MossBoulders", m_moss, root)
    mb_straw = MeshBuilder("Torii_ShimenawaRope", m_straw, root)
    mb_paper = MeshBuilder("Torii_ShidePaper", m_paper, root)
    mb_gold = MeshBuilder("Torii_GildedBronze", m_gold, root)
    mb_glow = MeshBuilder("Torii_LanternGlow", m_glow, root)

    pillar_x = 2.42
    top_x = 2.04
    pillar_top_z = 7.62

    # 1) Deep foundations down to z = -3.0 + kamebara stone pedestals + nemaki collars + leaning hashira pillars
    for side in (-1.0, 1.0):
        px = side * pillar_x
        tx = side * top_x
        # Battered 8-sided stone pier underground (-3.0 .. 0.05) + upper square stone pad
        mb_basalt.add_frustum(0.76, 0.64, 3.06, (px, 0.0, -1.47), segs=12, bevel_caps=0.02)
        mb_granite.add_box_z(1.30, 1.30, -0.25, 0.18, x=px, y=0.0, bevel=0.03, bevel_segs=2)

        # Turned bell-shaped basalt kamebara pedestal (0.14 .. 0.80)
        kamebara_prof = [
            (0.58, 0.14),
            (0.58, 0.24),
            (0.53, 0.36),
            (0.47, 0.56),
            (0.43, 0.72),
            (0.39, 0.80),
            (0.0, 0.80),
        ]
        mb_basalt.add_lathe(kamebara_prof, center=(px, 0.0, 0.0), segs=24)

        # Lower protective black nemaki sleeve aligned with pillar lean + bronze band rings
        lean_ratio = (tx - px) / pillar_top_z
        p_bot = Vector((px, 0.0, 0.72))
        p_nem_top = Vector((px + lean_ratio * 1.42, 0.0, 1.42))
        mb_lacquer.add_rod_between(p_bot, p_nem_top, 0.395, 0.382, segs=24, bevel_caps=0.015)
        mb_gold.add_cylinder(0.405, 0.06, (p_nem_top.x, 0.0, 1.40), rot=(0.0, side * 0.05, 0.0), segs=24, bevel_caps=0.01)

        # Main vermilion hashira pillar with gentle entasis taper + top daiwa lacquer collar
        p_top = Vector((tx, 0.0, pillar_top_z))
        mb_vermilion.add_rod_between(Vector((px + lean_ratio * 1.30, 0.0, 1.30)), p_top, 0.355, 0.305, segs=28)
        mb_lacquer.add_cylinder(0.385, 0.24, (tx - lean_ratio * 0.14, 0.0, 7.45), rot=(0.0, side * 0.05, 0.0), segs=24, bevel_caps=0.02)
        mb_gold.add_cylinder(0.392, 0.045, (tx - lean_ratio * 0.26, 0.0, 7.33), rot=(0.0, side * 0.05, 0.0), segs=24)

    # 2) Lower tie beam (nuki) with curved flared ends, bronze end caps, and twin kusabi wedges per pillar
    nuki_z = 5.88
    nuki_rings: list[list[Vector]] = []
    for si in range(21):
        t = -1.0 + 2.0 * (si / 20.0)
        x = t * 3.92
        at = abs(t)
        lift = 0.08 * max(0.0, (at - 0.62) / 0.38) ** 1.8
        hz = 0.21 * (1.0 - 0.14 * max(0.0, (at - 0.65) / 0.35))
        hy = 0.145
        zc = nuki_z + lift
        nuki_rings.append(
            [
                Vector((x, -hy, zc - hz)),
                Vector((x, hy, zc - hz)),
                Vector((x, hy, zc + hz)),
                Vector((x, -hy, zc + hz)),
            ]
        )
    mb_vermilion.add_loft(nuki_rings, closed_u=True, cap_start=True, cap_end=True)

    for side in (-1.0, 1.0):
        # Bronze nuki end sleeve
        mb_gold.add_box((0.10, 0.31, 0.39), (side * 3.91, 0.0, nuki_z + 0.08), rot=(0.0, -side * 0.10, 0.0), bevel=0.01)
        # Kusabi wedges on both sides of pillar top & bottom of nuki
        px_nuki = side * (pillar_x + (top_x - pillar_x) * (nuki_z / pillar_top_z))
        for w_dir in (-1.0, 1.0):
            wx = px_nuki + w_dir * 0.34
            mb_lacquer.add_box((0.26, 0.38, 0.14), (wx, 0.0, nuki_z + 0.24), rot=(0.0, w_dir * 0.06, 0.0), bevel=0.012)
            mb_lacquer.add_box((0.22, 0.36, 0.11), (wx, 0.0, nuki_z - 0.22), rot=(0.0, -w_dir * 0.05, 0.0), bevel=0.010)
            mb_gold.add_box((0.04, 0.39, 0.13), (wx + w_dir * 0.12, 0.0, nuki_z + 0.24), bevel=0.005)

    # 3) Central Gakuzuka nameplate (frame, vermilion bezel, gold plaque, calligraphy relief, corner studs)
    gaku_z = 6.76
    mb_lacquer.add_box((1.02, 0.44, 1.38), (0.0, 0.0, gaku_z), bevel=0.035, bevel_segs=2)
    mb_vermilion.add_box((0.84, 0.47, 1.18), (0.0, 0.0, gaku_z), bevel=0.020)
    mb_gold.add_box((0.68, 0.49, 1.00), (0.0, 0.0, gaku_z), bevel=0.015)
    # Center pillar behind plaque + top/bottom moldings
    mb_lacquer.add_box((0.40, 0.30, 1.56), (0.0, 0.0, gaku_z), bevel=0.02)
    for yf in (-0.255, 0.255):
        # Stylized plaque relief strokes & 4 corner bronze studs on front & back
        mb_lacquer.add_box((0.38, 0.03, 0.07), (0.0, yf, gaku_z + 0.28), bevel=0.005)
        mb_lacquer.add_box((0.08, 0.03, 0.46), (0.0, yf, gaku_z + 0.04), bevel=0.005)
        mb_lacquer.add_box((0.32, 0.03, 0.07), (0.0, yf, gaku_z - 0.02), bevel=0.005)
        mb_lacquer.add_box((0.40, 0.03, 0.07), (0.0, yf, gaku_z - 0.28), bevel=0.005)
        for sx in (-0.30, 0.30):
            for sz in (-0.46, 0.46):
                mb_gold.add_cylinder(0.035, 0.04, (sx, yf, gaku_z + sz), rot=(math.pi * 0.5, 0.0, 0.0), segs=10)

    # 4) Swept curved Shimaki (vermilion) & Kasagi (black lacquer cap) across 29 stations
    stations = 29
    shimaki_rings: list[list[Vector]] = []
    kasagi_rings: list[list[Vector]] = []
    gold_trim_rings: list[list[Vector]] = []

    for i in range(stations):
        t = -1.0 + 2.0 * (i / (stations - 1))
        at = abs(t)
        x = t * 4.92
        sori = 0.68 * (at ** 2.35)
        flare_y = 1.0 + 0.14 * (at ** 1.9)
        taper_z = 1.0 - 0.10 * (at ** 2.0)

        z_bot = 7.48 + sori
        z_mid = z_bot + 0.38 * taper_z
        hy_s = 0.24 * flare_y

        # Slight upward splay at tip ends for classic kasagi bevel silhouette
        shimaki_rings.append(
            [
                Vector((x * 0.94, -hy_s, z_bot)),
                Vector((x * 0.94, hy_s, z_bot)),
                Vector((x * 0.955, hy_s * 1.10, z_mid)),
                Vector((x * 0.955, -hy_s * 1.10, z_mid)),
            ]
        )

        # Gold fillet bead between shimaki & kasagi
        gold_trim_rings.append(
            [
                Vector((x * 0.955, -hy_s * 1.14, z_mid - 0.03)),
                Vector((x * 0.955, hy_s * 1.14, z_mid - 0.03)),
                Vector((x * 0.962, hy_s * 1.18, z_mid + 0.04)),
                Vector((x * 0.962, -hy_s * 1.18, z_mid + 0.04)),
            ]
        )

        # Pentagon pitched kasagi profile (wider overhang + center ridge!)
        hy_k = 0.34 * flare_y
        z_k0 = z_mid + 0.03
        z_k1 = z_k0 + 0.20 * taper_z
        z_ridge = z_k0 + 0.34 * taper_z
        kasagi_rings.append(
            [
                Vector((x, -hy_k, z_k0)),
                Vector((x, hy_k, z_k0)),
                Vector((x * 1.015, hy_k * 1.08, z_k1)),
                Vector((x * 1.015, 0.0, z_ridge)),
                Vector((x * 1.015, -hy_k * 1.08, z_k1)),
            ]
        )

    mb_vermilion.add_loft(shimaki_rings, closed_u=True, cap_start=True, cap_end=True)
    mb_gold.add_loft(gold_trim_rings, closed_u=True, cap_start=True, cap_end=True)
    mb_lacquer.add_loft(kasagi_rings, closed_u=True, cap_start=True, cap_end=True)

    # End caps on kasagi wings (flush at flared wing ends x = ±4.92*1.015)
    for side in (-1.0, 1.0):
        z_end = 7.48 + 0.68
        mb_gold.add_box((0.05, 0.72, 0.24), (side * 4.92 * 1.015, 0.0, z_end + 0.45), rot=(0.0, -side * 0.28, 0.0), bevel=0.01)

    # 5) Twin flanking Ishidoro stone lanterns at (±4.22, -1.35) with z=-3.0 piers & warm glowing cores
    for side in (-1.0, 1.0):
        lx = side * 4.22
        ly = -1.35
        # Deep tapered pier (-3.0 .. 0.05) + 2-tier hexagonal granite plinth
        mb_basalt.add_frustum(0.56, 0.46, 3.06, (lx, ly, -1.47), segs=8, bevel_caps=0.02)
        mb_granite.add_cylinder(0.68, 0.22, (lx, ly, 0.08), segs=6, bevel_caps=0.02)
        mb_basalt.add_cylinder(0.54, 0.18, (lx, ly, 0.26), segs=6, bevel_caps=0.02)

        # Turned Sao shaft with central bulbous band + lotus chudai platform
        sao_prof = [
            (0.42, 0.34),
            (0.32, 0.46),
            (0.20, 0.56),
            (0.18, 0.88),
            (0.25, 0.96),
            (0.18, 1.04),
            (0.17, 1.38),
            (0.26, 1.48),
            (0.48, 1.62),
            (0.54, 1.72),
            (0.48, 1.76),
            (0.0, 1.76),
        ]
        mb_granite.add_lathe(sao_prof, center=(lx, ly, 0.0), segs=18)

        # Open 6-pillar firebox (hibukuro) + warm glowing inner core + lattice mullions
        mb_glow.add_cylinder(0.27, 0.50, (lx, ly, 2.02), segs=12)
        for ki in range(6):
            ang = ki * (math.tau / 6.0)
            px = lx + math.cos(ang) * 0.34
            py = ly + math.sin(ang) * 0.34
            mb_basalt.add_cylinder(0.045, 0.56, (px, py, 2.02), segs=8)
            ang_next = (ki + 1) * (math.tau / 6.0)
            nx = lx + math.cos(ang_next) * 0.34
            ny = ly + math.sin(ang_next) * 0.34
            mb_basalt.add_beam_between((px, py, 2.02), (nx, ny, 2.02), 0.028, 0.028, bevel=0.004)
            mb_basalt.add_beam_between((px, py, 2.26), (nx, ny, 2.26), 0.045, 0.045, bevel=0.006)
        mb_basalt.add_cylinder(0.42, 0.08, (lx, ly, 2.30), segs=6, bevel_caps=0.01)

        # Curved hexagonal upturned Kasa umbrella roof (lofted across 5 hex rings)
        kasa_specs = [
            (0.88, 2.32, 0.09),
            (0.76, 2.34, 0.03),
            (0.52, 2.48, 0.0),
            (0.26, 2.68, 0.0),
            (0.11, 2.78, 0.0),
        ]
        kasa_rings: list[list[Vector]] = []
        for rad, kz, lift in kasa_specs:
            ring = []
            for ki in range(6):
                ang = ki * (math.tau / 6.0)
                ring.append(Vector((lx + math.cos(ang) * rad, ly + math.sin(ang) * rad, kz + lift)))
            kasa_rings.append(ring)
        mb_granite.add_loft(kasa_rings, closed_u=True, cap_start=True, cap_end=True)

        # 6 corner warabite curls seated directly onto kasa corners & carved hoju jewel finial
        for ki in range(6):
            ang = ki * (math.tau / 6.0)
            mb_basalt.add_frustum(0.068, 0.030, 0.14, (lx + math.cos(ang) * 0.83, ly + math.sin(ang) * 0.83, 2.43), rot=(0.0, 0.0, ang), segs=6)
        hoju_prof = [
            (0.18, 2.76),
            (0.20, 2.82),
            (0.10, 2.86),
            (0.17, 2.98),
            (0.13, 3.10),
            (0.04, 3.22),
            (0.0, 3.27),
        ]
        mb_basalt.add_lathe(hoju_prof, center=(lx, ly, 0.0), segs=16)

    # 6) Artisanal Shimenawa braided straw rope beneath Nuki + 5 folded white Shide streamers + outer mossy stones
    shime_stations = 13
    shime_segs = 10
    shime_rings: list[list[Vector]] = []
    for si in range(shime_stations):
        t = -1.0 + 2.0 * (si / (shime_stations - 1))
        sx = t * 1.96
        sz = 5.58 - 0.36 * (1.0 - t * t)
        # Thick twisted belly in center tapering cleanly toward pillar anchors
        rad = 0.048 + 0.105 * (1.0 - t * t) ** 0.85
        ring = []
        for k in range(shime_segs):
            ang = k * (math.tau / shime_segs)
            ring.append(Vector((sx, math.cos(ang) * rad, sz + math.sin(ang) * rad)))
        shime_rings.append(ring)
    mb_straw.add_loft(shime_rings, closed_u=True, cap_start=True, cap_end=True)

    # Twisted rope tie collars around both pillars at nuki height + hanging straw tassels
    for side in (-1.0, 1.0):
        px_s = side * 2.13
        mb_straw.add_cylinder(0.355, 0.14, (px_s, 0.0, 5.56), rot=(0.0, side * 0.05, 0.0), segs=12)

    # 5 white folded paper shide zigzags hanging cleanly beneath shimenawa
    for sh_x in (-1.22, -0.62, 0.0, 0.62, 1.22):
        t_sh = sh_x / 1.96
        z_top = 5.58 - 0.36 * (1.0 - t_sh * t_sh) - (0.048 + 0.105 * (1.0 - t_sh * t_sh) ** 0.85) + 0.02
        for zi, (dz, dx_o, tilt_s) in enumerate(((-0.08, 0.0, 0.25), (-0.21, 0.045, -0.35), (-0.34, -0.02, 0.30))):
            mb_paper.add_box((0.10, 0.025, 0.15), (sh_x + dx_o, 0.0, z_top + dz), rot=(0.0, tilt_s, 0.0))

    # Low weathered mossy boulders around outer pedestals & lanterns (center gate x in [-1.7, +1.7] stays completely open)
    moss_spots = (
        (-3.22, 0.42, 0.12, (0.55, 0.42, 0.32)),
        (3.26, -0.46, 0.10, (0.52, 0.40, 0.28)),
        (-4.95, -1.78, 0.08, (0.48, 0.36, 0.26)),
        (4.92, -1.72, 0.09, (0.46, 0.38, 0.28)),
    )
    for mx, my, mz, msc in moss_spots:
        mb_moss.add_sphere(0.65, (mx, my, mz), msc, subdivisions=1)

    return _export_glb(
        root,
        [mb_vermilion, mb_lacquer, mb_basalt, mb_granite, mb_moss, mb_straw, mb_paper, mb_gold, mb_glow],
        "landmark_torii_gate",
    )


# ---------------------------------------------------------------------------
# 2. landmark_japanese_pagoda.glb
# ---------------------------------------------------------------------------


def build_landmark_japanese_pagoda() -> dict:
    core.reset_scene()
    root = core.create_empty("landmark_japanese_pagoda")

    m_stone_base = mat_hex("PagodaIshigakiStone", "#5B5B53", roughness=0.92)
    m_granite = mat_hex("PagodaGranitePlinth", "#858072", roughness=0.88)
    m_vermilion = mat_hex("PagodaMineralCinnabar", "#9C2F22", roughness=0.84)
    m_plaster = mat_hex("PagodaShikkuiCream", "#DDD2BA", roughness=0.88)
    m_dark_wood = mat_hex("PagodaCedarDark", "#362419", roughness=0.88)
    m_roof_slate = mat_hex("PagodaRoofTileSlate", "#303B45", roughness=0.82)
    m_ridge_slate = mat_hex("PagodaRidgeSlate", "#4E5A63", roughness=0.84)
    m_moss_stone = mat_hex("PagodaMossStone", "#4C5E3B", roughness=0.94)
    m_bronze = mat_hex("PagodaBronzeSorin", "#A9843E", roughness=0.54, metallic=0.48)
    m_glow = mat_hex(
        "PagodaShojiWarmGlow",
        "#FFC15A",
        roughness=0.35,
        emission_hex="#FFBA4C",
        emission_strength=2.0,
    )

    mb_stone = MeshBuilder("Pagoda_StoneFoundation", m_stone_base, root)
    mb_granite = MeshBuilder("Pagoda_GranitePodium", m_granite, root)
    mb_vermilion = MeshBuilder("Pagoda_VermilionTimber", m_vermilion, root)
    mb_plaster = MeshBuilder("Pagoda_PlasterWalls", m_plaster, root)
    mb_wood = MeshBuilder("Pagoda_DarkTimber", m_dark_wood, root)
    mb_roof = MeshBuilder("Pagoda_CurvedRoofs", m_roof_slate, root)
    mb_ridge = MeshBuilder("Pagoda_HipRidges", m_ridge_slate, root)
    mb_moss = MeshBuilder("Pagoda_MossStones", m_moss_stone, root)
    mb_bronze = MeshBuilder("Pagoda_BronzeSorin", m_bronze, root)
    mb_glow = MeshBuilder("Pagoda_ShojiGlow", m_glow, root)

    # 1) Battered stone ishigaki foundation down to z = -3.0 + 2-tier granite podium + front entrance steps
    # Tapered battered stone retaining wall (-3.0 .. 0.15)
    mb_stone.add_frustum(5.95, 5.45, 3.16, (0.0, 0.0, -1.42), rot=(0.0, 0.0, math.pi * 0.25), segs=4, bevel_caps=0.0)
    # Stone water-table & granite podium tiers (0.05 .. 1.48)
    mb_stone.add_box_z(7.85, 7.85, -0.10, 0.30, bevel=0.03, bevel_segs=1)
    mb_granite.add_box_z(7.45, 7.45, 0.25, 0.92, bevel=0.025, bevel_segs=1)
    mb_granite.add_box_z(6.80, 6.80, 0.88, 1.48, bevel=0.025, bevel_segs=1)
    mb_granite.add_box_z(6.45, 6.45, 1.44, 1.56, bevel=0.0)

    # Low mossy stone corner accents around ground perimeter (z = -0.05 .. 0.32)
    for mx, my in ((-3.95, -3.75), (3.95, -3.75), (-3.95, 3.85), (3.95, 3.85)):
        mb_moss.add_sphere(0.45, (mx, my, 0.12), (1.05, 0.85, 0.55), subdivisions=1)

    # Front (-Y) 7-step stone stairway anchored down to z = -3.0
    mb_stone.add_box_z(2.45, 1.85, -3.0, 0.20, x=0.0, y=-4.18, bevel=0.0)
    stair_steps = 7
    y_start = -4.92
    y_end = -3.38
    for si in range(stair_steps):
        t0 = si / stair_steps
        t1 = (si + 1) / stair_steps
        sy0 = y_start + t0 * (y_end - y_start)
        sy1 = y_start + t1 * (y_end - y_start) + 0.04
        sz_top = 0.20 + t1 * (1.48 - 0.20)
        mb_granite.add_box_z(1.88, sy1 - sy0, -0.05, sz_top, x=0.0, y=0.5 * (sy0 + sy1), bevel=0.0)
    # Cheek balustrades & lotus post caps
    for sx in (-1.06, 1.06):
        mb_stone.add_beam_between((sx, -4.95, 0.45), (sx, -3.35, 1.72), 0.24, 0.56, bevel=0.0)
        mb_granite.add_box_z(0.32, 0.34, 0.0, 0.92, x=sx, y=-4.98, bevel=0.015)
        mb_bronze.add_frustum(0.11, 0.02, 0.22, (sx, -4.98, 1.02), segs=6)

    # Helper for adding curved square upturned pagoda roof + underside soffit + rafters + kawara ribs
    def _add_pagoda_roof(tier_idx: int, z_eave: float, core_w: float, roof_span: float, s: float) -> float:
        half_span = roof_span * 0.5
        apex_h = 1.48 * s
        rings_top: list[list[Vector]] = []
        rings_bot: list[list[Vector]] = []
        steps = 4
        pts_per_side = 3

        def _square_curved_ring(frac: float, z_off: float) -> list[Vector]:
            r_half = (0.36 * core_w) + frac * (half_span - 0.36 * core_w)
            z_slope = z_eave + apex_h * ((1.0 - frac) ** 1.38)
            ring: list[Vector] = []
            for side_i in range(4):
                for j in range(pts_per_side):
                    u = -1.0 + 2.0 * (j / pts_per_side)
                    corner_fac = abs(u) ** 2.2
                    flare_out = 1.0 + (0.095 * (frac ** 1.7)) * corner_fac
                    corner_lift = (0.38 * s) * (frac ** 2.1) * corner_fac
                    lx = r_half * u * flare_out
                    ly = -r_half * flare_out
                    ang = side_i * (math.pi * 0.5)
                    ca, sa = math.cos(ang), math.sin(ang)
                    wx = lx * ca - ly * sa
                    wy = lx * sa + ly * ca
                    ring.append(Vector((wx, wy, z_slope + corner_lift + z_off)))
            return ring

        for k in range(steps):
            frac = k / (steps - 1)
            thick = (0.18 - 0.04 * frac) * s
            rings_top.append(_square_curved_ring(frac, 0.0))
            rings_bot.append(_square_curved_ring(frac, -thick))

        mb_roof.add_loft(rings_top, closed_u=True, cap_start=True, cap_end=False)
        mb_wood.add_loft(list(reversed(rings_bot)), closed_u=True, cap_start=False, cap_end=False)
        mb_roof.add_loft([rings_top[-1], rings_bot[-1]], closed_u=True, cap_start=False, cap_end=False)

        # Raised kawara ceramic tile ribs running down each of the 4 faces
        rib_count = 5 if tier_idx < 1 else (3 if tier_idx < 3 else 2)
        for side_i in range(4):
            ang = side_i * (math.pi * 0.5)
            ca, sa = math.cos(ang), math.sin(ang)
            for ri in range(rib_count):
                u = 0.0 if rib_count == 1 else (-0.76 + 1.52 * (ri / (rib_count - 1)))
                r0 = 0.42 * core_w
                r1 = half_span * (1.0 + 0.06 * (abs(u) ** 2.0))
                z0 = z_eave + apex_h * 0.85 + 0.05
                z1 = z_eave + (0.34 * s) * (abs(u) ** 2.2) + 0.02
                p0 = Vector(((r0 * u) * ca - (-r0) * sa, (r0 * u) * sa + (-r0) * ca, z0))
                p1 = Vector(((r1 * u) * ca - (-r1) * sa, (r1 * u) * sa + (-r1) * ca, z1))
                mb_roof.add_beam_between(p0, p1, 0.058 * s, 0.058 * s, bevel=0.0)

        # 4 curved weathered silver-slate hip ridges + corner ornaments + hanging bronze bells (fūtaku)
        for ci in range(4):
            ang = ci * (math.pi * 0.5) + math.pi * 0.25
            ca, sa = math.cos(ang), math.sin(ang)
            pts_hip = []
            for hi in range(3):
                f = hi / 2.0
                r_hip = (0.38 * core_w + f * (half_span - 0.38 * core_w)) * (1.0 + 0.095 * (f ** 1.7)) * math.sqrt(2.0)
                z_hip = z_eave + apex_h * ((1.0 - f) ** 1.38) + (0.38 * s) * (f ** 2.1) + 0.07 * s
                pts_hip.append(Vector((ca * r_hip, sa * r_hip, z_hip)))
            for hi in range(2):
                mb_ridge.add_beam_between(pts_hip[hi], pts_hip[hi + 1], 0.14 * s, 0.12 * s, bevel=0.0)
            tip = pts_hip[-1]
            mb_bronze.add_frustum(0.11 * s, 0.02 * s, 0.22 * s, (tip.x, tip.y, tip.z + 0.08 * s), segs=5)
            mb_bronze.add_frustum(0.085 * s, 0.03 * s, 0.22 * s, (tip.x * 0.94, tip.y * 0.94, tip.z - 0.26 * s), segs=5)

        # Radiating exposed underside rafters (taruki)
        rafter_n = 3 if tier_idx < 3 else 2
        for side_i in range(4):
            ang = side_i * (math.pi * 0.5)
            ca, sa = math.cos(ang), math.sin(ang)
            for ri in range(rafter_n):
                u = -0.78 + 1.56 * (ri / max(1, rafter_n - 1))
                r_in = 0.45 * core_w
                r_out = half_span * 0.96
                z_in = z_eave + apex_h * 0.55 - 0.12 * s
                z_out = z_eave + (0.32 * s) * (abs(u) ** 2.2) - 0.14 * s
                p0 = Vector(((r_in * u) * ca - (-r_in) * sa, (r_in * u) * sa + (-r_in) * ca, z_in))
                p1 = Vector(((r_out * u) * ca - (-r_out) * sa, (r_out * u) * sa + (-r_out) * ca, z_out))
                mb_vermilion.add_beam_between(p0, p1, 0.068 * s, 0.082 * s, bevel=0.0)

        return z_eave + apex_h * 0.56

    # 2) Build 5 tapering pagoda tiers
    z = 1.54
    for tier in range(5):
        s = 1.0 - tier * 0.115
        w = 4.25 * s
        h = 2.30 * (1.0 if tier == 0 else (0.91 - tier * 0.03))
        hw = w * 0.5

        mb_plaster.add_box_z(w - 0.06, w - 0.06, z, z + h, bevel=0.0)
        if tier == 0:
            mb_vermilion.add_box_z(w + 0.18, w + 0.18, z, z + 0.18 * s, bevel=0.0)
        mb_vermilion.add_box_z(w + 0.22, w + 0.22, z + h - 0.22 * s, z + h + 0.04, bevel=0.0)

        # Perimeter columns + tokyō brackets (12 cols on lower 3 tiers, 8 cols on upper 2 tiers)
        bay_coords = (-hw, -hw * 0.34, hw * 0.34, hw) if tier < 3 else (-hw, 0.0, hw)
        col_segs = 8 if tier == 0 else 6
        for bx in bay_coords:
            for by in bay_coords:
                if abs(abs(bx) - hw) > 1e-3 and abs(abs(by) - hw) > 1e-3:
                    continue
                is_corner = abs(abs(bx) - hw) < 1e-3 and abs(abs(by) - hw) < 1e-3
                cr = (0.145 if is_corner else 0.115) * s
                mb_vermilion.add_cylinder(cr, h, (bx, by, z + h * 0.5), segs=col_segs, bevel_caps=0.0)
                if tier == 0:
                    mb_granite.add_cylinder(cr * 1.38, 0.14, (bx, by, z + 0.04), segs=6, bevel_caps=0.0)
                if is_corner or tier < 2:
                    mb_vermilion.add_box((cr * 3.1, cr * 3.1, 0.16 * s), (bx, by, z + h - 0.04 * s), bevel=0.0)
                if is_corner:
                    mb_wood.add_box((cr * 4.0, cr * 4.0, 0.14 * s), (bx, by, z + h + 0.10 * s), bevel=0.0)

        # Wrap-around mawari-en balcony deck & kōran perimeter railings on every tier
        bal_w = w + 1.20 * s
        bal_h_pos = z + 0.04
        if tier > 0:
            mb_wood.add_box_z(bal_w, bal_w, bal_h_pos - 0.14 * s, bal_h_pos + 0.04, bevel=0.0)
        rail_r = bal_w * 0.5 - 0.06 * s
        rail_z0 = z + 0.05
        rail_z1 = rail_z0 + 0.44 * s
        for side_i in range(4):
            ang = side_i * (math.pi * 0.5)
            ca, sa = math.cos(ang), math.sin(ang)
            skip_front = tier == 0 and side_i == 0
            if not skip_front:
                p_top0 = Vector((-(rail_r + 0.16 * s) * ca - (-rail_r) * sa, -(rail_r + 0.16 * s) * sa + (-rail_r) * ca, rail_z1))
                p_top1 = Vector(((rail_r + 0.16 * s) * ca - (-rail_r) * sa, (rail_r + 0.16 * s) * sa + (-rail_r) * ca, rail_z1))
                mb_vermilion.add_beam_between(p_top0, p_top1, 0.075 * s, 0.075 * s, bevel=0.0)
                p_mid0 = Vector((-rail_r * ca - (-rail_r) * sa, -rail_r * sa + (-rail_r) * ca, 0.5 * (rail_z0 + rail_z1)))
                p_mid1 = Vector((rail_r * ca - (-rail_r) * sa, rail_r * sa + (-rail_r) * ca, 0.5 * (rail_z0 + rail_z1)))
                mb_vermilion.add_beam_between(p_mid0, p_mid1, 0.055 * s, 0.055 * s, bevel=0.0)
                bal_us = (-0.45, 0.45) if tier < 2 else (0.0,)
                for u in bal_us:
                    rx = (rail_r * u) * ca - (-rail_r) * sa
                    ry = (rail_r * u) * sa + (-rail_r) * ca
                    mb_vermilion.add_box_z(0.055 * s, 0.055 * s, rail_z0, rail_z1, x=rx, y=ry, rot_z=ang, bevel=0.0)
            else:
                for sx in (-1.0, 1.0):
                    mb_vermilion.add_box_z(0.95, 0.075, rail_z1 - 0.06, rail_z1, x=sx * 1.98, y=-rail_r, bevel=0.0)
                    mb_vermilion.add_box_z(0.95, 0.055, rail_z0 + 0.18, rail_z0 + 0.24, x=sx * 1.98, y=-rail_r, bevel=0.0)
                    for bx_off in (1.52, 2.38):
                        mb_vermilion.add_box_z(0.06, 0.06, rail_z0, rail_z1, x=sx * bx_off, y=-rail_r, bevel=0.0)
        for cx in (-rail_r, rail_r):
            for cy in (-rail_r, rail_r):
                mb_vermilion.add_box_z(0.095 * s, 0.095 * s, rail_z0, rail_z1 + 0.09 * s, x=cx, y=cy, bevel=0.0)
                mb_bronze.add_frustum(0.06 * s, 0.015 * s, 0.14 * s, (cx, cy, rail_z1 + 0.15 * s), segs=5)

        # Warm glowing shoji windows with kumiko wood lattice on all 4 faces
        win_w = hw * 0.54
        win_h = h * 0.44
        win_z = z + h * 0.50
        for side_i in range(4):
            ang = side_i * (math.pi * 0.5)
            ca, sa = math.cos(ang), math.sin(ang)
            face_y = -(hw - 0.01)
            wx = -face_y * sa
            wy = face_y * ca
            if tier == 0 and side_i == 0:
                mb_wood.add_box((hw * 0.62, 0.16, h * 0.68), (0.0, -hw, z + h * 0.36), bevel=0.0)
                mb_vermilion.add_box((hw * 0.54, 0.20, h * 0.62), (0.0, -hw, z + h * 0.35), bevel=0.0)
                mb_glow.add_box((hw * 0.40, 0.22, h * 0.24), (0.0, -hw, z + h * 0.50), bevel=0.0)
                for lx in (-0.82, 0.82):
                    mb_bronze.add_cylinder(0.08, 0.05, (lx, -hw - 0.36, z + h * 0.72), segs=6)
                    mb_glow.add_cylinder(0.11, 0.24, (lx, -hw - 0.36, z + h * 0.58), segs=6)
                    mb_bronze.add_cylinder(0.09, 0.05, (lx, -hw - 0.36, z + h * 0.44), segs=6)
            else:
                mb_wood.add_box((win_w + 0.10 * s, 0.14 * s, win_h + 0.10 * s), (wx, wy, win_z), (0, 0, ang), bevel=0.0)
                mb_glow.add_box((win_w, 0.16 * s, win_h), (wx, wy, win_z), (0, 0, ang), bevel=0.0)
                mb_wood.add_box((0.035 * s, 0.18 * s, win_h), (wx, wy, win_z), (0, 0, ang))
                if tier < 3:
                    mb_wood.add_box((win_w, 0.18 * s, 0.035 * s), (wx, wy, win_z), (0, 0, ang))

        roof_span = w + 3.05 * s
        z = _add_pagoda_roof(tier, z + h + 0.06 * s, w, roof_span, s)

    # 3) Top bronze collar & ornate Sōrin spire (roban, fukubachi, 9 kurin rings, suien flame collar, hōju finial)
    mb_roof.add_box_z(1.20, 1.20, z - 0.12, z + 0.24, bevel=0.0)
    mb_bronze.add_box_z(0.96, 0.96, z + 0.20, z + 0.56, bevel=0.0)

    sorin_prof = [
        (0.46, z + 0.54),
        (0.48, z + 0.68),
        (0.38, z + 0.88),
        (0.22, z + 0.96),
        (0.16, z + 1.04),
        (0.13, z + 3.20),
        (0.18, z + 3.32),
        (0.08, z + 3.45),
        (0.15, z + 3.66),
        (0.11, z + 3.82),
        (0.03, z + 4.02),
        (0.0, z + 4.10),
    ]
    mb_bronze.add_lathe(sorin_prof, segs=8)

    for r_idx in range(9):
        rz = z + 1.16 + r_idx * 0.22
        mb_bronze.add_cylinder(0.26 - r_idx * 0.008, 0.065, (0.0, 0.0, rz), segs=8, bevel_caps=0.0)

    for wi in range(4):
        ang = wi * (math.pi * 0.5) + math.pi * 0.25
        ca, sa = math.cos(ang), math.sin(ang)
        mb_bronze.add_box((0.36, 0.04, 0.42), (ca * 0.20, sa * 0.20, z + 3.24), rot=(0.0, -0.18, ang), bevel=0.0)

    return _export_glb(
        root,
        [mb_stone, mb_granite, mb_vermilion, mb_plaster, mb_wood, mb_roof, mb_ridge, mb_moss, mb_bronze, mb_glow],
        "landmark_japanese_pagoda",
    )


# ---------------------------------------------------------------------------
# 3. landmark_vietnam_stilt_house.glb
# ---------------------------------------------------------------------------


def build_landmark_vietnam_stilt_house() -> dict:
    core.reset_scene()
    root = core.create_empty("landmark_vietnam_stilt_house")

    m_stone = mat_hex("StiltMossyStone", "#646359", roughness=0.92)
    m_ironwood = mat_hex("StiltIronwoodSmoked", "#382316", roughness=0.88)
    m_timber = mat_hex("StiltTimberAged", "#6B472B", roughness=0.86)
    m_bamboo = mat_hex("StiltBambooOchre", "#B4925B", roughness=0.90)
    m_thatch_a = mat_hex("StiltThatchLayer", "#8D522F", roughness=0.94)
    m_thatch_b = mat_hex("StiltThatchShadow", "#683B21", roughness=0.94)
    m_clay = mat_hex("StiltTerracottaJar", "#964B32", roughness=0.86)
    m_glow = mat_hex(
        "StiltWarmGlow",
        "#FFBE52",
        roughness=0.35,
        emission_hex="#FFBA4C",
        emission_strength=2.15,
    )

    mb_stone = MeshBuilder("Stilt_StoneFootings", m_stone, root)
    mb_iron = MeshBuilder("Stilt_IronwoodFrame", m_ironwood, root)
    mb_timber = MeshBuilder("Stilt_WarmTimber", m_timber, root)
    mb_bamboo = MeshBuilder("Stilt_BambooWeave", m_bamboo, root)
    mb_thatch_a = MeshBuilder("Stilt_ThatchRoof", m_thatch_a, root)
    mb_thatch_b = MeshBuilder("Stilt_ThatchLayers", m_thatch_b, root)
    mb_clay = MeshBuilder("Stilt_TerracottaJar", m_clay, root)
    mb_glow = MeshBuilder("Stilt_WarmGlow", m_glow, root)

    col_xs = (-2.45, -0.82, 0.82, 2.45)
    col_ys = (-1.85, -0.85, 0.55, 1.95)
    deck_z = 2.26
    wall_top_z = 4.62

    # 1) Stilt columns + river-stone pad collars + solid z = -3.0 foundation piers
    for xi, cx in enumerate(col_xs):
        for yi, cy in enumerate(col_ys):
            if yi == 2 and xi in (1, 2):
                top_post_z = deck_z
            elif yi == 0:
                top_post_z = 4.25 if xi in (0, 3) else deck_z + 0.95
            else:
                top_post_z = wall_top_z

            mb_stone.add_frustum(0.32, 0.25, 3.12, (cx, cy, -1.44), segs=8, bevel_caps=0.0)
            mb_stone.add_cylinder(0.24, 0.28, (cx, cy, 0.20), segs=10, bevel_caps=0.015)
            mb_iron.add_cylinder(0.145, top_post_z - 0.18, (cx, cy, 0.5 * (0.18 + top_post_z)), segs=10, bevel_caps=0.0)

    # 2) Heavy longitudinal & transverse floor girders + diagonal timber X-bracing (hệ cột kèo chống chéo)
    for cy in col_ys:
        mb_iron.add_box_z(5.55, 0.16, deck_z - 0.28, deck_z - 0.06, x=0.0, y=cy, bevel=0.0)
    for cx in col_xs:
        mb_iron.add_box_z(0.16, 4.35, deck_z - 0.24, deck_z - 0.02, x=cx, y=0.05, bevel=0.0)

    for jx in (-2.90, -2.05, -1.25, -0.42, 0.42, 1.25, 2.05, 2.90):
        mb_timber.add_box_z(0.10, 4.65, deck_z - 0.16, deck_z - 0.01, x=jx, y=0.05, bevel=0.0)

    brace_pairs = [
        ((-2.45, -0.85, 0.55), (-2.45, 0.55, 1.98)),
        ((-2.45, 0.55, 0.55), (-2.45, -0.85, 1.98)),
        ((2.45, -0.85, 0.55), (2.45, 0.55, 1.98)),
        ((2.45, 0.55, 0.55), (2.45, -0.85, 1.98)),
        ((-2.45, -1.85, 0.55), (-0.82, -1.85, 1.98)),
        ((-0.82, -1.85, 0.55), (-2.45, -1.85, 1.98)),
        ((0.82, -1.85, 0.55), (2.45, -1.85, 1.98)),
        ((2.45, -1.85, 0.55), (0.82, -1.85, 1.98)),
        ((-2.45, 1.95, 0.55), (-0.82, 1.95, 1.98)),
        ((0.82, 1.95, 0.55), (2.45, 1.95, 1.98)),
    ]
    for p0, p1 in brace_pairs:
        mb_iron.add_beam_between(p0, p1, 0.095, 0.095, bevel=0.0)

    for cx in (-2.45, 2.45):
        sign_x = -1.0 if cx < 0 else 1.0
        mb_iron.add_beam_between((cx, -1.85, 3.55), (cx - sign_x * 0.65, -1.85, 4.20), 0.09, 0.09, bevel=0.0)
        mb_iron.add_beam_between((cx, -1.85, 3.55), (cx, -1.25, 4.20), 0.09, 0.09, bevel=0.0)

    # Stacked firewood log bundle tucked neatly under back-left undercroft on stone sleepers
    for sy in (1.10, 1.65):
        mb_stone.add_box_z(1.25, 0.14, -0.15, 0.14, x=-1.65, y=sy, bevel=0.0)
    for row_i, r_cnt in enumerate((5, 4, 3)):
        lz = 0.22 + row_i * 0.15
        for li in range(r_cnt):
            lx = -2.02 + row_i * 0.09 + li * 0.18
            mb_timber.add_cylinder(0.075, 0.88, (lx, 1.38, lz), rot=(math.pi * 0.5, 0.0, 0.0), segs=6)

    # 3) Elevated Planked Deck + Front & Left Drying Veranda (Hiên phơi) with woven trays
    mb_timber.add_box_z(6.05, 4.55, deck_z, deck_z + 0.16, x=0.0, y=0.05, bevel=0.015)
    mb_iron.add_box_z(2.45, 0.12, deck_z - 0.10, deck_z + 0.04, x=-1.95, y=-2.72, bevel=0.0)
    mb_iron.add_box_z(0.12, 1.05, deck_z - 0.10, deck_z + 0.04, x=-3.10, y=-2.25, bevel=0.0)
    mb_iron.add_box_z(0.12, 1.05, deck_z - 0.10, deck_z + 0.04, x=-0.82, y=-2.25, bevel=0.0)
    for slat_i in range(9):
        sx = -2.98 + slat_i * 0.255
        mb_timber.add_box_z(0.12, 0.92, deck_z + 0.04, deck_z + 0.12, x=sx, y=-2.28, bevel=0.0)
    for tx, ty, tr in ((-2.35, -2.30, 0.40), (-1.42, -2.28, 0.34)):
        mb_bamboo.add_cylinder(tr, 0.06, (tx, ty, deck_z + 0.15), segs=12, bevel_caps=0.0)
        mb_iron.add_torus(tr, 0.025, (tx, ty, deck_z + 0.19), major_segs=12, minor_segs=5)

    # Veranda perimeter balustrade railings
    rail_z0 = deck_z + 0.16
    rail_z1 = rail_z0 + 0.78
    mb_iron.add_box_z(3.85, 0.10, rail_z1 - 0.08, rail_z1, x=-1.04, y=-1.92, bevel=0.0)
    mb_iron.add_box_z(3.85, 0.08, rail_z0 + 0.18, rail_z0 + 0.25, x=-1.04, y=-1.92, bevel=0.0)
    for bi in range(11):
        bx = -2.85 + bi * 0.36
        mb_timber.add_box_z(0.06, 0.06, rail_z0, rail_z1 - 0.06, x=bx, y=-1.92, bevel=0.0)
    mb_iron.add_box_z(1.16, 0.10, rail_z1 - 0.08, rail_z1, x=2.38, y=-1.92, bevel=0.0)
    mb_iron.add_box_z(1.16, 0.08, rail_z0 + 0.18, rail_z0 + 0.25, x=2.38, y=-1.92, bevel=0.0)
    for bx in (1.92, 2.28, 2.64, 2.90):
        mb_timber.add_box_z(0.06, 0.06, rail_z0, rail_z1 - 0.06, x=bx, y=-1.92, bevel=0.0)
    for sx in (-2.94, 2.94):
        mb_iron.add_box_z(0.10, 1.15, rail_z1 - 0.08, rail_z1, x=sx, y=-1.36, bevel=0.0)
        for sy in (-1.75, -1.48, -1.20):
            mb_timber.add_box_z(0.06, 0.06, rail_z0, rail_z1 - 0.06, x=sx, y=sy, bevel=0.0)

    # 4) Grounded Wooden Staircase (9 flat plank treads + twin stringers + handrails + z=-3.0 stone base + chum nước)
    stair_cx = 1.34
    stair_w = 0.96
    p_bot_l = Vector((stair_cx - 0.44, -3.78, 0.14))
    p_top_l = Vector((stair_cx - 0.44, -1.94, deck_z + 0.12))
    p_bot_r = Vector((stair_cx + 0.44, -3.78, 0.14))
    p_top_r = Vector((stair_cx + 0.44, -1.94, deck_z + 0.12))
    mb_stone.add_box_z(1.36, 0.92, -3.0, 0.16, x=stair_cx, y=-3.76, bevel=0.02)
    # Clay water jar (chum nước) resting on grounded flat stone pad beside stair foot (x=+0.34, y=-3.42)
    mb_stone.add_box_z(0.68, 0.68, -0.35, 0.08, x=0.34, y=-3.42, bevel=0.015)
    jar_prof = [
        (0.18, 0.08),
        (0.24, 0.24),
        (0.28, 0.44),
        (0.24, 0.62),
        (0.17, 0.72),
        (0.20, 0.76),
        (0.16, 0.77),
        (0.0, 0.77),
    ]
    mb_clay.add_lathe(jar_prof, center=(0.34, -3.42, 0.0), segs=12)
    mb_timber.add_cylinder(0.21, 0.04, (0.34, -3.42, 0.79), segs=12)
    mb_iron.add_beam_between(p_bot_l, p_top_l, 0.09, 0.18, bevel=0.0)
    mb_iron.add_beam_between(p_bot_r, p_top_r, 0.09, 0.18, bevel=0.0)

    treads = 9
    for ti in range(treads):
        f = (ti + 0.5) / treads
        ty = -3.72 + f * (-1.98 - (-3.72))
        tz = 0.16 + f * ((deck_z + 0.10) - 0.16)
        mb_timber.add_box((stair_w, 0.25, 0.055), (stair_cx, ty, tz + 0.02), bevel=0.0)
    for sx_off in (-0.46, 0.46):
        px = stair_cx + sx_off
        mb_iron.add_box_z(0.09, 0.09, 0.14, 1.02, x=px, y=-3.78, bevel=0.0)
        mb_iron.add_box_z(0.09, 0.09, deck_z + 0.10, rail_z1 + 0.06, x=px, y=-1.92, bevel=0.0)
        mb_iron.add_beam_between((px, -3.78, 0.96), (px, -1.92, rail_z1), 0.075, 0.075, bevel=0.0)
        mb_timber.add_beam_between((px, -3.78, 0.56), (px, -1.92, rail_z1 - 0.36), 0.05, 0.05, bevel=0.0)

    # 5) Timber-Framed Bamboo Cabin Walls + Front Double Door + Glowing Lattice Windows + Propped Shutters
    cab_w = 5.10
    cab_y0 = -0.85
    cab_y1 = 1.98
    cab_yc = 0.5 * (cab_y0 + cab_y1)
    cab_d = cab_y1 - cab_y0
    mb_bamboo.add_box_z(cab_w, cab_d, deck_z + 0.14, wall_top_z, x=0.0, y=cab_yc, bevel=0.015)

    for gz in (deck_z + 0.22, deck_z + 1.05, wall_top_z - 0.06):
        mb_iron.add_box_z(cab_w + 0.12, cab_d + 0.12, gz - 0.07, gz + 0.07, x=0.0, y=cab_yc, bevel=0.0)

    mb_iron.add_box((1.16, 0.18, 1.88), (stair_cx, cab_y0 - 0.04, deck_z + 1.08), bevel=0.0)
    mb_timber.add_box((0.98, 0.14, 1.62), (stair_cx, cab_y0 - 0.07, deck_z + 0.96), bevel=0.0)
    mb_glow.add_box((0.92, 0.16, 0.22), (stair_cx, cab_y0 - 0.06, deck_z + 1.86), bevel=0.0)

    def _add_stilt_window(wx: float, wy: float, wz: float, rot_z: float, ww: float = 1.05, wh: float = 0.85, prop_dir: tuple[float, float] = (0.0, -1.0)) -> None:
        mb_iron.add_box((ww + 0.16, 0.18, wh + 0.16), (wx, wy, wz), (0, 0, rot_z), bevel=0.0)
        mb_glow.add_box((ww, 0.20, wh), (wx, wy, wz), (0, 0, rot_z), bevel=0.0)
        mb_iron.add_box((0.04, 0.23, wh), (wx, wy, wz), (0, 0, rot_z))
        mb_iron.add_box((ww, 0.23, 0.04), (wx, wy, wz), (0, 0, rot_z))
        px_d, py_d = prop_dir
        sh_cx = wx + px_d * 0.28
        sh_cy = wy + py_d * 0.28
        sh_cz = wz + wh * 0.36
        if abs(py_d) > 0.5:
            sh_rot = (py_d * -0.95, 0.0, rot_z)
        else:
            sh_rot = (px_d * -0.95, 0.0, rot_z)
        mb_timber.add_box((ww + 0.04, 0.54, 0.045), (sh_cx, sh_cy, sh_cz), sh_rot, bevel=0.0)
        mb_bamboo.add_rod_between((wx + px_d * 0.10, wy + py_d * 0.10, wz - wh * 0.44), (wx + px_d * 0.48, wy + py_d * 0.48, sh_cz - 0.06), 0.018, 0.015, segs=6)

    _add_stilt_window(-1.45, cab_y0 - 0.02, deck_z + 1.38, 0.0, ww=1.12, wh=0.84, prop_dir=(0.0, -1.0))
    _add_stilt_window(0.0, cab_y1 + 0.02, deck_z + 1.38, math.pi, ww=1.18, wh=0.84, prop_dir=(0.0, 1.0))
    _add_stilt_window(-cab_w * 0.5 - 0.02, cab_yc, deck_z + 1.38, -math.pi * 0.5, ww=1.02, wh=0.80, prop_dir=(-1.0, 0.0))
    _add_stilt_window(cab_w * 0.5 + 0.02, cab_yc, deck_z + 1.38, math.pi * 0.5, ww=1.02, wh=0.80, prop_dir=(1.0, 0.0))

    # Front veranda tie beam & 2 warm woven-bamboo hanging lanterns
    mb_iron.add_box_z(5.65, 0.16, 4.12, 4.30, x=0.0, y=-1.85, bevel=0.0)
    for lx in (-1.65, 0.15):
        mb_iron.add_cylinder(0.015, 0.24, (lx, -1.85, 4.02), segs=6)
        mb_glow.add_sphere(0.15, (lx, -1.85, 3.80), (1.0, 1.0, 1.28), subdivisions=1)
        mb_bamboo.add_torus(0.155, 0.018, (lx, -1.85, 3.88), major_segs=10, minor_segs=5)
        mb_bamboo.add_torus(0.155, 0.018, (lx, -1.85, 3.72), major_segs=10, minor_segs=5)

    # 6) Layered Thatch / Tile Roof (Mái lá / ngói xếp lớp) + exposed rafters + crossed khau cút finials
    roof_yc = 0.05
    ridge_z = 7.28
    eave_z = 4.20
    half_y = 2.80
    half_x = 3.32

    layers = 5
    for li in range(layers):
        f0 = li / layers
        f1 = min(1.0, (li + 1.15) / layers)
        mb_layer = mb_thatch_a if li % 2 == 0 else mb_thatch_b

        y_out = half_y * (1.0 - f0 * 0.92)
        y_in = half_y * (1.0 - f1 * 0.96)
        x_out = half_x * (1.0 - f0 * 0.14)
        x_in = half_x * (1.0 - f1 * 0.16)

        z_out = eave_z + (ridge_z - eave_z) * (f0 ** 1.18) - 0.04
        z_in = eave_z + (ridge_z - eave_z) * (f1 ** 1.18) + 0.06
        thick = 0.14 if li == 0 else 0.11

        for side in (-1.0, 1.0):
            s_rings: list[list[Vector]] = []
            for xi in range(7):
                tx = -1.0 + 2.0 * (xi / 6.0)
                sag = -0.06 * (1.0 - tx * tx)
                px_o = tx * x_out
                px_i = tx * x_in
                py_o = roof_yc + side * y_out
                py_i = roof_yc + side * y_in
                s_rings.append(
                    [
                        Vector((px_o, py_o, z_out + sag - thick)),
                        Vector((px_o, py_o, z_out + sag)),
                        Vector((px_i, py_i, z_in + sag)),
                        Vector((px_i, py_i, z_in + sag - thick)),
                    ]
                )
            mb_layer.add_loft(s_rings, closed_u=True, cap_start=True, cap_end=True)

            ribs = 9
            for ri in range(ribs):
                u = -0.88 + 1.76 * (ri / (ribs - 1))
                sag_o = -0.06 * (1.0 - u * u)
                rx_o = u * x_out
                rx_i = u * x_in
                mb_layer.add_beam_between(
                    (rx_o, roof_yc + side * y_out * 0.985, z_out + sag_o + 0.025),
                    (rx_i, roof_yc + side * y_in * 0.985, z_in + sag_o + 0.025),
                    0.09,
                    0.055,
                    bevel=0.0,
                )

    for gx in (-2.52, 2.52):
        part = bmesh.new()
        v0 = part.verts.new((gx - 0.16, cab_y0, wall_top_z - 0.05))
        v1 = part.verts.new((gx - 0.16, cab_y1, wall_top_z - 0.05))
        v2 = part.verts.new((gx - 0.16, roof_yc, ridge_z - 0.25))
        v3 = part.verts.new((gx + 0.16, cab_y0, wall_top_z - 0.05))
        v4 = part.verts.new((gx + 0.16, cab_y1, wall_top_z - 0.05))
        v5 = part.verts.new((gx + 0.16, roof_yc, ridge_z - 0.25))
        part.faces.new((v0, v2, v1))
        part.faces.new((v3, v4, v5))
        part.faces.new((v0, v1, v4, v3))
        part.faces.new((v1, v2, v5, v4))
        part.faces.new((v2, v0, v3, v5))
        bmesh.ops.recalc_face_normals(part, faces=part.faces)
        mb_bamboo._merge(part)
        # Timber king-post & collar tie across bamboo gable triangle
        g_dir = 1.0 if gx > 0 else -1.0
        gx_f = gx + g_dir * 0.17
        mb_iron.add_box_z(0.10, 0.10, wall_top_z, ridge_z - 0.30, x=gx_f, y=roof_yc, bevel=0.0)
        mb_iron.add_box_z(0.10, 1.50, wall_top_z + 0.95, wall_top_z + 1.05, x=gx_f, y=roof_yc, bevel=0.0)

    mb_iron.add_box_z(6.45, 0.22, ridge_z - 0.28, ridge_z - 0.04, x=0.0, y=roof_yc, bevel=0.0)
    mb_bamboo.add_box_z(6.35, 0.32, ridge_z - 0.06, ridge_z + 0.16, x=0.0, y=roof_yc, bevel=0.015)
    rafter_xs = [-2.85 + i * (5.70 / 8.0) for i in range(9)]
    for rx in rafter_xs:
        for side in (-1.0, 1.0):
            mb_iron.add_beam_between(
                (rx, roof_yc + side * 0.10, ridge_z - 0.24),
                (rx, roof_yc + side * 2.68, eave_z - 0.16),
                0.08,
                0.10,
                bevel=0.0,
            )

    for gx in (-2.96, 2.96):
        mb_iron.add_beam_between((gx, roof_yc + 0.72, ridge_z - 0.65), (gx, roof_yc - 0.42, ridge_z + 0.68), 0.11, 0.11, bevel=0.0)
        mb_iron.add_beam_between((gx, roof_yc - 0.72, ridge_z - 0.65), (gx, roof_yc + 0.42, ridge_z + 0.68), 0.11, 0.11, bevel=0.0)

    return _export_glb(
        root,
        [mb_stone, mb_iron, mb_timber, mb_bamboo, mb_thatch_a, mb_thatch_b, mb_clay, mb_glow],
        "landmark_vietnam_stilt_house",
    )


# ---------------------------------------------------------------------------
# 4. landmark_chinese_pavilion.glb (Strict Octagonal / Đình Bát Giác)
# ---------------------------------------------------------------------------


def build_landmark_chinese_pavilion() -> dict:
    core.reset_scene()
    root = core.create_empty("landmark_chinese_pavilion")

    m_stone_dark = mat_hex("PavilionGraniteMoss", "#5B5A53", roughness=0.92)
    m_marble = mat_hex("PavilionWeatheredLimestone", "#9A9280", roughness=0.88)
    m_vermilion = mat_hex("PavilionCinnabarLacquer", "#9E2B20", roughness=0.82)
    m_jade_tile = mat_hex("PavilionCeladonJadeTile", "#275447", roughness=0.80)
    m_gold = mat_hex("PavilionAntiqueBronze", "#AE883E", roughness=0.52, metallic=0.48)
    m_silk_glow = mat_hex(
        "PavilionSilkLantern",
        "#F27B38",
        roughness=0.42,
        emission_hex="#FF9B42",
        emission_strength=2.2,
    )
    m_win_glow = mat_hex(
        "PavilionClerestoryGlow",
        "#FFC562",
        roughness=0.35,
        emission_hex="#FFBD52",
        emission_strength=1.95,
    )

    mb_stone = MeshBuilder("Pavilion_GraniteFoundation", m_stone_dark, root)
    mb_marble = MeshBuilder("Pavilion_MarblePlinth", m_marble, root)
    mb_vermilion = MeshBuilder("Pavilion_VermilionStructure", m_vermilion, root)
    mb_jade = MeshBuilder("Pavilion_JadeTileRoofs", m_jade_tile, root)
    mb_gold = MeshBuilder("Pavilion_GoldTrims", m_gold, root)
    mb_silk = MeshBuilder("Pavilion_SilkLanterns", m_silk_glow, root)
    mb_glow = MeshBuilder("Pavilion_ClerestoryGlow", m_win_glow, root)

    rot_oct = math.pi / 8.0

    # 1) Deep Octagonal Foundation (-3.0 .. 0.08) + 2-tier carved marble Sumeru podium (0.0 .. 1.35)
    mb_stone.add_frustum(4.62, 4.36, 3.08, (0.0, 0.0, -1.46), rot=(0.0, 0.0, rot_oct), segs=8, bevel_caps=0.0)
    mb_marble.add_cylinder(4.32, 0.64, (0.0, 0.0, 0.34), rot=(0.0, 0.0, rot_oct), segs=8, bevel_caps=0.02)
    mb_stone.add_cylinder(3.96, 0.28, (0.0, 0.0, 0.78), rot=(0.0, 0.0, rot_oct), segs=8, bevel_caps=0.0)
    mb_marble.add_cylinder(4.14, 0.44, (0.0, 0.0, 1.13), rot=(0.0, 0.0, rot_oct), segs=8, bevel_caps=0.02)

    # Front (-Y) and Rear (+Y) 6-step carved marble stairways with cheek walls & z=-3.0 stair footings
    for s_dir in (-1.0, 1.0):
        mb_stone.add_box_z(2.28, 1.48, -3.0, 0.12, x=0.0, y=s_dir * 4.30, bevel=0.0)
        steps = 6
        y_outer = 4.92
        y_inner = 3.74
        for si in range(steps):
            t0 = si / steps
            t1 = (si + 1) / steps
            sy0 = s_dir * (y_outer - t0 * (y_outer - y_inner))
            sy1 = s_dir * (y_outer - t1 * (y_outer - y_inner))
            sz_top = 0.08 + t1 * (1.34 - 0.08)
            mb_marble.add_box_z(1.76, abs(sy1 - sy0) + 0.04, -0.04, sz_top, x=0.0, y=0.5 * (sy0 + sy1), bevel=0.0)
        for cx in (-0.98, 0.98):
            mb_stone.add_beam_between((cx, s_dir * 4.94, 0.36), (cx, s_dir * 3.74, 1.56), 0.22, 0.50, bevel=0.0)
            mb_marble.add_box_z(0.28, 0.28, 0.0, 0.86, x=cx, y=s_dir * 4.94, bevel=0.015)
            mb_marble.add_sphere(0.11, (cx, s_dir * 4.94, 0.95), (1.0, 1.0, 1.18), subdivisions=1)

    # 2) 8 Vermilion Columns + Stone Drum Bases + Ornate Lattice Railings across 6 enclosed bays
    col_r = 3.30
    col_pts = []
    for k in range(8):
        ang = rot_oct + k * (math.tau / 8.0)
        cx = math.cos(ang) * col_r
        cy = math.sin(ang) * col_r
        col_pts.append((cx, cy, ang))
        mb_marble.add_frustum(0.30, 0.24, 0.20, (cx, cy, 1.44), segs=8, bevel_caps=0.0)
        mb_gold.add_cylinder(0.205, 0.06, (cx, cy, 1.56), segs=12)
        mb_vermilion.add_cylinder(0.17, 3.36, (cx, cy, 3.20), segs=12, bevel_caps=0.0)
        mb_gold.add_cylinder(0.195, 0.06, (cx, cy, 4.78), segs=12)

    for k in range(8):
        nk = (k + 1) % 8
        p0 = Vector((col_pts[k][0], col_pts[k][1], 0.0))
        p1 = Vector((col_pts[nk][0], col_pts[nk][1], 0.0))
        is_stair_bay = k in (1, 5)
        mb_vermilion.add_beam_between(p0 + Vector((0, 0, 4.65)), p1 + Vector((0, 0, 4.65)), 0.22, 0.26, bevel=0.0)
        mb_vermilion.add_beam_between(p0 + Vector((0, 0, 4.22)), p1 + Vector((0, 0, 4.22)), 0.16, 0.16, bevel=0.0)
        for fi in range(3):
            ft = (fi + 1) / 4.0
            fp = p0.lerp(p1, ft)
            mb_gold.add_box_z(0.08, 0.08, 4.28, 4.56, x=fp.x, y=fp.y, bevel=0.0)
        for end_pt, target_pt in ((p0, p1), (p1, p0)):
            dir_v = (target_pt - end_pt).normalized()
            mb_gold.add_beam_between(end_pt + Vector((0, 0, 3.82)), end_pt + dir_v * 0.52 + Vector((0, 0, 4.20)), 0.11, 0.12, bevel=0.0)

        if not is_stair_bay:
            mb_vermilion.add_beam_between(p0 + Vector((0, 0, 1.72)), p1 + Vector((0, 0, 1.72)), 0.42, 0.09, bevel=0.0)
            mb_vermilion.add_beam_between(p0 + Vector((0, 0, 2.32)), p1 + Vector((0, 0, 2.32)), 0.14, 0.09, bevel=0.0)
            mb_vermilion.add_beam_between(p0 + Vector((0, 0, 2.04)), p1 + Vector((0, 0, 2.04)), 0.08, 0.06, bevel=0.0)
            for bi in range(3):
                bt = (bi + 0.5) / 3.0
                bp = p0.lerp(p1, bt)
                mb_vermilion.add_box_z(0.065, 0.065, 1.75, 2.30, x=bp.x, y=bp.y, bevel=0.0)
            for bi in range(2):
                ba = p0.lerp(p1, 0.18 + bi * 0.34)
                bb = p0.lerp(p1, 0.46 + bi * 0.34)
                mb_gold.add_beam_between(ba + Vector((0, 0, 1.40)), bb + Vector((0, 0, 1.68)), 0.045, 0.045, bevel=0.0)
                mb_gold.add_beam_between(bb + Vector((0, 0, 1.40)), ba + Vector((0, 0, 1.68)), 0.045, 0.045, bevel=0.0)

    # Interior octagonal coffered ceiling plate + central hanging palace lantern
    mb_vermilion.add_cylinder(3.22, 0.16, (0.0, 0.0, 4.78), rot=(0.0, 0.0, rot_oct), segs=8)
    mb_gold.add_cylinder(0.03, 0.55, (0.0, 0.0, 4.48), segs=6)
    mb_gold.add_cylinder(0.32, 0.08, (0.0, 0.0, 4.22), segs=8)
    mb_silk.add_cylinder(0.28, 0.48, (0.0, 0.0, 3.94), segs=8)
    mb_gold.add_cylinder(0.26, 0.06, (0.0, 0.0, 3.68), segs=8)

    # Helper: Octagonal Curved Flying-Eave Roof (2 tiers)
    def _build_octagonal_flying_roof(
        r_inner: float,
        r_outer: float,
        z_eave: float,
        z_peak: float,
        corner_lift: float,
        col_ring_r: float,
        with_lanterns: bool = False,
    ) -> None:
        rings_top: list[list[Vector]] = []
        rings_bot: list[list[Vector]] = []
        radial_steps = 5
        sub_per_facet = 3

        def _oct_curved_ring(frac: float, z_off: float) -> list[Vector]:
            rad = r_inner + frac * (r_outer - r_inner)
            z_base = z_peak - (z_peak - z_eave) * (frac ** 0.82)
            ring: list[Vector] = []
            for k in range(8):
                a0 = rot_oct + k * (math.tau / 8.0)
                a1 = rot_oct + (k + 1) * (math.tau / 8.0)
                p_a = Vector((math.cos(a0) * rad, math.sin(a0) * rad, 0.0))
                p_b = Vector((math.cos(a1) * rad, math.sin(a1) * rad, 0.0))
                for j in range(sub_per_facet):
                    u = j / sub_per_facet
                    pt = p_a.lerp(p_b, u)
                    edge_dist = abs(u - 0.5) * 2.0
                    corner_fac = edge_dist ** 2.2
                    flare = 1.0 + 0.075 * (frac ** 1.8) * corner_fac
                    lift = corner_lift * (frac ** 2.0) * corner_fac
                    ring.append(Vector((pt.x * flare, pt.y * flare, z_base + lift + z_off)))
            return ring

        for si in range(radial_steps):
            f = si / (radial_steps - 1)
            thick = 0.14 + 0.04 * (1.0 - f)
            rings_top.append(_oct_curved_ring(f, 0.0))
            rings_bot.append(_oct_curved_ring(f, -thick))

        mb_jade.add_loft(rings_top, closed_u=True, cap_start=True, cap_end=False)
        mb_vermilion.add_loft(list(reversed(rings_bot)), closed_u=True, cap_start=True, cap_end=False)
        mb_jade.add_loft([rings_top[-1], rings_bot[-1]], closed_u=True, cap_start=False, cap_end=False)

        for k in range(8):
            a0 = rot_oct + k * (math.tau / 8.0)
            a1 = rot_oct + (k + 1) * (math.tau / 8.0)
            for r_i in range(3):
                u = (r_i + 1) / 4.0
                ang_m = a0 * (1.0 - u) + a1 * u
                cos_half = math.cos(math.pi / 8.0)
                d_ang = (u - 0.5) * (math.tau / 8.0)
                f_scale = cos_half / math.cos(d_ang)
                p0 = Vector((math.cos(ang_m) * (r_inner + 0.32 * (r_outer - r_inner)) * f_scale, math.sin(ang_m) * (r_inner + 0.32 * (r_outer - r_inner)) * f_scale, z_peak - (z_peak - z_eave) * 0.40 - 0.14))
                p1 = Vector((math.cos(ang_m) * (r_outer * 0.94) * f_scale, math.sin(ang_m) * (r_outer * 0.94) * f_scale, z_eave - 0.07))
                mb_jade.add_beam_between(
                    Vector((math.cos(ang_m) * (r_inner + 0.12) * f_scale, math.sin(ang_m) * (r_inner + 0.12) * f_scale, z_peak - 0.01)),
                    Vector((math.cos(ang_m) * (r_outer * 0.99) * f_scale, math.sin(ang_m) * (r_outer * 0.99) * f_scale, z_eave + 0.04)),
                    0.06,
                    0.06,
                    bevel=0.0,
                )
                mb_vermilion.add_beam_between(p0, p1, 0.065, 0.08, bevel=0.0)

            hip_pts: list[Vector] = []
            for hi in range(5):
                hf = hi / 4.0
                hr = (r_inner + hf * (r_outer - r_inner)) * (1.0 + 0.082 * (hf ** 1.8))
                hz = z_peak - (z_peak - z_eave) * (hf ** 0.82) + corner_lift * (hf ** 2.0) + 0.065
                hip_pts.append(Vector((math.cos(a0) * hr, math.sin(a0) * hr, hz)))
            for hi in range(4):
                mb_gold.add_beam_between(hip_pts[hi], hip_pts[hi + 1], 0.12, 0.11, bevel=0.0)

            # Smooth tangent continuation + compact upturned dragon-horn finial (instead of sharp upward stick)
            tip = hip_pts[-1]
            tang = (tip - hip_pts[-2]).normalized()
            scroll_tip = tip + Vector((math.cos(a0) * 0.16, math.sin(a0) * 0.16, 0.15))
            mb_gold.add_beam_between(tip, scroll_tip, 0.10, 0.10, bevel=0.0)
            mb_gold.add_frustum(0.085, 0.02, 0.22, (scroll_tip.x, scroll_tip.y, scroll_tip.z + 0.09), segs=6)

            bx = math.cos(a0) * col_ring_r
            by = math.sin(a0) * col_ring_r
            mb_vermilion.add_box((0.40, 0.40, 0.14), (bx, by, z_eave - 0.12), rot=(0, 0, a0), bevel=0.0)
            mb_gold.add_box((0.52, 0.52, 0.12), (bx, by, z_eave + 0.01), rot=(0, 0, a0), bevel=0.0)

            if with_lanterns:
                lx = math.cos(a0) * (r_outer * 0.90)
                ly = math.sin(a0) * (r_outer * 0.90)
                lz = z_eave + corner_lift * 0.55 - 0.08
                mb_gold.add_cylinder(0.018, 0.30, (lx, ly, lz - 0.15), segs=6)
                mb_gold.add_cylinder(0.16, 0.055, (lx, ly, lz - 0.30), segs=10, bevel_caps=0.0)
                mb_silk.add_lathe(
                    [(0.11, lz - 0.72), (0.21, lz - 0.60), (0.24, lz - 0.52), (0.21, lz - 0.42), (0.11, lz - 0.31)],
                    center=(lx, ly, 0.0),
                    segs=10,
                )
                mb_gold.add_cylinder(0.14, 0.055, (lx, ly, lz - 0.74), segs=10, bevel_caps=0.0)
                mb_gold.add_cylinder(0.025, 0.18, (lx, ly, lz - 0.86), segs=6)

    _build_octagonal_flying_roof(
        r_inner=2.25,
        r_outer=5.15,
        z_eave=4.78,
        z_peak=6.58,
        corner_lift=0.56,
        col_ring_r=col_r,
        with_lanterns=True,
    )

    drum_r = 2.38
    mb_vermilion.add_cylinder(drum_r - 0.04, 1.24, (0.0, 0.0, 6.94), rot=(0.0, 0.0, rot_oct), segs=8, bevel_caps=0.0)
    for k in range(8):
        ang = rot_oct + k * (math.tau / 8.0)
        dx = math.cos(ang) * drum_r
        dy = math.sin(ang) * drum_r
        mb_vermilion.add_cylinder(0.125, 1.28, (dx, dy, 6.94), segs=8, bevel_caps=0.0)

        mid_ang = ang + math.pi / 8.0
        dist_f = (drum_r - 0.02) * math.cos(math.pi / 8.0)
        fx = math.cos(mid_ang) * dist_f
        fy = math.sin(mid_ang) * dist_f
        mb_gold.add_box((1.16, 0.14, 0.80), (fx, fy, 6.95), rot=(0, 0, mid_ang + math.pi * 0.5), bevel=0.0)
        mb_glow.add_box((1.02, 0.16, 0.66), (fx, fy, 6.95), rot=(0, 0, mid_ang + math.pi * 0.5), bevel=0.0)
        mb_vermilion.add_box((0.04, 0.18, 0.66), (fx, fy, 6.95), rot=(0, 0, mid_ang + math.pi * 0.5))
        mb_vermilion.add_box((1.02, 0.18, 0.04), (fx, fy, 6.95), rot=(0, 0, mid_ang + math.pi * 0.5))

    _build_octagonal_flying_roof(
        r_inner=0.32,
        r_outer=3.88,
        z_eave=7.46,
        z_peak=9.64,
        corner_lift=0.48,
        col_ring_r=drum_r,
        with_lanterns=False,
    )

    finial_prof = [
        (0.46, 9.52),
        (0.50, 9.64),
        (0.34, 9.74),
        (0.24, 9.86),
        (0.32, 10.02),
        (0.18, 10.16),
        (0.25, 10.30),
        (0.10, 10.44),
        (0.05, 10.62),
        (0.0, 10.76),
    ]
    mb_gold.add_lathe(finial_prof, segs=12)

    return _export_glb(
        root,
        [mb_stone, mb_marble, mb_vermilion, mb_jade, mb_gold, mb_silk, mb_glow],
        "landmark_chinese_pavilion",
    )


# ---------------------------------------------------------------------------
# 5. prop_wooden_sampan_boat.glb (Waterline strictly at z = 0.0)
# ---------------------------------------------------------------------------


def build_prop_wooden_sampan_boat() -> dict:
    core.reset_scene()
    root = core.create_empty("prop_wooden_sampan_boat")

    m_hull_dark = mat_hex("SampanHullDarkWood", "#2E1E14", roughness=0.88)
    m_teak = mat_hex("SampanDeckTeak", "#6C4A2F", roughness=0.86)
    m_canopy = mat_hex("SampanBambooCanopy", "#AE8A50", roughness=0.90)
    m_canopy_b = mat_hex("SampanBambooToasted", "#8E6C3B", roughness=0.90)
    m_bamboo_dark = mat_hex("SampanBambooHoops", "#49341D", roughness=0.88)
    m_rope = mat_hex("SampanRopeHemp", "#9A855E", roughness=0.94)
    m_hat = mat_hex("SampanNonLaPalm", "#C4A56A", roughness=0.92)
    m_brass = mat_hex("SampanBrassLantern", "#A8823A", roughness=0.50, metallic=0.52)
    m_glow = mat_hex(
        "SampanOilLampGlow",
        "#FFB84A",
        roughness=0.32,
        emission_hex="#FFB84A",
        emission_strength=2.50,
    )

    mb_hull = MeshBuilder("Sampan_CurvedHull", m_hull_dark, root)
    mb_teak = MeshBuilder("Sampan_DeckAndOar", m_teak, root)
    mb_canopy = MeshBuilder("Sampan_BambooCanopy", m_canopy, root)
    mb_canopy_b = MeshBuilder("Sampan_BambooCanopyToasted", m_canopy_b, root)
    mb_bdark = MeshBuilder("Sampan_BambooHoops", m_bamboo_dark, root)
    mb_rope = MeshBuilder("Sampan_RopeRigging", m_rope, root)
    mb_hat = MeshBuilder("Sampan_NonLaHat", m_hat, root)
    mb_brass = MeshBuilder("Sampan_BrassLamp", m_brass, root)
    mb_glow = MeshBuilder("Sampan_OilLampGlow", m_glow, root)

    # 1) Curved hollow planked sampan hull (19 stations x in [-2.68, +2.86], bow at +X, waterline z=0.0)
    def _hull_params(u: float) -> tuple[float, float, float, float]:
        # u in [-1.0 (stern), +1.0 (bow)]
        # x spans [-2.68 .. +2.86]
        x = -2.68 + 0.5 * (u + 1.0) * 5.54
        if u >= 0.0:
            # Graceful tapering pointed bow (+X)
            beam_f = (1.0 - u ** 1.85) ** 0.72
            z_keel = -0.32 + 0.60 * (u ** 2.15)
            z_gun = 0.39 + 0.34 * (u ** 2.0)
        else:
            au = abs(u)
            # Slightly fuller, square-ish traditional stern (-X) tapering gracefully
            beam_f = max(0.24, (1.0 - au ** 2.1) ** 0.58)
            z_keel = -0.32 + 0.56 * (au ** 2.3)
            z_gun = 0.39 + 0.25 * (au ** 2.1)
        half_w = max(0.055, 0.81 * beam_f)
        return x, half_w, z_keel, z_gun

    # Build double-walled closed hull loop per station: outer profile (port->keel->stbd) + inner profile (stbd->port)
    hull_stations = 21
    hull_rings: list[list[Vector]] = []
    rub_port: list[list[Vector]] = []
    rub_stbd: list[list[Vector]] = []
    keel_rings: list[list[Vector]] = []

    wall_t = 0.050
    for si in range(hull_stations):
        u = -1.0 + 2.0 * (si / (hull_stations - 1))
        x, hw, zk, zg = _hull_params(u)
        hw_bilge = max(0.035, hw * 0.72)
        zb = zk + (zg - zk) * 0.26

        # Outer 7-point U-section (port gunwale -> port chine -> port bilge -> keel -> stbd bilge -> stbd chine -> stbd gunwale)
        outer = [
            Vector((x, -hw, zg)),
            Vector((x, -hw * 0.92, 0.5 * (zg + zb))),
            Vector((x, -hw_bilge, zb)),
            Vector((x, 0.0, zk)),
            Vector((x, hw_bilge, zb)),
            Vector((x, hw * 0.92, 0.5 * (zg + zb))),
            Vector((x, hw, zg)),
        ]
        # Inner 7-point offset (inset inward toward centerline & upward above keel)
        in_w = max(0.015, hw - wall_t)
        in_wb = max(0.010, hw_bilge - wall_t * 0.85)
        in_zk = zk + wall_t * 1.15
        in_zb = zb + wall_t * 0.85
        inner = [
            Vector((x, in_w, zg)),
            Vector((x, in_w * 0.90, 0.5 * (zg + in_zb))),
            Vector((x, in_wb, in_zb)),
            Vector((x, 0.0, in_zk)),
            Vector((x, -in_wb, in_zb)),
            Vector((x, -in_w * 0.90, 0.5 * (zg + in_zb))),
            Vector((x, -in_w, zg)),
        ]
        hull_rings.append(outer + inner)

        # Exterior gunwale rub-rails
        rub_port.append(
            [
                Vector((x, -hw - 0.035, zg - 0.04)),
                Vector((x, -hw - 0.035, zg + 0.025)),
                Vector((x, -hw + 0.015, zg + 0.025)),
                Vector((x, -hw + 0.015, zg - 0.04)),
            ]
        )
        rub_stbd.append(
            [
                Vector((x, hw - 0.015, zg - 0.04)),
                Vector((x, hw - 0.015, zg + 0.025)),
                Vector((x, hw + 0.035, zg + 0.025)),
                Vector((x, hw + 0.035, zg - 0.04)),
            ]
        )
        # Keel spine skeg along bottom
        keel_rings.append(
            [
                Vector((x, -0.04, zk - 0.045)),
                Vector((x, 0.04, zk - 0.045)),
                Vector((x, 0.04, zk + 0.02)),
                Vector((x, -0.04, zk + 0.02)),
            ]
        )

    mb_hull.add_loft(hull_rings, closed_u=True, cap_start=True, cap_end=True)
    mb_hull.add_loft(rub_port, closed_u=True, cap_start=True, cap_end=True)
    mb_hull.add_loft(rub_stbd, closed_u=True, cap_start=True, cap_end=True)
    mb_hull.add_loft(keel_rings, closed_u=True, cap_start=True, cap_end=True)

    # Seal stern transom & bow stem watertightly along exact hull profile
    def _hull_cap_section(u_val: float) -> list[Vector]:
        xe, hwe, zke, zge = _hull_params(u_val)
        hwbe = max(0.035, hwe * 0.72)
        zbe = zke + (zge - zke) * 0.26
        return [
            Vector((xe, -hwe * 0.96, zge - 0.005)),
            Vector((xe, -hwbe * 0.96, zbe)),
            Vector((xe, 0.0, zke + 0.01)),
            Vector((xe, hwbe * 0.96, zbe)),
            Vector((xe, hwe * 0.96, zge - 0.005)),
        ]

    mb_hull.add_loft([_hull_cap_section(-1.0), _hull_cap_section(-0.975)], closed_u=True, cap_start=True, cap_end=True)
    mb_hull.add_loft([_hull_cap_section(0.975), _hull_cap_section(1.0)], closed_u=True, cap_start=True, cap_end=True)

    # Interior contour-clipped floorboards (z = -0.11, strictly inside inner hull walls!)
    for fi in range(7):
        py = -0.36 + fi * 0.12
        len_f = 2.40 - abs(py) * 1.85
        mb_teak.add_box((len_f, 0.105, 0.035), (0.02, py, -0.105), bevel=0.004)

    # Contour-fitted curved Foredeck (+X) & Stern Deck (-X) lofted strictly inside hull gunwales
    def _build_sheer_deck(u_list: tuple[float, ...]) -> None:
        d_rings: list[list[Vector]] = []
        for ud in u_list:
            dx, dhw, _, dzg = _hull_params(ud)
            dw = max(0.02, dhw - wall_t * 0.92)
            d_rings.append(
                [
                    Vector((dx, -dw, dzg - 0.08)),
                    Vector((dx, dw, dzg - 0.08)),
                    Vector((dx, dw, dzg - 0.02)),
                    Vector((dx, -dw, dzg - 0.02)),
                ]
            )
        mb_teak.add_loft(d_rings, closed_u=True, cap_start=True, cap_end=True)

    _build_sheer_deck((0.54, 0.68, 0.82, 0.94))
    _build_sheer_deck((-0.95, -0.82, -0.68, -0.56))

    # 7 Interior U-shaped frame ribs strictly inset inside inner hull skin
    for u_rib in (-0.48, -0.32, -0.16, 0.0, 0.16, 0.32, 0.48):
        rx, rhw, rzk, rzg = _hull_params(u_rib)
        w_in = max(0.03, rhw - wall_t - 0.022)
        wb_in = max(0.02, rhw * 0.72 - wall_t - 0.022)
        zk_in = rzk + wall_t + 0.055
        zb_in = rzk + (rzg - rzk) * 0.26 + wall_t + 0.045
        r_pts = [
            Vector((rx, -w_in * 0.92, rzg - 0.05)),
            Vector((rx, -wb_in, zb_in)),
            Vector((rx, 0.0, zk_in)),
            Vector((rx, wb_in, zb_in)),
            Vector((rx, w_in * 0.92, rzg - 0.05)),
        ]
        for k in range(len(r_pts) - 1):
            mb_teak.add_beam_between(r_pts[k], r_pts[k + 1], 0.038, 0.038, bevel=0.0)

    # 3 wooden thwart seat planks across mid/fore/aft
    for u_seat in (-0.44, 0.0, 0.46):
        sx, shw, _, szg = _hull_params(u_seat)
        mb_teak.add_box((0.26, (shw - wall_t) * 1.92, 0.050), (sx, 0.0, szg - 0.065), bevel=0.006)

    # 2) Curved 2-Tone Woven-Bamboo Tunnel Canopy (6 bays in [-1.06, +0.90], snug inside gunwales)
    arch_segs = 17
    can_t = 0.038

    def _canopy_arch_pt(cx: float, theta: float, rad_off: float = 0.0, x_crown_shift: float = 0.0) -> Vector:
        t_lon = (cx - (-1.06)) / (0.90 - (-1.06))
        arch_hog = 0.045 * math.sin(math.pi * t_lon)
        rx = 0.72 + rad_off
        rz = 1.04 + rad_off + arch_hog + x_crown_shift
        y = math.cos(theta) * rx
        z = 0.36 + math.sin(theta) * rz
        return Vector((cx, y, z))

    hx_list = [-1.04 + (0.88 - (-1.04)) * (hi / 6.0) for hi in range(7)]
    for bay_i in range(6):
        bx0 = -1.06 if bay_i == 0 else hx_list[bay_i] + 0.002
        bx1 = 0.90 if bay_i == 5 else hx_list[bay_i + 1] - 0.002
        bay_rings: list[list[Vector]] = []
        for ci in range(3):
            cx = bx0 + (bx1 - bx0) * (ci / 2.0)
            outer_arc = [_canopy_arch_pt(cx, math.pi * (j / (arch_segs - 1)), 0.0) for j in range(arch_segs)]
            inner_arc = [_canopy_arch_pt(cx, math.pi * (j / (arch_segs - 1)), -can_t) for j in range(arch_segs - 1, -1, -1)]
            bay_rings.append(outer_arc + inner_arc)
        mb_bay = mb_canopy if (bay_i % 2 == 0) else mb_canopy_b
        mb_bay.add_loft(bay_rings, closed_u=True, cap_start=True, cap_end=True)

    # 7 Exterior dark-bamboo hoop ribs + 5 longitudinal bamboo battens wrapping the canopy cleanly
    for hx in hx_list:
        pts_h = [_canopy_arch_pt(hx, math.pi * (j / 14.0), 0.014) for j in range(15)]
        for j in range(14):
            mb_bdark.add_rod_between(pts_h[j], pts_h[j + 1], 0.022, 0.022, segs=8)
    for b_theta in (0.14, 0.72, 1.5708, 2.42, 3.00):
        p0 = _canopy_arch_pt(-1.07, b_theta, 0.018)
        p1 = _canopy_arch_pt(0.91, b_theta, 0.018)
        mb_bdark.add_rod_between(p0, p1, 0.018, 0.018, segs=8)

    # Woven bamboo cargo basket tucked neatly on floorboards inside canopy
    mb_canopy.add_frustum(0.22, 0.28, 0.26, (-0.12, -0.14, 0.05), segs=14, bevel_caps=0.01)
    mb_bdark.add_torus(0.28, 0.020, (-0.12, -0.14, 0.18), major_segs=16, minor_segs=6)

    # 3) Stern Starboard Steering Oar (Mái chèo) + Oarlock + Port Bamboo Punting Pole
    mb_hull.add_cylinder(0.042, 0.34, (-1.92, 0.54, 0.58), segs=10, bevel_caps=0.008)
    mb_rope.add_torus(0.062, 0.020, (-1.92, 0.54, 0.67), rot=(0.3, 0.2, 0.0), major_segs=12, minor_segs=6)

    # Steering oar held cleanly over open stern deck (handle aft of canopy at x=-1.34)
    p_handle = Vector((-1.34, 0.35, 0.88))
    p_blade_neck = Vector((-2.95, 0.90, 0.25))
    p_blade_tip = Vector((-3.58, 1.12, -0.05))
    mb_teak.add_rod_between(p_handle, p_blade_neck, 0.034, 0.030, segs=10, bevel_caps=0.006)
    mb_teak.add_beam_between(p_blade_neck, p_blade_tip, 0.21, 0.036, bevel=0.010)

    # Port-side bamboo punting pole laid along port gunwale
    mb_bdark.add_rod_between((-2.25, -0.58, 0.53), (2.00, -0.52, 0.58), 0.025, 0.021, segs=10)

    # 4) Coiled bow mooring rope resting cleanly on bow foredeck + curved crane + brass oil lantern
    mb_rope.add_torus(0.16, 0.028, (1.82, -0.08, 0.54), rot=(0.0, 0.18, 0.0), major_segs=20, minor_segs=8)
    mb_rope.add_torus(0.10, 0.026, (1.82, -0.08, 0.57), rot=(0.0, 0.18, 0.0), major_segs=18, minor_segs=8)

    crane_pts = [
        Vector((2.24, 0.0, 0.52)),
        Vector((2.38, 0.0, 0.94)),
        Vector((2.50, 0.0, 1.34)),
        Vector((2.66, 0.0, 1.56)),
        Vector((2.84, 0.0, 1.54)),
    ]
    for ci in range(len(crane_pts) - 1):
        mb_hull.add_rod_between(crane_pts[ci], crane_pts[ci + 1], 0.034 - ci * 0.004, 0.030 - ci * 0.004, segs=10)

    # Detailed suspended brass & glowing glass oil lantern at crane tip (2.84, 0.0, 1.54 -> 1.06)
    lx, ly = 2.84, 0.0
    mb_brass.add_cylinder(0.012, 0.10, (lx, ly, 1.49), segs=8)
    lantern_base_prof = [
        (0.11, 1.05),
        (0.13, 1.08),
        (0.135, 1.13),
        (0.115, 1.17),
        (0.0, 1.17),
    ]
    mb_brass.add_lathe(lantern_base_prof, center=(lx, ly, 0.0), segs=18)
    # Warm glowing bulbous glass chimney globe + bright inner flame core
    mb_glow.add_sphere(0.115, (lx, ly, 1.27), (1.0, 1.0, 1.12), subdivisions=2)
    # Vented conical brass top cap + hanging bail ring
    lantern_cap_prof = [
        (0.12, 1.36),
        (0.14, 1.38),
        (0.08, 1.42),
        (0.06, 1.45),
        (0.0, 1.46),
    ]
    mb_brass.add_lathe(lantern_cap_prof, center=(lx, ly, 0.0), segs=18)
    # 4 protective vertical brass guard wires around glass globe
    for gi in range(4):
        ang = gi * (math.pi * 0.5)
        gx = lx + math.cos(ang) * 0.128
        gy = ly + math.sin(ang) * 0.128
        mb_brass.add_rod_between((gx, gy, 1.13), (gx, gy, 1.37), 0.009, 0.009, segs=6)

    # 5) Conical woven palm-leaf Non la hat resting on fore thwart bench (x=1.36, bench top z=0.422)
    hat_rx = 0.06
    mb_hat.add_frustum(
        0.21, 0.014, 0.16,
        (1.36, 0.22, 0.526),
        rot=(hat_rx, 0.0, 0.0),
        segs=18,
    )
    mb_bdark.add_torus(
        0.21, 0.011,
        (1.36, 0.225, 0.446),
        rot=(hat_rx, 0.0, 0.0),
        major_segs=18,
        minor_segs=5,
    )
    mb_bdark.add_torus(
        0.132, 0.006,
        (1.36, 0.221, 0.510),
        rot=(hat_rx, 0.0, 0.0),
        major_segs=16,
        minor_segs=5,
    )

    return _export_glb(
        root,
        [mb_hull, mb_teak, mb_canopy, mb_canopy_b, mb_bdark, mb_rope, mb_hat, mb_brass, mb_glow],
        "prop_wooden_sampan_boat",
    )


# ---------------------------------------------------------------------------
# Entrypoint & Validation
# ---------------------------------------------------------------------------

BUILDERS = [
    build_landmark_torii_gate,
    build_landmark_japanese_pagoda,
    build_landmark_vietnam_stilt_house,
    build_landmark_chinese_pavilion,
    build_prop_wooden_sampan_boat,
]


def main() -> None:
    results = []
    warnings = []
    for fn in BUILDERS:
        info = fn()
        results.append(info)
        slug = info["slug"]
        kb = info["size_kb"]
        min_z = info["bbox_min"][2]
        max_z = info["bbox_max"][2]
        status = "OK"
        if not (150.0 <= kb <= 450.0):
            status = f"SIZE_OUT_OF_RANGE({kb:.1f}KB)"
            warnings.append(f"{slug}: size {kb:.1f}KB not in [150, 450]")
        if slug == "prop_wooden_sampan_boat":
            if not (min_z < -0.05 and max_z > 0.5):
                status = f"WATERLINE_ERR(z={min_z}..{max_z})"
                warnings.append(f"{slug}: waterline z={min_z}..{max_z}")
        else:
            if min_z > -2.95:
                status = f"FOUNDATION_SHALLOW(min_z={min_z})"
                warnings.append(f"{slug}: min_z={min_z} > -2.95")

        print(
            f"[landmarks_asia_builder] {slug}.glb | {kb:6.1f} KB | "
            f"{info['meshes']:2d} meshes | {info['vertices']:5d} verts | {info['polygons']:5d} polys | "
            f"z=[{min_z:.2f}, {max_z:.2f}] | {status}"
        )

    print(json.dumps({"pack": "landmarks_asia_m03", "count": len(results), "assets": results}, indent=2))
    if warnings:
        print("[landmarks_asia_builder] WARNINGS:", "; ".join(warnings))
        sys.exit(2)


if __name__ == "__main__":
    main()
