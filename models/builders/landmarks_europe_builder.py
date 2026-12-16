#!/usr/bin/env python3
"""Core v5.0 — High-Detail European & Nordic Landmark 3D CAD Builders (Máy #4).

Builds and exports 5 richly detailed architectural landmarks into `models/glb/`
using Blender 4.2 `bpy` + `bmesh`, matching the artisanal detail standards of
`models/builders/alpine_village_builder.py`:
  1. landmark_scottish_castle  (Highland stone keep, turrets, battlements, arched gatehouse)
  2. landmark_norway_rorbu     (Falu-red fisherman cabin on timber pilings, jetty & slate roof)
  3. landmark_amalfi_villa     (Stepped cliffside terracotta/cream villa cluster, loggia & balconies)
  4. landmark_santorini_dome   (Cycladic stepped whitewash church, cobalt domes, 3-arch bell-cote)
  5. landmark_greek_windmill   (Cycladic stone drum, tiered thatch roof & 12-sail timber rigging)

Coordinate convention:
  - +Z is up, -Y is the primary hero front facade.
  - z = 0.0 is main ground / waterline level.
  - All 5 landmarks include deep solid stone/piling foundations down to z = -3.5 m
    so they never float on steep mountain slopes or coastal cliffs.
"""
from __future__ import annotations

import glob
import json
import math
import sys
from pathlib import Path


def _ensure_python_deps() -> None:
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

from models import bpy_core as core  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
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
    roughness: float = 0.78,
    metallic: float = 0.0,
    emission_hex: str | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    em = hex_col(emission_hex) if emission_hex else None
    return core.make_material(
        name,
        hex_col(hex_str),
        roughness=roughness,
        metallic=metallic,
        emission_color=em,
        emission_strength=emission_strength,
    )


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


class MeshCollector:
    """Accumulates detailed bmesh primitives into clean material-grouped Blender meshes.

    Grouping by logical architectural part keeps Cycles import fast and keeps
    exported non-Draco .glb file sizes strictly inside the 150-450 KB target band.
    """

    def __init__(self, root: bpy.types.Object):
        self.root = root
        self._buckets: dict[str, tuple[bmesh.types.BMesh, bpy.types.Material]] = {}

    def _bm(self, group: str, material: bpy.types.Material) -> bmesh.types.BMesh:
        if group not in self._buckets:
            self._buckets[group] = (bmesh.new(), material)
        return self._buckets[group][0]

    @staticmethod
    def _merge_part(
        dst: bmesh.types.BMesh,
        src: bmesh.types.BMesh,
        loc: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        smooth_mode: str = "flat",
    ) -> None:
        bmesh.ops.recalc_face_normals(src, faces=src.faces)
        xform = Matrix.Translation(Vector(loc)) @ Euler(rot, "XYZ").to_matrix().to_4x4()
        bmesh.ops.transform(src, matrix=xform, verts=src.verts)
        vmap = {}
        for v in src.verts:
            vmap[v.index] = dst.verts.new(v.co)
        for f in src.faces:
            nf = dst.faces.new([vmap[v.index] for v in f.verts])
            if smooth_mode == "all":
                nf.smooth = True
            elif smooth_mode == "sides":
                nf.smooth = abs(f.normal.z) < 0.85
            else:
                nf.smooth = False
        src.free()

    def add_box(
        self,
        group: str,
        size: tuple[float, float, float],
        loc: tuple[float, float, float],
        material: bpy.types.Material,
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        bevel: float = 0.0,
    ) -> None:
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
        if bevel > 0.0:
            off = min(bevel, min(abs(size[0]), abs(size[1]), abs(size[2])) * 0.22)
            if off > 0.001:
                bmesh.ops.bevel(bm, geom=list(bm.edges), offset=off, segments=1, affect="EDGES")
        self._merge_part(self._bm(group, material), bm, loc=loc, rot=rot, smooth_mode="flat")

    def add_box_z(
        self,
        group: str,
        sx: float,
        sy: float,
        z0: float,
        z1: float,
        material: bpy.types.Material,
        x: float = 0.0,
        y: float = 0.0,
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        bevel: float = 0.0,
    ) -> None:
        h = max(0.01, z1 - z0)
        self.add_box(group, (sx, sy, h), (x, y, 0.5 * (z0 + z1)), material, rot=rot, bevel=bevel)

    def add_cylinder(
        self,
        group: str,
        radius: float,
        depth: float,
        segments: int,
        loc: tuple[float, float, float],
        material: bpy.types.Material,
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        bevel: float = 0.0,
        smooth: bool = False,
    ) -> None:
        self.add_cone(
            group,
            radius,
            radius,
            depth,
            segments,
            loc,
            material,
            rot=rot,
            bevel=bevel,
            smooth=smooth,
        )

    def add_cone(
        self,
        group: str,
        radius1: float,
        radius2: float,
        depth: float,
        segments: int,
        loc: tuple[float, float, float],
        material: bpy.types.Material,
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        bevel: float = 0.0,
        smooth: bool = False,
        jitter: float = 0.0,
        seed: int = 0,
    ) -> None:
        bm = bmesh.new()
        bmesh.ops.create_cone(
            bm,
            cap_ends=True,
            cap_tris=False,
            segments=segments,
            radius1=radius1,
            radius2=max(0.004, radius2),
            depth=depth,
        )
        if jitter > 0.0:
            for idx, v in enumerate(bm.verts):
                h1 = math.sin((idx + 1) * 12.9898 + seed * 78.233) * 43758.5453
                f1 = h1 - math.floor(h1)
                v.co.x *= 1.0 + (f1 - 0.5) * 2.0 * jitter
                v.co.y *= 1.0 + (f1 - 0.5) * 2.0 * jitter
        if bevel > 0.0 and radius2 > 0.05:
            cap_edges = [e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-4]
            if cap_edges:
                off = min(bevel, radius1 * 0.2, radius2 * 0.2, depth * 0.2)
                if off > 0.001:
                    bmesh.ops.bevel(bm, geom=cap_edges, offset=off, segments=1, affect="EDGES")
        mode = "sides" if smooth else "flat"
        self._merge_part(self._bm(group, material), bm, loc=loc, rot=rot, smooth_mode=mode)

    def add_icosphere(
        self,
        group: str,
        radius: float,
        subdivisions: int,
        scale: tuple[float, float, float],
        loc: tuple[float, float, float],
        material: bpy.types.Material,
        rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
        jitter: float = 0.0,
        seed: int = 0,
        smooth: bool = False,
    ) -> None:
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=subdivisions, radius=radius)
        for idx, v in enumerate(bm.verts):
            v.co.x *= scale[0]
            v.co.y *= scale[1]
            v.co.z *= scale[2]
            if jitter > 0.0:
                n = math.sin(v.co.x * 13.7 + v.co.y * 29.3 + v.co.z * 47.1 + seed * 19.9 + idx) * 43758.5453
                f = n - math.floor(n)
                v.co *= 1.0 + (f - 0.5) * 2.0 * jitter
        self._merge_part(
            self._bm(group, material),
            bm,
            loc=loc,
            rot=rot,
            smooth_mode="all" if smooth else "flat",
        )

    def add_dome(
        self,
        group: str,
        radius: float,
        z_scale: float,
        rings: int,
        segments: int,
        loc: tuple[float, float, float],
        material: bpy.types.Material,
    ) -> None:
        """Create a closed smooth hemisphere with clean pole."""
        bm = bmesh.new()
        ring_verts: list[list[bmesh.types.BMVert]] = []
        for ri in range(rings):
            phi = (ri / rings) * (math.pi * 0.5)
            r = radius * math.cos(phi)
            z = radius * math.sin(phi) * z_scale
            row = []
            for si in range(segments):
                theta = (si / segments) * math.tau
                row.append(bm.verts.new((r * math.cos(theta), r * math.sin(theta), z)))
            ring_verts.append(row)
        apex = bm.verts.new((0.0, 0.0, radius * z_scale))
        base_center = bm.verts.new((0.0, 0.0, 0.0))

        for ri in range(rings - 1):
            r0, r1 = ring_verts[ri], ring_verts[ri + 1]
            for si in range(segments):
                ns = (si + 1) % segments
                bm.faces.new((r0[si], r0[ns], r1[ns], r1[si]))

        top_ring = ring_verts[-1]
        for si in range(segments):
            ns = (si + 1) % segments
            bm.faces.new((top_ring[si], top_ring[ns], apex))
            bm.faces.new((base_center, ring_verts[0][ns], ring_verts[0][si]))

        self._merge_part(self._bm(group, material), bm, loc=loc, smooth_mode="all")

    def add_barrel_vault(
        self,
        group: str,
        width: float,
        length: float,
        vault_h: float,
        segments: int,
        loc: tuple[float, float, float],
        material: bpy.types.Material,
        yaw: float = 0.0,
    ) -> None:
        """Create a closed Cycladic barrel-vault roof oriented along local Y."""
        bm = bmesh.new()
        hw = width * 0.5
        hl = length * 0.5
        front_arc = []
        back_arc = []
        for si in range(segments + 1):
            t = si / segments
            ang = math.pi * (1.0 - t)
            px = hw * math.cos(ang)
            pz = vault_h * math.sin(ang)
            front_arc.append(bm.verts.new((px, -hl, pz)))
            back_arc.append(bm.verts.new((px, hl, pz)))
        for si in range(segments):
            bm.faces.new((front_arc[si], front_arc[si + 1], back_arc[si + 1], back_arc[si]))
        bm.faces.new(list(reversed(front_arc)))
        bm.faces.new(back_arc)
        bm.faces.new((front_arc[0], back_arc[0], back_arc[-1], front_arc[-1]))
        self._merge_part(self._bm(group, material), bm, loc=loc, rot=(0.0, 0.0, yaw), smooth_mode="sides")

    def add_arched_plate(
        self,
        group: str,
        width: float,
        rect_h: float,
        arch_r: float,
        depth: float,
        loc: tuple[float, float, float],
        material: bpy.types.Material,
        yaw: float = 0.0,
        segs: int = 10,
        smooth_arch: bool = True,
    ) -> None:
        """Single watertight rectangular+arch profile extruded along local Y centered at rect center."""
        bm = bmesh.new()
        hw = width * 0.5
        hd = depth * 0.5
        z_bot = -rect_h * 0.5
        z_top = rect_h * 0.5

        profile: list[tuple[float, float]] = [(-hw, z_bot), (hw, z_bot)]
        if arch_r > 0.01:
            for si in range(segs + 1):
                ang = (si / segs) * math.pi
                profile.append((arch_r * math.cos(ang), z_top + arch_r * math.sin(ang)))
        else:
            profile.append((hw, z_top))
            profile.append((-hw, z_top))

        front = [bm.verts.new((px, -hd, pz)) for px, pz in profile]
        back = [bm.verts.new((px, hd, pz)) for px, pz in profile]
        n = len(profile)
        bm.faces.new(list(reversed(front)))
        bm.faces.new(back)
        side_faces = []
        for i in range(n):
            ni = (i + 1) % n
            f = bm.faces.new((front[i], front[ni], back[ni], back[i]))
            if arch_r > 0.01 and 2 <= i < n - 1:
                side_faces.append(f)

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        xform = Matrix.Translation(Vector(loc)) @ Euler((0.0, 0.0, yaw), "XYZ").to_matrix().to_4x4()
        bmesh.ops.transform(bm, matrix=xform, verts=bm.verts)
        dst = self._bm(group, material)
        vmap = {v.index: dst.verts.new(v.co) for v in bm.verts}
        side_set = set(side_faces)
        for f in bm.faces:
            nf = dst.faces.new([vmap[v.index] for v in f.verts])
            nf.smooth = bool(smooth_arch and (f in side_set))
        bm.free()

    def finalize(self) -> list[bpy.types.Object]:
        created = []
        for group, (bm, mat) in self._buckets.items():
            mesh = bpy.data.meshes.new(f"{group}_Mesh")
            bm.to_mesh(mesh)
            bm.free()
            obj = bpy.data.objects.new(group, mesh)
            bpy.context.collection.objects.link(obj)
            obj.parent = self.root
            core.assign_material(obj, mat)
            created.append(obj)
        return created


# ---------------------------------------------------------------------------
# Reusable High-Detail Architectural Components (shared material buckets)
# ---------------------------------------------------------------------------


def _build_chevron_prism(
    half_w: float,
    y0: float,
    y1: float,
    z_eaves_bot: float,
    z_apex_bot: float,
    vert_thick: float,
) -> bmesh.types.BMesh:
    """Closed watertight symmetric pitched chevron roof/bargeboard slab (zero apex overlap)."""
    bm = bmesh.new()
    pts = [
        (-half_w, z_eaves_bot),
        (0.0, z_apex_bot),
        (half_w, z_eaves_bot),
        (half_w, z_eaves_bot + vert_thick),
        (0.0, z_apex_bot + vert_thick),
        (-half_w, z_eaves_bot + vert_thick),
    ]
    front = [bm.verts.new((px, y0, pz)) for px, pz in pts]
    back = [bm.verts.new((px, y1, pz)) for px, pz in pts]
    bm.faces.new(list(reversed(front)))
    bm.faces.new(back)
    n = len(pts)
    for i in range(n):
        ni = (i + 1) % n
        bm.faces.new((front[i], front[ni], back[ni], back[i]))
    return bm


def add_gable_and_roof(
    mc: MeshCollector,
    tag: str,
    width: float,
    length: float,
    eaves_z: float,
    height: float,
    overhang: float,
    thickness: float,
    wall_mat: bpy.types.Material,
    roof_mat: bpy.types.Material,
    trim_mat: bpy.types.Material,
    rafter_mat: bpy.types.Material,
    x: float = 0.0,
    y: float = 0.0,
    yaw: float = 0.0,
    tile_ribs: int = 0,
    standing_seams: int = 0,
    rafter_count: int = 6,
    wall_bucket: str | None = None,
) -> None:
    """Watertight triangular gable fill + miter-free chevron pitched roof + bargeboards + rafters."""
    cos_z = math.cos(yaw)
    sin_z = math.sin(yaw)

    def _wxy(lx: float, ly: float) -> tuple[float, float]:
        return (x + lx * cos_z - ly * sin_z, y + lx * sin_z + ly * cos_z)

    # 1. Triangular gable attic prism
    hw_w = width * 0.5
    hl_w = length * 0.5
    bm_g = bmesh.new()
    v0 = bm_g.verts.new((-hw_w, -hl_w, 0.0))
    v1 = bm_g.verts.new((hw_w, -hl_w, 0.0))
    v2 = bm_g.verts.new((0.0, -hl_w, height))
    v3 = bm_g.verts.new((-hw_w, hl_w, 0.0))
    v4 = bm_g.verts.new((hw_w, hl_w, 0.0))
    v5 = bm_g.verts.new((0.0, hl_w, height))
    bm_g.faces.new((v0, v2, v1))
    bm_g.faces.new((v3, v4, v5))
    bm_g.faces.new((v0, v1, v4, v3))
    bm_g.faces.new((v1, v2, v5, v4))
    bm_g.faces.new((v2, v0, v3, v5))
    mc._merge_part(mc._bm(wall_bucket or f"{tag}_Walls", wall_mat), bm_g, loc=(x, y, eaves_z), rot=(0.0, 0.0, yaw))

    # 2. Unified chevron roof slab + separate front/back chevron bargeboards (ZERO apex overlap)
    hw = hw_w + overhang
    hl = hl_w + overhang
    ang = math.atan2(height, hw_w)
    vert_t = thickness / max(0.35, math.cos(ang))
    drop = overhang * math.tan(ang)
    z_eaves_bot = eaves_z - drop
    z_apex_bot = eaves_z + height

    bm_roof = _build_chevron_prism(hw, -hl, hl, z_eaves_bot, z_apex_bot, vert_t)
    mc._merge_part(mc._bm(f"{tag}_Roof", roof_mat), bm_roof, loc=(x, y, 0.0), rot=(0.0, 0.0, yaw))

    barge_vert_t = vert_t * 1.18
    for sy_end in (-hl, hl):
        y_a = sy_end - 0.065 if sy_end < 0 else sy_end - 0.015
        y_b = sy_end + 0.015 if sy_end < 0 else sy_end + 0.065
        bm_barge = _build_chevron_prism(hw + 0.03, y_a, y_b, z_eaves_bot - 0.03, z_apex_bot - 0.03, barge_vert_t)
        mc._merge_part(mc._bm(f"{tag}_RoofTrim", trim_mat), bm_barge, loc=(x, y, 0.0), rot=(0.0, 0.0, yaw))

    # Slope tile ribs / standing seams tucked cleanly below the ridge cap
    n_ribs = tile_ribs if tile_ribs > 0 else standing_seams
    rib_w = 0.072 if tile_ribs > 0 else 0.042
    rib_h = 0.058 if tile_ribs > 0 else 0.040
    half_slope = math.hypot(hw - 0.08, (z_apex_bot - z_eaves_bot) * ((hw - 0.08) / hw))
    for side in (-1.0, 1.0):
        lx = side * (hw * 0.5 + 0.04)
        rot_m = Euler((0.0, 0.0, yaw), "XYZ").to_matrix() @ Euler((0.0, side * ang, 0.0), "XYZ").to_matrix()
        z_mid_top = 0.5 * (z_eaves_bot + z_apex_bot) + vert_t - 0.01
        for ri in range(n_ribs):
            t = (ri + 0.5) / n_ribs
            ly = -hl + 0.08 + t * (2.0 * hl - 0.16)
            rx, ry = _wxy(lx, ly)
            mc.add_box(
                f"{tag}_Roof",
                (half_slope - 0.12, rib_w, rib_h),
                (rx, ry, z_mid_top + rib_h * 0.45),
                roof_mat,
                rot=tuple(rot_m.to_euler("XYZ")),
            )

    # 3. Ridge cap & timber ridge beam
    mc.add_box(
        f"{tag}_Roof",
        (0.28, hl * 2.0 + 0.10, 0.15),
        (x, y, z_apex_bot + vert_t + 0.03),
        roof_mat,
        rot=(0.0, 0.0, yaw),
    )
    mc.add_box(
        f"{tag}_Rafters",
        (0.16, hl * 2.0 + 0.14, 0.17),
        (x, y, z_apex_bot - 0.11),
        rafter_mat,
        rot=(0.0, 0.0, yaw),
    )

    # 4. Exposed underside rafters
    rafter_slope = math.hypot(hw - 0.05, (z_apex_bot - z_eaves_bot) * ((hw - 0.05) / hw))
    for r_i in range(rafter_count):
        t = 0.0 if rafter_count == 1 else r_i / (rafter_count - 1)
        ly = -(hl_w + overhang * 0.88) + t * 2.0 * (hl_w + overhang * 0.88)
        for side in (-1.0, 1.0):
            lx = side * (hw * 0.5 + 0.02)
            rx, ry = _wxy(lx, ly)
            rot_m = Euler((0.0, 0.0, yaw), "XYZ").to_matrix() @ Euler((0.0, side * ang, 0.0), "XYZ").to_matrix()
            mc.add_box(
                f"{tag}_Rafters",
                (rafter_slope - 0.06, 0.082, 0.105),
                (rx, ry, 0.5 * (z_eaves_bot + z_apex_bot) - 0.065),
                rafter_mat,
                rot=tuple(rot_m.to_euler("XYZ")),
            )


def add_deep_window(
    mc: MeshCollector,
    tag: str,
    x: float,
    y: float,
    z_center: float,
    w: float,
    h: float,
    facing: str,
    frame_mat: bpy.types.Material,
    glass_mat: bpy.types.Material,
    recess_mat: bpy.types.Material,
    shutter_mat: bpy.types.Material | None = None,
    arched: bool = False,
    flower_mats: tuple[bpy.types.Material, bpy.types.Material, bpy.types.Material] | None = None,
    seed: int = 1,
) -> None:
    """Deeply recessed architectural window with unified arch plates (zero coplanar Z-fighting)."""
    face_map = {
        "-Y": (0.0, (0.0, -1.0)),
        "+Y": (math.pi, (0.0, 1.0)),
        "-X": (-math.pi * 0.5, (-1.0, 0.0)),
        "+X": (math.pi * 0.5, (1.0, 0.0)),
    }
    yaw, (nx, ny) = face_map[facing]
    tx, ty = -ny, nx

    def _pt(along: float, out: float, dz: float) -> tuple[float, float, float]:
        return (x + tx * along + nx * out, y + ty * along + ny * out, z_center + dz)

    # Strictly staggered depth layers: Frame (+0.08) -> Recess (+0.105) -> Glass (+0.13) -> Mullions (+0.15)
    rect_h_inner = max(0.30, h - (w * 0.35 if arched else 0.0))
    rect_dz = -0.5 * (h - rect_h_inner) if arched else 0.0
    arch_r = w * 0.5 if arched else 0.0

    mc.add_arched_plate(
        f"{tag}_WinFrame",
        w + 0.18,
        rect_h_inner + (0.08 if arched else 0.14),
        arch_r + 0.09 if arched else 0.0,
        0.12,
        _pt(0.0, 0.02, rect_dz),
        frame_mat,
        yaw=yaw,
    )
    mc.add_arched_plate(
        f"{tag}_WinRecess",
        w,
        rect_h_inner,
        arch_r if arched else 0.0,
        0.06,
        _pt(0.0, 0.075, rect_dz),
        recess_mat,
        yaw=yaw,
    )
    mc.add_arched_plate(
        f"{tag}_WinGlow",
        max(0.12, w - 0.09),
        max(0.20, rect_h_inner - 0.08),
        max(0.06, arch_r - 0.045) if arched else 0.0,
        0.045,
        _pt(0.0, 0.108, rect_dz),
        glass_mat,
        yaw=yaw,
    )

    # Projecting sill, optional rectangular lintel or arch keystone, and proud mullions
    mc.add_box(f"{tag}_WinFrame", (w + 0.28, 0.20, 0.085), _pt(0.0, 0.08, -h * 0.5 - 0.045), frame_mat, rot=(0.0, 0.0, yaw))
    if not arched:
        mc.add_box(f"{tag}_WinFrame", (w + 0.24, 0.17, 0.085), _pt(0.0, 0.065, h * 0.5 + 0.05), frame_mat, rot=(0.0, 0.0, yaw))
    else:
        mc.add_box(f"{tag}_WinFrame", (0.14, 0.16, 0.18), _pt(0.0, 0.055, rect_dz + rect_h_inner * 0.5 + arch_r + 0.06), frame_mat, rot=(0.0, 0.0, yaw))

    mullion_h = (rect_h_inner + arch_r - 0.06) if arched else (h - 0.04)
    mullion_cz = rect_dz + (arch_r * 0.5 - 0.02 if arched else 0.0)
    mc.add_box(f"{tag}_WinFrame", (0.045, 0.04, mullion_h), _pt(0.0, 0.132, mullion_cz), frame_mat, rot=(0.0, 0.0, yaw))
    mc.add_box(f"{tag}_WinFrame", (max(0.10, w - 0.06), 0.04, 0.045), _pt(0.0, 0.132, rect_dz + rect_h_inner * 0.18), frame_mat, rot=(0.0, 0.0, yaw))

    if shutter_mat is not None:
        sw = max(0.24, w * 0.45)
        sh_h = rect_h_inner + (0.08 if arched else 0.04)
        for side in (-1.0, 1.0):
            mc.add_box(
                f"{tag}_Shutter",
                (sw, 0.05, sh_h),
                _pt(side * (w * 0.5 + sw * 0.5 + 0.08), 0.085, rect_dz),
                shutter_mat,
                rot=(0.0, 0.0, yaw - side * 0.16),
            )

    if flower_mats is not None:
        box_mat, leaf_mat, bloom_mat = flower_mats
        mc.add_box(f"{tag}_Planter", (w + 0.10, 0.22, 0.16), _pt(0.0, 0.18, -h * 0.5 - 0.14), box_mat, rot=(0.0, 0.0, yaw))
        for fi, frac in enumerate((-0.28, 0.0, 0.28)):
            mc.add_icosphere(f"{tag}_Foliage", 0.13, 1, (1.2, 0.9, 0.72), _pt(frac * w, 0.19, -h * 0.5 - 0.02), leaf_mat, jitter=0.12, seed=seed + fi)
            mc.add_icosphere(f"{tag}_Blooms", 0.075, 1, (1.0, 1.0, 0.9), _pt(frac * w + 0.02, 0.23, -h * 0.5 + 0.04), bloom_mat, jitter=0.10, seed=seed + fi + 17)


def add_stone_arch_opening(
    mc: MeshCollector,
    tag: str,
    x: float,
    y: float,
    z_base: float,
    open_w: float,
    open_h: float,
    depth: float,
    facing: str,
    stone_mat: bpy.types.Material,
    recess_mat: bpy.types.Material,
    door_mat: bpy.types.Material | None = None,
    n_voussoirs: int = 7,
) -> None:
    """Arched portal projecting cleanly forward from wall face with voussoirs, reveal & arched door."""
    face_map = {
        "-Y": (0.0, (0.0, -1.0)),
        "+Y": (math.pi, (0.0, 1.0)),
        "-X": (-math.pi * 0.5, (-1.0, 0.0)),
        "+X": (math.pi * 0.5, (1.0, 0.0)),
    }
    yaw, (nx, ny) = face_map[facing]
    tx, ty = -ny, nx

    def _pt(along: float, out: float, z: float) -> tuple[float, float, float]:
        return (x + tx * along + nx * out, y + ty * along + ny * out, z)

    arch_r = open_w * 0.5
    pier_h = max(0.30, open_h - arch_r)
    pier_w = 0.25

    for side in (-1.0, 1.0):
        px, py, _ = _pt(side * (arch_r + pier_w * 0.5), depth * 0.35 - 0.04, 0.0)
        mc.add_box_z(f"{tag}_ArchStone", pier_w, depth, z_base, z_base + pier_h, stone_mat, x=px, y=py, rot=(0.0, 0.0, yaw))
        cx, cy, _ = _pt(side * (arch_r + pier_w * 0.5), depth * 0.38 - 0.03, 0.0)
        mc.add_box_z(f"{tag}_ArchStone", pier_w + 0.07, depth + 0.06, z_base + pier_h - 0.09, z_base + pier_h + 0.02, stone_mat, x=cx, y=cy, rot=(0.0, 0.0, yaw))

    arch_cz = z_base + pier_h
    ring_r = arch_r + 0.14
    for vi in range(n_voussoirs):
        t = (vi + 0.5) / n_voussoirs
        ang = math.pi * (1.0 - t)
        vx = math.cos(ang) * ring_r
        vz = arch_cz + math.sin(ang) * ring_r
        is_key = vi == (n_voussoirs // 2)
        vw = 0.25 if is_key else 0.19
        vh = 0.34 if is_key else 0.26
        vd = depth + (0.09 if is_key else 0.04)
        rot_m = Euler((0.0, 0.0, yaw), "XYZ").to_matrix() @ Euler((0.0, -(ang - math.pi * 0.5), 0.0), "XYZ").to_matrix()
        mc.add_box(f"{tag}_ArchStone", (vw, vd, vh), _pt(vx, depth * 0.35 - 0.02, vz), stone_mat, rot=tuple(rot_m.to_euler("XYZ")))

    # Unified watertight arched recess and door plates strictly staggered proud of wall surface
    mc.add_arched_plate(
        f"{tag}_ArchRecess",
        open_w + 0.02,
        pier_h,
        arch_r,
        0.10,
        _pt(0.0, 0.03, z_base + pier_h * 0.5),
        recess_mat,
        yaw=yaw,
    )
    if door_mat is not None:
        mc.add_arched_plate(
            f"{tag}_ArchDoor",
            max(0.24, open_w - 0.12),
            max(0.24, pier_h - 0.02),
            max(0.08, arch_r - 0.06),
            0.08,
            _pt(0.0, 0.09, z_base + pier_h * 0.5),
            door_mat,
            yaw=yaw,
        )


def add_open_arch_bay(
    mc: MeshCollector,
    group: str,
    x: float,
    y: float,
    z_base: float,
    pier_w: float,
    open_w: float,
    open_h: float,
    wall_top_z: float,
    thickness: float,
    mat: bpy.types.Material,
    segs: int = 10,
) -> None:
    """Create a real open pierced Cycladic masonry arch bay (piers + arched spandrel, open sky inside)."""
    arch_r = open_w * 0.5
    pier_h = max(0.25, open_h - arch_r)
    arch_cz = z_base + pier_h
    outer_hw = arch_r + pier_w

    for side in (-1.0, 1.0):
        mc.add_box_z(group, pier_w, thickness, z_base, arch_cz, mat, x=x + side * (arch_r + pier_w * 0.5), y=y)

    # Single closed watertight arch spandrel from -arch_r..+arch_r up to wall_top_z (100% manifold)
    hd = thickness * 0.5
    bm = bmesh.new()
    bot_f = []
    top_f = []
    bot_b = []
    top_b = []
    for i in range(segs + 1):
        ang = math.pi * (1.0 - i / segs)
        ax = arch_r * math.cos(ang)
        az = arch_cz + arch_r * math.sin(ang)
        bot_f.append(bm.verts.new((ax, -hd, az)))
        top_f.append(bm.verts.new((ax, -hd, wall_top_z)))
        bot_b.append(bm.verts.new((ax, hd, az)))
        top_b.append(bm.verts.new((ax, hd, wall_top_z)))

    for i in range(segs):
        bm.faces.new((bot_f[i], bot_f[i + 1], top_f[i + 1], top_f[i]))
        bm.faces.new((bot_b[i], top_b[i], top_b[i + 1], bot_b[i + 1]))
        bm.faces.new((bot_f[i], bot_b[i], bot_b[i + 1], bot_f[i + 1]))
        bm.faces.new((top_f[i], top_f[i + 1], top_b[i + 1], top_b[i]))
    bm.faces.new((bot_f[0], top_f[0], top_b[0], bot_b[0]))
    bm.faces.new((bot_f[-1], bot_b[-1], top_b[-1], top_f[-1]))
    mc._merge_part(mc._bm(group, mat), bm, loc=(x, y, 0.0))

    # Outer corner blocks above each pier [-outer_hw..-arch_r] and [arch_r..outer_hw]
    for side_sign in (-1.0, 1.0):
        x_in = side_sign * arch_r
        x_out = side_sign * outer_hw
        x0, x1 = min(x_in, x_out), max(x_in, x_out)
        mc.add_box_z(group, x1 - x0, thickness, arch_cz, wall_top_z, mat, x=x + 0.5 * (x0 + x1), y=y)


def add_wall_lantern(
    mc: MeshCollector,
    tag: str,
    x: float,
    y: float,
    z: float,
    iron_mat: bpy.types.Material,
    glow_mat: bpy.types.Material,
    scale: float = 1.0,
) -> None:
    mc.add_cylinder(f"{tag}_LanternGlow", 0.10 * scale, 0.22 * scale, 6, (x, y, z), glow_mat)
    mc.add_cone(f"{tag}_LanternIron", 0.16 * scale, 0.02 * scale, 0.14 * scale, 6, (x, y, z + 0.17 * scale), iron_mat)
    mc.add_cylinder(f"{tag}_LanternIron", 0.09 * scale, 0.06 * scale, 6, (x, y, z - 0.13 * scale), iron_mat)


def add_chimney(
    mc: MeshCollector,
    tag: str,
    x: float,
    y: float,
    z0: float,
    z1: float,
    w: float,
    d: float,
    body_mat: bpy.types.Material,
    cap_mat: bpy.types.Material,
    pot_count: int = 2,
) -> None:
    mc.add_box_z(f"{tag}_Chimney", w, d, z0, z1, body_mat, x=x, y=y, bevel=0.012)
    mc.add_box_z(f"{tag}_ChimneyCap", w + 0.18, d + 0.18, z1 - 0.14, z1 + 0.06, cap_mat, x=x, y=y, bevel=0.01)
    for pi in range(pot_count):
        px = x if pot_count == 1 else x + (pi - 0.5 * (pot_count - 1)) * (w * 0.42)
        mc.add_cylinder(f"{tag}_ChimneyCap", 0.11, 0.34, 8, (px, y, z1 + 0.22), cap_mat)


def add_wrought_balcony(
    mc: MeshCollector,
    tag: str,
    x: float,
    y: float,
    z_floor: float,
    width: float,
    depth: float,
    facing: str,
    slab_mat: bpy.types.Material,
    iron_mat: bpy.types.Material,
    rail_h: float = 0.88,
) -> None:
    face_map = {"-Y": (0.0, (0.0, -1.0)), "+Y": (math.pi, (0.0, 1.0)), "-X": (-math.pi * 0.5, (-1.0, 0.0)), "+X": (math.pi * 0.5, (1.0, 0.0))}
    yaw, (nx, ny) = face_map[facing]
    tx, ty = -ny, nx

    def _pt(along: float, out: float, z: float) -> tuple[float, float, float]:
        return (x + tx * along + nx * out, y + ty * along + ny * out, z)

    mc.add_box(f"{tag}_BalconySlab", (width, depth, 0.16), _pt(0.0, depth * 0.5, z_floor), slab_mat, rot=(0.0, 0.0, yaw), bevel=0.015)
    for cf in (-0.36, 0.0, 0.36):
        mc.add_box(f"{tag}_BalconySlab", (0.18, depth * 0.72, 0.26), _pt(cf * width, depth * 0.36, z_floor - 0.18), slab_mat, rot=(0.0, 0.0, yaw))

    mc.add_box(f"{tag}_BalconyIron", (width, 0.055, 0.055), _pt(0.0, depth - 0.05, z_floor + rail_h), iron_mat, rot=(0.0, 0.0, yaw))
    mc.add_box(f"{tag}_BalconyIron", (width, 0.04, 0.04), _pt(0.0, depth - 0.05, z_floor + 0.16), iron_mat, rot=(0.0, 0.0, yaw))
    for side in (-1.0, 1.0):
        mc.add_box(f"{tag}_BalconyIron", (0.055, depth, 0.055), _pt(side * (width * 0.5 - 0.04), depth * 0.5, z_floor + rail_h), iron_mat, rot=(0.0, 0.0, yaw))

    n_bal = max(5, int(round(width / 0.26)))
    for bi in range(n_bal + 1):
        ax = -width * 0.5 + 0.05 + (bi / n_bal) * (width - 0.10)
        mc.add_box(f"{tag}_BalconyIron", (0.032, 0.032, rail_h), _pt(ax, depth - 0.05, z_floor + rail_h * 0.5 + 0.04), iron_mat, rot=(0.0, 0.0, yaw))
    for side in (-1.0, 1.0):
        for si in range(3):
            out = 0.18 + (si / 2.0) * (depth - 0.26)
            mc.add_box(f"{tag}_BalconyIron", (0.032, 0.032, rail_h), _pt(side * (width * 0.5 - 0.04), out, z_floor + rail_h * 0.5 + 0.04), iron_mat, rot=(0.0, 0.0, yaw))


# ---------------------------------------------------------------------------
# 1. landmark_scottish_castle
# ---------------------------------------------------------------------------


def build_landmark_scottish_castle() -> bpy.types.Object:
    core.reset_scene()
    root = core.create_empty("landmark_scottish_castle")
    mc = MeshCollector(root)

    granite_main = mat_hex("CastleGranite", "#69655D", 0.88)
    granite_dark = mat_hex("CastleGraniteDark", "#46433D", 0.90)
    granite_trim = mat_hex("CastleAshlarTrim", "#8A857A", 0.84)
    slate = mat_hex("CastleSlate", "#2D3843", 0.70)
    oak_dark = mat_hex("CastleOak", "#3F2B1D", 0.84)
    iron = mat_hex("CastleIron", "#202327", 0.48, metallic=0.80)
    pennant_red = mat_hex("CastlePennant", "#9E2622", 0.76)
    win_glow = mat_hex("CastleWindow2600K", "#FFBD5C", 0.30, emission_hex="#FFBD5C", emission_strength=2.2)

    # 1. Deep battered stone plinth down to z = -3.5 m
    mc.add_box_z("Castle_Foundation", 13.6, 8.2, -3.50, -0.35, granite_dark, bevel=0.05)
    mc.add_box_z("Castle_Foundation", 13.0, 7.6, -0.35, 0.55, granite_dark, bevel=0.04)
    mc.add_box_z("Castle_AshlarTrim", 13.2, 7.8, 0.45, 0.65, granite_trim, bevel=0.025)

    # 2. Central keep (8.2 x 6.2 x 11.2m) + East/West curtain wings (12.4 x 4.6 x 6.8m)
    mc.add_box_z("Castle_Keep", 8.2, 6.2, 0.55, 11.20, granite_main, bevel=0.04)
    mc.add_box_z("Castle_Keep", 12.4, 4.6, 0.55, 6.80, granite_main, y=0.35, bevel=0.04)

    # Horizontal string courses & alternating corner quoins
    for sz in (3.80, 7.60, 10.75):
        mc.add_box_z("Castle_AshlarTrim", 8.42, 6.42, sz, sz + 0.22, granite_trim)
    mc.add_box_z("Castle_AshlarTrim", 12.56, 4.76, 6.35, 6.58, granite_trim, y=0.35)
    for qx in (-4.05, 4.05):
        for qy in (-3.05, 3.05):
            for qz_i in range(7):
                z_q = 0.85 + qz_i * 1.35
                w_q = 0.66 if qz_i % 2 == 0 else 0.48
                mc.add_box_z("Castle_AshlarTrim", w_q, w_q, z_q, z_q + 0.55, granite_trim, x=qx, y=qy)

    # Buttresses along wings & keep
    for bx in (-6.2, -2.5, 2.5, 6.2):
        mc.add_box_z("Castle_Foundation", 0.58, 0.72, -3.50, 4.80, granite_dark, x=bx, y=-1.98)
        mc.add_box_z("Castle_Foundation", 0.58, 0.72, -3.50, 4.80, granite_dark, x=bx, y=2.68)

    # Keep corbels & crenellated battlements
    for mx in (-3.6, -2.4, -1.2, 0.0, 1.2, 2.4, 3.6):
        for sy in (-2.96, 2.96):
            mc.add_box_z("Castle_AshlarTrim", 0.62, 0.46, 11.10, 11.95, granite_trim, x=mx, y=sy)
            mc.add_box_z("Castle_Foundation", 0.34, 0.56, 10.60, 11.10, granite_dark, x=mx, y=sy * 1.02)
    for my in (-2.1, -0.7, 0.7, 2.1):
        for sx in (-3.96, 3.96):
            mc.add_box_z("Castle_AshlarTrim", 0.46, 0.68, 11.10, 11.95, granite_trim, x=sx, y=my)
    for wx in (-5.7, -4.5, 4.5, 5.7):
        mc.add_box_z("Castle_AshlarTrim", 0.65, 0.42, 6.72, 7.45, granite_trim, x=wx, y=-1.82)
        mc.add_box_z("Castle_AshlarTrim", 0.65, 0.42, 6.72, 7.45, granite_trim, x=wx, y=2.52)

    # Steep inner slate keep roof + twin baronial chimneys
    add_gable_and_roof(
        mc,
        "Castle",
        width=6.6,
        length=4.8,
        eaves_z=11.10,
        height=2.85,
        overhang=0.22,
        thickness=0.16,
        wall_mat=granite_main,
        roof_mat=slate,
        trim_mat=granite_trim,
        rafter_mat=oak_dark,
        standing_seams=8,
        rafter_count=5,
        wall_bucket="Castle_Keep",
    )
    add_chimney(mc, "Castle", 2.1, 1.5, 11.1, 14.9, 0.92, 0.85, granite_main, granite_trim, pot_count=2)
    add_chimney(mc, "Castle", -2.2, 1.5, 11.1, 14.5, 0.88, 0.82, granite_main, granite_trim, pot_count=2)

    # 3. Four Distinct Towers (2 Round Turrets with Conical Spires + Tall Square Keep Tower + Rear Bastion)
    for tx, ty, tr, th, spire_h in [(-4.5, -2.5, 1.62, 12.4, 3.8), (-5.8, 1.8, 1.42, 9.6, 3.3)]:
        mc.add_cylinder("Castle_Foundation", tr + 0.22, 4.10, 12, (tx, ty, -1.45), granite_dark, smooth=True)
        mc.add_cylinder("Castle_Keep", tr, th, 12, (tx, ty, th * 0.5), granite_main, smooth=True)
        mc.add_cylinder("Castle_AshlarTrim", tr + 0.18, 0.34, 12, (tx, ty, th - 0.15), granite_trim, smooth=True)
        mc.add_cone("Castle_Roof", tr + 0.34, 0.08, spire_h, 12, (tx, ty, th + spire_h * 0.5), slate, smooth=True)
        mc.add_cylinder("Castle_Iron", 0.05, 0.95, 6, (tx, ty, th + spire_h + 0.42), iron)

    # Front-right tall square keep tower + corner pepper-pot bartizan spire + tall pennant flagpole
    tx, ty, tw, th = 4.5, -2.5, 3.1, 13.8
    mc.add_box_z("Castle_Foundation", tw + 0.42, tw + 0.42, -3.50, 0.55, granite_dark, x=tx, y=ty, bevel=0.03)
    mc.add_box_z("Castle_Keep", tw, tw, 0.55, th, granite_main, x=tx, y=ty, bevel=0.03)
    mc.add_box_z("Castle_AshlarTrim", tw + 0.28, tw + 0.28, th - 0.32, th + 0.02, granite_trim, x=tx, y=ty)
    for mx_off in (-1.1, 0.0, 1.1):
        for sy_off in (-1.42, 1.42):
            mc.add_box_z("Castle_AshlarTrim", 0.56, 0.38, th, th + 0.80, granite_trim, x=tx + mx_off, y=ty + sy_off)
            mc.add_box_z("Castle_AshlarTrim", 0.38, 0.56, th, th + 0.80, granite_trim, x=tx + sy_off, y=ty + mx_off)
    bx, by = tx + 1.35, ty - 1.35
    mc.add_cylinder("Castle_AshlarTrim", 0.72, 2.2, 10, (bx, by, th + 0.5), granite_trim, smooth=True)
    mc.add_cone("Castle_Roof", 0.88, 0.06, 2.35, 10, (bx, by, th + 2.75), slate, smooth=True)
    mc.add_cylinder("Castle_Iron", 0.055, 3.2, 6, (tx - 0.55, ty + 0.45, th + 1.60), iron)
    mc.add_box("Castle_Pennant", (1.35, 0.04, 0.58), (tx + 0.14, ty + 0.45, th + 2.86), pennant_red)

    # Rear-right square bastion tower
    mc.add_box_z("Castle_Foundation", 3.2, 3.2, -3.50, 0.55, granite_dark, x=5.3, y=1.8, bevel=0.03)
    mc.add_box_z("Castle_Keep", 2.8, 2.8, 0.55, 9.8, granite_main, x=5.3, y=1.8, bevel=0.03)
    mc.add_cone("Castle_Roof", 2.25, 0.08, 2.6, 4, (5.3, 1.8, 11.1), slate, rot=(0.0, 0.0, math.pi * 0.25))

    # 4. Projecting Arched Gatehouse (-Y) with voussoirs, proud oak gate & visible portcullis
    mc.add_box_z("Castle_Foundation", 3.6, 1.6, -3.50, 0.45, granite_dark, x=0.0, y=-3.35, bevel=0.03)
    mc.add_box_z("Castle_Keep", 3.3, 1.4, 0.45, 5.2, granite_main, x=0.0, y=-3.35, bevel=0.03)
    for gmx in (-1.2, 0.0, 1.2):
        mc.add_box_z("Castle_AshlarTrim", 0.62, 0.36, 5.20, 5.85, granite_trim, x=gmx, y=-3.88)
    add_stone_arch_opening(
        mc,
        "Castle",
        x=0.0,
        y=-4.06,
        z_base=0.45,
        open_w=1.85,
        open_h=3.15,
        depth=0.38,
        facing="-Y",
        stone_mat=granite_trim,
        recess_mat=granite_dark,
        door_mat=oak_dark,
        n_voussoirs=7,
    )
    for px_s in (-0.55, 0.0, 0.55):
        mc.add_box("Castle_Iron", (0.045, 0.04, 2.05), (px_s, -4.20, 1.55), iron)
    for pbx in (-0.65, -0.32, 0.0, 0.32, 0.65):
        mc.add_box("Castle_Iron", (0.055, 0.055, 1.25), (pbx, -4.22, 2.75), iron)
    for pbz in (2.35, 2.75, 3.15):
        mc.add_box("Castle_Iron", (1.60, 0.055, 0.055), (0.0, -4.22, pbz), iron)
    add_wall_lantern(mc, "Castle", -1.46, -4.26, 2.45, iron, win_glow, scale=1.15)
    add_wall_lantern(mc, "Castle", 1.46, -4.26, 2.45, iron, win_glow, scale=1.15)

    # 5. 14 Deeply Recessed Narrow Lancet Windows
    lancets = [
        (-2.3, -3.12, 6.2, 0.52, 1.35, "-Y"),
        (2.3, -3.12, 6.2, 0.52, 1.35, "-Y"),
        (-1.8, -3.12, 9.2, 0.54, 1.45, "-Y"),
        (0.0, -3.12, 9.2, 0.58, 1.55, "-Y"),
        (1.8, -3.12, 9.2, 0.54, 1.45, "-Y"),
        (-5.2, -1.96, 4.4, 0.48, 1.25, "-Y"),
        (5.2, -1.96, 4.4, 0.48, 1.25, "-Y"),
        (-4.5, -4.10, 8.6, 0.44, 1.20, "-Y"),
        (-4.5, -4.10, 5.2, 0.44, 1.20, "-Y"),
        (4.5, -4.06, 6.4, 0.52, 1.35, "-Y"),
        (4.5, -4.06, 10.6, 0.52, 1.35, "-Y"),
        (6.06, -2.5, 9.8, 0.48, 1.30, "+X"),
        (-2.2, 3.12, 8.8, 0.52, 1.35, "+Y"),
        (2.2, 3.12, 8.8, 0.52, 1.35, "+Y"),
    ]
    for wx, wy, wz, ww, wh, wf in lancets:
        add_deep_window(mc, "Castle", wx, wy, wz, ww, wh, wf, granite_trim, win_glow, granite_dark, arched=True)

    mc.finalize()
    return root


# ---------------------------------------------------------------------------
# 2. landmark_norway_rorbu
# ---------------------------------------------------------------------------


def build_landmark_norway_rorbu() -> bpy.types.Object:
    core.reset_scene()
    root = core.create_empty("landmark_norway_rorbu")
    mc = MeshCollector(root)

    falu_red = mat_hex("RorbuFaluRed", "#A42D26", 0.78)
    trim_white = mat_hex("RorbuWhiteTrim", "#F0EDE4", 0.70)
    slate = mat_hex("RorbuSlate", "#272D35", 0.72)
    timber_dark = mat_hex("RorbuTimberDark", "#4E3A2C", 0.86)
    timber_deck = mat_hex("RorbuTimberDeck", "#6D533E", 0.84)
    granite = mat_hex("RorbuGranite", "#565A5E", 0.90)
    brick_chim = mat_hex("RorbuBrick", "#7E3A2D", 0.86)
    recess_dark = mat_hex("RorbuRecess", "#1E1916", 0.90)
    iron = mat_hex("RorbuIron", "#22252A", 0.46, metallic=0.82)
    win_glow = mat_hex("RorbuWin2600K", "#FFC866", 0.28, emission_hex="#FFC866", emission_strength=2.4)

    # 1. Rear natural coastal granite outcrop + 4x4 oak piling substructure down to z = -3.5 m
    mc.add_box_z("Rorbu_Granite", 6.9, 3.1, -3.50, 0.55, granite, x=0.0, y=1.55, bevel=0.08)
    mc.add_box_z("Rorbu_Granite", 5.8, 2.3, -3.50, 1.38, granite, x=0.35, y=1.75, bevel=0.08)
    mc.add_box_z("Rorbu_Granite", 3.6, 1.9, -3.50, 1.02, granite, x=-1.75, y=1.60, bevel=0.08)

    for px in (-3.0, -1.0, 1.0, 3.0):
        for py in (-2.6, -1.0, 0.6, 2.2):
            mc.add_cylinder("Rorbu_Pilings", 0.145, 5.10, 10, (px, py, -0.95), timber_dark, smooth=True)
        mc.add_box_z("Rorbu_Pilings", 0.24, 5.4, 1.28, 1.56, timber_dark, x=px, y=-0.2)

    for jx in (-1.75, -0.25):
        mc.add_cylinder("Rorbu_Pilings", 0.14, 4.95, 10, (jx, -3.95, -1.02), timber_dark, smooth=True)
    for b_i, bx in enumerate((-2.0, 0.0, 2.0)):
        mc.add_box("Rorbu_Pilings", (2.15, 0.12, 0.14), (bx, -2.6, 0.45), timber_dark, rot=(0.0, 0.42 if b_i % 2 == 0 else -0.42, 0.0))

    # 2. Planked main wooden deck + projecting front landing jetty + PILING-SUPPORTED stairs & bollards
    for pi in range(18):
        py = -2.85 + pi * 0.31
        mc.add_box_z("Rorbu_Deck", 6.65, 0.26, 1.54, 1.72, timber_deck, x=0.0, y=py)
    for ji in range(6):
        jy = -3.05 - ji * 0.24
        mc.add_box_z("Rorbu_Deck", 2.15, 0.20, 1.48, 1.66, timber_deck, x=-1.0, y=jy)

    # Sturdy timber staircase grounded with dual angled stringers + bottom pilings down to z=-3.50
    for sx_p in (-2.86, -2.02):
        mc.add_cylinder("Rorbu_Pilings", 0.12, 4.25, 8, (sx_p, -4.18, -1.38), timber_dark, smooth=True)
        mc.add_box("Rorbu_Pilings", (0.12, 1.68, 0.20), (sx_p, -3.65, 0.72), timber_dark, rot=(0.74, 0.0, 0.0))
    mc.add_box_z("Rorbu_Pilings", 1.12, 0.18, 0.05, 0.25, timber_dark, x=-2.44, y=-4.18)
    for si in range(4):
        mc.add_box_z("Rorbu_Deck", 0.92, 0.34, 1.18 - si * 0.29, 1.32 - si * 0.29, timber_deck, x=-2.44, y=-3.25 - si * 0.28)
    mc.add_box("Rorbu_Trim", (0.07, 1.65, 0.08), (-2.86, -3.65, 1.48), trim_white, rot=(0.74, 0.0, 0.0))
    mc.add_cylinder("Rorbu_Trim", 0.05, 0.85, 8, (-2.86, -4.18, 0.86), trim_white)

    for mx, my in ((-1.92, -4.18), (-0.08, -4.18), (3.05, -2.55)):
        mc.add_cylinder("Rorbu_Pilings", 0.12, 0.56, 8, (mx, my, 1.92), timber_dark, smooth=True)
    mc.add_cylinder("Rorbu_Deck", 0.24, 0.62, 10, (2.25, -2.25, 2.02), timber_deck, smooth=True)
    mc.add_box_z("Rorbu_Deck", 0.52, 0.44, 1.72, 2.14, timber_deck, x=1.55, y=-2.35, rot=(0, 0, 0.22))
    for side_x in (-3.22, 3.22):
        mc.add_box_z("Rorbu_Trim", 0.09, 3.6, 2.38, 2.48, trim_white, x=side_x, y=-1.05)
        for ry in (-2.75, -1.65, -0.55):
            mc.add_box_z("Rorbu_Trim", 0.09, 0.09, 1.70, 2.45, trim_white, x=side_x, y=ry)
    mc.add_cylinder("Rorbu_Pilings", 0.075, 1.65, 8, (-0.12, -4.15, 2.46), timber_dark)
    add_wall_lantern(mc, "Rorbu", -0.12, -4.15, 3.34, iron, win_glow, scale=1.05)

    # 3. Falu-Red Wooden Cabin + Board-and-Batten Cladding + White Corner Trim
    mc.add_box_z("Rorbu_Walls", 5.2, 3.8, 1.70, 4.55, falu_red, x=0.0, y=0.55, bevel=0.025)
    for rx in (-2.2, -1.65, -1.1, -0.55, 0.0, 0.55, 1.1, 1.65, 2.2):
        mc.add_box_z("Rorbu_Walls", 0.055, 3.88, 1.72, 4.53, falu_red, x=rx, y=0.55)
    for ry in (-1.0, -0.35, 0.3, 0.95, 1.6, 2.15):
        mc.add_box_z("Rorbu_Walls", 5.28, 0.055, 1.72, 4.53, falu_red, x=0.0, y=ry)
    for cx in (-2.56, 2.56):
        for cy in (-1.31, 2.41):
            mc.add_box_z("Rorbu_Trim", 0.18, 0.18, 1.70, 4.58, trim_white, x=cx, y=cy)
    mc.add_box_z("Rorbu_Trim", 5.36, 3.96, 1.70, 1.86, trim_white, x=0.0, y=0.55)

    # 4. Steep Nordic Slate Roof + Brick Chimney
    add_gable_and_roof(
        mc,
        "Rorbu",
        width=5.2,
        length=3.8,
        eaves_z=4.55,
        height=2.35,
        overhang=0.45,
        thickness=0.16,
        wall_mat=falu_red,
        roof_mat=slate,
        trim_mat=trim_white,
        rafter_mat=timber_dark,
        x=0.0,
        y=0.55,
        standing_seams=9,
        rafter_count=7,
    )
    add_chimney(mc, "Rorbu", 1.35, 1.25, 5.20, 7.45, 0.68, 0.68, brick_chim, granite, pot_count=1)

    # 5. Clean Non-Coplanar Front Door + Timber Awning + 7 Deep White-Framed Glowing Windows
    mc.add_box_z("Rorbu_Trim", 0.12, 0.14, 1.74, 3.68, trim_white, x=-1.70, y=-1.36)
    mc.add_box_z("Rorbu_Trim", 0.12, 0.14, 1.74, 3.68, trim_white, x=-0.60, y=-1.36)
    mc.add_box_z("Rorbu_Trim", 1.24, 0.15, 3.54, 3.68, trim_white, x=-1.15, y=-1.36)
    mc.add_box_z("Rorbu_Pilings", 0.98, 0.10, 1.75, 3.54, timber_dark, x=-1.15, y=-1.38)
    mc.add_box("Rorbu_WinGlow", (0.46, 0.05, 0.56), (-1.15, -1.425, 3.05), win_glow)
    mc.add_box("Rorbu_Iron", (0.04, 0.05, 0.16), (-0.78, -1.44, 2.55), iron)
    mc.add_box("Rorbu_Roof", (1.48, 0.68, 0.12), (-1.15, -1.66, 3.78), slate, rot=(0.24, 0.0, 0.0))
    add_wall_lantern(mc, "Rorbu", -0.36, -1.50, 3.15, iron, win_glow, scale=0.95)

    rorbu_wins = [
        (0.95, -1.36, 3.05, 1.15, 1.10, "-Y"),
        (0.0, -1.36, 5.45, 0.72, 0.85, "-Y"),
        (2.61, -0.25, 3.05, 0.92, 1.02, "+X"),
        (2.61, 1.25, 3.05, 0.92, 1.02, "+X"),
        (-2.61, -0.25, 3.05, 0.92, 1.02, "-X"),
        (-2.61, 1.25, 3.05, 0.92, 1.02, "-X"),
        (0.0, 2.46, 3.05, 1.05, 1.05, "+Y"),
    ]
    for wx, wy, wz, ww, wh, wf in rorbu_wins:
        add_deep_window(mc, "Rorbu", wx, wy, wz, ww, wh, wf, trim_white, win_glow, recess_dark)

    mc.finalize()
    return root


# ---------------------------------------------------------------------------
# 3. landmark_amalfi_villa
# ---------------------------------------------------------------------------


def build_landmark_amalfi_villa() -> bpy.types.Object:
    core.reset_scene()
    root = core.create_empty("landmark_amalfi_villa")
    mc = MeshCollector(root)

    peach = mat_hex("AmalfiPeach", "#DF9671", 0.80)
    ochre = mat_hex("AmalfiOchre", "#E6BC68", 0.80)
    cream = mat_hex("AmalfiCream", "#F1E5CE", 0.80)
    limestone = mat_hex("AmalfiLimestone", "#9C907D", 0.88)
    limestone_dark = mat_hex("AmalfiCliffStone", "#746B5C", 0.90)
    terra_tile = mat_hex("AmalfiTerraTile", "#AA4630", 0.76)
    shutter_green = mat_hex("AmalfiShutterGreen", "#265E3D", 0.64)
    timber = mat_hex("AmalfiTimber", "#5A3D28", 0.82)
    iron = mat_hex("AmalfiIron", "#202327", 0.45, metallic=0.82)
    recess = mat_hex("AmalfiRecess", "#221A15", 0.90)
    foliage = mat_hex("AmalfiFoliage", "#2E6A33", 0.78)
    bloom = mat_hex("AmalfiBougainvillea", "#C8345D", 0.64)
    win_glow = mat_hex("AmalfiWin2600K", "#FFD47A", 0.30, emission_hex="#FFD47A", emission_strength=2.1)

    # 1. Deep stepped cliffside retaining foundation down to z = -3.5 m + crisp arched cliff niches
    mc.add_box_z("Amalfi_CliffStone", 6.2, 4.9, -3.50, 0.30, limestone_dark, x=0.0, y=0.0, bevel=0.04)
    mc.add_box_z("Amalfi_CliffStone", 4.5, 4.2, -3.50, 1.90, limestone_dark, x=-1.9, y=0.85, bevel=0.04)
    mc.add_box_z("Amalfi_CliffStone", 3.8, 3.8, -3.50, 0.20, limestone_dark, x=3.15, y=-0.75, bevel=0.04)
    mc.add_box_z("Amalfi_StoneTrim", 10.2, 5.8, -0.35, 0.15, limestone, x=0.45, y=0.0, bevel=0.03)

    for ax in (-1.6, 0.0):
        add_stone_arch_opening(mc, "Amalfi", ax, -2.46, -1.65, 1.10, 1.42, 0.24, "-Y", limestone, recess, n_voussoirs=7)
    for si in range(7):
        mc.add_box_z("Amalfi_StoneTrim", 1.15, 0.38, -1.40 + si * 0.24, -1.10 + si * 0.24, limestone, x=4.95, y=-2.55 + si * 0.30)

    # 2. Three Stepped Interlocking Villa Wings
    mc.add_box_z("Amalfi_PeachWall", 5.4, 4.4, 0.10, 5.20, peach, x=0.0, y=0.0, bevel=0.03)
    mc.add_box_z("Amalfi_StoneTrim", 5.58, 4.58, 2.65, 2.85, limestone, x=0.0, y=0.0)
    mc.add_box_z("Amalfi_StoneTrim", 5.56, 4.56, 5.08, 5.26, limestone, x=0.0, y=0.0)

    mc.add_box_z("Amalfi_OchreWall", 4.0, 3.7, 1.70, 7.40, ochre, x=-1.85, y=0.85, bevel=0.03)
    mc.add_box_z("Amalfi_StoneTrim", 4.16, 3.86, 4.85, 5.04, limestone, x=-1.85, y=0.85)
    mc.add_box_z("Amalfi_StoneTrim", 4.16, 3.86, 7.28, 7.46, limestone, x=-1.85, y=0.85)

    mc.add_box_z("Amalfi_CreamWall", 3.4, 3.3, 0.10, 3.85, cream, x=3.15, y=-0.75, bevel=0.03)
    mc.add_box_z("Amalfi_StoneTrim", 3.56, 3.46, 3.74, 3.90, limestone, x=3.15, y=-0.75)

    # 3. Ground-floor 3-Bay Stone Loggia Arcade on Main Wing (-Y), clear of Cream Wing
    mc.add_box_z("Amalfi_StoneTrim", 4.1, 1.05, 0.05, 0.25, limestone, x=-0.60, y=-2.55)
    mc.add_box_z("Amalfi_PeachWall", 4.0, 0.55, 0.25, 2.65, peach, x=-0.60, y=-2.35)
    mc.add_box_z("Amalfi_StoneTrim", 4.15, 0.72, 2.58, 2.76, limestone, x=-0.60, y=-2.55)
    for l_i, lx in enumerate((-1.94, -0.60, 0.74)):
        add_stone_arch_opening(mc, "Amalfi", lx, -2.64, 0.25, 0.76, 1.96, 0.34, "-Y", limestone, recess, door_mat=timber if l_i == 1 else None, n_voussoirs=7)
    add_wall_lantern(mc, "Amalfi", -1.27, -2.86, 1.85, iron, win_glow)
    add_wall_lantern(mc, "Amalfi", 0.07, -2.86, 1.85, iron, win_glow)

    # 4. Barrel-Tile Terracotta Roofs & Stucco Chimney
    add_gable_and_roof(mc, "Amalfi", 5.4, 4.4, 5.20, 1.45, 0.42, 0.15, peach, terra_tile, limestone, timber, x=0.0, y=0.0, tile_ribs=8, rafter_count=6, wall_bucket="Amalfi_PeachWall")
    add_gable_and_roof(mc, "Amalfi", 4.0, 3.7, 7.40, 1.25, 0.36, 0.14, ochre, terra_tile, limestone, timber, x=-1.85, y=0.85, yaw=math.pi * 0.5, tile_ribs=7, rafter_count=5, wall_bucket="Amalfi_OchreWall")
    add_gable_and_roof(mc, "Amalfi", 3.4, 3.3, 3.85, 1.05, 0.34, 0.14, cream, terra_tile, limestone, timber, x=3.15, y=-0.75, tile_ribs=6, rafter_count=5, wall_bucket="Amalfi_CreamWall")
    add_chimney(mc, "Amalfi", -2.6, 1.5, 7.4, 9.25, 0.58, 0.58, cream, terra_tile, pot_count=1)

    # 5. Cantilevered Wrought-Iron Balconies & Deep Shuttered Glowing Windows
    add_wrought_balcony(mc, "Amalfi", 0.10, -2.20, 2.82, 1.85, 0.78, "-Y", limestone, iron)
    add_wrought_balcony(mc, "Amalfi", -1.85, -1.00, 5.22, 1.95, 0.78, "-Y", limestone, iron)
    add_wrought_balcony(mc, "Amalfi", 3.25, -2.40, 1.45, 1.75, 0.72, "-Y", limestone, iron)

    fl_mats = (timber, foliage, bloom)
    amalfi_wins = [
        (0.10, -2.21, 3.85, 0.88, 1.28, "-Y", True, fl_mats),
        (-1.72, -2.21, 3.85, 0.80, 1.12, "-Y", False, fl_mats),
        (-1.85, -1.01, 6.18, 0.88, 1.25, "-Y", True, fl_mats),
        (3.25, -2.41, 2.48, 0.88, 1.22, "-Y", True, fl_mats),
        (4.86, -0.75, 2.48, 0.82, 1.15, "+X", False, None),
        (-3.86, 0.85, 6.15, 0.82, 1.15, "-X", False, None),
        (0.0, 2.21, 3.85, 0.85, 1.15, "+Y", False, None),
    ]
    for idx, (wx, wy, wz, ww, wh, wf, arc, fm) in enumerate(amalfi_wins):
        add_deep_window(mc, "Amalfi", wx, wy, wz, ww, wh, wf, limestone, win_glow, recess, shutter_mat=shutter_green, arched=arc, flower_mats=fm, seed=idx * 7 + 1)

    mc.finalize()
    return root


# ---------------------------------------------------------------------------
# 4. landmark_santorini_dome
# ---------------------------------------------------------------------------


def build_landmark_santorini_dome() -> bpy.types.Object:
    core.reset_scene()
    root = core.create_empty("landmark_santorini_dome")
    mc = MeshCollector(root)

    white = mat_hex("CycladicWhite", "#F4F3EE", 0.80)
    white_warm = mat_hex("CycladicCream", "#E9E5DA", 0.84)
    cobalt = mat_hex("AegeanCobalt", "#1B5BA6", 0.54)
    volcanic = mat_hex("CalderaStone", "#5A534F", 0.90)
    terra_pot = mat_hex("CycladicTerra", "#B2583C", 0.82)
    bronze = mat_hex("BellBronze", "#9A7836", 0.32, metallic=0.86)
    iron = mat_hex("CycladicIron", "#24282E", 0.45, metallic=0.80)
    recess = mat_hex("CycladicRecess", "#1A222E", 0.88)
    foliage = mat_hex("CycladicPlant", "#346E36", 0.78)
    win_glow = mat_hex("SantoriniWin2600K", "#FFE099", 0.30, emission_hex="#FFE099", emission_strength=2.2)

    # 1. Caldera volcanic stone & whitewashed retaining base down to z = -3.5 m
    mc.add_box_z("Santo_CalderaRock", 7.8, 6.2, -3.50, -0.25, volcanic, x=0.0, y=0.0, bevel=0.06)
    mc.add_box_z("Santo_WhitePlaster", 7.2, 5.8, -0.35, 3.65, white, x=0.0, y=0.0, bevel=0.04)

    # Low front-right terrace (keeps ground door & window 100% clear; non-overlapping corner pier)
    mc.add_box_z("Santo_CalderaRock", 3.1, 1.5, -3.50, -0.25, volcanic, x=2.6, y=-2.85, bevel=0.05)
    mc.add_box_z("Santo_CreamPlaster", 3.0, 1.4, -0.35, 0.88, white_warm, x=2.6, y=-2.85, bevel=0.03)
    mc.add_box_z("Santo_WhitePlaster", 2.55, 0.24, 0.88, 1.38, white, x=2.38, y=-3.42)
    mc.add_box_z("Santo_WhitePlaster", 0.24, 1.05, 0.88, 1.38, white, x=3.95, y=-2.68)
    mc.add_box_z("Santo_CreamPlaster", 0.32, 0.32, 0.88, 1.48, white_warm, x=3.95, y=-3.42)

    # Left exterior Cycladic staircase with solid stepped cheek wall anchored flush against caldera facade
    for si in range(9):
        step_top = 0.05 + si * 0.40
        step_y = -2.85 + si * 0.32
        mc.add_box_z("Santo_CreamPlaster", 1.25, 0.36, -0.35, step_top, white_warm, x=-3.35, y=step_y)
        mc.add_box_z("Santo_WhitePlaster", 0.24, 0.36, step_top, step_top + 0.65, white, x=-4.06, y=step_y)
    mc.add_box_z("Santo_CalderaRock", 1.55, 3.2, -3.50, -0.30, volcanic, x=-3.45, y=-1.55, bevel=0.04)

    # 2. Upper Church Nave + Cornice Band + Barrel Vault + Secondary Left Apse Half-Dome
    mc.add_box_z("Santo_WhitePlaster", 5.0, 4.8, 3.55, 6.75, white, x=-0.35, y=0.25, bevel=0.04)
    mc.add_box_z("Santo_CreamPlaster", 5.14, 4.94, 6.66, 6.84, white_warm, x=-0.35, y=0.25)
    mc.add_barrel_vault("Santo_WhitePlaster", 4.65, 4.68, 1.15, 14, (-0.35, 0.25, 6.82), white)
    mc.add_cylinder("Santo_WhitePlaster", 1.35, 2.8, 14, (-2.65, 0.35, 4.95), white, smooth=True)
    mc.add_dome("Santo_Cobalt", 1.38, 0.90, 8, 16, (-2.65, 0.35, 6.32), cobalt)

    # 3. Main Cylindrical Drum (8 arched glowing windows) + Curved Meridional Cobalt Ribs + Lantern + Cross
    dx, dy = -0.35, 0.25
    mc.add_cylinder("Santo_WhitePlaster", 2.08, 1.45, 22, (dx, dy, 7.65), white, smooth=True)
    mc.add_cylinder("Santo_CreamPlaster", 2.20, 0.22, 22, (dx, dy, 8.32), white_warm, smooth=True)
    for wi in range(8):
        ang = wi * (math.tau / 8.0) + math.pi * 0.125
        wx = dx + math.cos(ang) * 2.04
        wy = dy + math.sin(ang) * 2.04
        mc.add_box("Santo_Cobalt", (0.14, 0.44, 0.72), (wx, wy, 7.62), cobalt, rot=(0.0, 0.0, ang))
        mc.add_box("Santo_WinGlow", (0.16, 0.30, 0.56), (wx, wy, 7.62), win_glow, rot=(0.0, 0.0, ang))

    dome_r = 2.12
    dome_z0 = 8.38
    dome_z_scale = 0.90
    mc.add_dome("Santo_Cobalt", dome_r, dome_z_scale, 10, 22, (dx, dy, dome_z0), cobalt)
    # 8 curved meridional dome ribs following exact dome surface tangent (zero protruding spikes)
    n_arc = 5
    for ri in range(8):
        theta = ri * (math.tau / 8.0)
        for ai in range(n_arc):
            p0 = 0.08 + (ai / n_arc) * 1.18
            p1 = 0.08 + ((ai + 1) / n_arc) * 1.18
            pt0 = Vector((math.cos(theta) * (dome_r + 0.02) * math.cos(p0), math.sin(theta) * (dome_r + 0.02) * math.cos(p0), dome_z0 + dome_r * dome_z_scale * math.sin(p0)))
            pt1 = Vector((math.cos(theta) * (dome_r + 0.02) * math.cos(p1), math.sin(theta) * (dome_r + 0.02) * math.cos(p1), dome_z0 + dome_r * dome_z_scale * math.sin(p1)))
            mid = (pt0 + pt1) * 0.5
            seg = pt1 - pt0
            q_rot = seg.to_track_quat("Z", "Y").to_euler("XYZ")
            mc.add_box("Santo_Cobalt", (0.065, 0.075, seg.length + 0.04), (dx + mid.x, dy + mid.y, mid.z), cobalt, rot=(q_rot.x, q_rot.y, q_rot.z))

    mc.add_cylinder("Santo_WhitePlaster", 0.34, 0.42, 12, (dx, dy, 10.28), white, smooth=True)
    mc.add_dome("Santo_Cobalt", 0.36, 0.85, 6, 12, (dx, dy, 10.48), cobalt)
    mc.add_box_z("Santo_WhitePlaster", 0.12, 0.12, 10.72, 11.52, white, x=dx, y=dy)
    mc.add_box("Santo_WhitePlaster", (0.58, 0.11, 0.11), (dx, dy, 11.24), white)

    # 4. Iconic 3-Arch Pierced Open Cycladic Bell-Cote cleanly in front of nave (-Y) with 3 Bronze Bells
    bx, by, bz = 2.28, -2.50, 3.65
    add_open_arch_bay(mc, "Santo_WhitePlaster", bx - 0.62, by, bz, 0.24, 0.76, 1.52, bz + 2.10, 0.46, white)
    add_open_arch_bay(mc, "Santo_WhitePlaster", bx + 0.62, by, bz, 0.24, 0.76, 1.52, bz + 2.10, 0.46, white)
    mc.add_box_z("Santo_CreamPlaster", 2.75, 0.54, bz + 2.08, bz + 2.24, white_warm, x=bx, y=by)
    add_open_arch_bay(mc, "Santo_WhitePlaster", bx, by, bz + 2.24, 0.24, 0.76, 1.36, bz + 3.68, 0.42, white)
    mc.add_box_z("Santo_CreamPlaster", 1.42, 0.50, bz + 3.66, bz + 3.80, white_warm, x=bx, y=by)

    for b_x, b_top_z in ((bx - 0.62, bz + 1.46), (bx + 0.62, bz + 1.46), (bx, bz + 3.54)):
        mc.add_box("Santo_LanternIron", (0.34, 0.08, 0.08), (b_x, by, b_top_z - 0.05), iron)
        mc.add_cone("Santo_BellBronze", 0.20, 0.09, 0.38, 10, (b_x, by, b_top_z - 0.28), bronze, smooth=True)
        mc.add_cylinder("Santo_LanternIron", 0.035, 0.14, 6, (b_x, by, b_top_z - 0.50), iron)
    mc.add_box_z("Santo_WhitePlaster", 0.10, 0.10, bz + 3.80, bz + 4.44, white, x=bx, y=by)
    mc.add_box("Santo_WhitePlaster", (0.44, 0.09, 0.09), (bx, by, bz + 4.22), white)

    # 5. Rounded Chimney, Smooth Cycladic Arched Cobalt Entry Portal, Terracotta Planters & Glowing Windows
    mc.add_cylinder("Santo_WhitePlaster", 0.30, 1.35, 10, (2.35, 1.35, 4.25), white, smooth=True)
    mc.add_cylinder("Santo_CreamPlaster", 0.38, 0.16, 10, (2.35, 1.35, 4.92), white_warm, smooth=True)
    mc.add_arched_plate("Santo_CreamPlaster", 1.56, 1.66, 0.78, 0.12, (-0.45, -2.93, 0.83), white_warm)
    mc.add_arched_plate("Santo_ArchRecess", 1.24, 1.60, 0.62, 0.06, (-0.45, -2.97, 0.80), recess)
    mc.add_arched_plate("Santo_ArchDoor", 1.12, 1.54, 0.56, 0.05, (-0.45, -3.005, 0.77), cobalt)
    mc.add_icosphere("Santo_BellBronze", 0.055, 1, (1.0, 0.7, 1.0), (-0.82, -3.05, 1.05), bronze)
    add_wall_lantern(mc, "Santo", -1.35, -3.02, 1.85, iron, win_glow)

    for px, py, pz in ((-1.45, -3.10, 0.0), (0.65, -3.10, 0.0), (2.95, -2.85, 0.88)):
        mc.add_cone("Santo_TerraPot", 0.23, 0.29, 0.44, 10, (px, py, pz + 0.22), terra_pot)
        mc.add_icosphere("Santo_Foliage", 0.27, 1, (1.1, 1.1, 0.9), (px, py, pz + 0.52), foliage, jitter=0.14, seed=int(abs(px) * 10 + 3))

    santo_wins = [
        (-2.15, -2.91, 2.05, 0.76, 1.05, "-Y"),
        (2.15, -2.91, 2.35, 0.78, 1.02, "-Y"),
        (-0.35, -2.16, 5.15, 0.88, 1.18, "-Y"),
        (3.61, -0.45, 2.15, 0.76, 1.02, "+X"),
        (-0.35, 2.91, 2.05, 0.82, 1.05, "+Y"),
    ]
    for wx, wy, wz, ww, wh, wf in santo_wins:
        add_deep_window(mc, "Santo", wx, wy, wz, ww, wh, wf, cobalt, win_glow, recess, shutter_mat=cobalt, arched=True)

    mc.finalize()
    return root


# ---------------------------------------------------------------------------
# 5. landmark_greek_windmill
# ---------------------------------------------------------------------------


def build_landmark_greek_windmill() -> bpy.types.Object:
    core.reset_scene()
    root = core.create_empty("landmark_greek_windmill")
    mc = MeshCollector(root)

    white = mat_hex("WindmillWhite", "#F4F3EE", 0.80)
    stone_base = mat_hex("WindmillStoneBase", "#8B8478", 0.90)
    stone_cap = mat_hex("WindmillStoneCap", "#A69E90", 0.86)
    thatch_a = mat_hex("WindmillThatchA", "#A67B3E", 0.88)
    thatch_b = mat_hex("WindmillThatchB", "#8B622D", 0.88)
    wood_spar = mat_hex("WindmillWood", "#6A4B34", 0.80)
    sail_cloth = mat_hex("WindmillSail", "#FAF4E4", 0.84)
    aegean_blue = mat_hex("WindmillBlue", "#1F5FA8", 0.58)
    iron = mat_hex("WindmillIron", "#24282E", 0.44, metallic=0.82)
    recess = mat_hex("WindmillRecess", "#1A222D", 0.88)
    win_glow = mat_hex("WindmillWin2600K", "#FFD985", 0.30, emission_hex="#FFD985", emission_strength=2.2)

    # 1. Deep stepped circular dry-stone masonry plinth down to z = -3.5 m
    mc.add_cone("Mill_StonePlinth", 3.42, 3.16, 3.60, 24, (0.0, 0.0, -1.70), stone_base, smooth=True)
    mc.add_cone("Mill_StonePlinth", 3.14, 2.98, 0.45, 24, (0.0, 0.0, 0.32), stone_base, smooth=True)
    mc.add_cylinder("Mill_StoneCap", 3.04, 0.16, 24, (0.0, 0.0, 0.58), stone_cap, bevel=0.02, smooth=True)

    for si in range(4):
        ang = -math.pi * 0.5 - 0.38 + si * 0.15
        sx = math.cos(ang) * 2.90
        sy = math.sin(ang) * 2.90
        mc.add_box_z("Mill_WhiteTower", 0.95, 0.55, 0.0, 0.24 + si * 0.18, white, x=sx, y=sy, rot=(0, 0, ang + math.pi * 0.5))

    # 2. Smooth tapered whitewashed cylindrical tower + cornice collar + timber track ring
    mc.add_cone("Mill_WhiteTower", 2.62, 2.12, 7.15, 24, (0.0, 0.0, 4.10), white, smooth=True)
    mc.add_cylinder("Mill_WhiteTower", 2.22, 0.24, 24, (0.0, 0.0, 7.52), white, bevel=0.02, smooth=True)
    mc.add_cylinder("Mill_Wood", 2.24, 0.16, 24, (0.0, 0.0, 7.70), wood_spar, smooth=True)

    # 3. Tiered Conical Thatch/Timber Roof + Radial Thatch Battens + Finial & Weathervane
    tiers = [
        (7.72, 2.48, 2.02, 0.72, thatch_a),
        (8.36, 2.18, 1.62, 0.72, thatch_b),
        (9.00, 1.76, 1.16, 0.72, thatch_a),
        (9.64, 1.30, 0.62, 0.72, thatch_b),
        (10.28, 0.74, 0.06, 0.78, thatch_a),
    ]
    for tz, r1, r2, th, tmat in tiers:
        mc.add_cone("Mill_ThatchRoof", r1, r2, th, 24, (0.0, 0.0, tz + th * 0.5), tmat, smooth=True)
    for ri in range(12):
        ang = ri * (math.tau / 12.0)
        mc.add_box("Mill_Wood", (0.55, 0.08, 0.09), (math.cos(ang) * 2.24, math.sin(ang) * 2.24, 7.64), wood_spar, rot=(0.0, 0.0, ang))
        p_bot = Vector((math.cos(ang) * 2.42, math.sin(ang) * 2.42, 7.78))
        p_top = Vector((math.cos(ang) * 0.16, math.sin(ang) * 0.16, 10.95))
        r_vec = p_top - p_bot
        r_mid = (p_bot + p_top) * 0.5
        r_q = r_vec.to_track_quat("Z", "Y").to_euler("XYZ")
        mc.add_box("Mill_Wood", (0.045, 0.045, r_vec.length), (r_mid.x, r_mid.y, r_mid.z), wood_spar, rot=(r_q.x, r_q.y, r_q.z))
    mc.add_cylinder("Mill_Wood", 0.12, 0.45, 10, (0.0, 0.0, 10.72), wood_spar)
    mc.add_cylinder("Mill_Iron", 0.035, 0.72, 6, (0.0, 0.0, 11.15), iron)
    mc.add_box("Mill_Iron", (0.52, 0.03, 0.14), (0.14, 0.0, 11.42), iron)

    # 4. Arched Stone-Framed Aegean-Blue Plank Door + Wall Lantern + 4 Deep Recessed Tower Windows
    add_stone_arch_opening(mc, "Mill", 0.0, -2.58, 0.56, 1.05, 1.98, 0.34, "-Y", stone_cap, recess, door_mat=aegean_blue, n_voussoirs=7)
    add_wall_lantern(mc, "Mill", 0.84, -2.68, 2.05, iron, win_glow)

    mill_wins = [
        (0.0, -2.36, 4.15, 0.68, 0.92, "-Y"),
        (-2.38, 0.0, 3.85, 0.65, 0.88, "-X"),
        (2.38, 0.0, 3.85, 0.65, 0.88, "+X"),
        (0.0, 2.30, 5.15, 0.65, 0.88, "+Y"),
    ]
    for wx, wy, wz, ww, wh, wf in mill_wins:
        add_deep_window(mc, "Mill", wx, wy, wz, ww, wh, wf, aegean_blue, win_glow, recess, arched=True)

    # 5. Protruding Wind-Shaft, Bowsprit, 12 Radial Wooden Spars (clear of door arch), 2 Brace Rings & 12 Sails
    hub_y = -3.05
    hub_z = 7.28
    mc.add_cylinder("Mill_Wood", 0.22, 1.85, 12, (0.0, -2.42, hub_z), wood_spar, rot=(math.pi * 0.5, 0.0, 0.0), smooth=True)
    mc.add_cylinder("Mill_Iron", 0.26, 0.24, 12, (0.0, -2.98, hub_z), iron, rot=(math.pi * 0.5, 0.0, 0.0))
    mc.add_cone("Mill_Wood", 0.14, 0.06, 2.25, 10, (0.0, -4.08, hub_z), wood_spar, rot=(math.pi * 0.5, 0.0, 0.0), smooth=True)
    bow_pt = Vector((0.0, -5.05, hub_z))

    n_spokes = 12
    spar_len = 3.92
    for hoop_r in (1.78, 3.28):
        for si in range(n_spokes):
            a0 = si * (math.tau / n_spokes)
            a1 = (si + 1) * (math.tau / n_spokes)
            p0 = Vector((math.cos(a0) * hoop_r, hub_y - 0.12, hub_z + math.sin(a0) * hoop_r))
            p1 = Vector((math.cos(a1) * hoop_r, hub_y - 0.12, hub_z + math.sin(a1) * hoop_r))
            mid = (p0 + p1) * 0.5
            seg_v = p1 - p0
            seg_ang = math.atan2(seg_v.z, seg_v.x)
            mc.add_box("Mill_Wood", (seg_v.length + 0.04, 0.06, 0.06), (mid.x, mid.y, mid.z), wood_spar, rot=(0.0, -seg_ang, 0.0))

    bm_sail = mc._bm("Mill_CanvasSails", sail_cloth)
    for si in range(n_spokes):
        ang = si * (math.tau / n_spokes) + 0.14
        dir_r = Vector((math.cos(ang), 0.0, math.sin(ang)))
        mid_r = dir_r * (spar_len * 0.5)
        mc.add_box("Mill_Wood", (spar_len, 0.085, 0.085), (mid_r.x, hub_y - 0.06, hub_z + mid_r.z), wood_spar, rot=(0.0, -ang, 0.0))

        tip_pt = Vector((dir_r.x * (spar_len - 0.25), hub_y - 0.06, hub_z + dir_r.z * (spar_len - 0.25)))
        stay_v = tip_pt - bow_pt
        stay_mid = (bow_pt + tip_pt) * 0.5
        stay_q = stay_v.to_track_quat("Z", "Y").to_euler("XYZ")
        mc.add_cylinder("Mill_Iron", 0.018, stay_v.length, 5, (stay_mid.x, stay_mid.y, stay_mid.z), iron, rot=(stay_q.x, stay_q.y, stay_q.z))

        tang = Vector((-math.sin(ang), 0.0, math.cos(ang)))
        p_root = Vector((dir_r.x * 0.90, hub_y - 0.10, hub_z + dir_r.z * 0.90))
        p_tip = Vector((dir_r.x * (spar_len - 0.15), hub_y - 0.10, hub_z + dir_r.z * (spar_len - 0.15)))
        p_clew = Vector((dir_r.x * 2.88 + tang.x * 1.08, hub_y - 0.32, hub_z + dir_r.z * 2.88 + tang.z * 1.08))

        bm_s = bmesh.new()
        nu, nv = 5, 4
        v_r = bm_s.verts.new(p_root)
        cols = []
        for iu in range(1, nu + 1):
            u = iu / float(nu)
            f_pt = p_root.lerp(p_clew, u)
            l_pt = p_root.lerp(p_tip, u)
            row = []
            for iv in range(nv + 1):
                v = iv / float(nv)
                pt = f_pt.lerp(l_pt, v)
                billow = -0.18 * math.sin(u * math.pi) * math.sin(v * math.pi)
                row.append(bm_s.verts.new((pt.x, pt.y + billow, pt.z)))
            cols.append(row)
        for iv in range(nv):
            bm_s.faces.new((v_r, cols[0][iv], cols[0][iv + 1]))
        for iu in range(len(cols) - 1):
            c0, c1 = cols[iu], cols[iu + 1]
            for iv in range(nv):
                bm_s.faces.new((c0[iv], c1[iv], c1[iv + 1], c0[iv + 1]))
        bmesh.ops.solidify(bm_s, geom=bm_s.faces[:], thickness=0.032)
        mc._merge_part(bm_sail, bm_s, smooth_mode="all")

    mc.finalize()
    return root


# ---------------------------------------------------------------------------
# Registry & CLI Entrypoint
# ---------------------------------------------------------------------------

EUROPE_LANDMARK_BUILDERS = [
    ("landmark_scottish_castle", build_landmark_scottish_castle),
    ("landmark_norway_rorbu", build_landmark_norway_rorbu),
    ("landmark_amalfi_villa", build_landmark_amalfi_villa),
    ("landmark_santorini_dome", build_landmark_santorini_dome),
    ("landmark_greek_windmill", build_landmark_greek_windmill),
]


def main() -> None:
    GLB_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    for slug, fn in EUROPE_LANDMARK_BUILDERS:
        root = fn()
        bbox_min, bbox_max = compute_bounds(root)
        glb_path = GLB_DIR / f"{slug}.glb"
        meta = core.export_asset(root_obj=root, glb_path=glb_path, blend_path=None)
        meta["slug"] = slug
        meta["bbox_min"] = bbox_min
        meta["bbox_max"] = bbox_max
        meta["dimensions_m"] = [round(bbox_max[i] - bbox_min[i], 3) for i in range(3)]
        meta["file_size_kb"] = round(glb_path.stat().st_size / 1024.0, 1)
        summary.append(meta)
    print(json.dumps({"pack": "landmarks_europe_core_v5", "count": len(summary), "assets": summary}, indent=2))


if __name__ == "__main__":
    main()
