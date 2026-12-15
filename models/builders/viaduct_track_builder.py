"""Artisanal Swiss Alpine Railway Infrastructure & Viaduct 3D CAD Builder (Blender 4.0).

Builds and exports 7 high-craft railway infrastructure assets using `models/bpy_core.py`:
  1. viaduct_arch_span     (14.0m carved stone masonry viaduct span, x=-7..+7, z=-26..0.95m, rail top z=0)
  2. bridge_truss_steel    (16.0m riveted dark-oxide steel Warren deck-truss gorge span, x=-8..+8, rail top z=0)
  3. bridge_covered_timber (14.0m Swiss covered larch timber bridge, x=-7..+7, clear 3.7m x 4.55m bore)
  4. tunnel_portal_stone   (Carved granite horseshoe tunnel portal at x=0 + 10.0m pitch-black bore x=0..+10)
  5. track_segment_6m      (6.0m precision ballasted track module, x=-3..+3, 10 oak sleepers, rail top z=0)
  6. signal_semaphore      (Vintage Swiss lattice-mast semaphore signal post, z=0..5.8m, red/white blade & lamps)
  7. catenary_pole_wood    (Trackside weathered timber telegraph pole, z=0..6.2m, dual cross-arms & insulators)

Coordinate convention (Blender metric before glTF Y-up export):
  - +X is track direction.
  - Y is transverse (twin steel rails centered at y = +/- 0.52 m).
  - +Z is up (z = 0.0 is the EXACT top of the steel rail heads where train wheels roll).

Usage:
  blender -b --factory-startup -P models/builders/viaduct_track_builder.py [-- --out-dir models]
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
from mathutils import Euler, Matrix, Vector  # noqa: E402

import bpy_core as core  # noqa: E402


RAIL_Y = 0.52  # Exact transverse rail center (+/- 0.52 m)


# ---------------------------------------------------------------------------
# Cohesive Swiss Alpine Railway PBR Material Palette
# ---------------------------------------------------------------------------

def build_palette() -> dict[str, bpy.types.Material]:
    """Create Principled BSDF materials for masonry, steel, trackwork, and signals."""
    return {
        # 3-tone weathered Alpine limestone + mossy wet base + carved granite
        "limestone_light": core.make_material("AlpineLimestoneLight", (0.50, 0.48, 0.44), roughness=0.80),
        "limestone_mid": core.make_material("AlpineLimestoneMid", (0.37, 0.36, 0.34), roughness=0.84),
        "limestone_dark": core.make_material("AlpineLimestoneDark", (0.25, 0.25, 0.26), roughness=0.88),
        "stone_moss_wet": core.make_material("MossyWetRiverStone", (0.11, 0.14, 0.10), roughness=0.58),
        "moss_accent": core.make_material("RiverMossAccent", (0.13, 0.22, 0.11), roughness=0.86),
        "granite_light": core.make_material("CarvedGraniteLight", (0.44, 0.44, 0.46), roughness=0.76),
        "granite_mid": core.make_material("CarvedGraniteMid", (0.31, 0.32, 0.34), roughness=0.82),
        "granite_dark": core.make_material("CarvedGraniteDark", (0.20, 0.21, 0.23), roughness=0.86),
        "concrete_base": core.make_material("SignalConcretePlinth", (0.42, 0.42, 0.40), roughness=0.88),
        "tunnel_black": core.make_material("TunnelAbyssBlack", (0.004, 0.004, 0.006), roughness=0.99),
        # Crushed granite ballast
        "ballast_main": core.make_material("CrushedGraniteBallast", (0.28, 0.28, 0.30), roughness=0.93),
        "ballast_stone": core.make_material("BallastShoulderStone", (0.34, 0.33, 0.35), roughness=0.90),
        # Timbers & sleepers
        "oak_sleeper": core.make_material("CreosoteOakSleeper", (0.13, 0.085, 0.055), roughness=0.82),
        "oak_sleeper_alt": core.make_material("WeatheredOakSleeper", (0.17, 0.110, 0.070), roughness=0.80),
        "larch_heavy": core.make_material("BridgeLarchHeavy", (0.23, 0.135, 0.072), roughness=0.75),
        "larch_dark": core.make_material("BridgeLarchDark", (0.14, 0.082, 0.046), roughness=0.79),
        "spruce_warm": core.make_material("BridgeSpruceWarm", (0.36, 0.225, 0.120), roughness=0.70),
        "shingle_roof": core.make_material("AlpineLarchShingle", (0.16, 0.115, 0.085), roughness=0.86),
        # Steel rails, tie-plates, oxide truss & wrought iron
        "rail_web": core.make_material("SteelRailWebRust", (0.16, 0.12, 0.10), roughness=0.62, metallic=0.72),
        "rail_head": core.make_material("PolishedRailHeadSteel", (0.68, 0.70, 0.73), roughness=0.22, metallic=0.94),
        "tie_plate": core.make_material("CastIronTiePlate", (0.12, 0.10, 0.095), roughness=0.68, metallic=0.68),
        "oxide_steel": core.make_material("RivetedOxideSteel", (0.13, 0.135, 0.145), roughness=0.56, metallic=0.78),
        "oxide_steel_light": core.make_material("OxideSteelGusset", (0.18, 0.185, 0.195), roughness=0.52, metallic=0.80),
        "wrought_iron": core.make_material("ForgedWroughtIron", (0.075, 0.080, 0.088), roughness=0.50, metallic=0.82),
        "galv_steel": core.make_material("GalvanizedHardware", (0.52, 0.54, 0.56), roughness=0.38, metallic=0.85),
        "copper_wire": core.make_material("VerdiCopperTie", (0.48, 0.28, 0.16), roughness=0.42, metallic=0.88),
        # Semaphore signal & ceramic insulators
        "mast_grey": core.make_material("SwissSignalMastGrey", (0.32, 0.35, 0.34), roughness=0.52, metallic=0.55),
        "semaphore_red": core.make_material("SwissSemaphoreRed", (0.72, 0.055, 0.055), roughness=0.36),
        "semaphore_white": core.make_material("SwissSemaphoreWhite", (0.92, 0.91, 0.88), roughness=0.36),
        "ceramic_white": core.make_material("GlazedCeramicInsulator", (0.90, 0.91, 0.92), roughness=0.18),
        "lamp_green": core.make_material(
            "SignalLampEmerald",
            (0.08, 0.85, 0.32),
            roughness=0.18,
            emission_color=(0.10, 1.00, 0.38),
            emission_strength=4.2,
        ),
        "lamp_amber": core.make_material(
            "SignalLampAmber",
            (1.00, 0.62, 0.10),
            roughness=0.18,
            emission_color=(1.00, 0.65, 0.14),
            emission_strength=3.6,
        ),
    }


# ---------------------------------------------------------------------------
# Artisanal CAD & BMesh Helpers
# ---------------------------------------------------------------------------

def compute_bounds(root_obj: bpy.types.Object) -> tuple[list[float], list[float]]:
    """Compute world-space axis-aligned bounding box across all descendant meshes."""
    bpy.context.view_layer.update()
    mins = [float("inf"), float("inf"), float("inf")]
    maxs = [float("-inf"), float("-inf"), float("-inf")]

    def _visit(obj: bpy.types.Object) -> None:
        if obj.type == "MESH" and obj.data and len(obj.data.vertices) > 0:
            mw = obj.matrix_world
            for v in obj.data.vertices:
                wv = mw @ v.co
                for i in range(3):
                    if wv[i] < mins[i]:
                        mins[i] = wv[i]
                    if wv[i] > maxs[i]:
                        maxs[i] = wv[i]
        for ch in obj.children:
            _visit(ch)

    _visit(root_obj)
    return [round(v, 4) for v in mins], [round(v, 4) for v in maxs]


def box_z(
    name: str,
    sx: float,
    sy: float,
    z0: float,
    z1: float,
    x: float = 0.0,
    y: float = 0.0,
    material: bpy.types.Material | None = None,
    parent: bpy.types.Object | None = None,
    bevel: float = 0.012,
) -> bpy.types.Object:
    """Create an axis-aligned bevelled box spanning exact vertical range [z0, z1]."""
    h = z1 - z0
    return core.make_box(
        name=name,
        size=(sx, sy, h),
        location=(x, y, 0.5 * (z0 + z1)),
        material=material,
        parent=parent,
        bevel=bevel,
    )


def make_strut(
    name: str,
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    w: float,
    h: float,
    material: bpy.types.Material,
    parent: bpy.types.Object,
    bevel: float = 0.005,
) -> bpy.types.Object:
    """Create a 3D rectangular structural member connecting p0 -> p1."""
    v0 = Vector(p0)
    v1 = Vector(p1)
    diff = v1 - v0
    length = diff.length
    mid = (v0 + v1) * 0.5
    z_axis = diff.normalized()
    up_ref = Vector((0.0, 1.0, 0.0)) if abs(z_axis.z) > 0.92 else Vector((0.0, 0.0, 1.0))
    x_axis = up_ref.cross(z_axis).normalized()
    y_axis = z_axis.cross(x_axis).normalized()
    rot_mat = Matrix((x_axis, y_axis, z_axis)).transposed()
    euler = rot_mat.to_euler("XYZ")
    obj = core.make_box(
        name=name,
        size=(w, h, length),
        location=(mid.x, mid.y, mid.z),
        rotation=(euler.x, euler.y, euler.z),
        material=material,
        parent=parent,
        bevel=bevel,
    )
    return obj


def make_frustum_box(
    name: str,
    bot_bounds: tuple[float, float, float, float],
    top_bounds: tuple[float, float, float, float],
    z0: float,
    z1: float,
    material: bpy.types.Material,
    parent: bpy.types.Object,
    bevel: float = 0.018,
) -> bpy.types.Object:
    """Create a battered 8-vertex hexahedron frustum from (x0, x1, y0, y1) at z0 and z1."""
    bx0, bx1, by0, by1 = bot_bounds
    tx0, tx1, ty0, ty1 = top_bounds
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm = bmesh.new()
    v = [
        bm.verts.new((bx0, by0, z0)),
        bm.verts.new((bx1, by0, z0)),
        bm.verts.new((bx1, by1, z0)),
        bm.verts.new((bx0, by1, z0)),
        bm.verts.new((tx0, ty0, z1)),
        bm.verts.new((tx1, ty0, z1)),
        bm.verts.new((tx1, ty1, z1)),
        bm.verts.new((tx0, ty1, z1)),
    ]
    faces = [
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ]
    for f_idx in faces:
        bm.faces.new([v[i] for i in f_idx])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bevel > 0.0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=1, affect="EDGES")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    core.assign_material(obj, material)
    core.set_shading(obj, smooth=False)
    return obj


def make_extruded_y_polygon(
    name: str,
    xz_pts: list[tuple[float, float]],
    y0: float,
    y1: float,
    material: bpy.types.Material,
    parent: bpy.types.Object,
    bevel: float = 0.012,
) -> bpy.types.Object:
    """Extrude a closed 2D X-Z polygon across Y in [y0, y1] with optional edge bevel."""
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm = bmesh.new()
    n = len(xz_pts)
    front = [bm.verts.new((x, y0, z)) for (x, z) in xz_pts]
    back = [bm.verts.new((x, y1, z)) for (x, z) in xz_pts]
    bm.faces.new(front)
    bm.faces.new(list(reversed(back)))
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new([front[i], back[i], back[j], front[j]])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bevel > 0.0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=1, affect="EDGES")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    core.assign_material(obj, material)
    core.set_shading(obj, smooth=False)
    return obj


def make_extruded_x_polygon(
    name: str,
    yz_pts: list[tuple[float, float]],
    x0: float,
    x1: float,
    material: bpy.types.Material,
    parent: bpy.types.Object,
    bevel: float = 0.0,
) -> bpy.types.Object:
    """Extrude a closed 2D Y-Z polygon along X in [x0, x1]."""
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm = bmesh.new()
    n = len(yz_pts)
    left = [bm.verts.new((x0, y, z)) for (y, z) in yz_pts]
    right = [bm.verts.new((x1, y, z)) for (y, z) in yz_pts]
    bm.faces.new(left)
    bm.faces.new(list(reversed(right)))
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new([left[i], right[i], right[j], left[j]])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bevel > 0.0:
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=bevel, segments=1, affect="EDGES")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    core.assign_material(obj, material)
    core.set_shading(obj, smooth=False)
    return obj


# ---------------------------------------------------------------------------
# Precision Steel I-Rails & Ballasted Track Sub-Assembly (Exact z_top = 0.0)
# ---------------------------------------------------------------------------

def build_steel_rails(
    prefix: str,
    x0: float,
    x1: float,
    parent: bpy.types.Object,
    pal: dict[str, bpy.types.Material],
    include_fishplates: bool = True,
) -> None:
    """Build twin Vignoles I-profile steel rails at y = +/- 0.52 m with exact top z = 0.000 m."""
    # Exact Vignoles I-rail Y-Z profile (local Y centered at 0.0, Z from -0.140 to -0.006)
    rail_body_yz = [
        (-0.058, -0.140),
        (0.058, -0.140),
        (0.058, -0.120),
        (0.011, -0.106),
        (0.010, -0.042),
        (0.033, -0.032),
        (0.033, -0.006),
        (-0.033, -0.006),
        (-0.033, -0.032),
        (-0.010, -0.042),
        (-0.011, -0.106),
        (-0.058, -0.120),
    ]
    # Bright polished running cap from z = -0.006 to EXACT z = 0.000 m (no bevel overshoot)
    rail_cap_yz = [
        (-0.033, -0.006),
        (0.033, -0.006),
        (0.029, 0.000),
        (-0.029, 0.000),
    ]
    for side, tag in ((-1.0, "L"), (1.0, "R")):
        ry = side * RAIL_Y
        body_pts = [(ry + py, pz) for (py, pz) in rail_body_yz]
        cap_pts = [(ry + py, pz) for (py, pz) in rail_cap_yz]
        make_extruded_x_polygon(f"{prefix}_RailWeb_{tag}", body_pts, x0, x1, pal["rail_web"], parent, bevel=0.0)
        make_extruded_x_polygon(f"{prefix}_RailRunningHead_{tag}", cap_pts, x0, x1, pal["rail_head"], parent, bevel=0.0)

        if include_fishplates:
            # Fishplate joint bars & 4 hex bolts near ends
            for end_idx, fx in enumerate((x0 + 0.24, x1 - 0.24)):
                for sy, ftag in ((-1.0, "In"), (1.0, "Out")):
                    core.make_box(
                        f"{prefix}_Fishplate_{tag}_{end_idx}_{ftag}",
                        size=(0.42, 0.016, 0.056),
                        location=(fx, ry + sy * 0.020, -0.074),
                        material=pal["tie_plate"],
                        parent=parent,
                        bevel=0.002,
                    )
                for b_i, bx in enumerate((fx - 0.14, fx - 0.05, fx + 0.05, fx + 0.14)):
                    core.make_cylinder(
                        f"{prefix}_FishBolt_{tag}_{end_idx}_{b_i}",
                        radius=0.009,
                        depth=0.058,
                        vertices=6,
                        location=(bx, ry, -0.074),
                        rotation=(math.pi * 0.5, 0.0, 0.0),
                        material=pal["galv_steel"],
                        parent=parent,
                        bevel=0.001,
                    )


def add_sleeper_with_plates(
    name_prefix: str,
    x_pos: float,
    idx: int,
    parent: bpy.types.Object,
    pal: dict[str, bpy.types.Material],
    sleeper_len_y: float = 1.92,
    sleeper_w_x: float = 0.22,
    z_bot: float = -0.225,
    z_top: float = -0.148,
) -> None:
    """Create one chamfered oak sleeper with twin ribbed cast-iron tie-plates & clips."""
    mat = pal["oak_sleeper"] if idx % 2 == 0 else pal["oak_sleeper_alt"]
    box_z(
        f"{name_prefix}_Sleeper_{idx:02d}",
        sleeper_w_x,
        sleeper_len_y,
        z_bot,
        z_top,
        x=x_pos,
        y=0.0,
        material=mat,
        parent=parent,
        bevel=0.014,
    )
    for side, tag in ((-1.0, "L"), (1.0, "R")):
        ry = side * RAIL_Y
        box_z(
            f"{name_prefix}_TiePlate_{idx:02d}_{tag}",
            0.18,
            0.20,
            z_top - 0.002,
            -0.140,
            x=x_pos,
            y=ry,
            material=pal["tie_plate"],
            parent=parent,
            bevel=0.003,
        )
        for clip_s, ctag in ((-1.0, "A"), (1.0, "B")):
            box_z(
                f"{name_prefix}_RailSpike_{idx:02d}_{tag}_{ctag}",
                0.032,
                0.026,
                -0.140,
                -0.114,
                x=x_pos,
                y=ry + clip_s * 0.074,
                material=pal["wrought_iron"],
                parent=parent,
                bevel=0.002,
            )


def build_ballasted_track_bed(
    prefix: str,
    x0: float,
    x1: float,
    num_sleepers: int,
    z_ballast_bot: float,
    bot_half_y: float,
    top_half_y: float,
    parent: bpy.types.Object,
    pal: dict[str, bpy.types.Material],
    add_shoulder_stones: bool = True,
) -> None:
    """Build trapezoidal crushed-granite ballast bed, oak sleepers, tie-plates, and I-rails."""
    # Main bevelled trapezoid ballast prism (flat ends at x0, x1 for clean tiling)
    ballast_yz = [
        (-bot_half_y, z_ballast_bot),
        (bot_half_y, z_ballast_bot),
        (top_half_y, -0.175),
        (top_half_y * 0.72, -0.160),
        (-top_half_y * 0.72, -0.160),
        (-top_half_y, -0.175),
    ]
    make_extruded_x_polygon(f"{prefix}_BallastTrapezoid", ballast_yz, x0, x1, pal["ballast_main"], parent, bevel=0.0)

    if add_shoulder_stones:
        span = x1 - x0
        n_stones = max(6, int(span * 2.2))
        for i in range(n_stones):
            sx = x0 + 0.25 + (span - 0.50) * (i / max(1, n_stones - 1))
            side = -1.0 if i % 2 == 0 else 1.0
            sy = side * (top_half_y + 0.14 + (i % 3) * 0.08)
            sz = z_ballast_bot + 0.08 + ((i + 1) % 3) * 0.04
            core.make_icosphere(
                f"{prefix}_BallastStone_{i:02d}",
                radius=0.085,
                subdivisions=1,
                scale=(1.35, 1.15, 0.58),
                location=(sx, sy, sz),
                material=pal["ballast_stone"] if i % 2 == 0 else pal["ballast_main"],
                parent=parent,
                jitter=0.20,
                seed=i * 7 + 3,
            )

    span = x1 - x0
    step = span / num_sleepers
    for i in range(num_sleepers):
        sx = x0 + step * (i + 0.5)
        add_sleeper_with_plates(prefix, sx, i, parent, pal)

    build_steel_rails(prefix, x0, x1, parent, pal, include_fishplates=True)


# ---------------------------------------------------------------------------
# 5. track_segment_6m (6.0m precision module, x=-3..+3, z=-0.45..0.0)
# ---------------------------------------------------------------------------

def build_track_segment_6m() -> bpy.types.Object:
    core.reset_scene()
    pal = build_palette()
    root = core.create_empty("track_segment_6m")

    build_ballasted_track_bed(
        prefix="Track6m",
        x0=-3.00,
        x1=3.00,
        num_sleepers=10,
        z_ballast_bot=-0.45,
        bot_half_y=1.68,
        top_half_y=1.18,
        parent=root,
        pal=pal,
        add_shoulder_stones=True,
    )
    return root


# ---------------------------------------------------------------------------
# 1. viaduct_arch_span (14.0m modular stone viaduct, x=-7..+7, z=-26..0.95m)
# ---------------------------------------------------------------------------

def build_viaduct_arch_span() -> bpy.types.Object:
    core.reset_scene()
    pal = build_palette()
    root = core.create_empty("viaduct_arch_span")

    limestones = (pal["limestone_light"], pal["limestone_mid"], pal["limestone_dark"])

    # Arch geometry: clear span = 10.20 m (R_in = 5.10 m), springing line z = -7.05 m
    z_spring = -7.05
    r_in = 5.10
    r_out = 5.96
    num_voussoirs = 25  # Odd count so index 12 is the central crown keystone
    keystone_idx = num_voussoirs // 2

    # 1A. Individual radial bevelled ashlar voussoir stone blocks + carved crown keystone
    for i in range(num_voussoirs):
        th0 = math.pi * (i / num_voussoirs)
        th1 = math.pi * ((i + 1) / num_voussoirs)
        # Slight mortar joint inset angle for crisp individual stone blocks
        pad = 0.0035
        a0 = th0 + pad
        a1 = th1 - pad
        is_key = i == keystone_idx
        ro = r_out + (0.24 if is_key else ((i % 2) * 0.04))
        ri = r_in - (0.04 if is_key else 0.0)
        yh = 2.22 if is_key else 2.09

        pts_v = [
            (ri * math.cos(a0), z_spring + ri * math.sin(a0)),
            (ro * math.cos(a0), z_spring + ro * math.sin(a0)),
            (ro * math.cos(a1), z_spring + ro * math.sin(a1)),
            (ri * math.cos(a1), z_spring + ri * math.sin(a1)),
        ]
        v_mat = pal["limestone_light"] if is_key else limestones[i % 3]
        v_name = "Viaduct_Keystone_Crown" if is_key else f"Viaduct_Voussoir_{i:02d}"
        make_extruded_y_polygon(v_name, pts_v, -yh, yh, v_mat, root, bevel=0.022)

        if is_key:
            # Decorative carved diamond/shield boss on both +/-Y faces of the keystone
            for sy, stag in ((-1.0, "F"), (1.0, "B")):
                core.make_box(
                    f"Viaduct_KeystoneBoss_{stag}",
                    size=(0.42, 0.10, 0.56),
                    location=(0.0, sy * (yh + 0.03), z_spring + 0.5 * (ri + ro)),
                    material=pal["limestone_dark"],
                    parent=root,
                    bevel=0.02,
                )

    # 1B. Spandrel masonry wall above the arch extrados (leaves arch interior 100% open)
    z_spandrel_top = -0.92
    for i in range(num_voussoirs):
        th0 = math.pi * (i / num_voussoirs)
        th1 = math.pi * ((i + 1) / num_voussoirs)
        x_a = r_out * math.cos(th0)
        z_a = z_spring + r_out * math.sin(th0)
        x_b = r_out * math.cos(th1)
        z_b = z_spring + r_out * math.sin(th1)
        # Note cos(th0) > cos(th1) as th goes 0 -> pi (x goes +5.96 -> -5.96)
        pts_sp = [
            (x_b, z_b),
            (x_a, z_a),
            (x_a, z_spandrel_top),
            (x_b, z_spandrel_top),
        ]
        make_extruded_y_polygon(
            f"Viaduct_SpandrelSeg_{i:02d}",
            pts_sp,
            -1.98,
            1.98,
            limestones[(i + 1) % 3],
            root,
            bevel=0.012,
        )

    # Outer spandrel haunches directly over the half-piers (|x| in 5.96 .. 7.00, flush at +-7.00)
    for sx, xtag in ((-1.0, "L"), (1.0, "R")):
        x_in = sx * r_out
        x_out = sx * 7.00
        x_min, x_max = min(x_in, x_out), max(x_in, x_out)
        make_frustum_box(
            f"Viaduct_SpandrelHaunch_{xtag}",
            (x_min, x_max, -1.98, 1.98),
            (x_min, x_max, -1.98, 1.98),
            z_spring,
            z_spandrel_top,
            pal["limestone_mid"],
            root,
            bevel=0.0,
        )

    # Relief ashlar blocks across the spandrel faces & vertical spandrel pilaster strips
    course_idx = 0
    for zc in (-6.1, -5.1, -4.1, -3.1, -2.1, -1.35):
        half_span_at_z = math.sqrt(max(0.0, (r_out + 0.12) ** 2 - (zc - z_spring) ** 2)) if zc < (z_spring + r_out + 0.12) else 0.0
        for bx in (-5.3, -4.4, -3.5, 3.5, 4.4, 5.3):
            if abs(bx) > half_span_at_z + 0.48:
                course_idx += 1
                for sy, stag in ((-1.0, "F"), (1.0, "B")):
                    core.make_box(
                        f"Viaduct_AshlarFace_{course_idx:02d}_{stag}",
                        size=(0.82, 0.08, 0.86),
                        location=(bx + ((course_idx % 2) * 0.18 - 0.09), sy * 2.00, zc),
                        material=limestones[course_idx % 3],
                        parent=root,
                        bevel=0.018,
                    )

    # Vertical spandrel pilaster strips flanking the arch above each pier
    for sx, xtag in ((-1.0, "L"), (1.0, "R")):
        px = sx * 6.18
        for c_i in range(7):
            pz0 = z_spring + c_i * ((z_spandrel_top - z_spring) / 7.0)
            pz1 = z_spring + (c_i + 1) * ((z_spandrel_top - z_spring) / 7.0) - 0.02
            for sy, stag in ((-1.0, "F"), (1.0, "B")):
                box_z(
                    f"Viaduct_Pilaster_{xtag}_{stag}_{c_i}",
                    0.76,
                    0.18,
                    pz0,
                    pz1,
                    x=px,
                    y=sy * 2.06,
                    material=limestones[c_i % 3],
                    parent=root,
                    bevel=0.018,
                )

    # 1C. Stepped pier impost capitals (z = -7.75 .. -7.05) & battered tapered half-piers (z = -26.0 .. -7.75)
    # Note: Outer X face stays strictly at x = +/- 7.00 m so 14.0m spans tile seamlessly!
    for sx, xtag in ((-1.0, "L"), (1.0, "R")):
        def _x_pair(inner_abs_x: float) -> tuple[float, float]:
            a, b = sx * 7.00, sx * inner_abs_x
            return (min(a, b), max(a, b))

        # 3-tier stepped pier impost capital
        impost_tiers = [
            (-7.75, -7.52, 5.02, 2.16, pal["limestone_dark"]),
            (-7.52, -7.28, 4.94, 2.26, pal["limestone_mid"]),
            (-7.28, -7.05, 4.86, 2.36, pal["limestone_light"]),
        ]
        for t_i, (tz0, tz1, in_x, hy, tmat) in enumerate(impost_tiers):
            ix0, ix1 = _x_pair(in_x)
            make_frustum_box(
                f"Viaduct_ImpostCap_{xtag}_{t_i}",
                (ix0, ix1, -hy, hy),
                (ix0, ix1, -hy, hy),
                tz0,
                tz1,
                tmat,
                root,
                bevel=0.016,
            )

        # Upper battered limestone pier shaft: z = -18.00 .. -7.75 (5 coursed battered tiers)
        upper_z_levels = (-18.00, -15.95, -13.90, -11.85, -9.80, -7.75)
        for seg_i in range(len(upper_z_levels) - 1):
            za = upper_z_levels[seg_i]
            zb = upper_z_levels[seg_i + 1]
            fa = (za - (-18.00)) / (-7.75 - (-18.00))
            fb = (zb - (-18.00)) / (-7.75 - (-18.00))
            in_xa = 4.60 + fa * (5.10 - 4.60)
            in_xb = 4.60 + fb * (5.10 - 4.60)
            hya = 2.66 - fa * (2.66 - 2.06)
            hyb = 2.66 - fb * (2.66 - 2.06)
            bx0, bx1 = _x_pair(in_xa)
            tx0, tx1 = _x_pair(in_xb)
            make_frustum_box(
                f"Viaduct_PierShaft_{xtag}_{seg_i}",
                (bx0, bx1, -hya, hya),
                (tx0, tx1, -hyb, hyb),
                za,
                zb,
                limestones[seg_i % 3],
                root,
                bevel=0.02,
            )
            # Rusticated horizontal stone belt band at each tier joint
            belt_x0, belt_x1 = _x_pair(in_xa - 0.05)
            make_frustum_box(
                f"Viaduct_PierBelt_{xtag}_{seg_i}",
                (belt_x0, belt_x1, -hya - 0.06, hya + 0.06),
                (belt_x0, belt_x1, -hya - 0.06, hya + 0.06),
                za,
                za + 0.30,
                pal["limestone_light"] if seg_i % 2 == 0 else pal["limestone_dark"],
                root,
                bevel=0.015,
            )

        # Mossy wet dark-stone river base: z = -26.00 .. -18.00
        moss_levels = (-26.00, -23.40, -20.70, -18.00)
        for m_i in range(len(moss_levels) - 1):
            za = moss_levels[m_i]
            zb = moss_levels[m_i + 1]
            fa = (za - (-26.00)) / 8.0
            fb = (zb - (-26.00)) / 8.0
            in_xa = 4.26 + fa * (4.60 - 4.26)
            in_xb = 4.26 + fb * (4.60 - 4.26)
            hya = 3.16 - fa * (3.16 - 2.70)
            hyb = 3.16 - fb * (3.16 - 2.70)
            bx0, bx1 = _x_pair(in_xa)
            tx0, tx1 = _x_pair(in_xb)
            make_frustum_box(
                f"Viaduct_MossPierBase_{xtag}_{m_i}",
                (bx0, bx1, -hya, hya),
                (tx0, tx1, -hyb, hyb),
                za,
                zb,
                pal["stone_moss_wet"],
                root,
                bevel=0.022,
            )

        # Submerged footing plinth ledge at z = -26.00 .. -25.10 + moss cushions
        fx0, fx1 = _x_pair(4.14)
        make_frustum_box(
            f"Viaduct_RiverFooting_{xtag}",
            (fx0, fx1, -3.32, 3.32),
            (fx0, fx1, -3.20, 3.20),
            -26.00,
            -25.10,
            pal["stone_moss_wet"],
            root,
            bevel=0.02,
        )

        # Pointed river cutwater starlings (upstream/downstream +/-Y triangular stone prows)
        # Flush on x = +/-7.00 seam so adjacent spans merge into a symmetric diamond starling!
        for sy, stag in ((-1.0, "Up"), (1.0, "Dn")):
            mesh_cw = bpy.data.meshes.new(f"Viaduct_Cutwater_{xtag}_{stag}_mesh")
            bm_cw = bmesh.new()
            x_seam = sx * 7.00
            x_in_b = sx * 4.30
            x_in_t = sx * 4.62
            y_root_b = sy * 2.95
            y_root_t = sy * 2.62
            y_tip_b = sy * 4.32
            y_tip_t = sy * 3.92

            vb0 = bm_cw.verts.new((x_seam, y_root_b, -26.00))
            vb1 = bm_cw.verts.new((x_in_b, y_root_b, -26.00))
            vb2 = bm_cw.verts.new((x_seam, y_tip_b, -26.00))
            vt0 = bm_cw.verts.new((x_seam, y_root_t, -18.00))
            vt1 = bm_cw.verts.new((x_in_t, y_root_t, -18.00))
            vt2 = bm_cw.verts.new((x_seam, y_tip_t, -18.00))
            vc_apex = bm_cw.verts.new((x_seam, sy * 2.54, -16.60))
            vc_in = bm_cw.verts.new((sx * 4.70, sy * 2.54, -17.35))

            bm_cw.faces.new([vb0, vb1, vb2])
            bm_cw.faces.new([vb0, vb2, vt2, vt0])
            bm_cw.faces.new([vb1, vb0, vt0, vt1])
            bm_cw.faces.new([vb2, vb1, vt1, vt2])
            # Sloped pyramidal cutwater stone hood cap (z = -18.00 .. -16.60)
            bm_cw.faces.new([vt0, vt2, vc_apex])
            bm_cw.faces.new([vt2, vt1, vc_in, vc_apex])
            bm_cw.faces.new([vt1, vt0, vc_apex, vc_in])
            bmesh.ops.recalc_face_normals(bm_cw, faces=bm_cw.faces)
            bm_cw.to_mesh(mesh_cw)
            bm_cw.free()
            obj_cw = bpy.data.objects.new(f"Viaduct_CutwaterStarling_{xtag}_{stag}", mesh_cw)
            bpy.context.collection.objects.link(obj_cw)
            obj_cw.parent = root
            core.assign_material(obj_cw, pal["stone_moss_wet"])
            core.set_shading(obj_cw, smooth=False)

            # Mossy wet organic cushion patches along the high-water mark (z ~ -18.2 m)
            core.make_icosphere(
                f"Viaduct_MossClump_{xtag}_{stag}",
                radius=0.38,
                subdivisions=1,
                scale=(1.6, 1.3, 0.42),
                location=(sx * 6.10, sy * 3.15, -18.05),
                material=pal["moss_accent"],
                parent=root,
                jitter=0.22,
                seed=11 if sx < 0 else 29,
            )

    # 1D. Deck structural slab, corbelled top cornice brackets & drainage scuppers
    make_frustum_box(
        "Viaduct_DeckMasonryFloor",
        (-7.00, 7.00, -2.02, 2.02),
        (-7.00, 7.00, -2.02, 2.02),
        -0.94,
        -0.44,
        pal["limestone_mid"],
        root,
        bevel=0.0,
    )
    make_frustum_box(
        "Viaduct_TopCorniceSlab",
        (-7.00, 7.00, -2.34, 2.34),
        (-7.00, 7.00, -2.38, 2.38),
        -0.92,
        -0.54,
        pal["limestone_light"],
        root,
        bevel=0.0,
    )

    # 14 pairs of stepped carved stone corbel brackets every 1.0 m
    for c_i in range(14):
        cx = -6.50 + c_i * 1.00
        for sy, stag in ((-1.0, "F"), (1.0, "B")):
            box_z(
                f"Viaduct_CorbelUpper_{c_i:02d}_{stag}",
                0.30,
                0.34,
                -1.14,
                -0.90,
                x=cx,
                y=sy * 2.16,
                material=pal["limestone_dark"] if c_i % 2 == 0 else pal["limestone_mid"],
                parent=root,
                bevel=0.016,
            )
            box_z(
                f"Viaduct_CorbelLower_{c_i:02d}_{stag}",
                0.24,
                0.22,
                -1.36,
                -1.14,
                x=cx,
                y=sy * 2.08,
                material=pal["limestone_light"],
                parent=root,
                bevel=0.014,
            )

    # Stone drainage scupper pipes protruding below cornice
    for sc_i, sc_x in enumerate((-3.5, 3.5)):
        for sy, stag in ((-1.0, "F"), (1.0, "B")):
            core.make_cylinder(
                f"Viaduct_DrainScupper_{sc_i}_{stag}",
                radius=0.055,
                depth=0.45,
                vertices=10,
                location=(sc_x, sy * 2.38, -1.05),
                rotation=(math.pi * 0.5, 0.0, 0.0),
                material=pal["wrought_iron"],
                parent=root,
            )

    # 1E. Stone parapet walls (y = +/- 2.15 m, z = -0.54 .. +0.95 m) + central pedestrian refuge alcove
    # Left segment [-7.00, -1.05] and Right segment [+1.05, +7.00]
    for sy, stag in ((-1.0, "F"), (1.0, "B")):
        py = sy * 2.15
        for seg_tag, x_a, x_b in (("L", -7.00, -1.05), ("R", 1.05, 7.00)):
            make_frustum_box(
                f"Viaduct_ParapetWall_{stag}_{seg_tag}",
                (x_a, x_b, py - 0.17, py + 0.17),
                (x_a, x_b, py - 0.16, py + 0.16),
                -0.54,
                0.83,
                pal["limestone_mid"],
                root,
                bevel=0.0,
            )
            # Individual bevelled ashlar coping stones topping the parapet at exact z = 0.95 m
            n_copes = 6
            step_c = (x_b - x_a) / n_copes
            for k in range(n_copes):
                ca = x_a + k * step_c + 0.01
                cb = x_a + (k + 1) * step_c - 0.01
                box_z(
                    f"Viaduct_ParapetCoping_{stag}_{seg_tag}_{k}",
                    cb - ca,
                    0.42,
                    0.83,
                    0.95,
                    x=0.5 * (ca + cb),
                    y=py,
                    material=pal["limestone_light"] if k % 2 == 0 else pal["limestone_dark"],
                    parent=root,
                    bevel=0.016,
                )
            # End stone pier post beside the central pedestrian refuge alcove
            post_x = -1.05 if seg_tag == "L" else 1.05
            box_z(
                f"Viaduct_RefugePillar_{stag}_{seg_tag}",
                0.38,
                0.46,
                -0.54,
                0.95,
                x=post_x,
                y=py,
                material=pal["limestone_light"],
                parent=root,
                bevel=0.018,
            )

        # Central cantilevered pedestrian refuge alcove (x = -1.05 .. +1.05, stepping out to |y| = 2.84 m)
        y_in = sy * 1.98
        y_out = sy * 2.86
        ry0, ry1 = min(y_in, y_out), max(y_in, y_out)
        box_z(
            f"Viaduct_RefugeFloor_{stag}",
            2.16,
            ry1 - ry0,
            -0.54,
            -0.04,
            x=0.0,
            y=0.5 * (ry0 + ry1),
            material=pal["limestone_light"],
            parent=root,
            bevel=0.016,
        )
        for br_i, br_x in enumerate((-0.78, 0.0, 0.78)):
            box_z(
                f"Viaduct_RefugeConsole_{stag}_{br_i}",
                0.28,
                0.68,
                -1.08,
                -0.54,
                x=br_x,
                y=sy * 2.42,
                material=pal["limestone_dark"],
                parent=root,
                bevel=0.018,
            )

        # Wrought-iron safety railing around the central pedestrian refuge alcove (z = -0.04 .. 0.95 m)
        y_rail_out = sy * 2.80
        y_rail_in = sy * 2.16
        # 4 forged corner/mid stanchion posts
        for p_i, (rx, ry) in enumerate(((-0.96, y_rail_in), (-0.96, y_rail_out), (0.96, y_rail_out), (0.96, y_rail_in))):
            box_z(
                f"Viaduct_RefugePost_{stag}_{p_i}",
                0.048,
                0.048,
                -0.04,
                0.95,
                x=rx,
                y=ry,
                material=pal["wrought_iron"],
                parent=root,
                bevel=0.004,
            )
        # Top & bottom horizontal forged bars (front & returns)
        for rz, rtag in ((0.10, "Bot"), (0.52, "Mid"), (0.91, "Top")):
            core.make_box(
                f"Viaduct_RefugeBarFront_{stag}_{rtag}",
                size=(1.96, 0.036, 0.036),
                location=(0.0, y_rail_out, rz),
                material=pal["wrought_iron"],
                parent=root,
                bevel=0.003,
            )
            for side_x, xtag in ((-0.96, "L"), (0.96, "R")):
                core.make_box(
                    f"Viaduct_RefugeBarSide_{stag}_{xtag}_{rtag}",
                    size=(0.036, abs(y_rail_out - y_rail_in), 0.036),
                    location=(side_x, 0.5 * (y_rail_out + y_rail_in), rz),
                    material=pal["wrought_iron"],
                    parent=root,
                    bevel=0.003,
                )
        # Vertical wrought-iron balusters
        for b_i in range(9):
            bx = -0.80 + b_i * 0.20
            box_z(
                f"Viaduct_RefugeBaluster_{stag}_{b_i}",
                0.022,
                0.022,
                0.10,
                0.91,
                x=bx,
                y=y_rail_out,
                material=pal["wrought_iron"],
                parent=root,
                bevel=0.002,
            )

    # 1F. Crushed granite ballast bed, 24 oak sleepers & steel I-rails (top at exact z = 0.000 m)
    build_ballasted_track_bed(
        prefix="ViaductTrack",
        x0=-7.00,
        x1=7.00,
        num_sleepers=24,
        z_ballast_bot=-0.45,
        bot_half_y=1.86,
        top_half_y=1.28,
        parent=root,
        pal=pal,
        add_shoulder_stones=True,
    )
    return root


# ---------------------------------------------------------------------------
# 2. bridge_truss_steel (16.0m riveted dark-oxide Warren deck-truss, x=-8..+8)
# ---------------------------------------------------------------------------

def build_bridge_truss_steel() -> bpy.types.Object:
    core.reset_scene()
    pal = build_palette()
    root = core.create_empty("bridge_truss_steel")

    truss_y = 1.16
    z_top_chord = -0.54
    z_bot_chord = -4.02
    panel_xs = (-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0)

    # 2A. Twin longitudinal Warren steel lattice girders (z = -4.20 .. -0.34 m)
    for sy, stag in ((-1.0, "L"), (1.0, "R")):
        gy = sy * truss_y

        # Heavy riveted box/I top and bottom chords (16.0 m exact span)
        box_z(f"Truss_TopChordWeb_{stag}", 16.00, 0.22, -0.72, -0.38, x=0.0, y=gy, material=pal["oxide_steel"], parent=root, bevel=0.008)
        box_z(f"Truss_TopChordFlange_{stag}", 16.00, 0.30, -0.42, -0.36, x=0.0, y=gy, material=pal["oxide_steel_light"], parent=root, bevel=0.006)
        box_z(f"Truss_BotChordWeb_{stag}", 16.00, 0.22, -4.12, -3.82, x=0.0, y=gy, material=pal["oxide_steel"], parent=root, bevel=0.008)
        box_z(f"Truss_BotChordFlange_{stag}", 16.00, 0.30, -4.16, -4.10, x=0.0, y=gy, material=pal["oxide_steel_light"], parent=root, bevel=0.006)

        # End cast-steel rocker bearing shoes grounded at z = -4.20 m
        for end_i, bx in enumerate((-7.72, 7.72)):
            box_z(
                f"Truss_BearingShoe_{stag}_{end_i}",
                0.52,
                0.42,
                -4.20,
                -4.10,
                x=bx,
                y=gy,
                material=pal["wrought_iron"],
                parent=root,
                bevel=0.01,
            )

        # Vertical stiffener posts + riveted gusset plates + rivet studs at all 9 panel nodes
        for p_i, px in enumerate(panel_xs):
            post_w = 0.24 if p_i in (0, 8) else 0.16
            x_clamped = max(-7.86, min(7.86, px))
            box_z(
                f"Truss_VertPost_{stag}_{p_i}",
                post_w,
                0.18,
                z_bot_chord,
                z_top_chord,
                x=x_clamped,
                y=gy,
                material=pal["oxide_steel"],
                parent=root,
                bevel=0.006,
            )
            # Riveted gusset plates (top & bottom nodes)
            gx = max(-7.74, min(7.74, px))
            for gz, gtag in ((-0.62, "Top"), (-3.94, "Bot")):
                core.make_box(
                    f"Truss_Gusset_{stag}_{p_i}_{gtag}",
                    size=(0.50, 0.26, 0.44),
                    location=(gx, gy, gz),
                    material=pal["oxide_steel_light"],
                    parent=root,
                    bevel=0.006,
                )
                for r_i, rx_off in enumerate((-0.16, 0.0, 0.16)):
                    for rz_off in (-0.12, 0.12):
                        core.make_cylinder(
                            f"Truss_Rivet_{stag}_{p_i}_{gtag}_{r_i}_{1 if rz_off > 0 else 0}",
                            radius=0.018,
                            depth=0.30,
                            vertices=6,
                            location=(gx + rx_off, gy, gz + rz_off),
                            rotation=(math.pi * 0.5, 0.0, 0.0),
                            material=pal["wrought_iron"],
                            parent=root,
                            bevel=0.002,
                        )

        # Warren alternating diagonal steel lattice struts + counter-diagonals
        for b_i in range(len(panel_xs) - 1):
            xa = max(-7.84, panel_xs[b_i])
            xb = min(7.84, panel_xs[b_i + 1])
            if b_i % 2 == 0:
                p_start = (xa, gy, z_bot_chord + 0.08)
                p_end = (xb, gy, z_top_chord - 0.08)
                c_start = (xa, gy, z_top_chord - 0.08)
                c_end = (xb, gy, z_bot_chord + 0.08)
            else:
                p_start = (xa, gy, z_top_chord - 0.08)
                p_end = (xb, gy, z_bot_chord + 0.08)
                c_start = (xa, gy, z_bot_chord + 0.08)
                c_end = (xb, gy, z_top_chord - 0.08)
            make_strut(f"Truss_WarrenDiag_{stag}_{b_i}", p_start, p_end, 0.20, 0.18, pal["oxide_steel"], root)
            make_strut(f"Truss_SubLattice_{stag}_{b_i}", c_start, c_end, 0.08, 0.09, pal["oxide_steel_light"], root)

    # 2B. Transverse floor beams, sway X-bracing frames & horizontal wind bracing
    for p_i, px in enumerate(panel_xs):
        fx = max(-7.88, min(7.88, px))
        box_z(f"Truss_FloorBeam_{p_i}", 0.22, truss_y * 2.24, -0.62, -0.30, x=fx, y=0.0, material=pal["oxide_steel"], parent=root, bevel=0.006)
        box_z(f"Truss_BotTieStrut_{p_i}", 0.16, truss_y * 2.08, -4.08, -3.90, x=fx, y=0.0, material=pal["oxide_steel"], parent=root, bevel=0.006)
        if p_i % 2 == 0:
            make_strut(
                f"Truss_SwayX_A_{p_i}",
                (fx, -truss_y + 0.08, -3.92),
                (fx, truss_y - 0.08, -0.64),
                0.09,
                0.09,
                pal["oxide_steel_light"],
                root,
            )
            make_strut(
                f"Truss_SwayX_B_{p_i}",
                (fx, truss_y - 0.08, -3.92),
                (fx, -truss_y + 0.08, -0.64),
                0.09,
                0.09,
                pal["oxide_steel_light"],
                root,
            )

    for b_i in range(0, len(panel_xs) - 1, 2):
        xa = max(-7.85, panel_xs[b_i])
        xb = min(7.85, panel_xs[b_i + 2])
        make_strut(f"Truss_WindTop_A_{b_i}", (xa, -truss_y, -0.62), (xb, truss_y, -0.62), 0.08, 0.06, pal["oxide_steel_light"], root)
        make_strut(f"Truss_WindTop_B_{b_i}", (xa, truss_y, -0.62), (xb, -truss_y, -0.62), 0.08, 0.06, pal["oxide_steel_light"], root)
        make_strut(f"Truss_WindBot_A_{b_i}", (xa, -truss_y, -3.98), (xb, truss_y, -3.98), 0.08, 0.06, pal["oxide_steel_light"], root)
        make_strut(f"Truss_WindBot_B_{b_i}", (xa, truss_y, -3.98), (xb, -truss_y, -3.98), 0.08, 0.06, pal["oxide_steel_light"], root)

    # Twin longitudinal steel rail stringer I-beams under y = +/- 0.52 m
    for sy, stag in ((-1.0, "L"), (1.0, "R")):
        box_z(f"Truss_RailStringer_{stag}", 16.00, 0.16, -0.50, -0.28, x=0.0, y=sy * RAIL_Y, material=pal["oxide_steel"], parent=root, bevel=0.006)

    # 2C. Side maintenance walkways with cantilevered brackets & 3-bar steel handrails
    for sy, stag in ((-1.0, "L"), (1.0, "R")):
        wy_center = sy * 1.80
        wy_outer = sy * 2.18
        # Cantilever steel outrigger brackets at every 2.0 m panel node
        for p_i, px in enumerate(panel_xs):
            fx = max(-7.88, min(7.88, px))
            y_a, y_b = min(sy * truss_y, wy_outer), max(sy * truss_y, wy_outer)
            box_z(
                f"Truss_WalkwayHorizBrkt_{stag}_{p_i}",
                0.14,
                y_b - y_a,
                -0.36,
                -0.22,
                x=fx,
                y=0.5 * (y_a + y_b),
                material=pal["oxide_steel"],
                parent=root,
                bevel=0.005,
            )
            make_strut(
                f"Truss_WalkwayKnee_{stag}_{p_i}",
                (fx, sy * (truss_y + 0.04), -1.05),
                (fx, wy_outer - sy * 0.06, -0.32),
                0.09,
                0.09,
                pal["oxide_steel_light"],
                root,
            )
            # Steel handrail stanchion post rising to z = +1.02 m
            box_z(
                f"Truss_HandrailPost_{stag}_{p_i}",
                0.055,
                0.055,
                -0.30,
                1.02,
                x=fx,
                y=wy_outer,
                material=pal["wrought_iron"],
                parent=root,
                bevel=0.004,
            )

        # Grated steel/plank maintenance catwalk panels + toe-kick plate
        for pl_i, y_off in enumerate((-0.22, 0.0, 0.22)):
            box_z(
                f"Truss_CatwalkPlank_{stag}_{pl_i}",
                16.00,
                0.18,
                -0.22,
                -0.165,
                x=0.0,
                y=wy_center + y_off,
                material=pal["larch_dark"] if pl_i == 1 else pal["oxide_steel_light"],
                parent=root,
                bevel=0.004,
            )
        box_z(f"Truss_ToeKick_{stag}", 16.00, 0.03, -0.22, -0.06, x=0.0, y=wy_outer - sy * 0.02, material=pal["oxide_steel"], parent=root, bevel=0.002)

        # 3 continuous steel handrail bars (top z = 1.00, mid z = 0.56, lower z = 0.16)
        for hz, htag in ((0.16, "Low"), (0.58, "Mid"), (1.00, "Top")):
            core.make_cylinder(
                f"Truss_HandrailPipe_{stag}_{htag}",
                radius=0.022,
                depth=16.00,
                vertices=10,
                location=(0.0, wy_outer, hz),
                rotation=(0.0, math.pi * 0.5, 0.0),
                material=pal["wrought_iron"],
                parent=root,
                bevel=0.0,
            )

    # 2D. Open timber bridge ties (32 heavy oak ties), inner check-rails & twin running I-rails (z_top = 0.0)
    num_ties = 32
    tie_step = 16.00 / num_ties
    for i in range(num_ties):
        tx = -8.00 + tie_step * (i + 0.5)
        add_sleeper_with_plates(
            "TrussDeck",
            tx,
            i,
            root,
            pal,
            sleeper_len_y=2.56,
            sleeper_w_x=0.24,
            z_bot=-0.285,
            z_top=-0.148,
        )

    # Outer timber guard kerbs & inner steel check-rails (strictly below z = -0.02 m)
    for sy, stag in ((-1.0, "L"), (1.0, "R")):
        box_z(f"Truss_TimberGuardKerb_{stag}", 16.00, 0.14, -0.15, -0.03, x=0.0, y=sy * 1.12, material=pal["larch_heavy"], parent=root, bevel=0.008)
        box_z(f"Truss_InnerCheckRail_{stag}", 16.00, 0.045, -0.14, -0.02, x=0.0, y=sy * 0.34, material=pal["rail_web"], parent=root, bevel=0.004)

    build_steel_rails("TrussTrack", -8.00, 8.00, root, pal, include_fishplates=True)
    return root


# ---------------------------------------------------------------------------
# 3. bridge_covered_timber (14.0m Swiss covered larch bridge, clear 3.7m x 4.55m)
# ---------------------------------------------------------------------------

def build_bridge_covered_timber() -> bpy.types.Object:
    core.reset_scene()
    pal = build_palette()
    root = core.create_empty("bridge_covered_timber")

    # CRITICAL CLEAR INTERIOR BORE:
    #   width:  y in [-1.85, +1.85] (clear 3.70 m; posts placed at y = +/- 2.12 m -> inner face |y| = 1.98 m!)
    #   height: z in [0.00, +4.55]  (clear 4.55 m; overhead tie beams start at z = +4.64 m!)
    post_y = 2.12
    z_tie_bot = 4.64
    z_tie_top = 4.88
    bent_xs = (-6.82, -3.41, 0.0, 3.41, 6.82)

    # 3A. Heavy underslung larch Howe/King-post deck trusses below z = 0.0 (z = -3.10 .. -0.28 m)
    for sy, stag in ((-1.0, "L"), (1.0, "R")):
        ty = sy * 1.42
        # Upper and lower heavy larch longitudinal chords (14.0 m span)
        box_z(f"CovBridge_SubTopChord_{stag}", 14.00, 0.26, -0.58, -0.30, x=0.0, y=ty, material=pal["larch_heavy"], parent=root, bevel=0.012)
        box_z(f"CovBridge_SubBotChord_{stag}", 13.60, 0.26, -3.10, -2.82, x=0.0, y=ty, material=pal["larch_dark"], parent=root, bevel=0.012)

        for b_i, bx in enumerate(bent_xs):
            # Vertical iron tension rods & heavy timber posts
            box_z(f"CovBridge_SubPost_{stag}_{b_i}", 0.22, 0.22, -2.88, -0.54, x=bx, y=ty, material=pal["larch_heavy"], parent=root, bevel=0.01)
            core.make_cylinder(
                f"CovBridge_IronRod_{stag}_{b_i}",
                radius=0.026,
                depth=2.76,
                vertices=8,
                location=(bx, ty + sy * 0.14, -1.72),
                material=pal["wrought_iron"],
                parent=root,
                bevel=0.0,
            )
            core.make_box(
                f"CovBridge_StarWasher_{stag}_{b_i}",
                size=(0.16, 0.04, 0.16),
                location=(bx, ty + sy * 0.15, -2.96),
                material=pal["wrought_iron"],
                parent=root,
                bevel=0.004,
            )

        # Diagonal larch compression struts in the 4 underslung bays
        for k in range(len(bent_xs) - 1):
            xa = bent_xs[k]
            xb = bent_xs[k + 1]
            if k < 2:
                p0, p1 = (xa, ty, -2.84), (xb, ty, -0.52)
            else:
                p0, p1 = (xa, ty, -0.52), (xb, ty, -2.84)
            make_strut(f"CovBridge_SubDiag_{stag}_{k}", p0, p1, 0.20, 0.20, pal["larch_heavy"], root, bevel=0.01)
            # Counter-brace
            c0 = (xa, ty, -0.52) if k < 2 else (xa, ty, -2.84)
            c1 = (xb, ty, -2.84) if k < 2 else (xb, ty, -0.52)
            make_strut(f"CovBridge_SubCounter_{stag}_{k}", c0, c1, 0.13, 0.13, pal["larch_dark"], root, bevel=0.008)

    # Transverse heavy timber floor beams & under-deck sway braces
    for b_i, bx in enumerate(bent_xs):
        box_z(f"CovBridge_FloorBeam_{b_i}", 0.26, post_y * 2.16, -0.58, -0.28, x=bx, y=0.0, material=pal["larch_dark"], parent=root, bevel=0.012)
        box_z(f"CovBridge_LowerCrossBeam_{b_i}", 0.20, 3.05, -3.06, -2.86, x=bx, y=0.0, material=pal["larch_dark"], parent=root, bevel=0.01)
        make_strut(f"CovBridge_UnderSwayA_{b_i}", (bx, -1.36, -2.88), (bx, 1.36, -0.56), 0.12, 0.12, pal["larch_heavy"], root)
        make_strut(f"CovBridge_UnderSwayB_{b_i}", (bx, 1.36, -2.88), (bx, -1.36, -0.56), 0.12, 0.12, pal["larch_heavy"], root)

    # Twin timber rail stringers + planked side boardwalks + 24 oak bridge ties + steel I-rails (z_top = 0.0)
    for sy, stag in ((-1.0, "L"), (1.0, "R")):
        box_z(f"CovBridge_Stringer_{stag}", 14.00, 0.22, -0.46, -0.26, x=0.0, y=sy * RAIL_Y, material=pal["larch_heavy"], parent=root, bevel=0.01)
        for pl_i, py_off in enumerate((1.38, 1.62, 1.86)):
            box_z(
                f"CovBridge_SidePlank_{stag}_{pl_i}",
                14.00,
                0.21,
                -0.20,
                -0.145,
                x=0.0,
                y=sy * py_off,
                material=pal["spruce_warm"] if pl_i % 2 == 0 else pal["larch_heavy"],
                parent=root,
                bevel=0.006,
            )

    num_ties = 24
    t_step = 14.00 / num_ties
    for i in range(num_ties):
        tx = -7.00 + t_step * (i + 0.5)
        add_sleeper_with_plates("CovDeck", tx, i, root, pal, sleeper_len_y=2.30, sleeper_w_x=0.22, z_bot=-0.27, z_top=-0.148)

    build_steel_rails("CovTrack", -7.00, 7.00, root, pal, include_fishplates=True)

    # 3B. Open-sided Swiss timber portal superstructure (|y| >= 1.98 m, overhead z >= 4.64 m)
    for sy, stag in ((-1.0, "L"), (1.0, "R")):
        wy = sy * post_y
        # 5 heavy vertical portal posts at y = +/- 2.12 m (inner face at |y| = 1.99 m > 1.85 m)
        for b_i, bx in enumerate(bent_xs):
            box_z(
                f"CovBridge_PortalPost_{stag}_{b_i}",
                0.26,
                0.26,
                -0.56,
                4.78,
                x=bx,
                y=wy,
                material=pal["larch_dark"] if b_i in (0, 4) else pal["larch_heavy"],
                parent=root,
                bevel=0.014,
            )
            # Longitudinal carved knee-braces in the XZ wall plane (strictly at y = +/- 2.12 m!)
            if b_i > 0:
                make_strut(
                    f"CovBridge_WallKneeL_{stag}_{b_i}",
                    (bx, wy, 3.72),
                    (bx - 0.92, wy, 4.66),
                    0.16,
                    0.16,
                    pal["spruce_warm"],
                    root,
                    bevel=0.01,
                )
            if b_i < len(bent_xs) - 1:
                make_strut(
                    f"CovBridge_WallKneeR_{stag}_{b_i}",
                    (bx, wy, 3.72),
                    (bx + 0.92, wy, 4.66),
                    0.16,
                    0.16,
                    pal["spruce_warm"],
                    root,
                    bevel=0.01,
                )

        # Top eaves wall plate beam (14.0 m long, z = 4.64 .. 4.88 m)
        box_z(f"CovBridge_EavesPlate_{stag}", 14.00, 0.26, z_tie_bot, z_tie_top, x=0.0, y=wy, material=pal["larch_dark"], parent=root, bevel=0.012)

        # Low slatted larch side parapet wall (z = -0.24 .. +1.12 m at |y| = 2.12..2.26 m; open above z = 1.12 m!)
        box_z(f"CovBridge_SideRailCap_{stag}", 14.00, 0.20, 1.04, 1.14, x=0.0, y=wy, material=pal["spruce_warm"], parent=root, bevel=0.01)
        box_z(f"CovBridge_SideSillBeam_{stag}", 14.00, 0.22, -0.28, -0.10, x=0.0, y=wy, material=pal["larch_dark"], parent=root, bevel=0.01)
        # Vertical rustic Swiss timber parapet slats along y = +/- 2.22 m
        for sl_i in range(36):
            sl_x = -6.80 + sl_i * (13.60 / 35.0)
            box_z(
                f"CovBridge_ParapetSlat_{stag}_{sl_i:02d}",
                0.18,
                0.045,
                -0.12,
                1.04,
                x=sl_x,
                y=wy + sy * 0.11,
                material=pal["spruce_warm"] if sl_i % 2 == 0 else pal["larch_heavy"],
                parent=root,
                bevel=0.005,
            )

    # 3C. Overhead king-post roof trusses (all members strictly at z >= 4.64 m!) & shingled roof
    z_ridge = 6.12
    overhang_y = 0.68
    roof_hy = post_y + overhang_y  # 2.80 m half-width
    z_eaves = 4.56  # Only at outer eaves |y| = 2.80 m; at |y| <= 1.85 m roof underside is > 5.05 m!

    for b_i, bx in enumerate(bent_xs):
        # Main horizontal tie beam spanning y = -2.24 .. +2.24 at z = 4.64 .. 4.88 m (> 4.55 m clear headroom!)
        box_z(f"CovBridge_OverheadTie_{b_i}", 0.24, post_y * 2.12, z_tie_bot, z_tie_top, x=bx, y=0.0, material=pal["larch_heavy"], parent=root, bevel=0.012)
        # Central king post (z = 4.86 .. 6.04 m) & diagonal king-post struts
        box_z(f"CovBridge_KingPost_{b_i}", 0.20, 0.20, 4.86, z_ridge - 0.06, x=bx, y=0.0, material=pal["larch_dark"], parent=root, bevel=0.01)
        for sy, stag in ((-1.0, "L"), (1.0, "R")):
            make_strut(
                f"CovBridge_PrincipalRafter_{b_i}_{stag}",
                (bx, sy * roof_hy, z_eaves),
                (bx, 0.0, z_ridge),
                0.18,
                0.20,
                pal["larch_heavy"],
                root,
                bevel=0.01,
            )
            make_strut(
                f"CovBridge_KingBrace_{b_i}_{stag}",
                (bx, 0.0, 4.92),
                (bx, sy * 1.15, 5.48),
                0.13,
                0.13,
                pal["spruce_warm"],
                root,
                bevel=0.008,
            )
            # Outer corner brace strictly outside |y| >= 1.88 m and z >= 4.20 m:
            make_strut(
                f"CovBridge_OuterHaunch_{b_i}_{stag}",
                (bx, sy * post_y, 4.18),
                (bx, sy * 1.89, 4.66),
                0.12,
                0.12,
                pal["spruce_warm"],
                root,
                bevel=0.008,
            )

    # Ridge beam & purlins (14.0 m exact modular length)
    box_z("CovBridge_RidgeBeam", 14.00, 0.20, z_ridge - 0.14, z_ridge + 0.04, x=0.0, y=0.0, material=pal["larch_dark"], parent=root, bevel=0.01)
    for sy, stag in ((-1.0, "L"), (1.0, "R")):
        box_z(f"CovBridge_MidPurlin_{stag}", 14.00, 0.16, 5.26, 5.42, x=0.0, y=sy * 1.18, material=pal["larch_heavy"], parent=root, bevel=0.008)

    # Pitched Alpine larch shingled roof slabs (two thick sloped roof planes + ridge cap)
    slope_angle = math.atan2(z_ridge - z_eaves, roof_hy)
    slope_len = math.hypot(roof_hy, z_ridge - z_eaves)
    for sy, stag in ((-1.0, "L"), (1.0, "R")):
        core.make_box(
            f"CovBridge_ShingleSlope_{stag}",
            size=(14.00, slope_len + 0.08, 0.13),
            location=(0.0, sy * (roof_hy * 0.5), 0.5 * (z_eaves + z_ridge) + 0.11),
            rotation=(-sy * slope_angle, 0.0, 0.0),
            material=pal["shingle_roof"],
            parent=root,
            bevel=0.012,
        )
        # Layered horizontal shingle batten strips for crisp Alpine roof texture
        for st_i in range(4):
            frac = 0.18 + st_i * 0.22
            ry = sy * roof_hy * frac
            rz = z_ridge - frac * (z_ridge - z_eaves) + 0.18
            core.make_box(
                f"CovBridge_ShingleCourse_{stag}_{st_i}",
                size=(14.00, 0.26, 0.035),
                location=(0.0, ry, rz),
                rotation=(-sy * slope_angle, 0.0, 0.0),
                material=pal["larch_dark"] if st_i % 2 == 0 else pal["shingle_roof"],
                parent=root,
                bevel=0.004,
            )

    box_z("CovBridge_RidgeCap", 14.00, 0.34, z_ridge + 0.10, z_ridge + 0.22, x=0.0, y=0.0, material=pal["larch_dark"], parent=root, bevel=0.014)

    # Traditional Swiss gabled portal timber fascia boards at both ends (strictly z >= 4.66 m!)
    for end_i, gx in enumerate((-6.92, 6.92)):
        gable_yz = [
            (-post_y, 4.66),
            (post_y, 4.66),
            (0.0, z_ridge + 0.04),
        ]
        make_extruded_x_polygon(
            f"CovBridge_PortalGable_{end_i}",
            gable_yz,
            gx - 0.06,
            gx + 0.06,
            pal["spruce_warm"],
            root,
            bevel=0.008,
        )

    return root


# ---------------------------------------------------------------------------
# 4. tunnel_portal_stone (Carved granite horseshoe portal x=0 + 10m bore x=0..10)
# ---------------------------------------------------------------------------

def build_tunnel_portal_stone() -> bpy.types.Object:
    core.reset_scene()
    pal = build_palette()
    root = core.create_empty("tunnel_portal_stone")

    granites = (pal["granite_light"], pal["granite_mid"], pal["granite_dark"])

    # Horseshoe opening geometry (clear base width = 3.90 m [y = +/-1.95], clear crown height = 4.65 m):
    #   Center at (y = 0, z_c = 2.60 m), R_in = 2.05 m -> z_crown = 2.60 + 2.05 = 4.65 m!
    #   Arc sweeps from alpha_start = -18.0 deg (y = +1.95, z = 1.966) through +90 deg to +198.0 deg (y = -1.95, z = 1.966).
    z_c = 2.60
    r_in = 2.05
    r_out = 2.82
    a_start = math.radians(-18.0)
    a_end = math.radians(198.0)
    z_spring_jamb = z_c + r_in * math.sin(a_start)  # ~1.966 m

    # 4A. Horseshoe radial bevelled granite voussoir arch ring at portal face (x = -0.28 .. +0.72)
    num_v = 23
    key_idx = num_v // 2
    for i in range(num_v):
        t0 = a_start + (a_end - a_start) * (i / num_v) + 0.004
        t1 = a_start + (a_end - a_start) * ((i + 1) / num_v) - 0.004
        is_key = i == key_idx
        ro = r_out + (0.34 if is_key else ((i % 2) * 0.06))
        ri = r_in + (0.0 if not is_key else -0.02)
        x_front = -0.38 if is_key else -0.26
        yz_pts = [
            (ri * math.cos(t0), z_c + ri * math.sin(t0)),
            (ro * math.cos(t0), z_c + ro * math.sin(t0)),
            (ro * math.cos(t1), z_c + ro * math.sin(t1)),
            (ri * math.cos(t1), z_c + ri * math.sin(t1)),
        ]
        make_extruded_x_polygon(
            "Tunnel_Keystone" if is_key else f"Tunnel_Voussoir_{i:02d}",
            yz_pts,
            x_front,
            0.75,
            pal["granite_light"] if is_key else granites[i % 3],
            root,
            bevel=0.022,
        )

    # Lower rusticated granite jamb piers below the horseshoe springing (z = -0.48 .. 1.97 m, |y| = 1.95 .. 2.82 m)
    for sy, stag in ((-1.0, "L"), (1.0, "R")):
        for c_i in range(5):
            jz0 = -0.48 + c_i * ((z_spring_jamb + 0.48) / 5.0)
            jz1 = -0.48 + (c_i + 1) * ((z_spring_jamb + 0.48) / 5.0) - 0.015
            y_in_j = sy * 1.95
            y_out_j = sy * (2.82 + (c_i % 2) * 0.06)
            ya, yb = min(y_in_j, y_out_j), max(y_in_j, y_out_j)
            make_frustum_box(
                f"Tunnel_JambBlock_{stag}_{c_i}",
                (-0.26, 0.75, ya, yb),
                (-0.26, 0.75, ya, yb),
                jz0,
                jz1,
                granites[c_i % 3],
                root,
                bevel=0.02,
            )

    # 4B. Portal facade spandrel masonry wall around the arch extrados (x = -0.10 .. +1.05, |y| <= 3.15, z <= 6.25)
    z_facade_top = 6.25
    w_half_y = 3.15
    for i in range(num_v):
        t0 = a_start + (a_end - a_start) * (i / num_v)
        t1 = a_start + (a_end - a_start) * ((i + 1) / num_v)
        y0, z0 = r_out * math.cos(t0), z_c + r_out * math.sin(t0)
        y1, z1 = r_out * math.cos(t1), z_c + r_out * math.sin(t1)
        # Project radially outward to the rectangular portal boundary (|y| = w_half_y or z = z_facade_top)
        tm = 0.5 * (t0 + t1)
        if abs(math.sin(tm)) >= 0.55 and math.sin(tm) > 0:
            # Project upward to top cornice line
            p_outer_0 = (max(-w_half_y, min(w_half_y, y0 * 1.12)), z_facade_top)
            p_outer_1 = (max(-w_half_y, min(w_half_y, y1 * 1.12)), z_facade_top)
        else:
            side_y = w_half_y if math.cos(tm) >= 0 else -w_half_y
            p_outer_0 = (side_y, min(z_facade_top, max(-0.48, z0)))
            p_outer_1 = (side_y, min(z_facade_top, max(-0.48, z1)))
        sp_pts = [(y0, z0), p_outer_0, p_outer_1, (y1, z1)]
        make_extruded_x_polygon(
            f"Tunnel_Spandrel_{i:02d}",
            sp_pts,
            -0.10,
            1.05,
            granites[(i + 1) % 3],
            root,
            bevel=0.014,
        )

    # Side facade masonry columns filling z = -0.48 .. z_facade_top outside the jambs (|y| = 2.80 .. 3.15)
    for sy, stag in ((-1.0, "L"), (1.0, "R")):
        ya, yb = min(sy * 2.76, sy * w_half_y), max(sy * 2.76, sy * w_half_y)
        make_frustum_box(
            f"Tunnel_FacadeSideFill_{stag}",
            (-0.10, 1.05, ya, yb),
            (-0.10, 1.05, ya, yb),
            -0.48,
            z_facade_top,
            pal["granite_mid"],
            root,
            bevel=0.016,
        )
        # Upper corner spandrel triangle fill so the rectangular facade crest is completely solid
        ya_c, yb_c = min(sy * 1.65, sy * w_half_y), max(sy * 1.65, sy * w_half_y)
        make_frustum_box(
            f"Tunnel_FacadeUpperCorner_{stag}",
            (-0.10, 1.05, ya_c, yb_c),
            (-0.10, 1.05, ya_c, yb_c),
            4.85,
            z_facade_top,
            pal["granite_dark"],
            root,
            bevel=0.014,
        )

        # Flanking monumental projecting granite pilasters (y = +/- 2.98 m)
        for p_c in range(7):
            pz0 = -0.48 + p_c * ((z_facade_top + 0.48) / 7.0)
            pz1 = -0.48 + (p_c + 1) * ((z_facade_top + 0.48) / 7.0) - 0.02
            box_z(
                f"Tunnel_Pilaster_{stag}_{p_c}",
                1.25,
                0.56,
                pz0,
                pz1,
                x=0.32,
                y=sy * 2.98,
                material=granites[p_c % 3],
                parent=root,
                bevel=0.02,
            )

    # Carved granite heritage date plaque above keystone
    core.make_box(
        "Tunnel_HeritagePlaqueFrame",
        size=(0.14, 1.25, 0.52),
        location=(-0.18, 0.0, 5.82),
        material=pal["granite_light"],
        parent=root,
        bevel=0.02,
    )
    core.make_box(
        "Tunnel_HeritagePlaqueInset",
        size=(0.08, 0.98, 0.34),
        location=(-0.23, 0.0, 5.82),
        material=pal["wrought_iron"],
        parent=root,
        bevel=0.01,
    )

    # 4C. Moulded cornice & crenellated stone coping along top crest (z = 6.22 .. 7.08 m)
    box_z("Tunnel_TopCornice", 1.46, 6.72, 6.22, 6.52, x=0.32, y=0.0, material=pal["granite_light"], parent=root, bevel=0.02)
    # Continuous low parapet base + 7 castellated granite merlons (crenellated stone coping)
    box_z("Tunnel_CrenelBase", 1.18, 6.50, 6.52, 6.72, x=0.30, y=0.0, material=pal["granite_mid"], parent=root, bevel=0.016)
    for m_i in range(7):
        my = -2.76 + m_i * 0.92
        box_z(
            f"Tunnel_CrenelMerlon_{m_i}",
            1.24,
            0.54,
            6.72,
            7.08,
            x=0.30,
            y=my,
            material=pal["granite_light"] if m_i % 2 == 0 else pal["granite_dark"],
            parent=root,
            bevel=0.02,
        )

    # 4D. Battered stone wing retaining walls extending out to y = +/- 4.50 m
    for sy, stag in ((-1.0, "L"), (1.0, "R")):
        # 3 stepped & forward-battered granite retaining tiers reaching exact |y| = 4.50 m
        wing_tiers = [
            (3.12, 3.62, 5.35, -0.72, -0.22),
            (3.58, 4.08, 4.10, -0.92, -0.30),
            (4.04, 4.50, 2.85, -1.10, -0.38),
        ]
        for w_i, (ya_abs, yb_abs, z_top_w, x_bot_front, x_top_front) in enumerate(wing_tiers):
            ya, yb = min(sy * ya_abs, sy * yb_abs), max(sy * ya_abs, sy * yb_abs)
            make_frustum_box(
                f"Tunnel_WingWall_{stag}_{w_i}",
                (x_bot_front, 0.95, ya, yb),
                (x_top_front, 0.95, ya, yb),
                -0.48,
                z_top_w,
                granites[w_i % 3],
                root,
                bevel=0.022,
            )
            # Bevelled granite wing coping cap stone
            make_frustum_box(
                f"Tunnel_WingCoping_{stag}_{w_i}",
                (x_top_front - 0.08, 1.00, ya - 0.04, yb + 0.04),
                (x_top_front - 0.08, 1.00, ya - 0.04, yb + 0.04),
                z_top_w,
                z_top_w + 0.20,
                pal["granite_light"],
                root,
                bevel=0.018,
            )

    # 4E. 10.0 m deep pitch-black interior tunnel bore (x = 0.00 .. +10.00 m)
    # Outer dark granite rock shell + pitch-black matte inner horseshoe vault liner
    bore_segs = 18
    for i in range(bore_segs):
        t0 = a_start + (a_end - a_start) * (i / bore_segs)
        t1 = a_start + (a_end - a_start) * ((i + 1) / bore_segs)
        # Pitch-black inner liner ring (r = 2.06 .. 2.22)
        liner_pts = [
            (2.06 * math.cos(t0), z_c + 2.06 * math.sin(t0)),
            (2.22 * math.cos(t0), z_c + 2.22 * math.sin(t0)),
            (2.22 * math.cos(t1), z_c + 2.22 * math.sin(t1)),
            (2.06 * math.cos(t1), z_c + 2.06 * math.sin(t1)),
        ]
        make_extruded_x_polygon(f"Tunnel_BlackVault_{i:02d}", liner_pts, 0.35, 10.00, pal["tunnel_black"], root, bevel=0.0)
        # Outer dark granite mountain barrel shell (r = 2.22 .. 2.74)
        shell_pts = [
            (2.22 * math.cos(t0), z_c + 2.22 * math.sin(t0)),
            (2.74 * math.cos(t0), z_c + 2.74 * math.sin(t0)),
            (2.74 * math.cos(t1), z_c + 2.74 * math.sin(t1)),
            (2.22 * math.cos(t1), z_c + 2.22 * math.sin(t1)),
        ]
        make_extruded_x_polygon(f"Tunnel_OuterBarrel_{i:02d}", shell_pts, 0.72, 10.00, pal["granite_dark"], root, bevel=0.0)

    # Lower side tunnel bore walls (z = -0.48 .. 1.98 m, |y| = 1.96 .. 2.74 m, x = 0.35 .. 10.00 m)
    for sy, stag in ((-1.0, "L"), (1.0, "R")):
        ya_in, yb_in = min(sy * 1.96, sy * 2.18), max(sy * 1.96, sy * 2.18)
        make_frustum_box(
            f"Tunnel_BlackSideWall_{stag}",
            (0.35, 10.00, ya_in, yb_in),
            (0.35, 10.00, ya_in, yb_in),
            -0.48,
            2.02,
            pal["tunnel_black"],
            root,
            bevel=0.0,
        )
        ya_sh, yb_sh = min(sy * 2.18, sy * 2.74), max(sy * 2.18, sy * 2.74)
        make_frustum_box(
            f"Tunnel_OuterSideShell_{stag}",
            (0.72, 10.00, ya_sh, yb_sh),
            (0.72, 10.00, ya_sh, yb_sh),
            -0.48,
            2.02,
            pal["granite_dark"],
            root,
            bevel=0.0,
        )

    # Pitch-black rear abyss occlusion curtain at x = 9.88 .. 10.00 m + pitch-black sub-floor slab
    box_z("Tunnel_AbyssEndWall", 0.12, 4.50, -0.46, 4.95, x=9.94, y=0.0, material=pal["tunnel_black"], parent=root, bevel=0.0)
    box_z("Tunnel_BoreSubFloor", 10.00, 4.60, -0.48, -0.43, x=5.00, y=0.0, material=pal["tunnel_black"], parent=root, bevel=0.0)

    # Continuous ballasted rail track inside the 10.0 m bore (x = 0.00 .. +10.00 m, rail top exact z = 0.000)
    build_ballasted_track_bed(
        prefix="TunnelTrack",
        x0=0.00,
        x1=10.00,
        num_sleepers=17,
        z_ballast_bot=-0.45,
        bot_half_y=1.78,
        top_half_y=1.22,
        parent=root,
        pal=pal,
        add_shoulder_stones=False,
    )
    return root


# ---------------------------------------------------------------------------
# 6. signal_semaphore (Swiss lattice-mast semaphore post, z = 0.0 .. 5.8 m)
# ---------------------------------------------------------------------------

def build_signal_semaphore() -> bpy.types.Object:
    core.reset_scene()
    pal = build_palette()
    root = core.create_empty("signal_semaphore")

    # 6A. Concrete & bolted cast-iron foundation plinth grounded at EXACT z = 0.000 m
    make_frustum_box(
        "Signal_ConcretePlinth",
        (-0.34, 0.34, -0.34, 0.34),
        (-0.28, 0.28, -0.28, 0.28),
        0.00,
        0.28,
        pal["concrete_base"],
        root,
        bevel=0.0,
    )
    box_z("Signal_BaseCastFlange", 0.44, 0.44, 0.28, 0.36, x=0.0, y=0.0, material=pal["wrought_iron"], parent=root, bevel=0.008)
    for bx in (-0.17, 0.17):
        for by in (-0.17, 0.17):
            box_z(f"Signal_AnchorBolt_{1 if bx>0 else 0}_{1 if by>0 else 0}", 0.04, 0.04, 0.36, 0.41, x=bx, y=by, material=pal["galv_steel"], parent=root, bevel=0.004)

    # 6B. Tapered 4-corner riveted steel lattice mast (z = 0.36 .. 5.48 m) + finial spire to exact z = 5.800 m
    z_m0, z_m1 = 0.36, 5.48
    hw0, hw1 = 0.16, 0.095

    def _mast_hw(z_val: float) -> float:
        t = (z_val - z_m0) / (z_m1 - z_m0)
        return hw0 + t * (hw1 - hw0)

    for sx, xtag in ((-1.0, "B"), (1.0, "F")):
        for sy, ytag in ((-1.0, "L"), (1.0, "R")):
            make_strut(
                f"Signal_MastCorner_{xtag}{ytag}",
                (sx * hw0, sy * hw0, z_m0),
                (sx * hw1, sy * hw1, z_m1),
                0.036,
                0.036,
                pal["mast_grey"],
                root,
                bevel=0.003,
            )

    # 13 tiers of crisp diagonal X-lattice lacing bars on all 4 mast faces
    n_tiers = 13
    for t_i in range(n_tiers):
        za = z_m0 + (z_m1 - z_m0) * (t_i / n_tiers)
        zb = z_m0 + (z_m1 - z_m0) * ((t_i + 1) / n_tiers)
        ha, hb = _mast_hw(za), _mast_hw(zb)
        for s_face, ftag in ((-1.0, "N"), (1.0, "P")):
            # +/-X faces
            make_strut(f"Signal_LatX_{ftag}_{t_i}_A", (s_face * ha, -ha, za), (s_face * hb, hb, zb), 0.018, 0.012, pal["oxide_steel_light"], root, bevel=0.001)
            make_strut(f"Signal_LatX_{ftag}_{t_i}_B", (s_face * ha, ha, za), (s_face * hb, -hb, zb), 0.018, 0.012, pal["oxide_steel_light"], root, bevel=0.001)
            # +/-Y faces
            make_strut(f"Signal_LatY_{ftag}_{t_i}_A", (-ha, s_face * ha, za), (hb, s_face * hb, zb), 0.018, 0.012, pal["oxide_steel_light"], root, bevel=0.001)
            make_strut(f"Signal_LatY_{ftag}_{t_i}_B", (ha, s_face * ha, za), (-hb, s_face * hb, zb), 0.018, 0.012, pal["oxide_steel_light"], root, bevel=0.001)

    # Mast cap collar & pointed finial reaching EXACT z = 5.800 m
    box_z("Signal_MastTopCap", 0.24, 0.24, 5.46, 5.54, x=0.0, y=0.0, material=pal["wrought_iron"], parent=root, bevel=0.006)
    core.make_cone(
        "Signal_FinialSpire",
        radius1=0.075,
        radius2=0.006,
        depth=0.26,
        vertices=12,
        location=(0.0, 0.0, 5.67),  # 5.67 + 0.13 = exact 5.800 m!
        material=pal["wrought_iron"],
        parent=root,
    )

    # 6C. Back maintenance ladder (-X face) & upper inspection platform
    lad_x = -0.22
    for sy, stag in ((-0.13, "L"), (0.13, "R")):
        box_z(f"Signal_LadderRail_{stag}", 0.016, 0.036, 0.34, 4.92, x=lad_x, y=sy, material=pal["wrought_iron"], parent=root, bevel=0.002)
    for r_i in range(16):
        rz = 0.56 + r_i * 0.275
        core.make_cylinder(
            f"Signal_LadderRung_{r_i:02d}",
            radius=0.011,
            depth=0.26,
            vertices=8,
            location=(lad_x, 0.0, rz),
            rotation=(math.pi * 0.5, 0.0, 0.0),
            material=pal["wrought_iron"],
            parent=root,
            bevel=0.0,
        )
    # Maintenance platform grating & safety handrail hoop at z = 4.35 .. 5.00 m
    box_z("Signal_MaintPlatform", 0.44, 0.52, 4.34, 4.39, x=-0.26, y=0.0, material=pal["oxide_steel"], parent=root, bevel=0.004)
    for hy, htag in ((-0.24, "L"), (0.24, "R")):
        box_z(f"Signal_PlatPost_{htag}", 0.025, 0.025, 4.39, 5.02, x=-0.45, y=hy, material=pal["wrought_iron"], parent=root, bevel=0.002)
    box_z("Signal_PlatBackBar", 0.025, 0.50, 4.99, 5.02, x=-0.45, y=0.0, material=pal["wrought_iron"], parent=root, bevel=0.002)

    # Base counterweight mechanism & vertical operating pull-rod
    make_strut("Signal_CounterweightArm", (0.04, 0.20, 0.72), (0.36, 0.20, 0.52), 0.03, 0.045, pal["wrought_iron"], root)
    core.make_cylinder("Signal_CounterweightDisc", 0.11, 0.08, vertices=14, location=(0.38, 0.20, 0.51), rotation=(math.pi * 0.5, 0.0, 0.0), material=pal["wrought_iron"], parent=root)
    core.make_cylinder("Signal_OperatingRod", 0.010, 4.45, vertices=8, location=(0.06, 0.14, 2.92), material=pal["galv_steel"], parent=root, bevel=0.0)

    # 6D. Red/white Swiss semaphore blade (z_pivot = 4.82 m, angled at 24 deg proceed aspect toward +Y)
    pivot_x, pivot_y, pivot_z = 0.13, 0.06, 4.82
    blade_pivot = core.create_empty("Signal_BladePivot", location=(pivot_x, pivot_y, pivot_z), parent=root)
    blade_pivot.rotation_euler = Euler((math.radians(24.0), 0.0, 0.0), "XYZ")

    core.make_cylinder("Signal_PivotHub", 0.085, 0.09, vertices=14, location=(0.0, 0.0, 0.0), rotation=(0.0, math.pi * 0.5, 0.0), material=pal["wrought_iron"], parent=blade_pivot)
    # Main red enamelled semaphore arm + crisp white band + Swiss rounded red/white paddle disc tip
    core.make_box("Signal_ArmRedBody", size=(0.024, 1.16, 0.22), location=(0.02, 0.62, 0.0), material=pal["semaphore_red"], parent=blade_pivot, bevel=0.003)
    core.make_box("Signal_ArmWhiteBand1", size=(0.028, 0.20, 0.224), location=(0.02, 0.42, 0.0), material=pal["semaphore_white"], parent=blade_pivot, bevel=0.002)
    core.make_box("Signal_ArmWhiteBorder", size=(0.026, 1.18, 0.032), location=(0.02, 0.62, 0.10), material=pal["semaphore_white"], parent=blade_pivot, bevel=0.002)
    core.make_box("Signal_ArmWhiteBorderBot", size=(0.026, 1.18, 0.032), location=(0.02, 0.62, -0.10), material=pal["semaphore_white"], parent=blade_pivot, bevel=0.002)
    core.make_cylinder("Signal_TipDiscRed", 0.21, 0.026, vertices=18, location=(0.02, 1.24, 0.0), rotation=(0.0, math.pi * 0.5, 0.0), material=pal["semaphore_red"], parent=blade_pivot)
    core.make_cylinder("Signal_TipRingWhite", 0.15, 0.030, vertices=18, location=(0.02, 1.24, 0.0), rotation=(0.0, math.pi * 0.5, 0.0), material=pal["semaphore_white"], parent=blade_pivot)
    core.make_cylinder("Signal_TipCoreRed", 0.09, 0.034, vertices=16, location=(0.02, 1.24, 0.0), rotation=(0.0, math.pi * 0.5, 0.0), material=pal["semaphore_red"], parent=blade_pivot)

    # 6E. Dual glowing emerald green & warm amber signal lamps (+X train-facing side with sun hoods)
    for lz, lmat, ltag in ((4.80, pal["lamp_green"], "Green"), (4.36, pal["lamp_amber"], "Amber")):
        core.make_box(f"Signal_LampBox_{ltag}", size=(0.20, 0.19, 0.22), location=(0.18, -0.06, lz), material=pal["wrought_iron"], parent=root, bevel=0.01)
        # Sun visor hood
        core.make_cylinder(
            f"Signal_LampVisor_{ltag}",
            radius=0.095,
            depth=0.14,
            vertices=14,
            location=(0.30, -0.06, lz + 0.02),
            rotation=(0.0, math.pi * 0.5, 0.0),
            material=pal["wrought_iron"],
            parent=root,
            bevel=0.004,
        )
        # Glowing emissive glass lens
        core.make_cylinder(
            f"Signal_LampLens_{ltag}",
            radius=0.078,
            depth=0.05,
            vertices=16,
            location=(0.28, -0.06, lz),
            rotation=(0.0, math.pi * 0.5, 0.0),
            material=lmat,
            parent=root,
            bevel=0.006,
            smooth=True,
        )

    return root


# ---------------------------------------------------------------------------
# 7. catenary_pole_wood (Weathered timber telegraph pole, z = 0.0 .. 6.2 m)
# ---------------------------------------------------------------------------

def build_catenary_pole_wood() -> bpy.types.Object:
    core.reset_scene()
    pal = build_palette()
    root = core.create_empty("catenary_pole_wood")

    # 7A. Creosote base boot & steel clamping bands grounded at EXACT z = 0.000 m
    make_frustum_box(
        "Pole_GroundStoneCollar",
        (-0.22, 0.22, -0.22, 0.22),
        (-0.19, 0.19, -0.19, 0.19),
        0.00,
        0.16,
        pal["granite_dark"],
        root,
        bevel=0.0,
    )
    core.make_cone(
        "Pole_CreosoteBaseSleeve",
        radius1=0.155,
        radius2=0.145,
        depth=0.70,
        vertices=16,
        location=(0.0, 0.0, 0.35),
        material=pal["oak_sleeper"],
        parent=root,
    )
    # Main tapered weathered larch timber pole shaft (z = 0.65 .. 6.06 m)
    core.make_cone(
        "Pole_TimberShaft",
        radius1=0.144,
        radius2=0.096,
        depth=5.41,
        vertices=16,
        location=(0.0, 0.0, 3.355),
        material=pal["larch_heavy"],
        parent=root,
    )
    # Galvanized clamping bands & conical zinc weather cap reaching EXACT z = 6.200 m
    for bz_i, bz in enumerate((0.28, 0.64, 4.72, 6.02)):
        r_b = 0.156 if bz < 1.0 else 0.106
        core.make_cylinder(
            f"Pole_SteelBand_{bz_i}",
            radius=r_b,
            depth=0.045,
            vertices=16,
            location=(0.0, 0.0, bz),
            material=pal["galv_steel"],
            parent=root,
            bevel=0.003,
        )
    core.make_cone(
        "Pole_ZincRainCap",
        radius1=0.125,
        radius2=0.005,
        depth=0.14,
        vertices=16,
        location=(0.0, 0.0, 6.13),  # 6.13 + 0.07 = exact 6.200 m!
        material=pal["galv_steel"],
        parent=root,
    )

    # Alternating forged iron lineman climbing foot-pegs
    for p_i in range(11):
        pz = 1.25 + p_i * 0.34
        side = -1.0 if p_i % 2 == 0 else 1.0
        core.make_box(
            f"Pole_ClimbStep_{p_i:02d}",
            size=(0.022, 0.15, 0.022),
            location=(0.0, side * 0.175, pz),
            material=pal["wrought_iron"],
            parent=root,
            bevel=0.003,
        )
        core.make_box(
            f"Pole_ClimbTip_{p_i:02d}",
            size=(0.022, 0.022, 0.048),
            location=(0.0, side * 0.24, pz + 0.018),
            material=pal["wrought_iron"],
            parent=root,
            bevel=0.003,
        )

    # 7B. Dual wooden cross-arms + flat-iron diagonal V-braces + 8 white ceramic petticoat insulators
    cross_arms = [
        ("Lower", 4.96, 1.92, (-0.82, -0.36, 0.36, 0.82)),
        ("Upper", 5.64, 1.54, (-0.64, -0.26, 0.26, 0.64)),
    ]
    for tag, arm_z, arm_span, pin_ys in cross_arms:
        # Chamfered timber cross-arm mounted on +X side of pole
        core.make_box(
            f"Pole_CrossArm_{tag}",
            size=(0.105, arm_span, 0.115),
            location=(0.135, 0.0, arm_z),
            material=pal["spruce_warm"] if tag == "Upper" else pal["larch_dark"],
            parent=root,
            bevel=0.012,
        )
        # Galvanized through-bolt & clamping plate
        core.make_box(
            f"Pole_ArmClamp_{tag}",
            size=(0.30, 0.16, 0.14),
            location=(0.03, 0.0, arm_z),
            material=pal["galv_steel"],
            parent=root,
            bevel=0.005,
        )
        # Diagonal galvanized steel V-braces
        for sy, stag in ((-1.0, "L"), (1.0, "R")):
            make_strut(
                f"Pole_ArmVBrace_{tag}_{stag}",
                (0.11, 0.0, arm_z - 0.44),
                (0.135, sy * (arm_span * 0.34), arm_z - 0.03),
                0.012,
                0.034,
                pal["galv_steel"],
                root,
                bevel=0.002,
            )

        # 4 turned white glazed ceramic petticoat insulators on each cross-arm
        for ins_i, iy in enumerate(pin_ys):
            ix = 0.135
            # Galvanized steel spindle pin
            core.make_cylinder(
                f"Pole_InsPin_{tag}_{ins_i}",
                radius=0.014,
                depth=0.16,
                vertices=10,
                location=(ix, iy, arm_z + 0.09),
                material=pal["galv_steel"],
                parent=root,
                bevel=0.002,
            )
            # Double-petticoat glazed white porcelain bells + top groove crown
            core.make_cone(
                f"Pole_CeramicSkirtLow_{tag}_{ins_i}",
                radius1=0.056,
                radius2=0.034,
                depth=0.062,
                vertices=16,
                location=(ix, iy, arm_z + 0.125),
                material=pal["ceramic_white"],
                parent=root,
            )
            core.make_cone(
                f"Pole_CeramicSkirtTop_{tag}_{ins_i}",
                radius1=0.050,
                radius2=0.028,
                depth=0.056,
                vertices=16,
                location=(ix, iy, arm_z + 0.168),
                material=pal["ceramic_white"],
                parent=root,
            )
            core.make_cylinder(
                f"Pole_CeramicCrown_{tag}_{ins_i}",
                radius=0.028,
                depth=0.036,
                vertices=16,
                location=(ix, iy, arm_z + 0.205),
                material=pal["ceramic_white"],
                parent=root,
                bevel=0.006,
                smooth=True,
            )
            # Copper tie-wire collar & short conductor stub along +X/-X track axis
            core.make_cylinder(
                f"Pole_CopperCollar_{tag}_{ins_i}",
                radius=0.031,
                depth=0.012,
                vertices=14,
                location=(ix, iy, arm_z + 0.194),
                material=pal["copper_wire"],
                parent=root,
                bevel=0.002,
            )
            core.make_cylinder(
                f"Pole_WireStub_{tag}_{ins_i}",
                radius=0.0055,
                depth=0.34,
                vertices=8,
                location=(ix, iy + 0.028, arm_z + 0.194),
                rotation=(0.0, math.pi * 0.5, 0.0),
                material=pal["copper_wire"],
                parent=root,
                bevel=0.0,
            )

    return root


# ---------------------------------------------------------------------------
# Registry & CLI Entrypoint
# ---------------------------------------------------------------------------

INFRA_BUILDERS = [
    ("viaduct_arch_span", build_viaduct_arch_span),
    ("bridge_truss_steel", build_bridge_truss_steel),
    ("bridge_covered_timber", build_bridge_covered_timber),
    ("tunnel_portal_stone", build_tunnel_portal_stone),
    ("track_segment_6m", build_track_segment_6m),
    ("signal_semaphore", build_signal_semaphore),
    ("catenary_pole_wood", build_catenary_pole_wood),
]


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Build 7 Swiss Alpine Railway Infrastructure 3D assets.")
    default_out = Path(__file__).resolve().parents[1]
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(default_out),
        help="Output models directory (contains glb/ and blend/).",
    )
    parser.add_argument("--only", type=str, default="", help="Optional single asset slug to build.")
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    glb_dir = out_dir / "glb"
    blend_dir = out_dir / "blend"

    results = []
    for slug, fn in INFRA_BUILDERS:
        if args.only and slug != args.only:
            continue
        root = fn()
        bbox_min, bbox_max = compute_bounds(root)
        meta = core.export_asset(
            root_obj=root,
            glb_path=glb_dir / f"{slug}.glb",
            blend_path=blend_dir / f"{slug}.blend",
        )
        meta["slug"] = slug
        meta["bbox_min"] = bbox_min
        meta["bbox_max"] = bbox_max
        meta["dimensions_m"] = [round(bbox_max[i] - bbox_min[i], 3) for i in range(3)]
        results.append(meta)

    if not results:
        raise SystemExit(f"Unknown --only slug '{args.only}'. Valid: {[s for s, _ in INFRA_BUILDERS]}")

    print(json.dumps({"pack": "viaduct_track_infrastructure", "count": len(results), "assets": results}, indent=2))


if __name__ == "__main__":
    main()
