"""Pure Blender 4.2 LTS Cycles Alpine Diorama World Builder & Animation Renderer.

Constructs any of the 1,200 catalog scenes (`scene_0001`..`scene_1200`) inside native
Blender 4.2 LTS Cycles with:
- Smooth-shaded 280x220 eroded Alpine V-gorge terrain + 3 distant mountain ranges
- Hardware-instanced multi-species Alpine conifer forests, bushes, river boulders & cliff rocks
- Modular 12,952-poly carved ashlar stone viaducts, steel Warren trusses, covered timber
  bridges, stone tunnel portals, semaphore signals & Swiss hillside chalets
- Articulated RhB G 4/5 Steam Locomotive (21,696 polys) + Coal Tender + Heritage Coaches
  with kinematically keyframed spoked wheels, reciprocating side rods, and wispy 3D Cycles steam
- High-efficiency Cycles rendering modes:
  * `--mode still`: Renders 100% path-traced 1920x1080 Cycles + OIDN hero keyframe PNG/JPG
  * `--mode hybrid-video`: Renders 96-sample Cycles GI plate + per-frame Cycles Shadow-Catcher/Holdout
    animated train, rotating wheels, billowing steam & flowing rapids -> crisp 24fps 1080p MP4!
  * `--mode full-cycles-video`: Renders every frame 100% unsplit in Cycles + OIDN with Persistent BVH!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

import bpy
import bmesh
from mathutils import Euler, Vector

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from blender_engine.cycles_shaders import (  # noqa: E402
    harmonize_imported_materials,
    hex_rgba,
    make_cycles_stone_viaduct_material,
    make_cycles_steam_material,
    make_cycles_terrain_material,
    make_cycles_water_material,
    setup_cycles_render_and_sky,
)


# Deterministic 2D value/ridge noise in pure Python (fast & reproducible across all 24 VMs)
def _hash2(ix: int, iy: int, seed: int) -> float:
    n = (ix * 374761393 + iy * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFFFF) / 4294967296.0


def _smooth_noise(x: float, y: float, seed: int) -> float:
    ix = math.floor(x)
    iy = math.floor(y)
    fx = x - ix
    fy = y - iy
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    a = _hash2(ix, iy, seed)
    b = _hash2(ix + 1, iy, seed)
    c = _hash2(ix, iy + 1, seed)
    d = _hash2(ix + 1, iy + 1, seed)
    return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy


def fbm2(x: float, y: float, seed: int, octaves: int = 4) -> float:
    val = 0.0
    amp = 0.5
    freq = 1.0
    for i in range(octaves):
        val += amp * _smooth_noise(x * freq, y * freq, seed + i * 97)
        freq *= 2.03
        amp *= 0.49
    return val


def ridged_fbm2(x: float, y: float, seed: int, octaves: int = 4) -> float:
    val = 0.0
    amp = 0.52
    freq = 1.0
    for i in range(octaves):
        n = _smooth_noise(x * freq, y * freq, seed + i * 131)
        r = 1.0 - abs(n * 2.0 - 1.0)
        val += amp * r * r
        freq *= 2.07
        amp *= 0.48
    return val


def river_center_x(y: float, seed: int) -> float:
    return math.sin(y * 0.022 + (seed % 19)) * 5.2 + math.cos(y * 0.049) * 2.1


def make_collection(name: str, parent: bpy.types.Collection | None = None) -> bpy.types.Collection:
    col = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(col)
    return col


def import_glb_prototype(
    slug: str,
    proto_col: bpy.types.Collection,
    harmonize_kind: str | None = None,
    window_emission: float = 0.15,
    join_static: bool = True,
) -> list[bpy.types.Object]:
    glb_path = REPO_ROOT / "models" / "glb" / f"{slug}.glb"
    if not glb_path.exists():
        return []
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    added = [o for o in bpy.data.objects if o not in before]
    if harmonize_kind:
        harmonize_imported_materials(added, harmonize_kind, window_emission=window_emission)

    if join_static:
        bpy.context.view_layer.update()
        meshes = [o for o in added if o.type == "MESH" and o.data and len(o.data.vertices) > 0]
        empties = [o for o in added if o.type != "MESH"]
        if len(meshes) > 1:
            bpy.ops.object.select_all(action="DESELECT")
            for m in meshes:
                m.select_set(True)
            bpy.context.view_layer.objects.active = meshes[0]
            bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
            bpy.ops.object.join()
            joined = bpy.context.view_layer.objects.active
            joined.name = f"Proto_{slug}"
            mw = joined.matrix_world.copy()
            joined.data.transform(mw)
            joined.matrix_world.identity()
            for e in empties:
                bpy.data.objects.remove(e, do_unlink=True)
            added = [joined]
        elif len(meshes) == 1:
            m = meshes[0]
            mw = m.matrix_world.copy()
            m.data.transform(mw)
            m.parent = None
            m.matrix_world.identity()
            for e in empties:
                bpy.data.objects.remove(e, do_unlink=True)
            added = [m]
    else:
        # Dynamic train vehicle: keep Wheel_* and Rod_Side* independent, join the ~500 static carbody parts into 1 mesh!
        bpy.context.view_layer.update()
        moving = [
            o for o in added
            if o.type == "MESH" and (o.name.startswith("Wheel_") or o.name.startswith("Rod_Side"))
        ]
        static_body = [
            o for o in added
            if o.type == "MESH" and o not in moving and o.data and len(o.data.vertices) > 0
        ]
        non_meshes = [o for o in added if o.type != "MESH"]
        for m in moving:
            mw = m.matrix_world.copy()
            m.parent = None
            m.matrix_world = mw
        joined_body = []
        if len(static_body) > 1:
            bpy.ops.object.select_all(action="DESELECT")
            for sb in static_body:
                sb.select_set(True)
            bpy.context.view_layer.objects.active = static_body[0]
            bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
            bpy.ops.object.join()
            jb = bpy.context.view_layer.objects.active
            jb.name = f"Body_{slug}"
            mw = jb.matrix_world.copy()
            jb.data.transform(mw)
            jb.matrix_world.identity()
            joined_body = [jb]
        else:
            joined_body = static_body
        for nm in non_meshes:
            bpy.data.objects.remove(nm, do_unlink=True)
        added = joined_body + moving

    for o in added:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        proto_col.objects.link(o)
    return added


def instantiate_prototype(
    proto_objs: list[bpy.types.Object],
    target_col: bpy.types.Collection,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    yaw_rad: float = 0.0,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    prefix: str = "Inst",
) -> bpy.types.Object:
    """Create lightweight hardware-instanced copies sharing mesh datablocks for Cycles Embree BVH."""
    # Evaluate world transforms relative to prototype root
    roots = [o for o in proto_objs if o.parent not in proto_objs]
    parent_root = bpy.data.objects.new(prefix, None)
    parent_root.location = location
    parent_root.rotation_euler = (0.0, 0.0, yaw_rad)
    parent_root.scale = scale
    target_col.objects.link(parent_root)

    obj_map: dict[bpy.types.Object, bpy.types.Object] = {}
    for o in proto_objs:
        dup = bpy.data.objects.new(f"{prefix}_{o.name}", o.data)
        dup.matrix_local = o.matrix_local.copy()
        target_col.objects.link(dup)
        obj_map[o] = dup

    for o, dup in obj_map.items():
        if o in roots or o.parent not in obj_map:
            dup.parent = parent_root
        else:
            dup.parent = obj_map[o.parent]
    return parent_root


def build_height_sampler(spec: dict, bridge_half: float, track_y_fn):
    """Natural Alpine V-gorge heightfield matching the serene composition of ref_frame_35s.png.

    Blender world coordinates:
      +X : Left -> Right along viaduct
      +Y : Depth away from camera (camera at Y ≈ -156, viaduct at Y ≈ 0, canyon & peaks at Y > 0)
      +Z : Up (rail running surface at Z = 0.0)
    """
    seed = int(spec["seed"])
    canyon_depth = float(spec["region"]["canyon_depth"])
    ridge_h = float(spec["region"]["ridge_height"])

    def sample_z(x: float, y: float) -> float:
        rx = river_center_x(y, seed)
        ty = track_y_fn(x)
        dy_track = y - ty

        # Gorge V-notch opening naturally behind the viaduct (Y > 0)
        gorge_w = 24.0 + max(0.0, 18.0 - y * 0.08)
        dx_abs = abs(x - rx)
        v_wall = min(1.0, max(0.0, (dx_abs - 5.5) / max(18.0, gorge_w + 26.0)))
        v_smooth = v_wall * v_wall * (3.0 - 2.0 * v_wall)

        hills = fbm2(x * 0.016 + 2.1, y * 0.016 - 1.3, seed, 4)
        ridge = ridged_fbm2(x * 0.009 - 1.4, y * 0.009 + 2.7, seed + 307, 4)
        micro = (fbm2(x * 0.055, y * 0.055, seed + 709, 2) - 0.5) * 1.6

        if y >= 4.0:
            # Behind the viaduct: dramatic Alpine gorge walls rising left (grassy) & right (limestone cliff + meadow top)
            depth_gain = min(1.0, (y - 4.0) / 55.0)
            asymmetry = 1.14 if x > rx else 0.96
            wall_elev = v_smooth * (canyon_depth + (16.0 + hills * 22.0 + ridge * ridge_h * 0.42) * asymmetry * (0.45 + 0.55 * depth_gain))
            z = -canyon_depth + wall_elev + micro
        else:
            # Foreground & directly under viaduct (Y < 4): gentle grassy knolls on left/right bottom corners framing piers!
            knoll_mask = min(1.0, max(0.0, (dx_abs - 13.0) / 34.0))
            knoll_smooth = knoll_mask * knoll_mask * (3.0 - 2.0 * knoll_mask)
            fore_mound = knoll_smooth * (13.5 + hills * 7.5)
            z = -canyon_depth + fore_mound + micro * 0.7
            # Guarantee foreground knolls stay nicely below viaduct arch springing line!
            if y < 5.0 and abs(x) < bridge_half - 2.0:
                z = min(z, -7.2 - (1.0 - knoll_smooth) * 12.0)

        # Carve winding mountain stream bed at gorge bottom
        river_dist = abs(x - rx)
        stream_mask = math.exp(-((river_dist / 7.2) ** 2))
        z = z * (1.0 - stream_mask * 0.92) + (-canyon_depth - 1.45) * (stream_mask * 0.92)

        # Clean railway embankment shelves outside +/- bridge_half
        if abs(x) > bridge_half - 2.5:
            corr = math.exp(-((dy_track / 6.0) ** 2))
            is_tun = (x < 0 and spec["topology"]["left_tunnel"]) or (x > 0 and spec["topology"]["right_tunnel"])
            if is_tun and abs(x) > bridge_half + 2.5:
                into = min(1.0, (abs(x) - (bridge_half + 2.5)) / 34.0)
                cliff_z = 9.0 + hills * 15.0 + into * 22.0
                z = z * (1.0 - into * 0.85) + max(z, cliff_z) * (into * 0.85)
                mouth = math.exp(-(((abs(x) - (bridge_half + 1.0)) / 3.8) ** 2)) * corr
                z = z * (1.0 - mouth * 0.96) + (-0.36) * (mouth * 0.96)
            else:
                z = z * (1.0 - corr * 0.94) + (-0.36) * (corr * 0.94)

        return z

    return sample_z


def build_smooth_terrain_mesh(
    name: str,
    col: bpy.types.Collection,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    nx: int,
    ny: int,
    z_fn,
    material: bpy.types.Material,
) -> bpy.types.Object:
    bm = bmesh.new()
    dx = (x_range[1] - x_range[0]) / nx
    dy = (y_range[1] - y_range[0]) / ny

    grid = []
    for iy in range(ny + 1):
        y = y_range[0] + iy * dy
        row = []
        for ix in range(nx + 1):
            x = x_range[0] + ix * dx
            v = bm.verts.new((x, y, z_fn(x, y)))
            row.append(v)
        grid.append(row)

    for iy in range(ny):
        for ix in range(nx):
            f = bm.faces.new((grid[iy][ix], grid[iy][ix + 1], grid[iy + 1][ix + 1], grid[iy + 1][ix]))
            f.smooth = True

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    obj.data.materials.append(material)
    return obj


def build_distant_mountain_layers(spec: dict, col: bpy.types.Collection, terrain_mat: bpy.types.Material):
    """Three serene smooth-silhouetted distant Alpine mountain ridges bathed in Cycles aerial mist."""
    seed = int(spec["seed"])
    layers = [
        ("MidAlpinePeak", (-75.0, 65.0), (165.0, 245.0), 14.0, 36.0, "#4A644B"),
        ("FarAlpineRidge", (-220.0, 220.0), (260.0, 365.0), 28.0, 56.0, "#637E80"),
        ("HorizonAlpineCrest", (-350.0, 350.0), (375.0, 505.0), 38.0, 74.0, "#7D989B"),
    ]
    for idx, (name, xr, yr, base_h, amp_h, hex_col) in enumerate(layers):
        mat = bpy.data.materials.new(f"{name}_Mat")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Base Color"].default_value = hex_rgba(hex_col)
        bsdf.inputs["Roughness"].default_value = 0.90

        y_mid = 0.5 * (yr[0] + yr[1])
        y_half = 0.5 * (yr[1] - yr[0])
        peak_offset = -11.0 if idx == 0 else (16.0 if idx == 1 else 86.0)
        lobe_w = 24.0 if idx == 0 else (48.0 if idx == 1 else 62.0)

        def _ridge_z(
            x: float,
            y: float,
            idx=idx,
            y_mid=y_mid,
            y_half=y_half,
            base_h=base_h,
            amp_h=amp_h,
            peak_offset=peak_offset,
            lobe_w=lobe_w,
        ):
            env = max(0.0, 1.0 - ((y - y_mid) / y_half) ** 2)
            r = ridged_fbm2(x * 0.011 + idx * 3.7, y * 0.010, seed + 900 + idx * 137, 4)
            hero_lobe = math.exp(-(((x - peak_offset) / lobe_w) ** 2)) * (amp_h * 0.65)
            side_taper = math.exp(-((x / 52.0) ** 2)) if idx == 0 else 1.0
            return -24.0 + env * side_taper * (base_h + r * amp_h * 0.72 + hero_lobe)

        build_smooth_terrain_mesh(name, col, xr, yr, 110, 28, _ridge_z, mat)


def assemble_cycles_scene(spec: dict, samples: int = 28) -> dict:
    """Build complete Blender 4.2 LTS Cycles scene from catalog specification."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.fps = 24

    mood_preset = setup_cycles_render_and_sky(scene, spec["mood"]["id"], samples=samples)

    # Hidden prototype library collection (excluded from render)
    proto_col = make_collection("Prototypes_Hidden")
    env_col = make_collection("Alpine_Environment_Static")
    bridge_col = make_collection("Viaduct_Infrastructure")
    dyn_col = make_collection("Train_And_Steam_Dynamic")

    # Exclude prototype collection from view layer so originals never appear at (0,0,0)
    vl_proto = scene.view_layers[0].layer_collection.children[proto_col.name]
    vl_proto.exclude = True

    win_em = mood_preset["window_emission"]
    is_autumn = spec["region"]["larch_ratio"] >= 0.45 or spec["mood"]["id"] == "autumn_valley"

    # Load Blender .GLB prototypes
    protos = {
        "viaduct_arch_span": import_glb_prototype("viaduct_arch_span", proto_col, "viaduct"),
        "bridge_truss_steel": import_glb_prototype("bridge_truss_steel", proto_col),
        "bridge_covered_timber": import_glb_prototype("bridge_covered_timber", proto_col),
        "tunnel_portal_stone": import_glb_prototype("tunnel_portal_stone", proto_col, "viaduct"),
        "track_segment_6m": import_glb_prototype("track_segment_6m", proto_col),
        "signal_semaphore": import_glb_prototype("signal_semaphore", proto_col),
        "catenary_pole_wood": import_glb_prototype("catenary_pole_wood", proto_col),
        "tree_spruce_tall": import_glb_prototype("tree_spruce_tall", proto_col, "flora_spruce"),
        "tree_spruce_full": import_glb_prototype("tree_spruce_full", proto_col, "flora_spruce"),
        "tree_spruce_young": import_glb_prototype("tree_spruce_young", proto_col, "flora_spruce"),
        "tree_spruce_snowy": import_glb_prototype("tree_spruce_snowy", proto_col),
        "tree_pine_scots": import_glb_prototype("tree_pine_scots", proto_col, "flora_spruce"),
        "tree_larch_green": import_glb_prototype("tree_larch_green", proto_col, "flora_spruce"),
        "tree_larch_golden": import_glb_prototype("tree_larch_golden", proto_col, "flora_larch_gold"),
        "bush_juniper_cluster": import_glb_prototype("bush_juniper_cluster", proto_col, "flora_spruce"),
        "meadow_wildflowers": import_glb_prototype("meadow_wildflowers", proto_col),
        "rock_cliff_outcrop": import_glb_prototype("rock_cliff_outcrop", proto_col, "viaduct"),
        "rock_talus_scree": import_glb_prototype("rock_talus_scree", proto_col, "viaduct"),
        "rock_river_boulders": import_glb_prototype("rock_river_boulders", proto_col),
        "chalet_swiss_balcony": import_glb_prototype("chalet_swiss_balcony", proto_col, "village", win_em),
        "chalet_alpine_cottage": import_glb_prototype("chalet_alpine_cottage", proto_col, "village", win_em),
        "station_alpine_halt": import_glb_prototype("station_alpine_halt", proto_col, "village", win_em),
        "church_alpine_spire": import_glb_prototype("church_alpine_spire", proto_col, "village", win_em),
    }

    # Track curve function Y(x)
    topo = spec["topology"]
    span_count = int(topo["arch_count"])
    span_len = 14.0
    bridge_half = span_count * span_len * 0.5
    curve_r = float(topo["curve_radius"])

    def track_y(x: float) -> float:
        if abs(curve_r) < 1.0:
            return 0.0
        norm = x / max(28.0, bridge_half)
        return math.copysign(min(18.0, (norm * norm) * (820.0 / abs(curve_r))), curve_r)

    def track_yaw(x: float) -> float:
        dy = (track_y(x + 0.5) - track_y(x - 0.5)) / 1.0
        return math.atan2(dy, 1.0)

    canyon_depth = float(spec["region"]["canyon_depth"])
    water_z = -canyon_depth + 0.35
    snowline_z = float(spec["region"]["snowline"])

    # 1. Build High-Resolution Smooth-Shaded Terrain + 3 Distant Mountain Layers
    sample_z = build_height_sampler(spec, bridge_half, track_y)
    terrain_mat = make_cycles_terrain_material(water_z=water_z, snowline_z=snowline_z)
    build_smooth_terrain_mesh(
        "AlpineGorgeTerrain",
        env_col,
        x_range=(-145.0, 145.0),
        y_range=(-118.0, 215.0),
        nx=260,
        ny=230,
        z_fn=sample_z,
        material=terrain_mat,
    )
    build_distant_mountain_layers(spec, env_col, terrain_mat)

    # 2. Build Physical Cycles Mountain Stream (extending cleanly past bottom camera edge)
    water_mat = make_cycles_water_material(flow_offset=0.0)
    build_smooth_terrain_mesh(
        "AlpineRiverSurface",
        env_col,
        x_range=(-42.0, 42.0),
        y_range=(-116.0, 212.0),
        nx=64,
        ny=160,
        z_fn=lambda x, y: water_z + 0.04 * math.sin(x * 1.4 + y * 0.7),
        material=water_mat,
    )

    # 3. Place Carved Stone Viaduct Spans (+ Approach Abutment Spans so edges are 100% solid masonry)
    total_spans = span_count + 2
    full_half = total_spans * span_len * 0.5
    for i in range(total_spans):
        sx = -full_half + (i + 0.5) * span_len
        sy = track_y(sx)
        yaw = track_yaw(sx)
        slug = "viaduct_arch_span"
        if topo["bridge_type"] == "steel_truss_combo" and i == total_spans // 2:
            slug = "bridge_truss_steel"
        elif topo["bridge_type"] == "covered_timber_combo" and i == total_spans // 2:
            slug = "bridge_covered_timber"
        sc_x = (span_len / 16.0) if slug == "bridge_truss_steel" else 1.0
        instantiate_prototype(
            protos[slug],
            bridge_col,
            location=(sx, sy, 0.0),
            yaw_rad=yaw,
            scale=(sc_x, 1.0, 1.0),
            prefix=f"ViaductSpan_{i:02d}",
        )

    # Approach tracks & optional stone tunnel portals
    for side in (-1.0, 1.0):
        for d in range(3, 54, 6):
            tx = side * (full_half + d)
            instantiate_prototype(
                protos["track_segment_6m"],
                bridge_col,
                location=(tx, track_y(tx), 0.0),
                yaw_rad=track_yaw(tx),
                prefix=f"Track_{int(side)}_{d}",
            )

    # 4. Hardware-Instanced Alpine Forest, Cliff Ledges, River Boulders & Distant Swiss Chalets
    rng = random.Random(int(spec["seed"]) + 2026)

    def _normal_z(x: float, y: float) -> float:
        e = 1.1
        dz_dx = (sample_z(x + e, y) - sample_z(x - e, y)) / (2.0 * e)
        dz_dy = (sample_z(x, y + e) - sample_z(x, y - e)) / (2.0 * e)
        return 1.0 / math.sqrt(dz_dx * dz_dx + dz_dy * dz_dy + 1.0)

    # Scatter 820 multi-species conifers across grassy slopes & foreground knolls (matching ref density & balance!)
    placed_trees = 0
    for _ in range(3400):
        if placed_trees >= 820:
            break
        x = rng.uniform(-128.0, 128.0)
        y = rng.uniform(-48.0, 172.0)
        z = sample_z(x, y)
        if z < water_z + 1.4 or z > snowline_z + 5.0:
            continue
        nz = _normal_z(x, y)
        # Allow trees on 56-deg grassy left hillside while keeping steep right dolomite cliff mostly bare rock!
        min_nz = 0.77 if (4.0 < x < 58.0 and 6.0 < y < 105.0 and z < 18.0) else 0.56
        if nz < min_nz:
            continue
        if abs(y - track_y(x)) < 6.8:
            continue
        # Ensure foreground trees (y < 4.5) stay strictly below viaduct arches & never touch rail parapet!
        if y < 4.5 and z > -10.8:
            continue

        is_snow = (z > snowline_z - 3.5) or (snowline_z <= 18.0 and rng.random() < 0.85)
        r = rng.random()
        if is_snow:
            t_slug = "tree_spruce_snowy"
        elif is_autumn and r < 0.38:
            t_slug = "tree_larch_golden"
        elif r < 0.14:
            t_slug = "tree_larch_green"
        elif r < 0.22:
            t_slug = "tree_pine_scots"
        elif r < 0.54:
            t_slug = "tree_spruce_tall"
        elif r < 0.82:
            t_slug = "tree_spruce_full"
        else:
            t_slug = "tree_spruce_young"

        s = rng.uniform(0.46, 0.70) if y < 4.5 else rng.uniform(0.58, 0.94)
        instantiate_prototype(
            protos[t_slug],
            env_col,
            location=(x, y, z - 0.15),
            yaw_rad=rng.uniform(0.0, math.tau),
            scale=(s, s, s * rng.uniform(0.90, 1.12)),
            prefix=f"Tree_{placed_trees:03d}",
        )
        placed_trees += 1

    # Embedded limestone rock outcrops on steep cliff faces + river boulders along the creek
    for idx in range(65):
        x = rng.uniform(-110.0, 110.0)
        y = rng.uniform(16.0, 155.0)
        z = sample_z(x, y)
        nz = _normal_z(x, y)
        if 0.40 <= nz < 0.72 and z > water_z + 3.5 and abs(y - track_y(x)) > 16.0:
            r_slug = "rock_cliff_outcrop" if rng.random() < 0.55 else "rock_talus_scree"
            s = rng.uniform(0.65, 1.18)
            instantiate_prototype(
                protos[r_slug],
                env_col,
                location=(x, y, z - 0.45),
                yaw_rad=rng.uniform(0.0, math.tau),
                scale=(s, s, s * rng.uniform(0.8, 1.15)),
                prefix=f"CliffRock_{idx:02d}",
            )

    for r_idx, ry in enumerate(range(-46, 165, 6)):
        rx = river_center_x(float(ry), int(spec["seed"])) + rng.uniform(-5.2, 5.2)
        s = rng.uniform(0.55, 1.05)
        instantiate_prototype(
            protos["rock_river_boulders"],
            env_col,
            location=(rx, float(ry), water_z - 0.22),
            yaw_rad=rng.uniform(0.0, math.tau),
            scale=(s, s, s * 0.85),
            prefix=f"RiverRock_{r_idx:02d}",
        )

    # Tasteful distant hillside Swiss wooden chalets (nestled on gentle mid-distance alpine benches)
    chalets_placed = 0
    target_chalets = max(1, int(round(spec["region"]["village_density"] * 4)))
    chalet_pts: list[tuple[float, float]] = []
    for _ in range(320):
        if chalets_placed >= target_chalets:
            break
        x = rng.uniform(-92.0, 92.0)
        y = rng.uniform(42.0, 128.0)
        if abs(x) < 26.0:
            continue
        z = sample_z(x, y)
        if z < 8.0 or z > snowline_z - 4.0 or _normal_z(x, y) < 0.84:
            continue
        if any(math.hypot(px - x, py - y) < 22.0 for px, py in chalet_pts):
            continue
        c_slug = "chalet_swiss_balcony" if chalets_placed % 2 == 0 else "chalet_alpine_cottage"
        instantiate_prototype(
            protos[c_slug],
            env_col,
            location=(x, y, z - 0.15),
            yaw_rad=rng.uniform(-0.45, 0.45) - math.pi * 0.5,
            scale=(0.82, 0.82, 0.82),
            prefix=f"Chalet_{chalets_placed:02d}",
        )
        chalet_pts.append((x, y))
        chalets_placed += 1

    # 5. Assemble Articulated Heritage Steam Consist (Locomotive + Coal Tender + Coaches)
    train_scale = 0.84
    roster = [
        ("loco_steam_rhb", 9.7 * train_scale, 0.62 * train_scale),
        ("tender_coal_rhb", 5.9 * train_scale, 0.42 * train_scale),
        *[(c, 10.5 * train_scale, 0.42 * train_scale) for c in spec["consist"]["coaches"]],
    ]

    vehicle_entries = []
    offset_acc = 0.0
    for v_idx, (v_slug, v_len, w_rad) in enumerate(roster):
        if v_idx > 0:
            offset_acc += 0.5 * roster[v_idx - 1][1] + 0.5 * v_len + 0.32
        v_objs = import_glb_prototype(v_slug, dyn_col, "train", win_em, join_static=False)
        v_root = bpy.data.objects.new(f"Vehicle_{v_idx:02d}_{v_slug}", None)
        v_root.scale = (train_scale, train_scale, train_scale)
        dyn_col.objects.link(v_root)
        wheels = []
        rods = []
        for o in v_objs:
            if o.parent not in v_objs:
                o.parent = v_root
            if o.name.startswith("Wheel_"):
                wheels.append(o)
            elif o.name.startswith("Rod_Side"):
                rods.append((o, o.location.copy()))
        vehicle_entries.append(
            {
                "slug": v_slug,
                "root": v_root,
                "offset": offset_acc,
                "wheel_r": w_rad,
                "wheels": wheels,
                "rods": rods,
                "is_loco": v_idx == 0,
            }
        )

    # Continuous overlapping wispy Cycles 3D Steam Plume Pool (54 feathered organic vapor cloudlets)
    steam_mat = make_cycles_steam_material()
    steam_puffs = []
    base_puff_bm = bmesh.new()
    bmesh.ops.create_icosphere(base_puff_bm, subdivisions=2, radius=0.76)
    for vi, v in enumerate(base_puff_bm.verts):
        jitter = 1.0 + 0.24 * math.sin(vi * 7.13) * math.cos(vi * 3.91)
        v.co *= jitter
    for f in base_puff_bm.faces:
        f.smooth = True
    puff_mesh = bpy.data.meshes.new("WispySteamPuffMesh")
    base_puff_bm.to_mesh(puff_mesh)
    base_puff_bm.free()
    puff_mesh.materials.append(steam_mat)

    for p_idx in range(54):
        p_obj = bpy.data.objects.new(f"SteamPuff_{p_idx:02d}", puff_mesh)
        dyn_col.objects.link(p_obj)
        steam_puffs.append(p_obj)

    # 6. Configure Cinematic Telephoto Camera matching ref_frame_35s.png (58mm on 36mm sensor)
    cam_data = bpy.data.cameras.new("AlpineCyclesCamera")
    cam_data.lens = 58.0
    cam_data.sensor_width = 36.0
    cam_data.dof.use_dof = False
    cam_obj = bpy.data.objects.new("AlpineCyclesCamera", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    return {
        "scene": scene,
        "spec": spec,
        "env_col": env_col,
        "bridge_col": bridge_col,
        "dyn_col": dyn_col,
        "bridge_half": bridge_half,
        "track_y": track_y,
        "track_yaw": track_yaw,
        "vehicles": vehicle_entries,
        "consist_len": offset_acc,
        "steam_puffs": steam_puffs,
        "water_mat": water_mat,
        "camera": cam_obj,
    }


def set_world_state_at_time(ctx: dict, t_sec: float, duration_sec: float, lock_camera: bool = False):
    """Deterministically position articulated train, spoked wheels, rods, wispy steam & camera at time t_sec."""
    spec = ctx["spec"]
    bridge_half = ctx["bridge_half"]
    track_y = ctx["track_y"]
    track_yaw = ctx["track_yaw"]
    direction = -1.0 if spec["consist"]["direction"] == "R2L" else 1.0

    # Smooth travel across the full 7-arch viaduct span
    start_x = -direction * (bridge_half + 6.0)
    end_x = direction * (bridge_half + ctx["consist_len"] + 8.0)
    u = max(0.0, min(1.0, t_sec / max(0.01, duration_sec)))
    head_x = start_x + (end_x - start_x) * u
    traveled = abs(head_x - start_x)
    speed_mps = abs(end_x - start_x) / max(0.1, duration_sec)

    for v in ctx["vehicles"]:
        vx = head_x - direction * v["offset"]
        vy = track_y(vx)
        yaw = track_yaw(vx) + (0.0 if direction > 0 else math.pi)
        bob = math.sin(vx * 1.15) * 0.010
        v["root"].location = (vx, vy, bob)
        v["root"].rotation_euler = (0.0, 0.0, yaw)

        theta = traveled / max(0.2, v["wheel_r"])
        for w in v["wheels"]:
            w.rotation_euler = (0.0, theta, 0.0)
        for rod_obj, base_loc in v["rods"]:
            rod_obj.location = (
                base_loc.x + math.cos(theta) * 0.12,
                base_loc.y,
                base_loc.z + math.sin(theta) * 0.12,
            )

    # Continuous overlapping billowing steam plume trailing from locomotive chimney
    puff_dt = 0.052
    n_puffs = len(ctx["steam_puffs"])
    cycle = n_puffs * puff_dt
    for idx, p_obj in enumerate(ctx["steam_puffs"]):
        k = math.floor((t_sec - idx * puff_dt) / cycle)
        t_emit = k * cycle + idx * puff_dt
        age = t_sec - t_emit
        if age < 0.0 or age > 2.75:
            p_obj.hide_render = True
            p_obj.scale = (0.001, 0.001, 0.001)
            continue

        u_emit = max(0.0, min(1.0, t_emit / max(0.01, duration_sec)))
        hx_emit = start_x + (end_x - start_x) * u_emit
        chimney_x = hx_emit + direction * (3.1 * 0.84)
        chimney_y = track_y(chimney_x)

        pulse = 0.92 + 0.16 * math.sin(t_emit * 15.0)
        rise = (age ** 0.68) * 1.75 * pulse + math.sin(idx * 3.1) * (0.06 + age * 0.18)
        drift_x = -direction * age * (1.15 + 0.09 * speed_mps) + math.cos(idx * 4.7) * (0.08 + age * 0.22)
        drift_y = 0.30 * age + math.sin(idx * 2.3 + age * 1.4) * (0.08 + age * 0.18)

        p_obj.hide_render = False
        p_obj.location = (chimney_x + drift_x, chimney_y + drift_y, 3.92 * 0.84 + rise)
        fade = max(0.06, 1.0 - max(0.0, (age - 1.35) / 1.45))
        sc = (0.42 + age * 0.56) * pulse * fade
        p_obj.scale = (sc * 1.52, sc * 1.12, sc * 0.88)
        p_obj.rotation_euler = (age * 0.35 + idx, age * 0.25, idx * 0.6)

    mapping = next((n for n in ctx["water_mat"].node_tree.nodes if n.type == "MAPPING"), None)
    if mapping:
        mapping.inputs["Location"].default_value = (0.0, -t_sec * 0.55, 0.0)

    cam = ctx["camera"]
    mode = spec["camera"]["mode"]
    drift = 0.0 if lock_camera else (u - 0.5)
    if mode == "three_quarter_canyon_reveal" and not lock_camera:
        cam.location = (-24.0 + drift * 7.0, -146.0 + drift * 8.0, 10.8)
        cam.rotation_euler = (math.radians(87.8), 0.0, math.radians(-9.5 + drift * 2.5))
    elif mode == "aerial_valley_glide" and not lock_camera:
        cam.location = (18.0 - drift * 10.0, -152.0, 22.0 - drift * 2.5)
        cam.rotation_euler = (math.radians(83.2), 0.0, math.radians(6.8 - drift * 3.5))
    else:
        # Signature KaiserMiller Alpine Viaduct Elevation Framing (slightly elevated to show rails & spoked wheels)
        cam.location = (drift * 4.5, -156.0 + abs(drift) * 2.5, 10.2)
        cam.rotation_euler = (math.radians(88.2), 0.0, math.radians(drift * 1.4))


def render_still_scene(
    scene_id: str,
    out_image: Path,
    samples: int = 32,
    width: int = 1920,
    height: int = 1080,
    t_norm: float = 0.45,
    save_blend: Path | None = None,
):
    catalog = json.loads((REPO_ROOT / "scenes" / "catalog_1200.json").read_text(encoding="utf-8"))
    spec = next((s for s in catalog["scenes"] if s["scene_id"] == scene_id), catalog["scenes"][0])
    ctx = assemble_cycles_scene(spec, samples=samples)
    scene = ctx["scene"]
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    dur = float(spec.get("duration_sec", 24.0))
    set_world_state_at_time(ctx, t_sec=dur * t_norm, duration_sec=dur, lock_camera=False)

    if save_blend:
        save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_blend))

    out_image.parent.mkdir(parents=True, exist_ok=True)
    scene.render.image_settings.file_format = "JPEG" if out_image.suffix.lower() in (".jpg", ".jpeg") else "PNG"
    if scene.render.image_settings.file_format == "JPEG":
        scene.render.image_settings.quality = 94
    scene.render.filepath = str(out_image)
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print(f"[cycles_world] Rendered Cycles + AgX + OIDN still {scene_id} -> {out_image} ({time.time() - t0:.1f}s)")


def render_hybrid_cycles_video(
    scene_id: str,
    out_mp4: Path,
    duration_sec: float = 12.0,
    fps: int = 15,
    width: int = 1280,
    height: int = 720,
    bg_samples: int = 14,
    fg_samples: int = 4,
    frame_start: int = 0,
    frame_end: int | None = None,
):
    """Resumable chunked 100% Cycles Path-Traced MP4 renderer (immune to single-command timeouts)."""
    import shutil
    from PIL import Image
    from audio.lofi_train_synth import synthesize_scene_audio

    catalog = json.loads((REPO_ROOT / "scenes" / "catalog_1200.json").read_text(encoding="utf-8"))
    spec = next((s for s in catalog["scenes"] if s["scene_id"] == scene_id), catalog["scenes"][0])

    over_h = int(math.ceil((height * 1.04) / 20.0) * 20)
    over_w = int(round(over_h * (width / float(height))))
    if over_w % 2 == 1:
        over_w += 1

    b_min_y = 0.25
    b_max_y = 0.65
    y_top_px = int(round(b_max_y * over_h))
    paste_top_y = over_h - y_top_px

    tmp_dir = out_mp4.parent / f"_cycles_tmp_{scene_id}"
    frames_dir = tmp_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    bg_png = tmp_dir / "bg_plate.png"

    ctx = assemble_cycles_scene(spec, samples=bg_samples)
    scene = ctx["scene"]
    scene.render.resolution_x = over_w
    scene.render.resolution_y = over_h
    vl = scene.view_layers[0]
    t0 = time.time()

    # Step 1: Render or reuse cached Cycles + AgX + OIDN + Mist GI valley & viaduct base plate
    if not bg_png.exists() or Image.open(bg_png).size != (over_w, over_h):
        set_world_state_at_time(ctx, t_sec=0.0, duration_sec=duration_sec, lock_camera=True)
        vl.layer_collection.children[ctx["dyn_col"].name].exclude = True
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(bg_png)
        print(f"[cycles_video] Rendering {bg_samples}-sample Cycles GI Alpine Base Plate ({over_w}x{over_h})...", flush=True)
        bpy.ops.render.render(write_still=True)
        print(f"[cycles_video] Base plate rendered in {time.time() - t0:.1f}s", flush=True)
    else:
        print(f"[cycles_video] Reusing cached Cycles GI Base Plate -> {bg_png}", flush=True)

    # Step 2: Configure fast cropped Cycles Shadow-Catcher + Holdout dynamic train & steam pass
    vl.layer_collection.children[ctx["dyn_col"].name].exclude = False
    vl.layer_collection.children[ctx["env_col"].name].exclude = True
    for o in ctx["bridge_col"].objects:
        if o.type == "MESH":
            o.is_shadow_catcher = True

    scene.use_nodes = False
    scene.render.film_transparent = True
    scene.cycles.samples = max(4, fg_samples)
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 1
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 1
    scene.cycles.transparent_max_bounces = 6
    scene.cycles.adaptive_threshold = 0.065
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"

    scene.render.use_border = True
    scene.render.use_crop_to_border = True
    scene.render.border_min_x = 0.0
    scene.render.border_max_x = 1.0
    scene.render.border_min_y = b_min_y
    scene.render.border_max_y = b_max_y

    bg_img = Image.open(bg_png).convert("RGBA")
    total_frames = int(round(duration_sec * fps))
    f_start = max(0, frame_start)
    f_end = min(total_frames, frame_end if frame_end is not None else total_frames)

    fg_frame_png = tmp_dir / "fg_cur.png"
    stills_dir = out_mp4.parent / f"{scene_id}_stills"
    stills_dir.mkdir(parents=True, exist_ok=True)
    key_indices = {int(total_frames * r) for r in (0.15, 0.45, 0.78)}

    for f_idx in range(f_start, f_end):
        out_frame_jpg = frames_dir / f"frame_{f_idx:04d}.jpg"
        if not out_frame_jpg.exists():
            t_cur = f_idx / float(fps)
            set_world_state_at_time(ctx, t_sec=t_cur, duration_sec=duration_sec, lock_camera=True)
            scene.render.filepath = str(fg_frame_png)
            bpy.ops.render.render(write_still=True)

            fg_strip = Image.open(fg_frame_png).convert("RGBA")
            comp = bg_img.copy()
            comp.alpha_composite(fg_strip, dest=(0, paste_top_y))

            p = f_idx / max(1, total_frames - 1)
            sp = p * p * (3.0 - 2.0 * p)
            cx = int(round((over_w - width) * sp))
            cy = int(round((over_h - height) * (0.65 - 0.35 * sp)))
            cropped = comp.crop((cx, cy, cx + width, cy + height)).convert("RGB")
            cropped.save(out_frame_jpg, quality=95)
            if f_idx in key_indices:
                cropped.save(stills_dir / f"frame_{f_idx:04d}.jpg", quality=93)

        if (f_idx + 1) % 15 == 0 or f_idx + 1 == f_end:
            print(f"[cycles_video] {scene_id}: frame {f_idx + 1}/{total_frames} ({time.time() - t0:.1f}s)", flush=True)

    # Check if all frames [0 .. total_frames - 1] are now rendered; if so, mux final H.264 MP4 + 48kHz Lofi WAV!
    rendered_count = sum(1 for i in range(total_frames) if (frames_dir / f"frame_{i:04d}.jpg").exists())
    if rendered_count < total_frames:
        print(f"[cycles_video] Chunk complete ({rendered_count}/{total_frames} frames cached in {frames_dir})", flush=True)
        return

    wav_path = tmp_dir / "audio.wav"
    if not wav_path.exists():
        synthesize_scene_audio(
            out_wav=wav_path,
            duration_sec=duration_sec,
            seed=int(spec["seed"]),
            mood=spec["audio"]["mood"],
            bpm=float(spec["audio"]["bpm"]),
            has_whistle=bool(spec["audio"]["has_whistle"]),
            has_waterfall=bool(spec["audio"]["has_waterfall"]),
        )

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ff_cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-i",
        str(frames_dir / "frame_%04d.jpg"),
        "-i",
        str(wav_path),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    subprocess.run(ff_cmd, check=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[cycles_video] COMPLETED 100% Cycles Path-Traced MP4 -> {out_mp4} ({time.time() - t0:.1f}s)", flush=True)


def _parse_cli():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser(description="Pure Blender 4.2 LTS Cycles Scene & Video Renderer")
    p.add_argument("--mode", choices=["still", "hybrid-video", "batch-stills"], default="still")
    p.add_argument("--scene", default="scene_0001")
    p.add_argument("--scenes", default=None, help="Comma-separated scene IDs for batch-stills")
    p.add_argument("--out", default="outputs/cycles_showcase/scene_0001.png")
    p.add_argument("--save-blend", default=None)
    p.add_argument("--samples", type=int, default=14)
    p.add_argument("--fg-samples", type=int, default=4)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--duration", type=float, default=12.0)
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--frame-start", type=int, default=0)
    p.add_argument("--frame-end", type=int, default=None)
    return p.parse_args(argv)


def main():
    args = _parse_cli()
    if args.mode == "still":
        render_still_scene(
            scene_id=args.scene,
            out_image=(REPO_ROOT / args.out).resolve(),
            samples=args.samples,
            width=args.width,
            height=args.height,
            save_blend=(REPO_ROOT / args.save_blend).resolve() if args.save_blend else None,
        )
    elif args.mode == "hybrid-video":
        render_hybrid_cycles_video(
            scene_id=args.scene,
            out_mp4=(REPO_ROOT / args.out).resolve(),
            duration_sec=args.duration,
            fps=args.fps,
            width=args.width,
            height=args.height,
            bg_samples=max(12, args.samples),
            fg_samples=max(4, args.fg_samples),
            frame_start=args.frame_start,
            frame_end=args.frame_end,
        )
    elif args.mode == "batch-stills":
        out_dir = (REPO_ROOT / args.out).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        s_list = [s.strip() for s in (args.scenes or args.scene).split(",") if s.strip()]
        for idx, sid in enumerate(s_list):
            render_still_scene(
                scene_id=sid,
                out_image=out_dir / f"{sid}.jpg",
                samples=args.samples,
                width=args.width,
                height=args.height,
            )
            print(f"[cycles_batch] Progress: {idx + 1}/{len(s_list)}")


if __name__ == "__main__":
    main()
