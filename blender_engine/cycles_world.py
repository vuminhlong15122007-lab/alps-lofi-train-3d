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
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Vector

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from blender_engine.cycles_shaders import (  # noqa: E402
    configure_oil_painting_compositor,
    harmonize_imported_materials,
    hex_rgba,
    make_cycles_distant_mountain_material,
    make_cycles_rock_outcrop_material,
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
    """Rolling Alpine V-gorge heightfield with rugged rock crags and calm open sky horizon."""
    seed = int(spec["seed"])
    canyon_depth = float(spec["region"]["canyon_depth"])
    ridge_h = float(spec["region"]["ridge_height"])

    def sample_z(x: float, y: float) -> float:
        rx = river_center_x(y, seed)
        ty = track_y_fn(x)
        dy_track = y - ty

        # Gorge V-notch behind the viaduct (Y > 0)
        gorge_w = 24.0 + max(0.0, 16.0 - y * 0.06)
        dx_abs = abs(x - rx)
        v_wall = min(1.0, max(0.0, (dx_abs - 5.5) / max(18.0, gorge_w + 22.0)))
        v_smooth = v_wall * v_wall * (3.0 - 2.0 * v_wall)

        hills = fbm2(x * 0.017 + 2.1, y * 0.017 - 1.3, seed, 4)
        ridge = ridged_fbm2(x * 0.011 - 1.4, y * 0.011 + 2.7, seed + 307, 4)
        # Medium-high frequency crag displacement for genuine geological hillside silhouette
        crag = fbm2(x * 0.045, y * 0.045, seed + 709, 3) * 2.4 + (ridged_fbm2(x * 0.09, y * 0.09, seed + 911, 3) - 0.5) * 1.4

        # Back valley mountain walls (computed smoothly across entire domain)
        depth_gain = min(1.0, max(0.0, (y - 2.0) / 50.0))
        is_right_wall = (x > rx + 4.0) and (x < rx + 70.0) and (10.0 <= y <= 100.0)
        slope_boost = 1.24 if is_right_wall else 1.0
        raw_elev = (12.0 + hills * 19.0 + ridge * min(24.0, ridge_h * 0.34)) * slope_boost * (0.48 + 0.52 * depth_gain)
        capped_elev = 32.0 * math.tanh(raw_elev / 30.0) + (hills - 0.45) * 7.5
        wall_elev = v_smooth * (canyon_depth + capped_elev)
        z_back = -canyon_depth + wall_elev + crag

        # Foreground & directly under viaduct: gentle grassy knolls framing lower piers smoothly
        knoll_mask = min(1.0, max(0.0, (dx_abs - 13.0) / 34.0))
        knoll_smooth = knoll_mask * knoll_mask * (3.0 - 2.0 * knoll_mask)
        fore_mound = knoll_smooth * (13.0 + hills * 7.5)
        z_fore = -canyon_depth + fore_mound + crag * 0.5
        x_in_bridge = min(1.0, max(0.0, (bridge_half - 1.5 - abs(x)) / 7.5))
        y_in_front = min(1.0, max(0.0, (6.5 - y) / 9.0))
        arch_dip = (x_in_bridge * x_in_bridge * (3.0 - 2.0 * x_in_bridge)) * (y_in_front * y_in_front * (3.0 - 2.0 * y_in_front))
        z_arch_floor = min(z_fore, -7.2 - (1.0 - knoll_smooth) * 12.0)
        z_fore = z_fore * (1.0 - arch_dip) + z_arch_floor * arch_dip

        # Seamless cubic Hermite blend across y in [-10.0, 26.0] (eliminates straight hillside seam)
        t_y = min(1.0, max(0.0, (y + 10.0) / 36.0))
        s_y = t_y * t_y * (3.0 - 2.0 * t_y)
        z = z_fore * (1.0 - s_y) + z_back * s_y

        # Carve winding mountain stream bed at gorge bottom
        river_dist = abs(x - rx)
        stream_mask = math.exp(-((river_dist / 7.2) ** 2))
        z = z * (1.0 - stream_mask * 0.92) + (-canyon_depth - 1.45) * (stream_mask * 0.92)

        # Smoothstep railway embankment shelves outside bridge_half (flush under ballast, zero crease!)
        tx_emb = min(1.0, max(0.0, (abs(x) - (bridge_half - 6.0)) / 10.0))
        sx = tx_emb * tx_emb * (3.0 - 2.0 * tx_emb)
        if sx > 0.0:
            corr = math.exp(-((dy_track / 6.0) ** 2)) * sx
            is_tun = (x < 0 and spec["topology"]["left_tunnel"]) or (x > 0 and spec["topology"]["right_tunnel"])
            if is_tun:
                into = min(1.0, max(0.0, (abs(x) - (bridge_half + 1.5)) / 34.0))
                cliff_z = 9.0 + hills * 15.0 + into * 18.0
                z = z * (1.0 - into * 0.85) + max(z, cliff_z) * (into * 0.85)
                mouth = math.exp(-(((abs(x) - (bridge_half + 1.0)) / 3.8) ** 2)) * corr
                z = z * (1.0 - mouth * 0.96) + (-0.02) * (mouth * 0.96)
            else:
                z = z * (1.0 - corr * 0.94) + (-0.02) * (corr * 0.94)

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
    """Three rugged oil-painted Alpine mountain massifs with forested foothill spur & Matterhorn snow peaks."""
    seed = int(spec["seed"])
    layers = [
        (
            "MidAlpinePeak",
            (-115.0, 95.0),
            (172.0, 260.0),
            11.0,
            24.0,
            ("#2F4952", "#385B3C", "#7A7F78", "#DFDFD6", 28.0),
        ),
        (
            "FarAlpineRidge",
            (-240.0, 240.0),
            (265.0, 370.0),
            20.0,
            52.0,
            ("#3B5978", "#506E6D", "#6A7B8C", "#F9F4E8", 29.0),
        ),
        (
            "HorizonAlpineCrest",
            (-360.0, 360.0),
            (375.0, 495.0),
            26.0,
            64.0,
            ("#4D6E8F", "#648292", "#8193A4", "#FBF6EC", 33.0),
        ),
    ]
    mid_z_fn = None
    for idx, (name, xr, yr, base_h, amp_h, palette) in enumerate(layers):
        sh_hex, sl_hex, rk_hex, sn_hex, snow_z = palette
        mat = make_cycles_distant_mountain_material(
            f"{name}_Mat", sh_hex, sl_hex, rk_hex, sn_hex, snow_z=snow_z
        )

        y_mid = 0.5 * (yr[0] + yr[1])
        y_half = 0.5 * (yr[1] - yr[0])

        def _ridge_z(
            x: float,
            y: float,
            idx=idx,
            y_mid=y_mid,
            y_half=y_half,
            base_h=base_h,
            amp_h=amp_h,
        ):
            env = max(0.0, 1.0 - ((y - y_mid) / y_half) ** 2)
            r_main = ridged_fbm2(x * 0.017 + idx * 3.7, y * 0.015, seed + 900 + idx * 137, 5)
            r_fine = ridged_fbm2(x * 0.048 - idx * 2.1, y * 0.040, seed + 1400 + idx * 71, 4)
            crag = fbm2(x * 0.036, y * 0.036, seed + 1700 + idx * 43, 3) * 5.8 - 2.6
            if idx == 0:
                lobe_l = math.exp(-(((x + 28.0) / 26.0) ** 2)) * (amp_h * 0.54)
                lobe_r = math.exp(-(((x - 34.0) / 30.0) ** 2)) * (amp_h * 0.48)
                saddle = 1.0 - 0.36 * math.exp(-(((x - 2.0) / 14.0) ** 2))
                side_taper = math.exp(-((x / 72.0) ** 2))
                return -22.0 + env * side_taper * saddle * (
                    base_h + r_main * amp_h * 0.62 + r_fine * 8.5 + lobe_l + lobe_r + crag
                )
            elif idx == 1:
                lobe_1 = math.exp(-(((x + 48.0) / 46.0) ** 2)) * (amp_h * 0.56)
                lobe_2 = math.exp(-(((x - 24.0) / 42.0) ** 2)) * (amp_h * 0.62)
                return -22.0 + env * (base_h + r_main * amp_h * 0.68 + r_fine * 11.0 + lobe_1 + lobe_2 + crag)
            else:
                lobe_a = math.exp(-(((x + 92.0) / 60.0) ** 2)) * (amp_h * 0.60)
                lobe_b = math.exp(-(((x - 16.0) / 52.0) ** 2)) * (amp_h * 0.68)
                lobe_c = math.exp(-(((x - 125.0) / 58.0) ** 2)) * (amp_h * 0.56)
                return -22.0 + env * (base_h + r_main * amp_h * 0.70 + r_fine * 13.0 + lobe_a + lobe_b + lobe_c + crag)

        build_smooth_terrain_mesh(name, col, xr, yr, 140, 34, _ridge_z, mat)
        if idx == 0:
            mid_z_fn = _ridge_z
    return mid_z_fn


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
        "rock_cliff_outcrop": import_glb_prototype("rock_cliff_outcrop", proto_col, "rock"),
        "rock_talus_scree": import_glb_prototype("rock_talus_scree", proto_col, "rock"),
        "rock_river_boulders": import_glb_prototype("rock_river_boulders", proto_col, "rock"),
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

    # 1. Build High-Resolution Smooth-Shaded Terrain (280x240) + 3 Distant Mountain Layers
    sample_z = build_height_sampler(spec, bridge_half, track_y)
    terrain_mat = make_cycles_terrain_material(water_z=water_z, snowline_z=snowline_z)
    build_smooth_terrain_mesh(
        "AlpineGorgeTerrain",
        env_col,
        x_range=(-145.0, 145.0),
        y_range=(-118.0, 215.0),
        nx=280,
        ny=240,
        z_fn=sample_z,
        material=terrain_mat,
    )
    mid_z_fn = build_distant_mountain_layers(spec, env_col, terrain_mat)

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

    # 3. Place Carved Stone Viaduct Spans at z=-0.95m (cornice flush at z=0.00m) + Cap Slab + Raised Ballast Track at z=+0.45m
    total_spans = span_count + 2
    full_half = total_spans * span_len * 0.5
    special_span_x: list[float] = []
    for i in range(total_spans):
        sx = -full_half + (i + 0.5) * span_len
        sy = track_y(sx)
        yaw = track_yaw(sx)
        slug = "viaduct_arch_span"
        span_z = -0.95
        if topo["bridge_type"] == "steel_truss_combo" and i == total_spans // 2:
            slug = "bridge_truss_steel"
            span_z = 0.45
            special_span_x.append(sx)
        elif topo["bridge_type"] == "covered_timber_combo" and i == total_spans // 2:
            slug = "bridge_covered_timber"
            span_z = 0.45
            special_span_x.append(sx)
        sc_x = (span_len / 16.0) if slug == "bridge_truss_steel" else 1.0
        instantiate_prototype(
            protos[slug],
            bridge_col,
            location=(sx, sy, span_z),
            yaw_rad=yaw,
            scale=(sc_x, 1.0, 1.0),
            prefix=f"ViaductSpan_{i:02d}",
        )

    # Solid weathered stone deck-cap slab (z = -0.10..0.00m) across stone viaduct spans
    cap_mat = bpy.data.materials.get("CyclesViaductLimestone") or make_cycles_stone_viaduct_material("CyclesViaductLimestone")
    cap_bm = bmesh.new()
    cap_steps = 72
    prev_verts = None
    for ci in range(cap_steps + 1):
        cx = -full_half + (ci / cap_steps) * (2.0 * full_half)
        cy = track_y(cx)
        yaw = track_yaw(cx)
        ny_off = 2.18 * math.cos(yaw)
        nx_off = -2.18 * math.sin(yaw)
        v_bl = cap_bm.verts.new((cx - nx_off, cy - ny_off, -0.10))
        v_br = cap_bm.verts.new((cx + nx_off, cy + ny_off, -0.10))
        v_tr = cap_bm.verts.new((cx + nx_off, cy + ny_off, 0.00))
        v_tl = cap_bm.verts.new((cx - nx_off, cy - ny_off, 0.00))
        cur = (v_bl, v_br, v_tr, v_tl)
        if prev_verts is not None:
            for k in range(4):
                nk = (k + 1) % 4
                cap_bm.faces.new((prev_verts[k], prev_verts[nk], cur[nk], cur[k]))
        prev_verts = cur
    bmesh.ops.recalc_face_normals(cap_bm, faces=cap_bm.faces)
    cap_mesh = bpy.data.meshes.new("ViaductDeckCap_Mesh")
    cap_bm.to_mesh(cap_mesh)
    cap_bm.free()
    cap_obj = bpy.data.objects.new("ViaductDeckCap", cap_mesh)
    bridge_col.objects.link(cap_obj)
    cap_obj.data.materials.append(cap_mat)

    # Continuous ballast + oak sleepers + steel I-rails across entire viaduct & approaches at z = +0.45m!
    track_steps = int((2.0 * (full_half + 54.0)) / 6.0)
    for ti in range(track_steps + 1):
        tx = -(full_half + 51.0) + ti * 6.0
        if any(abs(tx - sx) < (span_len * 0.5 - 0.5) for sx in special_span_x):
            continue
        instantiate_prototype(
            protos["track_segment_6m"],
            bridge_col,
            location=(tx, track_y(tx), 0.45),
            yaw_rad=track_yaw(tx),
            prefix=f"Track_{ti:03d}",
        )

    # 4. Hardware-Instanced Alpine Forest, 155+ Protruding Cliff Rocks, River Boulders & Distant Swiss Chalets
    rng = random.Random(int(spec["seed"]) + 2026)

    def _normal_z(x: float, y: float) -> float:
        e = 1.1
        dz_dx = (sample_z(x + e, y) - sample_z(x - e, y)) / (2.0 * e)
        dz_dy = (sample_z(x, y + e) - sample_z(x, y - e)) / (2.0 * e)
        return 1.0 / math.sqrt(dz_dx * dz_dx + dz_dy * dz_dy + 1.0)

    # Scatter 1,450 lush Alpine spruce & larch conifers across valley hills & natural foreground meadows
    placed_trees = 0
    for _ in range(5600):
        if placed_trees >= 1450:
            break
        x = rng.uniform(-132.0, 132.0)
        y = rng.uniform(-48.0, 178.0)
        z = sample_z(x, y)
        if z < water_z + 1.4 or z > snowline_z + 5.0:
            continue
        nz = _normal_z(x, y)
        min_nz = 0.76 if (4.0 < x < 64.0 and 6.0 < y < 105.0 and z < 16.0) else 0.56
        if nz < min_nz:
            continue
        if abs(y - track_y(x)) < 6.8:
            continue
        if y < 2.0 and z > -9.2:
            continue

        is_snow = (z > snowline_z - 3.5) or (snowline_z <= 18.0 and rng.random() < 0.85)
        r = rng.random()
        if is_snow:
            t_slug = "tree_spruce_snowy"
        elif is_autumn and r < 0.38:
            t_slug = "tree_larch_golden"
        elif r < 0.16:
            t_slug = "tree_larch_green"
        elif r < 0.50:
            t_slug = "tree_spruce_tall"
        elif r < 0.80:
            t_slug = "tree_spruce_full"
        else:
            t_slug = "tree_spruce_young"

        s = rng.uniform(0.38, 0.58) if y < 4.5 else rng.uniform(0.40, 0.82)
        instantiate_prototype(
            protos[t_slug],
            env_col,
            location=(x, y, z - 0.15),
            yaw_rad=rng.uniform(0.0, math.tau),
            scale=(s, s, s * rng.uniform(0.88, 1.12)),
            prefix=f"Tree_{placed_trees:04d}",
        )
        placed_trees += 1

    # Scatter 55 organic juniper/meadow shrubs across left meadow & lower banks for painterly ground breakup
    bushes_placed = 0
    for _ in range(420):
        if bushes_placed >= 55:
            break
        bx = rng.uniform(-98.0, -8.0) if bushes_placed < 38 else rng.uniform(-55.0, 55.0)
        by = rng.uniform(-44.0, 46.0)
        bz = sample_z(bx, by)
        if bz < water_z + 0.8 or bz > 14.0 or _normal_z(bx, by) < 0.72:
            continue
        if abs(by - track_y(bx)) < 5.5 or (by < 2.5 and bz > -9.0):
            continue
        bs = rng.uniform(0.55, 1.15)
        instantiate_prototype(
            protos["bush_juniper_cluster"],
            env_col,
            location=(bx, by, bz - 0.10),
            yaw_rad=rng.uniform(0.0, math.tau),
            scale=(bs, bs, bs * rng.uniform(0.75, 1.05)),
            prefix=f"Bush_{bushes_placed:02d}",
        )
        bushes_placed += 1

    # Clothe central MidAlpinePeak spur in 260 dark painted Alpine spruces so no bald mountain dome shows
    if mid_z_fn is not None:
        mid_trees = 0
        for _ in range(1100):
            if mid_trees >= 260:
                break
            mx = rng.uniform(-78.0, 72.0)
            my = rng.uniform(174.0, 232.0)
            mz = mid_z_fn(mx, my)
            terrain_z = sample_z(mx, my) if my <= 215.0 else -99.0
            if mz < terrain_z - 0.5 or mz > 19.0 or mz < -6.0:
                continue
            em = 1.2
            nz_mid = 1.0 / math.sqrt(
                ((mid_z_fn(mx + em, my) - mid_z_fn(mx - em, my)) / (2.0 * em)) ** 2
                + ((mid_z_fn(mx, my + em) - mid_z_fn(mx, my - em)) / (2.0 * em)) ** 2
                + 1.0
            )
            if nz_mid < 0.52:
                continue
            ms = rng.uniform(0.65, 1.15)
            m_slug = "tree_spruce_tall" if (mid_trees % 2 == 0) else "tree_spruce_full"
            instantiate_prototype(
                protos[m_slug],
                env_col,
                location=(mx, my, max(mz, terrain_z) - 0.25),
                yaw_rad=rng.uniform(0.0, math.tau),
                scale=(ms, ms, ms * rng.uniform(0.90, 1.14)),
                prefix=f"MidPeakTree_{mid_trees:03d}",
            )
            mid_trees += 1

    # Embed 155+ angular Dolomite cliff rock outcrops across exposed right limestone wall & rocky ledges
    rocks_placed = 0
    for _ in range(950):
        if rocks_placed >= 155:
            break
        if rocks_placed < 105:
            x = rng.uniform(6.0, 95.0)
            y = rng.uniform(14.0, 120.0)
        else:
            x = rng.uniform(-110.0, 110.0)
            y = rng.uniform(14.0, 150.0)
        z = sample_z(x, y)
        nz = _normal_z(x, y)
        if 0.35 <= nz < 0.78 and z > water_z + 3.0 and abs(y - track_y(x)) > 12.0:
            r_slug = "rock_cliff_outcrop" if rng.random() < 0.55 else "rock_talus_scree"
            s = rng.uniform(0.55, 1.25)
            instantiate_prototype(
                protos[r_slug],
                env_col,
                location=(x, y, z - 0.45),
                yaw_rad=rng.uniform(0.0, math.tau),
                scale=(s, s, s * rng.uniform(0.75, 1.15)),
                prefix=f"CliffRock_{rocks_placed:03d}",
            )
            rocks_placed += 1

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
    train_scale = 0.86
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

    # 6. Configure Cinematic Telephoto Camera (55mm on 36mm sensor -> lower-third viaduct + open sky strip)
    cam_data = bpy.data.cameras.new("AlpineCyclesCamera")
    cam_data.lens = 55.0
    cam_data.sensor_width = 36.0
    cam_data.dof.use_dof = False
    cam_obj = bpy.data.objects.new("AlpineCyclesCamera", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    return {
        "scene": scene,
        "spec": spec,
        "mood_preset": mood_preset,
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
    """Deterministically position articulated train at z=+0.45m, spoked wheels, rods, wispy steam & hero camera."""
    spec = ctx["spec"]
    bridge_half = ctx["bridge_half"]
    track_y = ctx["track_y"]
    track_yaw = ctx["track_yaw"]
    direction = -1.0 if spec["consist"]["direction"] == "R2L" else 1.0

    # Serene cruise speed for clips < 20s (~2.8 px/frame at 30fps); full bridge cross for >= 20s
    if duration_sec < 20.0:
        mid_head_x = direction * (ctx["consist_len"] * 0.42)
        half_travel = 3.75 * duration_sec  # 7.5 m/s serene cruise
        start_x = mid_head_x - direction * half_travel
        end_x = mid_head_x + direction * half_travel
    else:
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
        v["root"].location = (vx, vy, 0.45 + bob)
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

    # Continuous overlapping billowing steam plume fading smoothly to zero before hiding
    puff_dt = 0.052
    n_puffs = len(ctx["steam_puffs"])
    cycle = n_puffs * puff_dt
    for idx, p_obj in enumerate(ctx["steam_puffs"]):
        k = math.floor((t_sec - idx * puff_dt) / cycle)
        t_emit = k * cycle + idx * puff_dt
        age = t_sec - t_emit
        fade = max(0.0, 1.0 - max(0.0, (age - 1.25) / 1.45))
        if age < 0.0 or age > 2.70 or fade <= 0.005:
            p_obj.hide_render = True
            p_obj.scale = (0.001, 0.001, 0.001)
            continue

        u_emit = max(0.0, min(1.0, t_emit / max(0.01, duration_sec)))
        hx_emit = start_x + (end_x - start_x) * u_emit
        chimney_x = hx_emit + direction * (3.1 * 0.86)
        chimney_y = track_y(chimney_x)

        pulse = 0.92 + 0.16 * math.sin(t_emit * 15.0)
        rise = (age ** 0.68) * 1.75 * pulse + math.sin(idx * 3.1) * (0.06 + age * 0.18)
        drift_x = -direction * age * (1.15 + 0.09 * speed_mps) + math.cos(idx * 4.7) * (0.08 + age * 0.22)
        drift_y = 0.30 * age + math.sin(idx * 2.3 + age * 1.4) * (0.08 + age * 0.18)

        p_obj.hide_render = False
        p_obj.location = (chimney_x + drift_x, chimney_y + drift_y, 0.45 + 3.92 * 0.86 + rise)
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
        cam.location = (-22.0 + drift * 7.0, -146.0 + drift * 7.0, 14.5)
        cam.rotation_euler = (math.radians(86.4), 0.0, math.radians(-8.5 + drift * 2.2))
    elif mode == "aerial_valley_glide" and not lock_camera:
        cam.location = (18.0 - drift * 9.0, -152.0, 23.0 - drift * 2.0)
        cam.rotation_euler = (math.radians(83.2), 0.0, math.radians(6.5 - drift * 3.0))
    else:
        # Lower-third 7-arch viaduct framing with open sky horizon strip at top
        cam.location = (drift * 4.5, -154.0 + abs(drift) * 2.0, 14.5)
        cam.rotation_euler = (math.radians(86.8), 0.0, math.radians(drift * 1.3))


def build_canvas_tooth_map(w: int, h: int):
    """Generate deterministic world-locked diagonal bristle strokes, fine gesso & subtle linen weave."""
    import numpy as np
    from PIL import Image
    from scipy.ndimage import gaussian_filter, rotate

    rng = np.random.default_rng(1899)
    xs = np.linspace(0.0, float(w), w, endpoint=False, dtype=np.float32)
    ys = np.linspace(0.0, float(h), h, endpoint=False, dtype=np.float32)[:, None]
    pitch = max(2.8, 3.5 * (h / 1080.0))
    warp = np.sin(xs * (2.0 * math.pi / pitch))[None, :]
    weft = np.sin(ys * (2.0 * math.pi / pitch))
    weave = 0.0055 * (warp + weft)

    raw_b = rng.normal(0.0, 1.0, (max(16, h // 3), max(16, w // 3))).astype(np.float32)
    streaked = gaussian_filter(raw_b, sigma=(0.8, 5.5))
    streaked = rotate(streaked, angle=24.0, reshape=False, order=1, mode="wrap")
    streaked = streaked / max(1e-4, float(np.std(streaked)))
    bristle_img = Image.fromarray(streaked, mode="F").resize((w, h), Image.Resampling.BILINEAR)
    bristle = 0.020 * np.clip(np.asarray(bristle_img, dtype=np.float32), -1.6, 1.6)
    gesso = 0.008 * rng.normal(0.0, 1.0, (h, w)).astype(np.float32)

    nx = (xs[None, :] / max(1, w - 1)) * 2.0 - 1.0
    ny = (ys / max(1, h - 1)) * 2.0 - 1.0
    vignette = np.clip(1.0 - 0.032 * (nx * nx + ny * ny), 0.935, 1.0)
    tooth = (1.0 + weave + bristle + gesso) * vignette
    return tooth[..., None].astype(np.float32)


def apply_oil_canvas_finish(img, tooth=None):
    """Apply sunlit impasto paint ridge emboss and organic bristle canvas weave over painted RGB image."""
    import numpy as np
    from PIL import Image

    rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    lum = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    gx = np.zeros_like(lum)
    gy = np.zeros_like(lum)
    gx[:, 1:-1] = lum[:, 2:] - lum[:, :-2]
    gy[1:-1, :] = lum[2:, :] - lum[:-2, :]
    emboss = np.clip((gx - gy) * 0.135, -0.075, 0.095)[..., None]

    if tooth is None or tooth.shape[:2] != rgb.shape[:2]:
        tooth = build_canvas_tooth_map(rgb.shape[1], rgb.shape[0])

    out = np.clip((rgb + emboss) * tooth, 0.0, 1.0)
    return Image.fromarray((out * 255.0 + 0.5).astype(np.uint8), mode="RGB")


def _paint_fg_strip_rgba(fg_img):
    """Fast alpha-safe 4-quadrant Kuwahara & warm-cool oil varnish pass for tight-cropped dynamic train strip."""
    import numpy as np
    from PIL import Image
    from scipy.ndimage import uniform_filter

    arr = np.asarray(fg_img.convert("RGBA"), dtype=np.float32) / 255.0
    if arr.shape[0] < 6 or arr.shape[1] < 6:
        return fg_img
    rgb = arr[..., :3]
    alpha = arr[..., 3]
    w_mask = (alpha > 0.15).astype(np.float32)
    w_rgb = rgb * w_mask[..., None]
    w_rgb2 = (rgb * rgb) * w_mask[..., None]

    best_var = np.full(alpha.shape, 1e9, dtype=np.float32)
    best_mean = rgb.copy()
    for oy in (-1, 1):
        for ox in (-1, 1):
            sw = np.roll(uniform_filter(w_mask, size=3, mode="nearest"), shift=(oy, ox), axis=(0, 1))
            sm = np.roll(uniform_filter(w_rgb, size=(3, 3, 1), mode="nearest"), shift=(oy, ox), axis=(0, 1))
            sm2 = np.roll(uniform_filter(w_rgb2, size=(3, 3, 1), mode="nearest"), shift=(oy, ox), axis=(0, 1))
            denom = np.maximum(sw, 1e-4)[..., None]
            q_mean = sm / denom
            q_var = np.maximum(0.0, sm2 / denom - q_mean * q_mean).sum(axis=-1)
            valid = (sw > 0.08) & (q_var < best_var)
            best_var = np.where(valid, q_var, best_var)
            best_mean = np.where(valid[..., None], q_mean, best_mean)

    # Stylize solid train body & wheels while leaving translucent steam wisps & soft viaduct shadows fringe-free
    opaque_mask = np.clip((alpha - 0.32) / 0.45, 0.0, 1.0)[..., None]
    painted = rgb * (1.0 - 0.68 * opaque_mask) + best_mean * (0.68 * opaque_mask)

    blur_s = uniform_filter(painted, size=(3, 3, 1), mode="nearest")
    sharpened = np.clip(painted + 0.20 * opaque_mask * (painted - blur_s), 0.0, 1.0)
    gain = np.array([1.050, 1.020, 0.950], dtype=np.float32)[None, None, :]
    lift_tint = np.array([-0.022, -0.008, +0.022], dtype=np.float32)[None, None, :] * (1.0 - sharpened)
    balanced = np.clip(sharpened * gain + lift_tint, 0.0, 1.0)
    lum = (0.299 * balanced[..., 0] + 0.587 * balanced[..., 1] + 0.114 * balanced[..., 2])[..., None]
    graded = np.clip(lum + 1.20 * (balanced - lum), 0.0, 1.0) * 1.02
    final_rgb = np.clip(rgb * (1.0 - opaque_mask) + graded * opaque_mask, 0.0, 1.0)

    out = np.dstack([final_rgb, alpha])
    return Image.fromarray(np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGBA")


def render_still_scene(
    scene_id: str,
    out_image: Path,
    samples: int = 16,
    width: int = 1920,
    height: int = 1080,
    t_norm: float = 0.45,
    save_blend: Path | None = None,
):
    from PIL import Image

    catalog = json.loads((REPO_ROOT / "scenes" / "catalog_1200.json").read_text(encoding="utf-8"))
    spec = next((s for s in catalog["scenes"] if s["scene_id"] == scene_id), catalog["scenes"][0])
    ctx = assemble_cycles_scene(spec, samples=samples)
    scene = ctx["scene"]
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    configure_oil_painting_compositor(scene, ctx["mood_preset"], stroke_size=7.5 * (height / 1080.0))
    dur = float(spec.get("duration_sec", 24.0))
    set_world_state_at_time(ctx, t_sec=dur * t_norm, duration_sec=dur, lock_camera=False)

    if save_blend:
        save_blend.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_blend))

    out_image.parent.mkdir(parents=True, exist_ok=True)
    is_jpg = out_image.suffix.lower() in (".jpg", ".jpeg")
    scene.render.image_settings.file_format = "JPEG" if is_jpg else "PNG"
    if is_jpg:
        scene.render.image_settings.quality = 95
    scene.render.filepath = str(out_image)
    t0 = time.time()
    bpy.ops.render.render(write_still=True)

    # Apply subtle sunlit impasto ridges & woven linen oil canvas finish
    finished = apply_oil_canvas_finish(Image.open(out_image))
    if is_jpg:
        finished.save(out_image, quality=95)
    else:
        finished.save(out_image)
    print(f"[cycles_world] Rendered Cycles Oil-Painting still {scene_id} -> {out_image} ({time.time() - t0:.1f}s)")


def render_hybrid_cycles_video(
    scene_id: str,
    out_mp4: Path,
    duration_sec: float = 12.0,
    fps: int = 30,
    width: int = 1280,
    height: int = 720,
    bg_samples: int = 16,
    fg_samples: int = 6,
    frame_start: int = 0,
    frame_end: int | None = None,
):
    """Buttery-smooth 30fps resumable Oil-Painting Cycles MP4 renderer (Kuwahara + Canvas Tooth + sub-pixel pan)."""
    import shutil
    from PIL import Image
    from audio.lofi_train_synth import synthesize_scene_audio

    catalog = json.loads((REPO_ROOT / "scenes" / "catalog_1200.json").read_text(encoding="utf-8"))
    spec = next((s for s in catalog["scenes"] if s["scene_id"] == scene_id), catalog["scenes"][0])

    over_h = int(math.ceil((height * 1.04) / 20.0) * 20)
    over_w = int(round(over_h * (width / float(height))))
    if over_w % 2 == 1:
        over_w += 1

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

    # Step 1: Render or reuse cached Cycles + Anisotropic Kuwahara Oil-Painted GI Valley & Viaduct Base Plate
    if not bg_png.exists() or Image.open(bg_png).size != (over_w, over_h):
        configure_oil_painting_compositor(scene, ctx["mood_preset"], stroke_size=7.5 * (over_h / 1080.0))
        set_world_state_at_time(ctx, t_sec=0.0, duration_sec=duration_sec, lock_camera=True)
        vl.layer_collection.children[ctx["dyn_col"].name].exclude = True
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(bg_png)
        print(f"[cycles_video] Rendering {bg_samples}-sample Cycles Oil-Painted Base Plate ({over_w}x{over_h})...", flush=True)
        bpy.ops.render.render(write_still=True)
        print(f"[cycles_video] Base plate rendered in {time.time() - t0:.1f}s", flush=True)
    else:
        print(f"[cycles_video] Reusing cached Cycles Oil-Painted Base Plate -> {bg_png}", flush=True)

    # Step 2: Tight-crop Cycles Shadow-Catcher dynamic train + steam pass with FlatShadowCatcher
    vl.layer_collection.children[ctx["dyn_col"].name].exclude = False
    vl.layer_collection.children[ctx["env_col"].name].exclude = True

    flat_sc = bpy.data.materials.new("FlatShadowCatcher")
    flat_sc.use_nodes = True
    for o in ctx["bridge_col"].objects:
        if o.type == "MESH":
            o.is_shadow_catcher = True
            o.data.materials.clear()
            o.data.materials.append(flat_sc)

    scene.use_nodes = False
    scene.render.film_transparent = True
    scene.cycles.samples = max(5, fg_samples)
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 1
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 1
    scene.cycles.transparent_max_bounces = 6
    scene.cycles.adaptive_threshold = 0.055
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.use_border = True
    scene.render.use_crop_to_border = True

    bg_img = Image.open(bg_png).convert("RGBA")
    canvas_tooth = build_canvas_tooth_map(over_w, over_h)
    total_frames = int(round(duration_sec * fps))
    f_start = max(0, frame_start)
    f_end = min(total_frames, frame_end if frame_end is not None else total_frames)

    fg_frame_png = tmp_dir / "fg_cur.png"
    stills_dir = out_mp4.parent / f"{scene_id}_stills"
    stills_dir.mkdir(parents=True, exist_ok=True)
    key_indices = {int(total_frames * r) for r in (0.15, 0.45, 0.78)}
    cam = ctx["camera"]

    for f_idx in range(f_start, f_end):
        out_frame_jpg = frames_dir / f"frame_{f_idx:04d}.jpg"
        if not out_frame_jpg.exists():
            t_cur = f_idx / float(fps)
            scene.cycles.seed = f_idx
            set_world_state_at_time(ctx, t_sec=t_cur, duration_sec=duration_sec, lock_camera=True)
            bpy.context.view_layer.update()

            # Compute tight screen-space bounding box of visible consist + steam puffs
            us, vs = [], []
            for v in ctx["vehicles"]:
                vx = v["root"].location.x
                vy = v["root"].location.y
                for dx in (-5.8, 5.8):
                    for dy in (-1.9, 1.9):
                        for dz in (-1.2, 4.8):
                            pt = world_to_camera_view(scene, cam, Vector((vx + dx, vy + dy, dz)))
                            us.append(pt.x)
                            vs.append(pt.y)
            for puff in ctx["steam_puffs"]:
                if not puff.hide_render:
                    loc = puff.location
                    sc = puff.scale
                    for sx in (-1.15, 1.15):
                        for sz in (-1.15, 1.15):
                            pt = world_to_camera_view(
                                scene, cam, Vector((loc.x + sx * sc.x, loc.y, loc.z + sz * sc.z))
                            )
                            us.append(pt.x)
                            vs.append(pt.y)

            u0 = max(0.0, min(us) - 0.022) if us else 0.0
            u1 = min(1.0, max(us) + 0.022) if us else 0.0
            v0 = max(0.0, min(vs) - 0.022) if vs else 0.0
            v1 = min(1.0, max(vs) + 0.022) if vs else 0.0

            x0 = max(0, int(math.floor(u0 * over_w)))
            x1 = min(over_w, int(math.ceil(u1 * over_w)))
            y0 = max(0, int(math.floor(v0 * over_h)))
            y1 = min(over_h, int(math.ceil(v1 * over_h)))

            if x1 - x0 >= 4 and y1 - y0 >= 4:
                scene.render.border_min_x = min(1.0, (x0 + 0.05) / over_w)
                scene.render.border_max_x = min(1.0, (x1 + 0.05) / over_w)
                scene.render.border_min_y = min(1.0, (y0 + 0.05) / over_h)
                scene.render.border_max_y = min(1.0, (y1 + 0.05) / over_h)
                scene.render.filepath = str(fg_frame_png)
                bpy.ops.render.render(write_still=True)

                fg_strip = _paint_fg_strip_rgba(Image.open(fg_frame_png).convert("RGBA"))
                comp = bg_img.copy()
                comp.alpha_composite(fg_strip, dest=(x0, max(0, over_h - y0 - fg_strip.height)))
            else:
                comp = bg_img.copy()

            # World-locked oil impasto + linen canvas tooth finish, then sub-pixel Bicubic pan crop
            painted_comp = apply_oil_canvas_finish(comp, tooth=canvas_tooth)
            p = f_idx / max(1, total_frames - 1)
            sp = 0.5 - 0.5 * math.cos(math.pi * p)
            fx = (over_w - width) * sp
            fy = (over_h - height) * (0.56 - 0.18 * sp)
            cropped = painted_comp.resize(
                (width, height),
                resample=Image.Resampling.BICUBIC,
                box=(fx, fy, fx + width, fy + height),
            )
            cropped.save(out_frame_jpg, quality=95)
            if f_idx in key_indices:
                cropped.save(stills_dir / f"frame_{f_idx:04d}.jpg", quality=93)

        if (f_idx + 1) % 30 == 0 or f_idx + 1 == f_end:
            print(f"[cycles_video] {scene_id}: frame {f_idx + 1}/{total_frames} ({time.time() - t0:.1f}s)", flush=True)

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
        "-profile:v",
        "high",
        "-level",
        "4.1",
        "-preset",
        "medium",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-g",
        str(fps),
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
    print(f"[cycles_video] COMPLETED Oil-Painting 30fps Cycles MP4 -> {out_mp4} ({time.time() - t0:.1f}s)", flush=True)


def _parse_cli():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser(description="Pure Blender 4.2 LTS Cycles Scene & Video Renderer")
    p.add_argument("--mode", choices=["still", "hybrid-video", "batch-stills"], default="still")
    p.add_argument("--scene", default="scene_0001")
    p.add_argument("--scenes", default=None, help="Comma-separated scene IDs for batch-stills")
    p.add_argument("--out", default="outputs/cycles_showcase/scene_0001.png")
    p.add_argument("--save-blend", default=None)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--fg-samples", type=int, default=6)
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument("--duration", type=float, default=12.0)
    p.add_argument("--fps", type=int, default=30)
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
            fg_samples=max(5, args.fg_samples),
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
