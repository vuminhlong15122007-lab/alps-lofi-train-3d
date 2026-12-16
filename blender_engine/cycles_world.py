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
GLB_DIR = REPO_ROOT / "models" / "glb"
sys.path.insert(0, str(REPO_ROOT))


def _glb_exists(slug: str | None) -> bool:
    return bool(slug) and (GLB_DIR / f"{slug}.glb").is_file()


def _resolve_glb_slug(primary: str | None, fallback: str) -> str:
    if primary and _glb_exists(primary):
        return primary
    return fallback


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
from blender_engine.world_atlas import get_region_profile, get_sub_location  # noqa: E402


def _get_scene_sub_loc(spec: dict) -> tuple[dict, dict, float]:
    region_id = spec["region"]["id"]
    region_profile = get_region_profile(region_id)
    sub_spec = spec.get("sub_location") or {}
    sub_loc = dict(get_sub_location(region_id, sub_spec.get("id")))
    topo = spec.get("topology", {})
    for key in (
        "stage_layout",
        "bridge_type",
        "arch_count",
        "curve_radius",
        "left_tunnel",
        "right_tunnel",
        "has_station",
        "has_crossing_gate",
        "has_oasis",
        "has_chalets",
        "flora_density",
        "water_boats",
    ):
        if key in sub_spec:
            sub_loc[key] = sub_spec[key]
        elif key in topo:
            sub_loc[key] = topo[key]
    mirror_x = -1.0 if (spec.get("mirror_x") or topo.get("mirror_x")) else 1.0
    return region_profile, sub_loc, mirror_x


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
    region_id: str = "swiss_alps_landwasser",
    train_livery: str = "swiss_crimson",
    vehicle_index: int = 0,
) -> list[bpy.types.Object]:
    glb_path = REPO_ROOT / "models" / "glb" / f"{slug}.glb"
    if not glb_path.exists():
        return []
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    added = [o for o in bpy.data.objects if o not in before]
    if harmonize_kind:
        harmonize_imported_materials(
            added,
            harmonize_kind,
            window_emission=window_emission,
            region_id=region_id,
            train_livery=train_livery,
            vehicle_index=vehicle_index,
        )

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


def _smax(a: float, b: float, k: float = 4.5) -> float:
    h = max(k - abs(a - b), 0.0) / k
    return max(a, b) + h * h * k * 0.25


def _mesa_monolith(
    mx: float,
    y: float,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    height: float,
    warp_x: float,
    warp_y: float,
    thumb: tuple[float, float, float, float, float] | None = None,
) -> float:
    wx = (mx - cx + warp_x) / rx
    wy = (y - cy + warp_y) / ry
    r = math.hypot(wx, wy)
    talus = height * 0.34 * math.exp(-((r / 1.55) ** 2.0))
    bench = height * 0.60 * math.exp(-((r / 1.12) ** 4.2))
    cap = height * math.exp(-(r ** 5.2))
    val = _smax(_smax(talus, bench, k=3.5), cap, k=3.0)
    if thumb is not None:
        tx, ty, trx, try_, th = thumb
        tr = math.hypot((mx - tx + warp_x * 0.45) / trx, (y - ty + warp_y * 0.45) / try_)
        t_talus = th * 0.38 * math.exp(-((tr / 1.50) ** 2.0))
        t_shaft = th * math.exp(-(tr ** 4.4))
        val = _smax(val, _smax(t_talus, t_shaft, k=2.5), k=4.0)
    return val


def build_height_sampler(spec: dict, bridge_half: float, track_y_fn, water_z: float | None = None):
    """Multi-Biome World Terrain Heightfield supporting all 12 destinations and 9 Core v5 stage topologies."""
    seed = int(spec["seed"])
    tv = spec.get("terrain_variation") or {}
    t_seed = int(tv.get("terrain_seed", seed))
    canyon_w_scale = float(tv.get("canyon_width_scale", 1.0))
    ridge_h_scale = float(tv.get("ridge_height_scale", 1.0))
    nx_shift = float(tv.get("noise_shift_x", 0.0))
    ny_shift = float(tv.get("noise_shift_y", 0.0))

    region_id = spec["region"]["id"]
    _, sub_loc, mirror_x = _get_scene_sub_loc(spec)
    stage_layout = sub_loc.get("stage_layout", spec["topology"].get("stage_layout", "grand_viaduct"))
    canyon_depth = float(spec["region"]["canyon_depth"])
    eff_water_z = float(water_z) if water_z is not None else (-canyon_depth + 0.35)
    ridge_h = float(spec["region"]["ridge_height"]) * ridge_h_scale
    has_lake = bool(spec["region"].get("has_lake", False))
    has_oasis = bool(sub_loc.get("has_oasis", region_id == "egypt_sahara_oasis"))

    def sample_z(x: float, y: float) -> float:
        mx = x * mirror_x
        rx = river_center_x(y, seed) * mirror_x
        ty = track_y_fn(x)
        dy_track = y - ty

        sx_n = mx + nx_shift
        sy_n = y + ny_shift
        hills = fbm2(sx_n * 0.017 + 2.1, sy_n * 0.017 - 1.3, t_seed, 4)
        ridge = ridged_fbm2(sx_n * 0.011 - 1.4, sy_n * 0.011 + 2.7, t_seed + 307, 4)
        crag = fbm2(sx_n * 0.045, sy_n * 0.045, t_seed + 709, 3) * 2.4 + (ridged_fbm2(sx_n * 0.09, sy_n * 0.09, t_seed + 911, 3) - 0.5) * 1.4

        # ------------------------------------------------------------------
        # Topology A1: River Delta Flatland & Low Trestle Bridge (Nile / Mekong / Floodplain)
        # ------------------------------------------------------------------
        if stage_layout == "river_delta_flatland":
            if region_id == "egypt_sahara_oasis":
                dune_wave = math.sin(mx * 0.042 + y * 0.022 + (seed % 7)) * 1.35 + math.sin(mx * 0.017 - y * 0.028) * 1.85
                bank_s = min(1.0, max(0.0, (abs(x - rx) - 32.0) / 36.0))
                z = -1.75 + bank_s * (dune_wave + (hills - 0.5) * 4.2) + (1.0 - bank_s) * ((hills - 0.5) * 1.2)
                pyr_flat = min(1.0, max(0.0, (y - 125.0) / 35.0))
                z = max(eff_water_z + 0.65, z * (1.0 - pyr_flat * 0.78) + (-2.05) * (pyr_flat * 0.78))
            else:
                outer = min(1.0, max(0.0, (abs(x) - 54.0) / 48.0))
                outer_s = outer * outer * (3.0 - 2.0 * outer)
                z = -1.75 + (hills - 0.48) * 2.6 + outer_s * (6.5 + ridge * 7.5)
            # Wide meandering alluvial river channel beneath central trestle spans
            chan_w = 27.0 if y < 145.0 else 32.0
            chan_mask = math.exp(-(((x - rx) / chan_w) ** 4))
            z = z * (1.0 - chan_mask * 0.94) + (eff_water_z - 1.85) * (chan_mask * 0.94)
            # Natural bank embankment approaches ONLY outside trestle abutments
            approach_s = min(1.0, max(0.0, (abs(x) - (bridge_half - 3.5)) / 7.5))
            if approach_s > 0.0:
                emb_mask = math.exp(-((dy_track / 5.2) ** 2)) * (approach_s * approach_s * (3.0 - 2.0 * approach_s))
                z = z * (1.0 - emb_mask * 0.94) + (-0.03) * (emb_mask * 0.94)
            return z

        # ------------------------------------------------------------------
        # Topology A2: Desert Mesa Corridor & Sandstone Caravan Crossing
        # ------------------------------------------------------------------
        if stage_layout == "desert_mesa_corridor":
            dune_wave = math.sin(mx * 0.044 + y * 0.025 + (seed % 7)) * 1.9 + math.sin(mx * 0.018 - y * 0.031) * 2.4
            if region_id == "usa_grand_canyon":
                flank = min(1.0, max(0.0, (abs(mx - 4.0) - 66.0) / 48.0))
                flank_s = flank * flank * (3.0 - 2.0 * flank)
                depth_s = min(1.0, max(0.0, (y - 18.0) / 52.0))
                raw_side = (7.0 + ridge * 9.0 + hills * 4.5) * flank_s * depth_s
                side_elev = raw_side - 0.65 * math.sin(raw_side * (math.tau / 7.5))
                wx = (fbm2(mx * 0.032 + 1.7, y * 0.032 - 0.9, seed + 401, 3) - 0.5) * 10.5
                wy = (fbm2(mx * 0.032 - 2.3, y * 0.032 + 1.4, seed + 521, 3) - 0.5) * 8.5
                b1 = _mesa_monolith(mx, y, -74.0, 148.0, 24.0, 18.0, 42.0, wx, wy, thumb=(-46.0, 144.0, 7.2, 7.2, 28.0))
                b2 = _mesa_monolith(mx, y, 6.0, 180.0, 26.0, 19.0, 36.0, wx, wy)
                b3 = _mesa_monolith(mx, y, 84.0, 136.0, 34.0, 19.0, 44.0, wx, wy, thumb=(54.0, 146.0, 14.0, 13.0, 26.0))
                butte_h = max(b1, b2, b3)
                butte_h = max(0.0, butte_h - 0.65 * math.sin(butte_h * (math.tau / 8.5))) + crag * 0.35 * min(1.0, butte_h / 18.0)
                z = max(eff_water_z + 0.65, -2.25 + dune_wave * 0.55 + (hills - 0.5) * 3.0 + side_elev + butte_h)
            else:
                flank = min(1.0, max(0.0, (abs(mx - 6.0) - 42.0) / 46.0))
                flank_s = flank * flank * (3.0 - 2.0 * flank)
                depth_s = min(1.0, max(0.0, (y - 18.0) / 52.0))
                raw_mesa = (10.0 + ridge * 18.0 + hills * 8.0) * flank_s * depth_s
                stepped_mesa = math.floor(raw_mesa / 4.2) * 4.2 + 1.8
                mesa_elev = raw_mesa * 0.38 + stepped_mesa * 0.62 if flank_s * depth_s > 0.05 else 0.0
                z = max(eff_water_z + 0.65, -2.25 + dune_wave * (1.0 - 0.55 * flank_s) + (hills - 0.5) * 4.4 + mesa_elev)
            if has_oasis:
                oasis_r2 = ((mx - 18.0) / 24.0) ** 2 + ((y + 26.0) / 15.0) ** 2
                oasis_mask = math.exp(-(oasis_r2 * 1.45))
                z = z * (1.0 - oasis_mask) + (eff_water_z - 1.45) * oasis_mask
            if region_id == "egypt_sahara_oasis":
                pyr_flat = min(1.0, max(0.0, (y - 140.0) / 36.0))
                z = z * (1.0 - pyr_flat * 0.80) + (-2.05) * (pyr_flat * 0.80)
            emb_mask = math.exp(-((dy_track / 5.4) ** 2))
            if emb_mask > 0.005:
                z = z * (1.0 - emb_mask * 0.94) + (-0.03) * (emb_mask * 0.94)
            return z

        # ------------------------------------------------------------------
        # Topology A3: Ground-Level Meadow Valley / Japan Plain / Sahara Oasis / Siberia Taiga
        # ------------------------------------------------------------------
        if stage_layout == "ground_level_meadow_valley":
            if region_id == "egypt_sahara_oasis":
                dune_wave = math.sin(mx * 0.048 + y * 0.026 + (seed % 7)) * 1.65 + math.sin(mx * 0.019 - y * 0.032) * 2.2
                z = max(eff_water_z + 0.65, -2.2 + dune_wave + (hills - 0.5) * 4.8)
                if has_oasis:
                    oasis_r2 = ((mx - 14.0) / 26.0) ** 2 + ((y + 24.0) / 17.0) ** 2
                    oasis_mask = math.exp(-(oasis_r2 * 1.35))
                    z = z * (1.0 - oasis_mask) + (eff_water_z - 1.35) * oasis_mask
                pyr_flat = min(1.0, max(0.0, (y - 125.0) / 36.0))
                z = z * (1.0 - pyr_flat * 0.78) + (-2.05) * (pyr_flat * 0.78)
            elif region_id == "siberia_aurora_birch":
                drift = math.sin(mx * 0.035 + y * 0.02) * 0.85 + (hills - 0.5) * 4.2
                flank = min(1.0, max(0.0, (abs(x) - 26.0) / 48.0))
                flank_s = flank * flank * (3.0 - 2.0 * flank)
                depth_s = min(1.0, max(0.0, (y - 10.0) / 48.0))
                z = -2.1 + drift + flank_s * (6.5 + depth_s * 11.0 + ridge * 5.0)
                stream_mask = math.exp(-(((x - rx) / 9.5) ** 2))
                z = z * (1.0 - stream_mask * 0.88) + (eff_water_z - 1.3) * (stream_mask * 0.88)
            else:
                flank = min(1.0, max(0.0, (abs(x) - 28.0) / 44.0))
                flank_s = flank * flank * (3.0 - 2.0 * flank)
                depth_s = min(1.0, max(0.0, (y - 12.0) / 50.0))
                side_hill = flank_s * (9.5 + ridge * 13.5 + crag * 0.7) * (0.42 + 0.58 * depth_s)
                fore_undul = (hills - 0.45) * 3.8 + crag * 0.35
                center_clear = math.exp(-((x / 26.0) ** 2))
                z = -2.35 + fore_undul + side_hill * (1.0 - 0.55 * center_clear)
                lake_back = math.exp(-(((mx + 10.0) / 22.0) ** 2 + ((y - 16.0) / 13.0) ** 2)) if has_lake else 0.0
                lake_fore = math.exp(-(((mx + 8.0) / 26.0) ** 2 + ((y + 24.0) / 14.0) ** 2)) if has_lake else 0.0
                lake_mask = max(lake_back, lake_fore)
                stream_mask = math.exp(-(((x - rx) / 8.5) ** 2))
                water_m = min(1.0, max(stream_mask * 0.85, lake_mask))
                z = z * (1.0 - water_m) + (eff_water_z - 1.4) * water_m

            emb_mask = math.exp(-((dy_track / 5.4) ** 2))
            if emb_mask > 0.005:
                z = z * (1.0 - emb_mask * 0.94) + (-0.03) * (emb_mask * 0.94)
            return z

        # ------------------------------------------------------------------
        # Topology B: Coastal Cliff Causeway (Vietnam Hai Van / Italy Amalfi / China Guilin / Egypt Red Sea)
        # ------------------------------------------------------------------
        if stage_layout == "coastal_cliff_causeway":
            arch_cnt = int(sub_loc.get("arch_count", spec["topology"]["arch_count"]))
            cove_center_x = -0.5 * 14.0 if (arch_cnt % 2 == 1) else 0.0
            cove_recess = 18.0 * math.exp(-(((x - cove_center_x) / (14.0 * 1.22)) ** 4))
            dy_sea = dy_track - cove_recess
            sea_transition = min(1.0, max(0.0, (dy_sea + 1.4) / 4.4))
            sea_s = sea_transition * sea_transition * (3.0 - 2.0 * sea_transition)
            sea_z = eff_water_z - 2.6 - max(0.0, -dy_sea - 4.0) * 0.10
            cliff_t = min(1.0, max(0.0, (dy_sea - 1.5) / 46.0))
            cliff_s = cliff_t * cliff_t * (3.0 - 2.0 * cliff_t)
            land_h = 2.0 + cliff_s * (26.0 + hills * 14.0 + ridge * min(22.0, ridge_h * 0.30)) + crag * 0.9
            if region_id == "vietnam_haivan_terrace":
                terraced = math.floor(land_h / 2.2) * 2.2 + 1.1
                land_h = land_h * 0.62 + terraced * 0.38
            elif region_id == "china_guilin_karst":
                k1 = 22.0 * math.exp(-(((mx + 42.0) / 24.0) ** 2 + ((y - 68.0) / 24.0) ** 2))
                k2 = 25.0 * math.exp(-(((mx - 36.0) / 26.0) ** 2 + ((y - 76.0) / 26.0) ** 2))
                land_h += (k1 + k2) * cliff_s
            elif region_id == "egypt_sahara_oasis":
                stepped = math.floor(land_h / 4.5) * 4.5 + 1.6
                land_h = min(land_h * 0.45 + stepped * 0.55, 15.5 + (hills - 0.5) * 4.0)

            z = sea_z * (1.0 - sea_s) + land_h * sea_s
            is_tun = (x < 0 and bool(sub_loc.get("left_tunnel"))) or (x > 0 and bool(sub_loc.get("right_tunnel")))
            if is_tun and abs(x) > bridge_half - 1.8 and dy_track > -13.5:
                cape_t = min(1.0, max(0.0, (dy_track + 13.5) / 8.0))
                cape_s = cape_t * cape_t * (3.0 - 2.0 * cape_t)
                lat_t = min(1.0, max(0.0, (abs(dy_track) - 2.35) / 1.55))
                lat_s = lat_t * lat_t * (3.0 - 2.0 * lat_t)
                flank_in = min(1.0, max(0.0, (abs(x) - (bridge_half - 1.0)) / 3.0))
                bore_in = min(1.0, max(0.0, (abs(x) - (bridge_half + 7.2)) / 5.5))
                into = bore_in * (1.0 - lat_s) + max(bore_in, flank_in) * lat_s
                into_s = into * into * (3.0 - 2.0 * into) * cape_s
                headland_z = 11.5 + hills * 12.0 + into_s * 16.0
                z = z * (1.0 - into_s * 0.96) + max(z, headland_z) * (into_s * 0.96)
                if abs(x) > bridge_half - 2.2 and abs(x) < bridge_half + 10.8 and abs(dy_track) < 3.4:
                    bore_start = min(1.0, max(0.0, (abs(x) - (bridge_half - 2.0)) / 1.8))
                    bore_end = min(1.0, max(0.0, ((bridge_half + 10.6) - abs(x)) / 3.4))
                    bore_m = (
                        math.exp(-((dy_track / 2.45) ** 2))
                        * (bore_start * bore_start * (3.0 - 2.0 * bore_start))
                        * (bore_end * bore_end * (3.0 - 2.0 * bore_end))
                    )
                    z = z * (1.0 - bore_m * 0.99) + (-0.12) * (bore_m * 0.99)
            elif dy_sea > -0.5 and z > -0.06:
                track_clear = math.exp(-((dy_track / 4.2) ** 2))
                if track_clear > 0.005:
                    z = z * (1.0 - track_clear * 0.96) + (-0.08) * (track_clear * 0.96)
            return z

        # ------------------------------------------------------------------
        # Topology C: Village Station Crossing & Harbor Promenade
        # ------------------------------------------------------------------
        if stage_layout == "village_station_crossing":
            harbor_t = min(1.0, max(0.0, (dy_track + 1.8) / 4.5))
            harbor_s = harbor_t * harbor_t * (3.0 - 2.0 * harbor_t)
            sea_z = eff_water_z - 2.4
            back_t = min(1.0, max(0.0, (dy_track - 12.0) / 44.0))
            back_s = back_t * back_t * (3.0 - 2.0 * back_t)
            town_terrace = 0.2 + hills * 3.0 + back_s * (16.0 + ridge * 16.0) + crag * 0.65
            if mx < -18.0 and dy_track > 6.5:
                knoll_y = min(1.0, (dy_track - 6.5) / 14.0)
                knoll_y_s = knoll_y * knoll_y * (3.0 - 2.0 * knoll_y)
                town_terrace += min(1.0, (-mx - 18.0) / 24.0) * 5.5 * knoll_y_s
            z = sea_z * (1.0 - harbor_s) + town_terrace * harbor_s
            plaza_x = max(0.0, 1.0 - abs(x) / 56.0)
            plaza_y = math.exp(-(((dy_track - 6.0) / 8.5) ** 2))
            plaza_m = plaza_x * plaza_y
            z = z * (1.0 - plaza_m * 0.88) + (-0.05) * (plaza_m * 0.88)
            if region_id == "egypt_sahara_oasis":
                pyr_flat = min(1.0, max(0.0, (y - 135.0) / 36.0))
                z = z * (1.0 - pyr_flat * 0.80) + (-2.05) * (pyr_flat * 0.80)
            is_tun = (x < 0 and bool(sub_loc.get("left_tunnel"))) or (x > 0 and bool(sub_loc.get("right_tunnel")))
            if not (is_tun and abs(x) > bridge_half - 1.5):
                track_clear = math.exp(-((dy_track / 4.8) ** 2))
                if track_clear > 0.005:
                    z = z * (1.0 - track_clear * 0.97) + (-0.08) * (track_clear * 0.97)
            if is_tun and abs(x) > bridge_half - 1.8 and dy_track > -13.5:
                cape_t = min(1.0, max(0.0, (dy_track + 13.5) / 8.0))
                cape_s = cape_t * cape_t * (3.0 - 2.0 * cape_t)
                lat_t = min(1.0, max(0.0, (abs(dy_track) - 2.35) / 1.55))
                lat_s = lat_t * lat_t * (3.0 - 2.0 * lat_t)
                flank_in = min(1.0, max(0.0, (abs(x) - (bridge_half - 1.0)) / 3.0))
                bore_in = min(1.0, max(0.0, (abs(x) - (bridge_half + 7.2)) / 5.5))
                into = bore_in * (1.0 - lat_s) + max(bore_in, flank_in) * lat_s
                into_s = into * into * (3.0 - 2.0 * into) * cape_s
                headland_z = 11.0 + hills * 11.0 + into_s * 15.0
                z = z * (1.0 - into_s * 0.96) + max(z, headland_z) * (into_s * 0.96)
                if abs(x) > bridge_half - 2.2 and abs(x) < bridge_half + 10.8 and abs(dy_track) < 3.4:
                    bore_start = min(1.0, max(0.0, (abs(x) - (bridge_half - 2.0)) / 1.8))
                    bore_end = min(1.0, max(0.0, ((bridge_half + 10.6) - abs(x)) / 3.4))
                    bore_m = (
                        math.exp(-((dy_track / 2.45) ** 2))
                        * (bore_start * bore_start * (3.0 - 2.0 * bore_start))
                        * (bore_end * bore_end * (3.0 - 2.0 * bore_end))
                    )
                    z = z * (1.0 - bore_m * 0.99) + (-0.12) * (bore_m * 0.99)
            return z

        # ------------------------------------------------------------------
        # Topology D: Dramatic Canyon / Viaduct / Truss Bridge / Tunnel Ledge
        # ------------------------------------------------------------------
        gorge_w = max(18.0, (24.0 + max(0.0, 16.0 - y * 0.06)) * canyon_w_scale)
        if region_id == "norway_flam_fjord":
            gorge_w += 10.0
        dx_abs = abs(x - rx)
        v_wall = min(1.0, max(0.0, (dx_abs - 5.5) / max(18.0, gorge_w + 22.0)))
        v_smooth = v_wall * v_wall * (3.0 - 2.0 * v_wall)

        depth_gain = min(1.0, max(0.0, (y - 2.0) / 50.0))
        is_right_wall = (mx > river_center_x(y, seed) + 4.0) and (mx < river_center_x(y, seed) + 70.0) and (10.0 <= y <= 100.0)
        slope_boost = 1.24 if is_right_wall else 1.0
        raw_elev = (12.0 + hills * 19.0 + ridge * min(24.0, ridge_h * 0.34)) * slope_boost * (0.48 + 0.52 * depth_gain)
        capped_elev = 32.0 * math.tanh(raw_elev / 30.0) + (hills - 0.45) * 7.5
        wall_elev = v_smooth * (canyon_depth + capped_elev)

        if region_id == "usa_grand_canyon":
            wall_elev = wall_elev - 0.95 * math.sin(wall_elev * (math.tau / 7.5))
        elif region_id == "china_guilin_karst":
            k_left = 24.0 * math.exp(-(((mx + 48.0) / 22.0) ** 2 + ((y - 66.0) / 22.0) ** 2))
            k_right = 26.0 * math.exp(-(((mx - 46.0) / 22.0) ** 2 + ((y - 72.0) / 22.0) ** 2))
            wall_elev += k_left + k_right

        z_back = -canyon_depth + wall_elev + crag

        knoll_mask = min(1.0, max(0.0, (dx_abs - 13.0) / 34.0))
        knoll_smooth = knoll_mask * knoll_mask * (3.0 - 2.0 * knoll_mask)
        fore_mound = knoll_smooth * (13.0 + hills * 7.5)
        z_fore = -canyon_depth + fore_mound + crag * 0.5
        x_in_bridge = min(1.0, max(0.0, (bridge_half - 1.5 - abs(x)) / 7.5))
        y_in_front = min(1.0, max(0.0, (6.5 - y) / 9.0))
        arch_dip = (x_in_bridge * x_in_bridge * (3.0 - 2.0 * x_in_bridge)) * (y_in_front * y_in_front * (3.0 - 2.0 * y_in_front))
        z_arch_floor = min(z_fore, -7.2 - (1.0 - knoll_smooth) * 12.0)
        z_fore = z_fore * (1.0 - arch_dip) + z_arch_floor * arch_dip

        t_y = min(1.0, max(0.0, (y + 10.0) / 36.0))
        s_y = t_y * t_y * (3.0 - 2.0 * t_y)
        z = z_fore * (1.0 - s_y) + z_back * s_y

        river_dist = abs(x - rx)
        stream_w = 13.5 if region_id == "norway_flam_fjord" else 7.2
        stream_mask = math.exp(-((river_dist / stream_w) ** 2))
        z = z * (1.0 - stream_mask * 0.92) + (eff_water_z - 1.8) * (stream_mask * 0.92)

        if stage_layout == "mountain_tunnel_ledge" and dy_track > 5.0:
            wb_t = min(1.0, (dy_track - 5.0) / 22.0)
            wb_s = wb_t * wb_t * (3.0 - 2.0 * wb_t)
            z = max(z, 1.5 + wb_s * (27.0 + hills * 12.0))

        tx_emb = min(1.0, max(0.0, (abs(x) - (bridge_half - 10.0)) / 9.0))
        sx = tx_emb * tx_emb * (3.0 - 2.0 * tx_emb)
        if sx > 0.0:
            corr = math.exp(-((dy_track / 5.4) ** 2)) * sx
            is_tun = (x < 0 and bool(sub_loc.get("left_tunnel"))) or (x > 0 and bool(sub_loc.get("right_tunnel")))
            if is_tun:
                # Tight portal flank hug + smoothly tapered tunnel bore end (no cliff clipping or protruding wings)
                lat_t = min(1.0, max(0.0, (abs(dy_track) - 2.35) / 1.55))
                lat_s = lat_t * lat_t * (3.0 - 2.0 * lat_t)
                flank_in = min(1.0, max(0.0, (abs(x) - (bridge_half - 1.0)) / 3.0))
                bore_in = min(1.0, max(0.0, (abs(x) - (bridge_half + 7.2)) / 5.5))
                into = bore_in * (1.0 - lat_s) + max(bore_in, flank_in) * lat_s
                into_s = into * into * (3.0 - 2.0 * into)
                lat_cover = max(0.75, math.exp(-((dy_track / 24.0) ** 2))) if dy_track >= 0.0 else math.exp(-((dy_track / 11.5) ** 2))
                cliff_z = 11.5 + hills * 14.0 + into_s * 16.0
                w_cliff = into_s * lat_cover * 0.96
                z = z * (1.0 - w_cliff) + max(z, cliff_z) * w_cliff
                if abs(dy_track) < 3.4 and abs(x) > bridge_half - 2.2 and abs(x) < bridge_half + 10.8:
                    bore_start = min(1.0, max(0.0, (abs(x) - (bridge_half - 2.0)) / 1.8))
                    bore_end = min(1.0, max(0.0, ((bridge_half + 10.6) - abs(x)) / 3.4))
                    mouth = (
                        math.exp(-((dy_track / 2.45) ** 2))
                        * (bore_start * bore_start * (3.0 - 2.0 * bore_start))
                        * (bore_end * bore_end * (3.0 - 2.0 * bore_end))
                    )
                    z = z * (1.0 - mouth * 0.99) + (-0.12) * (mouth * 0.99)
            else:
                z = z * (1.0 - corr * 0.98) + (-0.10) * (corr * 0.98)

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


DISTANT_MOUNTAIN_PROFILES = {
    "swiss_alps_landwasser": [
        ("MidAlpinePeak", (-115.0, 95.0), (172.0, 260.0), 11.0, 24.0, ("#2F4952", "#385B3C", "#7A7F78", "#DFDFD6", 28.0)),
        ("FarAlpineRidge", (-240.0, 240.0), (265.0, 370.0), 20.0, 52.0, ("#3B5978", "#506E6D", "#6A7B8C", "#F9F4E8", 29.0)),
        ("HorizonAlpineCrest", (-360.0, 360.0), (375.0, 495.0), 26.0, 64.0, ("#4D6E8F", "#648292", "#8193A4", "#FBF6EC", 33.0)),
    ],
    "japan_fuji_sakura": [
        ("MidKyotoHill", (-130.0, 180.0), (168.0, 252.0), 6.0, 14.0, ("#324A42", "#476A48", "#6C7276", "#EFEAE4", 31.0)),
        ("FarFujiVolcano", (-260.0, 340.0), (250.0, 372.0), 10.0, 22.0, ("#364B68", "#4A607A", "#687488", "#FFF9F4", 24.0)),
        ("HorizonFujiMist", (-360.0, 360.0), (380.0, 495.0), 14.0, 30.0, ("#50698B", "#697E99", "#8794A6", "#FBF4EE", 34.0)),
    ],
    "vietnam_haivan_terrace": [
        ("MidHaiVanSpur", (-150.0, 150.0), (172.0, 260.0), 10.0, 24.0, ("#264A4B", "#3A6B4E", "#656E5E", "#DCE2D6", 999.0)),
        ("FarTruongSon", (-260.0, 260.0), (265.0, 375.0), 16.0, 36.0, ("#375D60", "#4A7866", "#748678", "#DCE6DC", 999.0)),
        ("HorizonAnnamMist", (-360.0, 360.0), (380.0, 495.0), 18.0, 40.0, ("#547782", "#698B88", "#8EA49E", "#DCE6E0", 999.0)),
    ],
    "scotland_glenfinnan": [
        ("MidHighlandMoor", (-130.0, 130.0), (172.0, 260.0), 10.0, 22.0, ("#33494A", "#4C5E44", "#746F65", "#DAD7D0", 62.0)),
        ("FarNevisRange", (-240.0, 240.0), (265.0, 370.0), 17.0, 40.0, ("#435A6E", "#5A6C5E", "#7B7C78", "#E6E4DF", 66.0)),
        ("HorizonLochCrest", (-360.0, 360.0), (375.0, 495.0), 20.0, 46.0, ("#5A7188", "#71828A", "#90989D", "#EAEAE6", 70.0)),
    ],
    "norway_flam_fjord": [
        ("MidFjordWall", (-130.0, 130.0), (172.0, 260.0), 12.0, 26.0, ("#23374F", "#334A5E", "#5B6A79", "#E9EEF4", 18.0)),
        ("FarAurlandRidge", (-240.0, 240.0), (265.0, 370.0), 18.0, 42.0, ("#2B4362", "#3E5973", "#64768A", "#EEF2F7", 19.0)),
        ("HorizonNordicGlacier", (-360.0, 360.0), (375.0, 495.0), 20.0, 44.0, ("#3C5576", "#516E88", "#75889B", "#F2F6FA", 21.0)),
    ],
    "usa_grand_canyon": [
        ("MidSandstoneButte", (-185.0, 185.0), (175.0, 265.0), 10.0, 26.0, ("#58382E", "#8A543B", "#B97D56", "#D9AC80", 999.0)),
        ("FarColoradoRim", (-280.0, 280.0), (265.0, 380.0), 16.0, 38.0, ("#6E4B42", "#9D6850", "#C48E6D", "#E0B995", 999.0)),
        ("HorizonCanyonMesa", (-390.0, 390.0), (380.0, 505.0), 20.0, 44.0, ("#886862", "#B28674", "#D0A38B", "#E6C6A8", 999.0)),
    ],
    "italy_amalfi_tuscany": [
        ("MidAmalfiSpur", (-145.0, 145.0), (172.0, 260.0), 9.0, 20.0, ("#32506A", "#4A6E58", "#8A8270", "#D6CBB8", 999.0)),
        ("FarApennineCrest", (-245.0, 245.0), (265.0, 370.0), 14.0, 32.0, ("#496A85", "#608074", "#989388", "#DED8CB", 999.0)),
        ("HorizonTyrrhenian", (-360.0, 360.0), (375.0, 495.0), 16.0, 34.0, ("#6483A0", "#7C9796", "#ACA89E", "#E6E2D8", 999.0)),
    ],
    "greece_santorini_aegean": [
        ("MidCalderaRim", (-145.0, 145.0), (172.0, 260.0), 8.0, 18.0, ("#385A79", "#55747B", "#8D8B84", "#DFDDD6", 999.0)),
        ("FarAegeanIsle", (-250.0, 250.0), (265.0, 370.0), 11.0, 24.0, ("#4E7292", "#6A8698", "#9CA0A4", "#E6E5E0", 999.0)),
        ("HorizonCyclades", (-360.0, 360.0), (375.0, 495.0), 12.0, 26.0, ("#6A8AA8", "#839DAE", "#B0B4B8", "#ECEBE8", 999.0)),
    ],
    "egypt_sahara_oasis": [
        ("MidDuneWave", (-180.0, 180.0), (270.0, 345.0), 2.0, 9.0, ("#7C593D", "#A87B51", "#CEA16A", "#E9C592", 999.0)),
        ("FarDesertPlateau", (-270.0, 270.0), (350.0, 445.0), 4.0, 12.0, ("#8D6A4E", "#B68C64", "#D8B07E", "#EED1A4", 999.0)),
        ("HorizonSaharaMist", (-380.0, 380.0), (450.0, 560.0), 6.0, 14.0, ("#A28068", "#C49E7A", "#E2BE92", "#F2DBB5", 999.0)),
    ],
    "china_guilin_karst": [
        ("MidGuilinKarst", (-140.0, 140.0), (168.0, 255.0), 12.0, 34.0, ("#2B4D48", "#3B695B", "#618678", "#9BBAA9", 999.0)),
        ("FarKarstPinnacles", (-250.0, 250.0), (260.0, 370.0), 18.0, 48.0, ("#3E6463", "#507D73", "#74988C", "#B0CBBF", 999.0)),
        ("HorizonLiRiverMist", (-360.0, 360.0), (375.0, 495.0), 22.0, 52.0, ("#567B7D", "#6C928D", "#8EAD9F", "#C8DDD4", 999.0)),
    ],
    "siberia_aurora_birch": [
        ("MidTaigaCrest", (-140.0, 140.0), (172.0, 260.0), 6.0, 16.0, ("#283B5C", "#3A4E6E", "#65748A", "#E4EAF2", 6.0)),
        ("FarUralSnowRidge", (-250.0, 250.0), (265.0, 370.0), 11.0, 26.0, ("#344C72", "#476084", "#728298", "#EDF1F7", 7.0)),
        ("HorizonPolarCrest", (-360.0, 360.0), (375.0, 495.0), 14.0, 30.0, ("#456087", "#5A7499", "#8394AB", "#F2F5FA", 8.0)),
    ],
    "peru_andes_machupicchu": [
        ("MidAndesCloudSpur", (-130.0, 130.0), (172.0, 260.0), 14.0, 30.0, ("#2B4845", "#3C6747", "#6F786C", "#F4EFE6", 44.0)),
        ("FarCordilleraPeak", (-240.0, 240.0), (265.0, 370.0), 22.0, 52.0, ("#385A68", "#4D7466", "#74817B", "#F8F4EC", 46.0)),
        ("HorizonIncaGlacier", (-360.0, 360.0), (375.0, 495.0), 26.0, 62.0, ("#4D6E85", "#648486", "#889496", "#FBF7F0", 48.0)),
    ],
}


def build_distant_mountain_layers(spec: dict, col: bpy.types.Collection, terrain_mat: bpy.types.Material):
    """Build 3 iconic oil-painted distant massif layers (Matterhorn Alps, Mt. Fuji, Guilin Karsts, Grand Canyon Mesas, etc.)."""
    seed = int(spec["seed"])
    tv = spec.get("terrain_variation") or {}
    t_seed = int(tv.get("terrain_seed", seed))
    ridge_h_scale = float(tv.get("ridge_height_scale", 1.0))
    nx_shift = float(tv.get("noise_shift_x", 0.0)) * 0.45
    ny_shift = float(tv.get("noise_shift_y", 0.0)) * 0.35

    region_id = spec["region"]["id"]
    _, sub_loc, mirror_x = _get_scene_sub_loc(spec)
    stage_layout = sub_loc.get("stage_layout", spec["topology"].get("stage_layout", "grand_viaduct"))
    layers = DISTANT_MOUNTAIN_PROFILES.get(region_id, DISTANT_MOUNTAIN_PROFILES["swiss_alps_landwasser"])
    mid_z_fn = None

    for idx, (name, xr, yr, base_h, amp_h, palette) in enumerate(layers):
        sh_hex, sl_hex, rk_hex, sn_hex, snow_z = palette
        mat = make_cycles_distant_mountain_material(
            f"{name}_Mat_{region_id}", sh_hex, sl_hex, rk_hex, sn_hex, snow_z=snow_z
        )

        y_mid = 0.5 * (yr[0] + yr[1])
        y_half = 0.5 * (yr[1] - yr[0])
        eff_amp_h = amp_h * (0.85 + 0.15 * ridge_h_scale)

        def _ridge_z(
            x: float,
            y: float,
            idx=idx,
            y_mid=y_mid,
            y_half=y_half,
            base_h=base_h,
            amp_h=eff_amp_h,
            region_id=region_id,
            stage_layout=stage_layout,
        ):
            xm = x * mirror_x
            xn = xm + nx_shift
            yn = y + ny_shift
            env = max(0.0, 1.0 - ((y - y_mid) / y_half) ** 2)
            r_main = ridged_fbm2(xn * 0.017 + idx * 3.7, yn * 0.015, t_seed + 900 + idx * 137, 5)
            r_fine = ridged_fbm2(xn * 0.048 - idx * 2.1, yn * 0.040, t_seed + 1400 + idx * 71, 4)
            crag = fbm2(xn * 0.036, yn * 0.036, t_seed + 1700 + idx * 43, 3) * 5.8 - 2.6

            if region_id == "japan_fuji_sakura":
                if idx == 0:
                    center_dip = 1.0 - 0.68 * math.exp(-(((xm - 58.0) / 56.0) ** 2))
                    return -18.0 + env * center_dip * (base_h + r_main * amp_h * 0.65 + crag * 0.6)
                elif idx == 1:
                    fuji_r = math.hypot((xm - 88.0) / 108.0, (y - 296.0) / 54.0)
                    fuji_slope = math.exp(-(fuji_r ** 1.48) * 1.18)
                    cone_h = min(68.0, 84.0 * fuji_slope)
                    flanks = base_h + r_main * amp_h * 0.45 + r_fine * 4.5
                    return -14.0 + max(env * flanks, cone_h)
                else:
                    return -16.0 + env * (base_h + r_main * amp_h * 0.6 + crag * 0.8)

            if region_id == "china_guilin_karst":
                karst_sum = 0.0
                peaks = [(-110, 215, 22, 34), (-48, 205, 19, 44), (16, 222, 24, 48), (78, 212, 20, 40)] if idx == 0 else (
                    [(-165, 315, 34, 52), (-78, 305, 28, 62), (0, 320, 32, 66), (92, 310, 30, 58), (180, 318, 35, 50)]
                    if idx == 1 else
                    [(-210, 425, 44, 62), (-85, 435, 38, 70), (42, 420, 40, 72), (175, 430, 42, 60)]
                )
                for px, py, pr, ph in peaks:
                    d2 = ((xm - px) / pr) ** 2 + ((y - py) / (pr * 0.85)) ** 2
                    karst_sum = max(karst_sum, ph * (math.exp(-d2) ** 1.25))
                return -20.0 + max(env * (base_h + r_fine * 6.0), env * 0.35 * base_h + karst_sum + crag * 0.7)

            if region_id == "usa_grand_canyon":
                wx = (fbm2(xn * 0.02 + idx * 1.9, yn * 0.02, t_seed + 1901, 3) - 0.5) * 16.0
                wy = (fbm2(xn * 0.02 - 1.3, yn * 0.02 + idx * 2.1, t_seed + 2011, 3) - 0.5) * 12.0
                if idx == 0:
                    if stage_layout == "desert_mesa_corridor":
                        mesas = [(-118.0, 224.0, 48.0, 22.0, 40.0, None), (46.0, 228.0, 40.0, 20.0, 36.0, None)]
                    else:
                        mesas = [(-104.0, 214.0, 42.0, 22.0, 38.0, None), (6.0, 232.0, 34.0, 18.0, 26.0, None), (102.0, 216.0, 44.0, 22.0, 42.0, None)]
                elif idx == 1:
                    mesas = [(-148.0, 322.0, 74.0, 28.0, 48.0, None), (-8.0, 332.0, 62.0, 26.0, 40.0, None), (138.0, 318.0, 78.0, 28.0, 52.0, None)]
                else:
                    mesas = [(-195.0, 442.0, 104.0, 32.0, 50.0, None), (22.0, 450.0, 110.0, 32.0, 46.0, None), (212.0, 438.0, 100.0, 32.0, 54.0, None)]
                mesa_h = max((_mesa_monolith(xm, y, cx, cy, rx, ry, mh, wx, wy, th) for cx, cy, rx, ry, mh, th in mesas), default=0.0)
                base_rim = env * (base_h * 0.45 + r_main * amp_h * 0.25)
                h_tot = max(base_rim, env * 0.25 * base_h + mesa_h + crag * 0.45)
                h_tot = h_tot - 0.85 * math.sin(h_tot * (math.tau / 9.5))
                return -20.0 + h_tot

            if region_id == "egypt_sahara_oasis":
                wave = math.sin(xn * 0.025 + idx * 1.4) * 3.5 + r_main * amp_h * 0.65
                return -10.0 + env * (base_h + wave + crag * 0.4)

            if region_id in ("vietnam_haivan_terrace", "italy_amalfi_tuscany", "greece_santorini_aegean"):
                sea_dip = 1.0 - 0.55 * math.exp(-(((xm - 20.0) / 95.0) ** 2))
                return -20.0 + env * sea_dip * (base_h + r_main * amp_h * 0.68 + r_fine * 9.0 + crag * 0.8)

            if region_id == "siberia_aurora_birch":
                return -18.0 + env * (base_h + r_main * amp_h * 0.58 + r_fine * 5.5 + crag * 0.6)

            if idx == 0:
                lobe_l = math.exp(-(((xm + 28.0) / 26.0) ** 2)) * (amp_h * 0.54)
                lobe_r = math.exp(-(((xm - 34.0) / 30.0) ** 2)) * (amp_h * 0.48)
                saddle = 1.0 - 0.36 * math.exp(-(((xm - 2.0) / 14.0) ** 2))
                side_taper = math.exp(-((xm / 72.0) ** 2))
                return -22.0 + env * side_taper * saddle * (
                    base_h + r_main * amp_h * 0.62 + r_fine * 8.5 + lobe_l + lobe_r + crag
                )
            elif idx == 1:
                lobe_1 = math.exp(-(((xm + 48.0) / 46.0) ** 2)) * (amp_h * 0.56)
                lobe_2 = math.exp(-(((xm - 24.0) / 42.0) ** 2)) * (amp_h * 0.62)
                return -22.0 + env * (base_h + r_main * amp_h * 0.68 + r_fine * 11.0 + lobe_1 + lobe_2 + crag)
            else:
                lobe_a = math.exp(-(((xm + 92.0) / 60.0) ** 2)) * (amp_h * 0.60)
                lobe_b = math.exp(-(((xm - 16.0) / 52.0) ** 2)) * (amp_h * 0.68)
                lobe_c = math.exp(-(((xm - 125.0) / 58.0) ** 2)) * (amp_h * 0.56)
                return -22.0 + env * (base_h + r_main * amp_h * 0.70 + r_fine * 13.0 + lobe_a + lobe_b + lobe_c + crag)

        nx_m, ny_m = (168, 42) if region_id == "usa_grand_canyon" else (140, 34)
        build_smooth_terrain_mesh(name, col, xr, yr, nx_m, ny_m, _ridge_z, mat)
        if idx == 0:
            mid_z_fn = _ridge_z
    return mid_z_fn


def _compute_camera_pose(
    spec: dict,
    bridge_half: float,
    track_y_fn,
    water_z: float,
    sample_z,
    u: float,
    lock_camera: bool,
    head_x: float | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    """Return (cam_loc, cam_euler_xyz, focal_lens_mm) for all 14 Core v4 World Tour camera modes."""
    mode = spec["camera"]["mode"]
    region_id = spec["region"]["id"]
    _, sub_loc, mirror_x = _get_scene_sub_loc(spec)
    stage_layout = sub_loc.get("stage_layout", spec["topology"].get("stage_layout", "grand_viaduct"))
    flat = stage_layout in ("ground_level_meadow_valley", "river_delta_flatland", "desert_mesa_corridor")
    drift = 0.0 if lock_camera else (u - 0.5)
    direction = -1.0 if spec["consist"]["direction"] == "R2L" else 1.0

    # Legacy v3 mode aliases mapped to Core v4 modes
    alias_map = {
        "telephoto_viaduct_drift": "telephoto_compressed_horizon",
        "three_quarter_hero_approach": "trackside_leading_line_front",
        "aerial_birdseye_sweep": "high_aerial_drone_sweep",
        "rear_three_quarter_departure": "trackside_leading_line_rear",
        "coastal_water_reflection": "waterline_mirror_reflection",
        "village_harbor_street_view": "station_platform_life",
    }
    mode = alias_map.get(mode, mode)

    # Preserve verified Alps showcase framing verbatim on unmirrored Swiss viaduct hero scenes
    if mode == "telephoto_compressed_horizon" and region_id == "swiss_alps_landwasser" and stage_layout in (
        "grand_viaduct",
        "sweeping_curved_viaduct",
    ) and mirror_x > 0:
        loc = (drift * 4.5, -154.0 + abs(drift) * 2.0, 14.5)
        rot = (math.radians(86.8), 0.0, math.radians(drift * 1.3))
        return loc, rot, 55.0

    world_space_x = False

    if mode == "epic_wide_establishing":
        loc = [-24.0 + drift * 7.5, -96.0 + drift * 3.0, 9.2 if flat else 13.5]
        tgt = [2.0, track_y_fn(2.0) + 18.0, 6.2]
        lens = 30.0
    elif mode == "telephoto_compressed_horizon":
        loc = [drift * 5.5, -145.0 + abs(drift) * 2.5, 9.5 if flat else 14.2]
        tgt = [0.0, track_y_fn(0.0) + 14.0, 5.8]
        lens = 56.0
    elif mode == "trackside_leading_line_front":
        loc = [-38.0 + drift * 6.0, -32.0 + drift * 3.0, 4.4 if flat else 7.8]
        tgt = [6.0, track_y_fn(6.0) + 10.0, 4.4]
        lens = 36.0
    elif mode == "trackside_leading_line_rear":
        loc = [38.0 - drift * 6.0, -34.0 + drift * 2.5, 4.6 if flat else 8.2]
        tgt = [-8.0, track_y_fn(-8.0) + 16.0, 6.4]
        lens = 36.0
    elif mode == "low_angle_monumental_up":
        low_z = max(water_z + 2.8, -1.2 if flat else -11.0)
        loc = [16.0 + drift * 4.5, -34.0, low_z]
        tgt = [-2.0, track_y_fn(0.0) + 8.0, 9.6]
        lens = 29.0
    elif mode == "high_aerial_drone_sweep":
        loc = [-32.0 + drift * 12.0, -76.0 + drift * 6.0, 35.0 - drift * 2.0]
        tgt = [4.0, track_y_fn(4.0) + 16.0, 1.8]
        lens = 32.0
    elif mode == "reverse_bank_vista":
        loc = [-28.0 + drift * 6.0, track_y_fn(0.0) + 50.0, 10.2 if flat else 14.8]
        tgt = [4.0, track_y_fn(4.0) - 8.0, 4.2]
        lens = 35.0
    elif mode == "foreground_framed_parallax":
        loc = [22.0 - drift * 8.0, -94.0, 5.5 if flat else 11.8]
        tgt = [-2.0, track_y_fn(-2.0) + 16.0, 6.6]
        lens = 44.0
    elif mode == "waterline_mirror_reflection":
        sea_cam_z = max(water_z + 2.4, -0.4 if flat else -4.6)
        loc = [28.0 - drift * 6.0, -50.0, sea_cam_z]
        tgt = [-4.0, track_y_fn(-4.0) + 14.0, 4.8]
        lens = 36.0
    elif mode == "tunnel_emergence_dramatic":
        world_space_x = True
        has_l = bool(sub_loc.get("left_tunnel"))
        has_r = bool(sub_loc.get("right_tunnel"))
        tun_sign = -1.0 if (has_l and not has_r) else (1.0 if (has_r and not has_l) else (-1.0 if direction > 0 else 1.0))
        loc = [-tun_sign * 30.0 + drift * 4.5, -42.0, 6.2 if flat else 7.0]
        aim_x = tun_sign * bridge_half * 0.45
        tgt = [aim_x, track_y_fn(aim_x) + 10.0, 5.4]
        lens = 44.0
    elif mode == "station_platform_life":
        loc = [-30.0 + drift * 4.5, -28.0, 4.2 if flat else 4.6]
        tgt = [4.0, track_y_fn(4.0) + 4.0, 3.6]
        lens = 35.0
    elif mode == "panoramic_wide_horizon":
        loc = [drift * 6.0, -84.0, 8.6 if flat else 12.8]
        tgt = [0.0, track_y_fn(0.0) + 30.0, 7.2]
        lens = 26.0
    elif mode == "locomotive_hero_closeup":
        world_space_x = True
        has_l = bool(sub_loc.get("left_tunnel"))
        has_r = bool(sub_loc.get("right_tunnel"))
        hx = direction * 6.0 if (head_x is None or lock_camera) else max(-bridge_half - 4.0, min(bridge_half + 4.0, float(head_x)))
        ahead_x = hx + direction * 18.0
        # Never place closeup camera past a tunnel cliff or canyon abutment wall
        blocked_ahead = (direction > 0 and has_r and ahead_x > bridge_half - 6.0) or (
            direction < 0 and has_l and ahead_x < -bridge_half + 6.0
        )
        if blocked_ahead:
            cam_x = hx - direction * 16.0 + drift * 2.5
            cam_y = track_y_fn(cam_x) - 22.0
            loc = [cam_x, cam_y, 4.2 if flat else 5.8]
            tgt = [hx - direction * 2.0, track_y_fn(hx) + 1.0, 2.8]
            lens = 45.0
        else:
            if not flat:
                ahead_x = max(-bridge_half + 4.0, min(bridge_half - 4.0, ahead_x))
            loc = [ahead_x + drift * 2.5, track_y_fn(hx) - 19.5, 3.8 if flat else 5.2]
            tgt = [hx - direction * 2.5, track_y_fn(hx) + 1.0, 2.5]
            lens = 50.0
    elif mode == "bridge_arch_underlook":
        under_z = max(water_z + 1.9, -1.2 if flat else -7.5)
        loc = [15.0 + drift * 4.0, -24.0, under_z]
        tgt = [0.0, track_y_fn(0.0) + 3.0, 3.2]
        lens = 26.0
    else:
        loc = [drift * 5.0, -142.0 + abs(drift) * 2.0, 9.0 if flat else 14.0]
        tgt = [0.0, track_y_fn(0.0) + 8.0, 5.2]
        lens = 52.0

    if not world_space_x:
        loc[0] *= mirror_x
        tgt[0] *= mirror_x

    # 6-point terrain sightline clearance guard: never clip ground or foreground ridge
    loc[2] = max(loc[2], sample_z(loc[0], loc[1]) + 3.6)
    for s in (0.12, 0.25, 0.40, 0.55, 0.70):
        px = loc[0] + (tgt[0] - loc[0]) * s
        py = loc[1] + (tgt[1] - loc[1]) * s
        ray_z = loc[2] + (tgt[2] - loc[2]) * s
        terr_z = sample_z(px, py) + 1.8
        if ray_z < terr_z:
            lift = (terr_z - ray_z) / max(0.25, 1.0 - s)
            loc[2] += min(lift, 14.0)

    direction_vec = Vector((tgt[0] - loc[0], tgt[1] - loc[1], tgt[2] - loc[2]))
    euler = direction_vec.to_track_quat("-Z", "Y").to_euler()
    return (loc[0], loc[1], loc[2]), (euler.x, euler.y, euler.z), lens


def _build_ribbon_mesh(
    name: str,
    target_col: bpy.types.Collection,
    x_min: float,
    x_max: float,
    track_y_fn,
    profile_pts: list[tuple[float, float]],
    material: bpy.types.Material,
    steps: int = 72,
    skip_fn=None,
):
    """Extrude a clean 2D cross-section profile [(lateral_dy, z), ...] along track_y(x) and close loops."""
    bm = bmesh.new()
    n_prof = len(profile_pts)
    prev_ring = None
    for ci in range(steps + 1):
        cx = x_min + (ci / steps) * (x_max - x_min)
        if skip_fn and skip_fn(cx):
            prev_ring = None
            continue
        cy = track_y_fn(cx)
        dy_dx = (track_y_fn(cx + 0.5) - track_y_fn(cx - 0.5)) / 1.0
        yaw = math.atan2(dy_dx, 1.0)
        nx = -math.sin(yaw)
        ny = math.cos(yaw)
        cur_ring = [bm.verts.new((cx + nx * ly, cy + ny * ly, lz)) for ly, lz in profile_pts]
        if prev_ring is not None:
            for k in range(n_prof):
                nk = (k + 1) % n_prof
                bm.faces.new((prev_ring[k], prev_ring[nk], cur_ring[nk], cur_ring[k]))
        prev_ring = cur_ring
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    target_col.objects.link(obj)
    obj.data.materials.append(material)
    return obj


def _build_river_pier_mesh(
    name: str,
    target_col: bpy.types.Collection,
    x_positions: list[float],
    track_y_fn,
    track_yaw_fn,
    top_z: float,
    bot_z: float,
    material: bpy.types.Material,
):
    """Build pointed masonry/concrete cutwater river piers beneath a low delta trestle."""
    bm = bmesh.new()
    cap_z = top_z - 0.75
    for px in x_positions:
        py = track_y_fn(px)
        yaw = track_yaw_fn(px)
        ca, sa = math.cos(yaw), math.sin(yaw)

        def _tx(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
            return (px + ca * lx - sa * ly, py + sa * lx + ca * ly, lz)

        # Pointed hexagonal cutwater shaft (bot_z -> cap_z) + wider pier cap (cap_z -> top_z)
        shaft_pts = [(-1.35, -2.05), (1.35, -2.05), (1.75, 0.0), (1.35, 2.05), (-1.35, 2.05), (-1.75, 0.0)]
        cap_pts = [(-1.70, -2.45), (1.70, -2.45), (1.70, 2.45), (-1.70, 2.45)]
        bot_v = [bm.verts.new(_tx(lx, ly, bot_z)) for lx, ly in shaft_pts]
        mid_v = [bm.verts.new(_tx(lx, ly, cap_z)) for lx, ly in shaft_pts]
        n_s = len(shaft_pts)
        for k in range(n_s):
            nk = (k + 1) % n_s
            bm.faces.new((bot_v[k], bot_v[nk], mid_v[nk], mid_v[k]))
        c0 = [bm.verts.new(_tx(lx, ly, cap_z)) for lx, ly in cap_pts]
        c1 = [bm.verts.new(_tx(lx, ly, top_z)) for lx, ly in cap_pts]
        for k in range(4):
            nk = (k + 1) % 4
            bm.faces.new((c0[k], c0[nk], c1[nk], c1[k]))
        bm.faces.new(c1)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    target_col.objects.link(obj)
    obj.data.materials.append(material)
    return obj


def _build_tunnel_headland_cap(
    name: str,
    target_col: bpy.types.Collection,
    sign_x: float,
    bridge_half: float,
    track_y_fn,
    water_z: float,
    seed: int,
    material: bpy.types.Material,
    track_yaw_fn=None,
) -> bpy.types.Object:
    """3D smooth rocky overburden arch burying the 10m tunnel barrel while keeping the horseshoe bore open."""
    bm = bmesh.new()
    n_u = 20
    n_k = 17
    inner_rings: list[list] = []
    outer_rings: list[list] = []
    bot_z = min(-2.2, water_z - 2.4)
    r_in = 2.82

    for iu in range(n_u + 1):
        u = iu / n_u
        x_c = sign_x * (bridge_half + 1.85 + u * 14.0)
        y_c = track_y_fn(x_c)
        if track_yaw_fn is not None:
            yaw = track_yaw_fn(x_c)
        else:
            yaw = math.atan2((track_y_fn(x_c + 0.5) - track_y_fn(x_c - 0.5)), 1.0)
        nx = -math.sin(yaw)
        ny = math.cos(yaw)

        gt = min(1.0, u / 0.40)
        grow = gt * gt * (3.0 - 2.0 * gt)
        dy_front = 3.95 + 7.2 * grow
        dy_back = 4.65 + 9.5 * grow
        z_crest = 6.20 + (8.6 + 5.2 * u) * grow

        def _pt(lat: float, zv: float) -> tuple[float, float, float]:
            return (x_c + lat * nx, y_c + lat * ny, zv)

        in_ring = [bm.verts.new(_pt(-r_in, bot_z))]
        out_ring = [bm.verts.new(_pt(-dy_front, bot_z))]
        for ik in range(1, n_k - 1):
            ang = math.pi * (ik - 1) / (n_k - 3)
            ca, sa = math.cos(ang), math.sin(ang)
            in_ring.append(bm.verts.new(_pt(-r_in * ca, 2.60 + r_in * sa)))
            rad_y = dy_front if ca >= 0.0 else dy_back
            lat_o = -rad_y * ca
            px_o, py_o, _ = _pt(lat_o, 0.0)
            crag_j = (fbm2(px_o * 0.075, py_o * 0.075, seed + 733, 3) - 0.5) * 2.1 * grow
            arch_lift = sa ** 0.58
            zo = (bot_z + 0.8) * (1.0 - arch_lift) + (z_crest + crag_j) * arch_lift
            out_ring.append(bm.verts.new((px_o, py_o, max(zo, 2.60 + (r_in + 0.18) * sa))))
        in_ring.append(bm.verts.new(_pt(r_in, bot_z)))
        out_ring.append(bm.verts.new(_pt(dy_back, bot_z)))
        inner_rings.append(in_ring)
        outer_rings.append(out_ring)

    for iu in range(n_u):
        for ik in range(n_k - 1):
            bm.faces.new((outer_rings[iu][ik], outer_rings[iu][ik + 1], outer_rings[iu + 1][ik + 1], outer_rings[iu + 1][ik]))
            bm.faces.new((inner_rings[iu][ik], inner_rings[iu + 1][ik], inner_rings[iu + 1][ik + 1], inner_rings[iu][ik + 1]))
        bm.faces.new((inner_rings[iu][0], outer_rings[iu][0], outer_rings[iu + 1][0], inner_rings[iu + 1][0]))
        bm.faces.new((outer_rings[iu][-1], inner_rings[iu][-1], inner_rings[iu + 1][-1], outer_rings[iu + 1][-1]))

    for ik in range(n_k - 1):
        bm.faces.new((inner_rings[0][ik], inner_rings[0][ik + 1], outer_rings[0][ik + 1], outer_rings[0][ik]))
        bm.faces.new((outer_rings[-1][ik], outer_rings[-1][ik + 1], inner_rings[-1][ik + 1], inner_rings[-1][ik]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        f.smooth = True
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    target_col.objects.link(obj)
    obj.data.materials.append(material)
    return obj


def assemble_cycles_scene(spec: dict, samples: int = 28) -> dict:
    """Build complete Blender 4.2 LTS Cycles World-Tour scene from Core v5 catalog specification."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.fps = 24

    region_id = spec["region"]["id"]
    region_profile, sub_loc, mirror_x = _get_scene_sub_loc(spec)
    stage_layout = sub_loc.get("stage_layout", spec["topology"].get("stage_layout", "grand_viaduct"))
    bridge_type = sub_loc.get("bridge_type", spec["topology"].get("bridge_type", "stone_viaduct"))
    has_aurora = bool(spec["region"].get("has_aurora", region_profile.get("has_aurora", False)))
    mood_preset = setup_cycles_render_and_sky(
        scene,
        spec["mood"]["id"],
        samples=samples,
        region_id=region_id,
        has_aurora=has_aurora,
        sun_azimuth_offset_deg=float(spec.get("sun_azimuth_offset_deg", 0.0)),
        mist_tint_hex=region_profile.get("mist_tint"),
        mist_scale=float(region_profile.get("mist_scale", 1.0)),
    )

    proto_col = make_collection("Prototypes_Hidden")
    env_col = make_collection("Alpine_Environment_Static")
    bridge_col = make_collection("Viaduct_Infrastructure")
    dyn_col = make_collection("Train_And_Steam_Dynamic")

    vl_proto = scene.view_layers[0].layer_collection.children[proto_col.name]
    vl_proto.exclude = True

    win_em = mood_preset["window_emission"]
    is_autumn = spec["region"]["larch_ratio"] >= 0.45 or spec["mood"]["id"] == "autumn_valley"

    protos: dict[str, list[bpy.types.Object]] = {}

    def get_proto(slug: str, harm_kind: str | None = None) -> list[bpy.types.Object]:
        if slug not in protos:
            protos[slug] = import_glb_prototype(
                slug,
                proto_col,
                harmonize_kind=harm_kind,
                window_emission=win_em,
                region_id=region_id,
            )
        return protos[slug]

    topo = spec["topology"]
    span_count = int(sub_loc.get("arch_count", topo["arch_count"]))
    span_len = 14.0
    bridge_half = span_count * span_len * 0.5
    curve_r = float(topo.get("curve_radius", sub_loc.get("curve_radius", 0.0)))

    def track_y(x: float) -> float:
        if abs(curve_r) < 1.0:
            return 0.0
        norm = x / max(28.0, bridge_half)
        return math.copysign(min(18.0, (norm * norm) * (820.0 / abs(curve_r))), curve_r)

    def track_yaw(x: float) -> float:
        dy = (track_y(x + 0.5) - track_y(x - 0.5)) / 1.0
        return math.atan2(dy, 1.0)

    canyon_depth = float(spec["region"]["canyon_depth"])
    if stage_layout in ("ground_level_meadow_valley", "desert_mesa_corridor"):
        water_z = -3.8
    elif stage_layout == "river_delta_flatland":
        water_z = -4.0
    elif stage_layout == "coastal_cliff_causeway":
        water_z = -6.8
    elif stage_layout == "village_station_crossing":
        water_z = -6.4
    else:
        water_z = -canyon_depth + 0.35
    snowline_z = float(spec["region"]["snowline"])

    # 1. Build High-Resolution Smooth-Shaded Biome Terrain + 3 Distant Mountain Layers
    sample_z = build_height_sampler(spec, bridge_half, track_y, water_z=water_z)
    terrain_mat = make_cycles_terrain_material(water_z=water_z, snowline_z=snowline_z, region_id=region_id)
    y_min_terr = -135.0
    y_max_terr = 285.0 if region_id == "egypt_sahara_oasis" else 215.0
    build_smooth_terrain_mesh(
        "AlpineGorgeTerrain",
        env_col,
        x_range=(-148.0, 148.0),
        y_range=(y_min_terr, y_max_terr),
        nx=280,
        ny=260 if region_id == "egypt_sahara_oasis" else 240,
        z_fn=sample_z,
        material=terrain_mat,
    )
    mid_z_fn = build_distant_mountain_layers(spec, env_col, terrain_mat)

    # 2. Build Physical Cycles River / Fjord / Bay / Oasis Water Surface
    water_mat = make_cycles_water_material(flow_offset=0.0, region_id=region_id)
    has_oasis = bool(sub_loc.get("has_oasis", False))
    has_surface_water = stage_layout != "desert_mesa_corridor" or has_oasis
    if has_surface_water:
        is_wide_water = stage_layout in (
            "coastal_cliff_causeway",
            "village_station_crossing",
            "ground_level_meadow_valley",
            "river_delta_flatland",
            "desert_mesa_corridor",
        )
        wx_range = (-148.0, 148.0) if is_wide_water else (-48.0, 48.0)
        build_smooth_terrain_mesh(
            "AlpineRiverSurface",
            env_col,
            x_range=wx_range,
            y_range=(-165.0, y_max_terr - 5.0),
            nx=72 if is_wide_water else 64,
            ny=160,
            z_fn=lambda x, y: water_z + 0.04 * math.sin(x * 1.4 + y * 0.7),
            material=water_mat,
        )

    # 3. Build 9 Distinct Core v4 Stage Layouts + Track + Tunnels (all rail-support structures in bridge_col!)
    cap_mat = make_cycles_stone_viaduct_material(
        f"CyclesViaductLimestone_{region_id}", "#888276", region_id=region_id
    )
    girder_mat = bpy.data.materials.new(f"RiverGirderIron_{region_id}")
    girder_mat.use_nodes = True
    g_bsdf = girder_mat.node_tree.nodes.get("Principled BSDF")
    if g_bsdf is not None:
        g_bsdf.inputs["Base Color"].default_value = hex_rgba("#383C42")
        g_bsdf.inputs["Metallic"].default_value = 0.55
        g_bsdf.inputs["Roughness"].default_value = 0.52

    total_spans = span_count + 2
    full_half = total_spans * span_len * 0.5
    special_span_x: list[float] = []
    no_tunnel_layout = stage_layout in ("ground_level_meadow_valley", "desert_mesa_corridor", "river_delta_flatland")
    has_left_tun = bool(sub_loc.get("left_tunnel")) and not no_tunnel_layout
    has_right_tun = bool(sub_loc.get("right_tunnel")) and not no_tunnel_layout
    rib_x_min = -(bridge_half + 3.5) if has_left_tun else -(full_half + 46.0)
    rib_x_max = (bridge_half + 3.5) if has_right_tun else (full_half + 46.0)

    if stage_layout in ("ground_level_meadow_valley", "desert_mesa_corridor"):
        _build_ribbon_mesh(
            "GroundEmbankmentBerm",
            bridge_col,
            -(full_half + 52.0),
            full_half + 52.0,
            track_y,
            [(-13.5, -6.2), (13.5, -6.2), (2.3, -0.02), (-2.3, -0.02)],
            terrain_mat,
            steps=84,
        )
    elif stage_layout == "river_delta_flatland":
        # Natural alluvial riverbanks outside trestle abutments
        _build_ribbon_mesh(
            "GroundEmbankmentBerm",
            bridge_col,
            -(full_half + 52.0),
            full_half + 52.0,
            track_y,
            [(-11.5, -6.0), (11.5, -6.0), (2.3, -0.02), (-2.3, -0.02)],
            terrain_mat,
            steps=88,
            skip_fn=lambda cx: abs(cx) < bridge_half - 1.5,
        )
        pier_xs = [-bridge_half + k * span_len for k in range(span_count + 1)]
        if bridge_type == "steel_truss_combo":
            for i in range(span_count):
                sx = -bridge_half + (i + 0.5) * span_len
                instantiate_prototype(
                    get_proto("bridge_truss_steel", "village"),
                    bridge_col,
                    location=(sx, track_y(sx), 0.45),
                    yaw_rad=track_yaw(sx),
                    scale=(span_len / 16.0, 1.0, 1.0),
                    prefix=f"RiverTrussSpan_{i:02d}",
                )
                special_span_x.append(sx)
            _build_river_pier_mesh(
                "RiverTrestlePiers", bridge_col, pier_xs, track_y, track_yaw, 0.05, water_z - 5.5, cap_mat
            )
        else:
            _build_ribbon_mesh(
                "RiverTrestleDeck",
                bridge_col,
                -(bridge_half + 2.5),
                bridge_half + 2.5,
                track_y,
                [(-2.25, -1.15), (2.25, -1.15), (2.35, 0.00), (-2.35, 0.00)],
                girder_mat,
                steps=56,
            )
            _build_ribbon_mesh(
                "RiverGirderRailL",
                bridge_col,
                -(bridge_half + 2.5),
                bridge_half + 2.5,
                track_y,
                [(-2.35, -0.15), (-2.08, -0.15), (-2.08, 0.56), (-2.35, 0.56)],
                girder_mat,
                steps=56,
            )
            _build_ribbon_mesh(
                "RiverGirderRailR",
                bridge_col,
                -(bridge_half + 2.5),
                bridge_half + 2.5,
                track_y,
                [(2.08, -0.15), (2.35, -0.15), (2.35, 0.56), (2.08, 0.56)],
                girder_mat,
                steps=56,
            )
            _build_river_pier_mesh(
                "RiverTrestlePiers", bridge_col, pier_xs, track_y, track_yaw, -1.05, water_z - 5.5, cap_mat
            )
    elif stage_layout == "coastal_cliff_causeway":
        mid_arch_idx = {total_spans // 2 - 1, total_spans // 2} if total_spans >= 4 else set()
        for i in mid_arch_idx:
            sx = -full_half + (i + 0.5) * span_len
            instantiate_prototype(
                get_proto("viaduct_arch_span", "viaduct"),
                bridge_col,
                location=(sx, track_y(sx), -0.95),
                yaw_rad=track_yaw(sx),
                prefix=f"CoveSpan_{i:02d}",
            )
            special_span_x.append(sx)

        cove_x_min = (min(special_span_x) - span_len * 0.42) if special_span_x else 1e9
        cove_x_max = (max(special_span_x) + span_len * 0.42) if special_span_x else -1e9
        _build_ribbon_mesh(
            "CoastalSeawallBastion",
            bridge_col,
            rib_x_min,
            rib_x_max,
            track_y,
            [(-4.6, -15.5), (3.6, -15.5), (2.4, 0.00), (-2.4, 0.00)],
            cap_mat,
            steps=220,
            skip_fn=lambda cx: cove_x_min < cx < cove_x_max,
        )
        _build_ribbon_mesh(
            "ViaductDeckCap",
            bridge_col,
            rib_x_min,
            rib_x_max,
            track_y,
            [(-2.25, -0.10), (2.25, -0.10), (2.25, 0.00), (-2.25, 0.00)],
            cap_mat,
            steps=84,
        )
    elif stage_layout == "village_station_crossing":
        _build_ribbon_mesh(
            "VillageStationTerrace",
            bridge_col,
            rib_x_min,
            rib_x_max,
            track_y,
            [(-4.2, -13.5), (9.8, -13.5), (9.8, 0.04), (-2.3, 0.00)],
            cap_mat,
            steps=76,
        )
    else:
        for i in range(total_spans):
            if has_left_tun and i == 0:
                continue
            if has_right_tun and i == total_spans - 1:
                continue
            sx = -full_half + (i + 0.5) * span_len
            sy = track_y(sx)
            yaw = track_yaw(sx)
            slug = "viaduct_arch_span"
            span_z = -0.95
            if bridge_type == "steel_truss_combo" and i == total_spans // 2:
                slug = "bridge_truss_steel"
                span_z = 0.45
                special_span_x.append(sx)
            elif bridge_type == "covered_timber_combo" and i == total_spans // 2:
                slug = "bridge_covered_timber"
                span_z = 0.45
                special_span_x.append(sx)
            sc_x = (span_len / 16.0) if slug == "bridge_truss_steel" else (1.045 if abs(curve_r) >= 1.0 else 1.0)
            harm = "viaduct" if slug == "viaduct_arch_span" else "village"
            instantiate_prototype(
                get_proto(slug, harm),
                bridge_col,
                location=(sx, sy, span_z),
                yaw_rad=yaw,
                scale=(sc_x, 1.0, 1.0),
                prefix=f"ViaductSpan_{i:02d}",
            )

        cap_x_min = -(bridge_half + 2.4) if has_left_tun else -full_half
        cap_x_max = (bridge_half + 2.4) if has_right_tun else full_half
        _build_ribbon_mesh(
            "ViaductDeckCap",
            bridge_col,
            cap_x_min,
            cap_x_max,
            track_y,
            [(-2.18, -0.10), (2.18, -0.10), (2.18, 0.00), (-2.18, 0.00)],
            cap_mat,
            steps=72,
            skip_fn=lambda cx: any(abs(cx - sx) < span_len * 0.47 for sx in special_span_x),
        )

    # Continuous ballast + oak sleepers + steel I-rails across entire track at z = +0.45m
    track_proto = get_proto("track_segment_6m")
    track_steps = int((2.0 * (full_half + 54.0)) / 6.0)
    for ti in range(track_steps + 1):
        tx = -(full_half + 51.0) + ti * 6.0
        if has_left_tun and tx < -(bridge_half + 5.0):
            continue
        if has_right_tun and tx > (bridge_half + 5.0):
            continue
        if any(abs(tx - sx) < (span_len * 0.48) for sx in special_span_x):
            continue
        instantiate_prototype(
            track_proto,
            bridge_col,
            location=(tx, track_y(tx), 0.45),
            yaw_rad=track_yaw(tx),
            prefix=f"Track_{ti:03d}",
        )

    # Stone tunnel portals on tunnel approaches & railway semaphores along flat/station tracks
    if has_left_tun:
        tx_l = -bridge_half - 1.5
        instantiate_prototype(
            get_proto("tunnel_portal_stone", "viaduct"),
            env_col,
            location=(tx_l, track_y(tx_l), 0.0),
            yaw_rad=track_yaw(tx_l) + math.pi,
            prefix="TunnelPortal_Left",
        )
        _build_tunnel_headland_cap(
            "TunnelPortal_HeadlandCap_Left",
            env_col,
            -1.0,
            bridge_half,
            track_y,
            water_z,
            int(spec["seed"]),
            terrain_mat,
            track_yaw_fn=track_yaw,
        )
    if has_right_tun:
        tx_r = bridge_half + 1.5
        instantiate_prototype(
            get_proto("tunnel_portal_stone", "viaduct"),
            env_col,
            location=(tx_r, track_y(tx_r), 0.0),
            yaw_rad=track_yaw(tx_r),
            prefix="TunnelPortal_Right",
        )
        _build_tunnel_headland_cap(
            "TunnelPortal_HeadlandCap_Right",
            env_col,
            1.0,
            bridge_half,
            track_y,
            water_z,
            int(spec["seed"]) + 19,
            terrain_mat,
            track_yaw_fn=track_yaw,
        )
    if stage_layout in ("ground_level_meadow_valley", "desert_mesa_corridor", "river_delta_flatland", "village_station_crossing"):
        sem_proto = get_proto("signal_semaphore", "village")
        cat_proto = get_proto("catenary_pole_wood", "village")
        sem_xs = [-bridge_half - 10.0, bridge_half + 10.0] if stage_layout == "river_delta_flatland" else [-38.0, 38.0]
        for s_idx, sx in enumerate(sem_xs):
            instantiate_prototype(
                sem_proto,
                env_col,
                location=(sx, track_y(sx) + 2.6, 0.0),
                yaw_rad=track_yaw(sx),
                prefix=f"Semaphore_{s_idx}",
            )
        if stage_layout in ("ground_level_meadow_valley", "village_station_crossing") and region_id != "egypt_sahara_oasis":
            for p_idx, px in enumerate(range(-60, 65, 24)):
                instantiate_prototype(
                    cat_proto,
                    env_col,
                    location=(float(px), track_y(float(px)) + 2.5, 0.0),
                    yaw_rad=track_yaw(float(px)),
                    prefix=f"CatPole_{p_idx}",
                )

    # Compute initial camera position so trees/props never occlude camera-to-train sightline (symmetric for reverse_bank!)
    c0_loc, _, _ = _compute_camera_pose(spec, bridge_half, track_y, water_z, sample_z, u=0.45, lock_camera=True)
    sight_targets = [(tx, track_y(tx), 2.2) for tx in (-32.0, -20.0, -8.0, 0.0, 8.0, 20.0, 32.0) if abs(tx) <= bridge_half + 4.0]

    def _in_camera_train_corridor(px: float, py: float, pz: float, prop_h: float = 8.0) -> bool:
        cx, cy, cz = c0_loc
        if math.hypot(px - cx, py - cy) < 16.0 and (pz + prop_h) > (cz - 4.0):
            return True
        for tx, ty, tz in sight_targets:
            dx = tx - cx
            dy = ty - cy
            l2 = dx * dx + dy * dy
            if l2 < 1.0:
                continue
            s = ((px - cx) * dx + (py - cy) * dy) / l2
            if 0.02 < s < 0.98:
                proj_x = cx + dx * s
                proj_y = cy + dy * s
                perp = math.hypot(px - proj_x, py - proj_y)
                ray_z = cz + (tz - cz) * s
                tol = 6.2 + 1.8 * s
                if perp < tol and (pz + prop_h) > (ray_z - 1.5):
                    return True
        return False

    # 4. Place Data-Driven World Landmarks, Stations, Watercraft, Crossing Gates & Regional Flora
    rng = random.Random(int(spec["seed"]) + 2026)
    tv = spec.get("terrain_variation") or {}
    fg_flora_mode = int(tv.get("foreground_flora_cluster", 0))
    sec_cluster_mode = int(tv.get("secondary_cluster_mode", 0))
    landmark_pts: list[tuple[float, float, float]] = []
    bbox_cache: dict[str, tuple[float, float, float, float, float, float]] = {}

    def _get_proto_bbox(slug: str, harm: str) -> tuple[float, float, float, float, float, float]:
        if slug in bbox_cache:
            return bbox_cache[slug]
        objs = get_proto(slug, harm)
        xs, ys, zs = [], [], []
        for o in objs:
            if o.type == "MESH" and o.data and len(o.data.vertices) > 0:
                mat_l = o.matrix_local
                p = o.parent
                while p is not None and p in objs:
                    mat_l = p.matrix_local @ mat_l
                    p = p.parent
                step = 1 if len(o.data.vertices) <= 4096 else max(1, len(o.data.vertices) // 2048)
                for vi in range(0, len(o.data.vertices), step):
                    wc = mat_l @ o.data.vertices[vi].co
                    xs.append(wc.x)
                    ys.append(wc.y)
                    zs.append(wc.z)
        if xs:
            bb = (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))
        else:
            bb = (-4.0, 4.0, -4.0, 4.0, 0.0, 6.0)
        bbox_cache[slug] = bb
        return bb

    def _eval_rotated_corners(
        px: float,
        py: float,
        yaw: float,
        sc: float,
        bb: tuple[float, float, float, float, float, float],
    ) -> tuple[float, float, float, float, tuple[float, float]]:
        x0, x1, y0, y1, _, _ = bb
        xm = 0.5 * (x0 + x1)
        ym = 0.5 * (y0 + y1)
        ca, sa = math.cos(yaw), math.sin(yaw)
        zc = sample_z(px, py)
        c_zs: list[float] = []
        min_cz = 1e9
        low_xy = (px, py)
        pts_local = (
            (x0 * sc, y0 * sc),
            (x0 * sc, y1 * sc),
            (x1 * sc, y0 * sc),
            (x1 * sc, y1 * sc),
            (xm * sc, y0 * sc),
            (xm * sc, y1 * sc),
            (x0 * sc, ym * sc),
            (x1 * sc, ym * sc),
        )
        for ux, uy in pts_local:
            wx = px + ca * ux - sa * uy
            wy = py + sa * ux + ca * uy
            cz = sample_z(wx, wy)
            c_zs.append(cz)
            if cz < min_cz:
                min_cz = cz
                low_xy = (wx, wy)
        max_cz = max(c_zs) if c_zs else zc
        drop = max(zc, max_cz) - min_cz
        return zc, min_cz, max_cz, drop, low_xy

    def _build_retaining_plinth(
        name: str,
        px: float,
        py: float,
        yaw: float,
        sc: float,
        bb: tuple[float, float, float, float, float, float],
        top_z: float,
        bot_z: float,
    ):
        if top_z - bot_z < 0.25:
            return
        x0, x1, y0, y1, _, _ = bb
        tx0, tx1 = x0 * sc * 0.96, x1 * sc * 0.96
        ty0, ty1 = y0 * sc * 0.96, y1 * sc * 0.96
        bx0, bx1 = x0 * sc * 1.03, x1 * sc * 1.03
        by0, by1 = y0 * sc * 1.03, y1 * sc * 1.03
        ca, sa = math.cos(yaw), math.sin(yaw)

        def _wpt(lx_p: float, ly_p: float, lz_p: float) -> tuple[float, float, float]:
            return (px + ca * lx_p - sa * ly_p, py + sa * lx_p + ca * ly_p, lz_p)

        bm = bmesh.new()
        b_v = [bm.verts.new(_wpt(ux, uy, bot_z)) for ux, uy in ((bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1))]
        t_v = [bm.verts.new(_wpt(ux, uy, top_z)) for ux, uy in ((tx0, ty0), (tx1, ty0), (tx1, ty1), (tx0, ty1))]
        for k in range(4):
            nk = (k + 1) % 4
            bm.faces.new((b_v[k], b_v[nk], t_v[nk], t_v[k]))
        bm.faces.new(t_v)
        bm.faces.new(list(reversed(b_v)))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        mesh = bpy.data.meshes.new(f"{name}_Mesh")
        bm.to_mesh(mesh)
        bm.free()
        obj = bpy.data.objects.new(name, mesh)
        env_col.objects.link(obj)
        obj.data.materials.append(cap_mat)

    def place_landmark(slug: str, harm: str, x: float, y: float, scale: float = 1.0, yaw: float = 0.0, z_ovr: float | None = None, prefix: str = "LM"):
        z = z_ovr if z_ovr is not None else (sample_z(x, y) - 0.18)
        instantiate_prototype(
            get_proto(slug, harm),
            env_col,
            location=(x, y, z),
            yaw_rad=yaw,
            scale=(scale, scale, scale),
            prefix=prefix,
        )
        bb = _get_proto_bbox(slug, harm)
        fp_rad = 0.5 * math.hypot((bb[1] - bb[0]) * scale, (bb[3] - bb[2]) * scale)
        protect_r = max(7.5 * scale, fp_rad + 2.5, 18.0 * scale if scale >= 1.8 else 7.5 * scale)
        landmark_pts.append((x, y, protect_r))

    def _near_landmark(x: float, y: float) -> bool:
        return any(math.hypot(x - lx, y - ly) < lr for lx, ly, lr in landmark_pts)

    def _place_slope_grounded_landmark(
        slug: str,
        harm: str,
        lx: float,
        ly: float,
        sc: float,
        yaw: float,
        z_off: float,
        prefix: str,
    ):
        bb = _get_proto_bbox(slug, harm)
        fp_span = max((bb[1] - bb[0]) * sc, (bb[3] - bb[2]) * sc)
        existing_skirt = max(0.0, -bb[4] * sc)
        building_h = max(3.0, (bb[5] - bb[4]) * sc)
        zc, min_cz, _, drop, low_xy = _eval_rotated_corners(lx, ly, yaw, sc, bb)

        # Wide-footprint cliff landmarks: evaluate yaw-rotated 4-corner drop; if > 18m, shift horizontally up to 18m away from cliff drop
        if fp_span >= 6.0 and drop > 18.0:
            rx_here = river_center_x(ly, int(spec["seed"])) * mirror_x
            away_x = -1.0 if lx < rx_here else 1.0
            e_grad = 3.0
            gx = (sample_z(lx + e_grad, ly) - sample_z(lx - e_grad, ly)) / (2.0 * e_grad)
            gy = (sample_z(lx, ly + e_grad) - sample_z(lx, ly - e_grad)) / (2.0 * e_grad)
            ax = lx - low_xy[0]
            ay = ly - low_xy[1]
            dirs: list[tuple[float, float]] = [(away_x, 0.0), (away_x * 0.78, 0.62)]
            for dx_r, dy_r in ((gx, gy), (ax, ay), (away_x + gx * 1.4, gy)):
                nrm = math.hypot(dx_r, dy_r)
                if nrm > 1e-4:
                    dirs.append((dx_r / nrm, dy_r / nrm))

            best_score = drop
            best_pos = (lx, ly)
            for dx_u, dy_u in dirs:
                for dist in (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0):
                    cx = lx + dx_u * dist
                    cy = ly + dy_u * dist
                    if abs(cx) > 132.0 or cy < -38.0 or cy > y_max_terr - 12.0:
                        continue
                    if abs(cy - track_y(cx)) < 10.5:
                        continue
                    c_zc, _, _, c_drop, _ = _eval_rotated_corners(cx, cy, yaw, sc, bb)
                    if c_zc < water_z + 1.0:
                        continue
                    if _in_camera_train_corridor(cx, cy, c_zc, building_h * 0.65):
                        continue
                    score = c_drop + 0.05 * dist
                    if score < best_score:
                        best_score = score
                        best_pos = (cx, cy)
            lx, ly = best_pos
            zc, min_cz, _, drop, _ = _eval_rotated_corners(lx, ly, yaw, sc, bb)

        # Slope-aware foundation sink so uphill & downhill corners embed cleanly without burying the structure
        center_overhang = max(0.0, (zc + z_off) - (min_cz + existing_skirt))
        sink = min(max(center_overhang * 0.70, 0.22 * max(0.0, drop - 1.5)), max(1.8, 0.36 * building_h)) if drop > 1.5 else 0.0
        lz = zc + z_off - sink

        place_landmark(slug, harm, lx, ly, scale=sc, yaw=yaw, z_ovr=lz, prefix=prefix)

        # Guarantee zero air gap on extreme cliff drops via masonry retaining plinth under rotated footprint
        if fp_span >= 5.0 and slug not in ("landmark_torii_gate", "landmark_waterfall_cascade"):
            base_z = lz + min(0.0, bb[4] * sc)
            if base_z > (min_cz - 0.35):
                _build_retaining_plinth(
                    f"{prefix}_Plinth",
                    lx,
                    ly,
                    yaw,
                    sc,
                    bb,
                    top_z=lz + max(0.45, existing_skirt * 0.22),
                    bot_z=min_cz - 3.8,
                )

    # Data-driven sub-location landmarks from world_atlas.py with subtle per-scene seeded jitter & mirroring
    for lm_idx, lm in enumerate(sub_loc.get("landmarks", [])):
        slug = lm["slug"]
        harm = lm.get("harm", "world_landmark")
        base_x = float(lm["x"]) * mirror_x
        base_y = float(lm["y"])
        anchor = lm.get("anchor_mode", "terrain")
        z_off = float(lm.get("z_offset", -0.20))
        if anchor == "horizon_ground" or base_y > 160.0:
            jx = rng.uniform(-5.5, 5.5)
            jy = rng.uniform(-3.0, 3.0)
        else:
            jx = rng.uniform(-3.2, 3.2)
            jy = rng.uniform(-2.2, 2.2)
        lx = base_x + jx
        ly = base_y + jy
        sc = float(lm.get("scale", 1.0)) * rng.uniform(0.95, 1.05)
        yaw = float(lm.get("yaw", 0.0)) * mirror_x + rng.uniform(-0.07, 0.07)
        lm_prefix = lm.get("prefix", f"LM_{lm_idx:02d}")

        if anchor == "water":
            lz = water_z + z_off
            place_landmark(slug, harm, lx, ly, scale=sc, yaw=yaw, z_ovr=lz, prefix=lm_prefix)
        elif anchor == "horizon_ground":
            ly_clamped = min(y_max_terr - 6.0, ly)
            lz = sample_z(lx, ly_clamped) + z_off
            place_landmark(slug, harm, lx, ly, scale=sc, yaw=yaw, z_ovr=lz, prefix=lm_prefix)
        else:
            # Keep foreground non-water landmarks clear of track corridor and firmly grounded on steep slopes
            if abs(ly - track_y(lx)) < 8.5 and ly < 120.0:
                ly = track_y(lx) + (11.0 if ly >= track_y(lx) else -11.0)
            _place_slope_grounded_landmark(slug, harm, lx, ly, sc, yaw, z_off, lm_prefix)

    # Keep lush hero Sakura accent cluster specifically along Fuji/Kyoto pond vistas
    if region_id == "japan_fuji_sakura" and stage_layout in ("ground_level_meadow_valley", "river_delta_flatland", "village_station_crossing"):
        for idx, (sx, sy, ss) in enumerate([
            (-26.0 * mirror_x, track_y(-26.0 * mirror_x) + 12.0, 1.05),
            (4.0 * mirror_x, track_y(4.0 * mirror_x) + 15.0, 1.08),
            (18.0 * mirror_x, track_y(18.0 * mirror_x) + 16.0, 1.05),
            (25.0 * mirror_x, track_y(25.0 * mirror_x) + 20.0, 1.15),
            (41.0 * mirror_x, track_y(41.0 * mirror_x) + 24.0, 1.18),
        ]):
            sz = sample_z(sx, sy)
            if sz > water_z + 0.5 and not _in_camera_train_corridor(sx, sy, sz, 6.5 * ss):
                instantiate_prototype(
                    get_proto("tree_sakura_blossom", "flora_sakura"),
                    env_col,
                    location=(sx, sy, sz - 0.35),
                    yaw_rad=idx * 1.1,
                    scale=(ss, ss, ss),
                    prefix=f"HeroSakura_{idx}",
                )

    # Regional passenger station building + masonry platform apron (with safe GLB fallback)
    if sub_loc.get("has_station") or topo.get("has_station") or stage_layout == "village_station_crossing":
        st_slug = _resolve_glb_slug(region_profile.get("station_slug", "station_alpine_halt"), "station_alpine_halt")
        st_harm = "desert_station" if st_slug == "prop_desert_station_arch" else "village"
        st_x = 4.0 * mirror_x
        st_y = track_y(st_x) + 5.8
        if stage_layout != "village_station_crossing":
            _build_ribbon_mesh(
                "StationPlatformPad",
                bridge_col,
                st_x - 12.0,
                st_x + 12.0,
                track_y,
                [(2.15, -6.5), (9.8, -6.5), (9.8, 0.04), (2.15, 0.04)],
                cap_mat,
                steps=16,
            )
        st_scale = 1.12 if st_slug == "prop_desert_station_arch" else 0.88
        place_landmark(st_slug, st_harm, st_x, st_y, scale=st_scale, yaw=track_yaw(st_x), z_ovr=0.04, prefix="RegionStation_Main")

    # Authentic railway crossing gate on road/desert/delta approaches
    if sub_loc.get("has_crossing_gate") and stage_layout in (
        "ground_level_meadow_valley",
        "desert_mesa_corridor",
        "village_station_crossing",
        "river_delta_flatland",
    ):
        gx = (-bridge_half - 8.0 if stage_layout == "river_delta_flatland" else -24.0) * mirror_x
        gy_far = track_y(gx) + 3.5
        if sample_z(gx, gy_far) > water_z + 0.4 and not _in_camera_train_corridor(gx, gy_far, 0.0, 2.8):
            instantiate_prototype(
                get_proto("prop_rail_crossing_gate", "prop_crossing_gate"),
                env_col,
                location=(gx, gy_far, 0.02),
                yaw_rad=track_yaw(gx),
                scale=(0.95, 0.95, 0.95),
                prefix="RailCrossingGate_Far",
            )
        gx_n = gx + 3.8 * mirror_x
        gy_near = track_y(gx_n) - 3.5
        if sample_z(gx_n, gy_near) > water_z + 0.4 and not _in_camera_train_corridor(gx_n, gy_near, 0.0, 2.8):
            instantiate_prototype(
                get_proto("prop_rail_crossing_gate", "prop_crossing_gate"),
                env_col,
                location=(gx_n, gy_near, 0.02),
                yaw_rad=track_yaw(gx_n) + math.pi,
                scale=(0.95, 0.95, 0.95),
                prefix="RailCrossingGate_Near",
            )

    # Regional watercraft (Nile felucca sailboats / Southeast Asian wooden sampans) on open water
    boat_slug = region_profile.get("water_prop_slug")
    target_boats = int(sub_loc.get("water_boats", 0))
    if boat_slug and target_boats > 0 and has_surface_water:
        boat_pts: list[tuple[float, float]] = []
        boats_placed = 0
        for _ in range(260):
            if boats_placed >= target_boats:
                break
            if stage_layout == "river_delta_flatland":
                by = rng.choice([rng.uniform(-46.0, -14.0), rng.uniform(14.0, 76.0)])
                bx = river_center_x(by, int(spec["seed"])) * mirror_x + rng.uniform(-20.0, 20.0)
            elif stage_layout in ("coastal_cliff_causeway", "village_station_crossing"):
                bx = rng.uniform(-68.0, 68.0)
                by = track_y(bx) - rng.uniform(13.0, 52.0)
            else:
                bx = rng.uniform(-55.0, 55.0)
                by = rng.uniform(-46.0, 62.0)

            if abs(by - track_y(bx)) < 11.0:
                continue
            if sample_z(bx, by) > water_z - 0.55:
                continue
            if math.hypot(bx - c0_loc[0], by - c0_loc[1]) < 18.0:
                continue
            if _in_camera_train_corridor(bx, by, water_z, prop_h=5.0):
                continue
            if any(math.hypot(bx - obx, by - oby) < 10.5 for obx, oby in boat_pts):
                continue
            bs = rng.uniform(0.92, 1.25)
            byaw = rng.uniform(-0.85, 0.85) + (math.pi if rng.random() < 0.5 else 0.0)
            instantiate_prototype(
                get_proto(boat_slug, "prop_boat"),
                env_col,
                location=(bx, by, water_z - 0.08),
                yaw_rad=byaw,
                scale=(bs, bs, bs),
                prefix=f"WaterBoat_{boats_placed:02d}",
            )
            boat_pts.append((bx, by))
            boats_placed += 1

    # Terrain normal helper
    def _normal_z(x: float, y: float) -> float:
        e = 1.1
        dz_dx = (sample_z(x + e, y) - sample_z(x - e, y)) / (2.0 * e)
        dz_dy = (sample_z(x, y + e) - sample_z(x, y - e)) / (2.0 * e)
        return 1.0 / math.sqrt(dz_dx * dz_dx + dz_dy * dz_dy + 1.0)

    andes_canopy = _resolve_glb_slug("tree_andes_cloud_canopy", "tree_pine_scots")
    andes_canopy_h = "world_flora" if _glb_exists("tree_andes_cloud_canopy") else "flora_spruce"
    andes_poly = _resolve_glb_slug("tree_andes_polylepis", "tree_spruce_full")
    andes_poly_h = "world_flora" if _glb_exists("tree_andes_polylepis") else "flora_spruce"

    def _pick_region_flora(z_val: float, y_val: float) -> tuple[str, str | None, float]:
        r = rng.random()
        if region_id == "japan_fuji_sakura":
            if r < 0.45:
                return "tree_sakura_blossom", "flora_sakura", rng.uniform(0.68, 1.12)
            if r < 0.62:
                return "tree_bamboo_grove", "world_flora", rng.uniform(0.62, 1.05)
            if r < 0.84:
                return "tree_pine_scots", "flora_spruce", rng.uniform(0.45, 0.78)
            return "tree_larch_golden", "flora_larch_gold", rng.uniform(0.42, 0.72)
        if region_id == "vietnam_haivan_terrace":
            if r < 0.44:
                return "tree_bamboo_grove", "world_flora", rng.uniform(0.70, 1.18)
            if r < 0.76:
                return "tree_tropical_palm", "world_flora", rng.uniform(0.82, 1.25)
            return "tree_pine_scots", "flora_spruce", rng.uniform(0.48, 0.80)
        if region_id == "usa_grand_canyon":
            if r < 0.72:
                return "tree_saguaro_cactus", "world_flora", rng.uniform(0.75, 1.32)
            return "bush_juniper_cluster", "flora_spruce", rng.uniform(0.65, 1.15)
        if region_id == "egypt_sahara_oasis":
            return "tree_tropical_palm", "world_flora", rng.uniform(0.85, 1.35)
        if region_id in ("italy_amalfi_tuscany", "greece_santorini_aegean"):
            if r < 0.68:
                return "tree_mediterranean_cypress", "world_flora", rng.uniform(0.82, 1.38)
            if r < 0.82:
                return "tree_tropical_palm", "world_flora", rng.uniform(0.72, 1.08)
            return "bush_juniper_cluster", "flora_spruce", rng.uniform(0.62, 1.05)
        if region_id == "china_guilin_karst":
            if r < 0.48:
                return "tree_bamboo_grove", "world_flora", rng.uniform(0.72, 1.20)
            if r < 0.88:
                return "tree_pine_scots", "flora_spruce", rng.uniform(0.44, 0.78)
            return "bush_juniper_cluster", "flora_spruce", rng.uniform(0.65, 1.10)
        if region_id == "siberia_aurora_birch":
            if r < 0.52:
                return "tree_birch_silver", "world_flora", rng.uniform(0.80, 1.28)
            return "tree_spruce_snowy", None, rng.uniform(0.44, 0.78)
        if region_id == "norway_flam_fjord":
            if r < 0.25:
                return "tree_birch_silver", "world_flora", rng.uniform(0.78, 1.18)
            if r < 0.50:
                return "tree_spruce_snowy", None, rng.uniform(0.42, 0.75)
            return ("tree_spruce_tall" if r < 0.75 else "tree_pine_scots"), "flora_spruce", rng.uniform(0.42, 0.78)
        if region_id == "peru_andes_machupicchu":
            if r < 0.44:
                s_c = rng.uniform(0.76, 1.18) if _glb_exists("tree_andes_cloud_canopy") else rng.uniform(0.50, 0.86)
                return andes_canopy, andes_canopy_h, s_c
            if r < 0.74:
                s_p = rng.uniform(0.72, 1.14) if _glb_exists("tree_andes_polylepis") else rng.uniform(0.46, 0.82)
                return andes_poly, andes_poly_h, s_p
            if r < 0.88:
                return "tree_bamboo_grove", "world_flora", rng.uniform(0.64, 1.06)
            return "bush_juniper_cluster", "flora_spruce", rng.uniform(0.65, 1.15)

        is_snow = (z_val > snowline_z - 3.5) or (snowline_z <= 18.0 and rng.random() < 0.85)
        if is_snow:
            t_slug, h_kind = "tree_spruce_snowy", None
        elif is_autumn and r < 0.38:
            t_slug, h_kind = "tree_larch_golden", "flora_larch_gold"
        elif r < 0.16:
            t_slug, h_kind = "tree_larch_green", "flora_spruce"
        elif r < 0.50:
            t_slug, h_kind = "tree_spruce_tall", "flora_spruce"
        elif r < 0.80:
            t_slug, h_kind = "tree_spruce_full", "flora_spruce"
        else:
            t_slug, h_kind = "tree_spruce_young", "flora_spruce"
        s_a = rng.uniform(0.38, 0.58) if y_val < 4.5 else rng.uniform(0.40, 0.82)
        return t_slug, h_kind, s_a

    # Scatter authentic region-specific flora & trees scaled by sub-location density
    base_flora_target = {
        "egypt_sahara_oasis": 140,
        "usa_grand_canyon": 250,
        "greece_santorini_aegean": 320,
        "italy_amalfi_tuscany": 640,
        "siberia_aurora_birch": 980,
    }.get(region_id, 1320)
    flora_target = max(12, int(round(base_flora_target * float(sub_loc.get("flora_density", 1.0)))))

    placed_trees = 0
    for _ in range(5600):
        if placed_trees >= flora_target:
            break
        if region_id == "egypt_sahara_oasis":
            if stage_layout == "river_delta_flatland":
                y = rng.uniform(-42.0, 92.0)
                rx_here = river_center_x(y, int(spec["seed"])) * mirror_x
                side = -1.0 if rng.random() < 0.5 else 1.0
                x = rx_here + side * rng.uniform(29.0, 62.0)
            elif stage_layout in ("desert_mesa_corridor", "ground_level_meadow_valley") and has_oasis:
                ang = rng.uniform(0.0, math.tau)
                rad = rng.uniform(12.0, 38.0)
                ox = (18.0 if stage_layout == "desert_mesa_corridor" else 14.0) * mirror_x
                oy = -25.0 if stage_layout == "desert_mesa_corridor" else -22.0
                x = ox + math.cos(ang) * rad * 1.15
                y = oy + math.sin(ang) * rad * 0.72
                if rng.random() < 0.30:
                    x = rng.uniform(-58.0, 58.0)
                    y = rng.uniform(14.0, 56.0)
            else:
                x = rng.uniform(-68.0, 68.0)
                y = rng.uniform(-34.0, 72.0)
        else:
            x = rng.uniform(-132.0, 132.0)
            y = rng.uniform(-48.0, 178.0)

        z = sample_z(x, y)
        min_flora_z = water_z + (0.65 if region_id == "egypt_sahara_oasis" else 1.1)
        if z < min_flora_z or z > snowline_z + 5.0:
            continue
        if region_id == "usa_grand_canyon" and stage_layout == "desert_mesa_corridor" and z > 12.0:
            continue
        if _near_landmark(x, y):
            continue
        if abs(y - track_y(x)) < 6.8:
            continue
        if stage_layout not in ("ground_level_meadow_valley", "desert_mesa_corridor", "river_delta_flatland", "coastal_cliff_causeway", "village_station_crossing") and y < 2.0 and z > -9.2:
            continue

        nz = _normal_z(x, y)
        min_nz = 0.78 if region_id == "usa_grand_canyon" else (0.76 if (4.0 < x * mirror_x < 64.0 and 6.0 < y < 105.0 and z < 16.0) else 0.54)
        if nz < min_nz:
            continue
        if _in_camera_train_corridor(x, y, z, prop_h=9.0):
            continue

        t_slug, h_kind, s = _pick_region_flora(z, y)
        instantiate_prototype(
            get_proto(t_slug, h_kind),
            env_col,
            location=(x, y, z - 0.38),
            yaw_rad=rng.uniform(0.0, math.tau),
            scale=(s, s, s * rng.uniform(0.88, 1.12)),
            prefix=f"Tree_{placed_trees:04d}",
        )
        placed_trees += 1

    # Foreground framing flora clusters (adds compositional variety without encroaching on train sightline)
    if fg_flora_mode > 0 and region_id != "egypt_sahara_oasis" and spec.get("index", 0) != 1:
        fg_placed = 0
        side_choices = [-1.0] if fg_flora_mode == 1 else ([1.0] if fg_flora_mode == 2 else [-1.0, 1.0])
        for _ in range(90):
            if fg_placed >= 6:
                break
            fg_side = side_choices[fg_placed % len(side_choices)] * mirror_x
            fx = fg_side * rng.uniform(26.0, 56.0)
            fy = rng.uniform(-34.0, -10.0)
            fz = sample_z(fx, fy)
            if fz < water_z + 1.0 or fz > snowline_z + 2.0 or _normal_z(fx, fy) < 0.65:
                continue
            if abs(fy - track_y(fx)) < 9.0 or _near_landmark(fx, fy):
                continue
            if math.hypot(fx - c0_loc[0], fy - c0_loc[1]) < 15.0 or _in_camera_train_corridor(fx, fy, fz, prop_h=9.5):
                continue
            f_slug, f_kind, f_sc = _pick_region_flora(fz, fy)
            instantiate_prototype(
                get_proto(f_slug, f_kind),
                env_col,
                location=(fx, fy, fz - 0.35),
                yaw_rad=rng.uniform(0.0, math.tau),
                scale=(f_sc * 0.92, f_sc * 0.92, f_sc * 0.95),
                prefix=f"FgFrameFlora_{fg_placed:02d}",
            )
            fg_placed += 1

    # Scatter low meadow shrubs/tufts
    if region_id not in ("egypt_sahara_oasis",):
        bushes_placed = 0
        for _ in range(360):
            if bushes_placed >= 48:
                break
            bx = rng.uniform(-98.0, -8.0) * mirror_x if bushes_placed < 30 else rng.uniform(-55.0, 55.0)
            by = rng.uniform(-44.0, 46.0)
            bz = sample_z(bx, by)
            if bz < water_z + 0.8 or bz > 14.0 or _normal_z(bx, by) < 0.72 or _near_landmark(bx, by):
                continue
            if abs(by - track_y(bx)) < 5.8 or _in_camera_train_corridor(bx, by, bz, prop_h=2.2):
                continue
            bs = rng.uniform(0.55, 1.10)
            instantiate_prototype(
                get_proto("bush_juniper_cluster", "flora_spruce"),
                env_col,
                location=(bx, by, bz - 0.10),
                yaw_rad=rng.uniform(0.0, math.tau),
                scale=(bs, bs, bs * rng.uniform(0.75, 1.05)),
                prefix=f"Bush_{bushes_placed:02d}",
            )
            bushes_placed += 1

    # Mid-distance mountain trees (region-aware native canopy for Andes, Fuji, Vietnam & Alpine peaks)
    if mid_z_fn is not None and region_id in (
        "swiss_alps_landwasser", "scotland_glenfinnan", "japan_fuji_sakura", "vietnam_haivan_terrace", "peru_andes_machupicchu"
    ):
        mid_trees = 0
        for _ in range(950):
            if mid_trees >= 220:
                break
            mx_p = rng.uniform(-78.0, 72.0) * mirror_x
            my_p = rng.uniform(174.0, 232.0)
            mz_p = mid_z_fn(mx_p, my_p)
            terrain_z = sample_z(mx_p, my_p) if my_p <= y_max_terr else -99.0
            if mz_p < terrain_z - 0.5 or mz_p > 19.0 or mz_p < -6.0:
                continue
            em = 1.2
            nz_mid = 1.0 / math.sqrt(
                ((mid_z_fn(mx_p + em, my_p) - mid_z_fn(mx_p - em, my_p)) / (2.0 * em)) ** 2
                + ((mid_z_fn(mx_p, my_p + em) - mid_z_fn(mx_p, my_p - em)) / (2.0 * em)) ** 2
                + 1.0
            )
            if nz_mid < 0.52:
                continue
            ms = rng.uniform(0.65, 1.15)
            if region_id == "peru_andes_machupicchu":
                m_slug = andes_canopy if (mid_trees % 2 == 0) else andes_poly
                m_kind = andes_canopy_h if (mid_trees % 2 == 0) else andes_poly_h
            elif region_id == "japan_fuji_sakura":
                m_slug, m_kind = ("tree_pine_scots", "flora_spruce") if (mid_trees % 3 != 0) else ("tree_sakura_blossom", "flora_sakura")
            elif region_id == "vietnam_haivan_terrace":
                m_slug, m_kind = ("tree_bamboo_grove", "world_flora") if (mid_trees % 2 == 0) else ("tree_pine_scots", "flora_spruce")
            else:
                m_slug, m_kind = ("tree_spruce_tall" if (mid_trees % 2 == 0) else "tree_spruce_full"), "flora_spruce"
            instantiate_prototype(
                get_proto(m_slug, m_kind),
                env_col,
                location=(mx_p, my_p, max(mz_p, terrain_z) - 0.25),
                yaw_rad=rng.uniform(0.0, math.tau),
                scale=(ms, ms, ms * rng.uniform(0.90, 1.14)),
                prefix=f"MidPeakTree_{mid_trees:03d}",
            )
            mid_trees += 1

    # Cliff outcrops & shoreline boulders harmonized to regional rock palette
    is_arid_strata = region_id in ("egypt_sahara_oasis", "usa_grand_canyon")
    rocks_placed = 0
    rock_cap = 16 if region_id == "egypt_sahara_oasis" else (22 if region_id == "usa_grand_canyon" else 140)
    for _ in range(850):
        if rocks_placed >= rock_cap:
            break
        if rocks_placed < 95:
            x = rng.uniform(6.0, 95.0) * mirror_x
            y = rng.uniform(14.0, 120.0)
        else:
            x = rng.uniform(-110.0, 110.0)
            y = rng.uniform(14.0, 150.0)
        z = sample_z(x, y)
        nz = _normal_z(x, y)
        if 0.50 <= nz < 0.78 and z > water_z + 2.5 and abs(y - track_y(x)) > 11.0 and not _near_landmark(x, y):
            if _in_camera_train_corridor(x, y, z, prop_h=4.0):
                continue
            r_slug = "rock_talus_scree" if is_arid_strata else ("rock_cliff_outcrop" if rng.random() < 0.55 else "rock_talus_scree")
            s = rng.uniform(0.55, 1.25)
            sz_scale = s * (rng.uniform(0.38, 0.58) if is_arid_strata else rng.uniform(0.62, 0.92))
            instantiate_prototype(
                get_proto(r_slug, "rock"),
                env_col,
                location=(x, y, z - 0.85 * s),
                yaw_rad=rng.uniform(0.0, math.tau),
                scale=(s, s, sz_scale),
                prefix=f"CliffRock_{rocks_placed:03d}",
            )
            rocks_placed += 1

    boulder_proto = get_proto("rock_river_boulders", "rock")
    if stage_layout not in (
        "coastal_cliff_causeway",
        "village_station_crossing",
        "ground_level_meadow_valley",
        "river_delta_flatland",
        "desert_mesa_corridor",
    ):
        for r_idx, ry in enumerate(range(-46, 165, 6)):
            rx = river_center_x(float(ry), int(spec["seed"])) * mirror_x + rng.uniform(-5.2, 5.2)
            s = rng.uniform(0.55, 1.05)
            instantiate_prototype(
                boulder_proto,
                env_col,
                location=(rx, float(ry), water_z - 0.22),
                yaw_rad=rng.uniform(0.0, math.tau),
                scale=(s, s, s * 0.85),
                prefix=f"RiverRock_{r_idx:02d}",
            )

    # Classic Alpine chalets (only on European Alpine/Highland mountain sub-locations when enabled)
    if bool(sub_loc.get("has_chalets", region_id in ("swiss_alps_landwasser", "scotland_glenfinnan"))):
        chalets_placed = 0
        target_chalets = max(1, int(round(spec["region"]["village_density"] * 4)))
        chalet_pts: list[tuple[float, float]] = []
        for _ in range(320):
            if chalets_placed >= target_chalets:
                break
            x = rng.uniform(-92.0, 92.0)
            y = rng.uniform(42.0, 128.0)
            if abs(x) < 26.0 or _near_landmark(x, y):
                continue
            z = sample_z(x, y)
            if z < 8.0 or z > snowline_z - 4.0 or _normal_z(x, y) < 0.84:
                continue
            if any(math.hypot(px - x, py - y) < 22.0 for px, py in chalet_pts):
                continue
            c_slug = "chalet_swiss_balcony" if chalets_placed % 2 == 0 else "chalet_alpine_cottage"
            instantiate_prototype(
                get_proto(c_slug, "village"),
                env_col,
                location=(x, y, z - 0.15),
                yaw_rad=rng.uniform(-0.45, 0.45) - math.pi * 0.5,
                scale=(0.82, 0.82, 0.82),
                prefix=f"Chalet_{chalets_placed:02d}",
            )
            chalet_pts.append((x, y))
            chalets_placed += 1

    # Regional secondary house/outpost clusters (adds variety between scenes of same sub-location)
    sec_props = [p for p in (region_profile.get("secondary_props") or []) if _glb_exists(p)]
    if sec_cluster_mode > 0 and spec.get("index", 0) != 1 and sec_props:
        sec_target = 1 if sec_cluster_mode in (1, 2) else 2
        sec_placed = 0
        for _ in range(180):
            if sec_placed >= sec_target:
                break
            if sec_cluster_mode == 1:
                sx = rng.uniform(-76.0, -34.0) * mirror_x
                sy = rng.uniform(36.0, 92.0)
            elif sec_cluster_mode == 2:
                sx = rng.uniform(34.0, 76.0) * mirror_x
                sy = rng.uniform(36.0, 92.0)
            else:
                sx = rng.uniform(-68.0, 68.0)
                sy = rng.uniform(68.0, 122.0)
            if abs(sx) < 24.0 or abs(sy - track_y(sx)) < 16.0 or _near_landmark(sx, sy):
                continue
            sz = sample_z(sx, sy)
            if sz < water_z + 2.8 or sz > snowline_z - 2.0 or _normal_z(sx, sy) < 0.78:
                continue
            if math.hypot(sx - c0_loc[0], sy - c0_loc[1]) < 22.0 or _in_camera_train_corridor(sx, sy, sz, prop_h=8.5):
                continue
            p_slug = sec_props[(sec_placed + sec_cluster_mode) % len(sec_props)]
            p_harm = "village" if p_slug.startswith(("chalet_", "hut_")) else "world_landmark"
            p_scale = rng.uniform(0.84, 1.02) if p_slug.startswith("landmark_") else rng.uniform(0.86, 1.05)
            p_yaw = rng.uniform(-0.35, 0.35)
            _place_slope_grounded_landmark(p_slug, p_harm, sx, sy, p_scale, p_yaw, -0.22, f"SecCluster_{sec_placed:02d}")
            sec_placed += 1

    # 5. Assemble Dynamic Multi-Consist Train (RhB Steam / Crocodile Electric + Heritage/Panorama Coaches + 8 Liveries)
    train_livery = spec["consist"].get("livery", "swiss_crimson")
    train_scale = 0.86
    VEHICLE_LENGTHS = {
        "loco_steam_rhb": 9.7,
        "shard_02_crocodile_ce68_loco": 15.8,
        "tender_coal_rhb": 5.9,
        "shard_01_glacier_dome_coach": 15.0,
    }
    loco_req = spec["consist"].get("locomotive", "loco_steam_rhb")
    loco_slug = _resolve_glb_slug(loco_req, "loco_steam_rhb")
    is_electric = "crocodile" in loco_slug
    tender_req = spec["consist"].get("tender", "tender_coal_rhb")
    if is_electric:
        tender_slug = None
    else:
        tender_slug = _resolve_glb_slug(tender_req or "tender_coal_rhb", "tender_coal_rhb")

    roster: list[tuple[str, float, float, int]] = [
        (loco_slug, VEHICLE_LENGTHS.get(loco_slug, 9.7) * train_scale, 0.62 * train_scale, 0),
    ]
    if tender_slug:
        roster.append((tender_slug, VEHICLE_LENGTHS.get(tender_slug, 5.9) * train_scale, 0.42 * train_scale, 1))
    for ci, c in enumerate(spec["consist"]["coaches"]):
        c_slug = _resolve_glb_slug(c, "coach_teal_panorama")
        roster.append((c_slug, VEHICLE_LENGTHS.get(c_slug, 10.5) * train_scale, 0.42 * train_scale, 2 + ci))

    vehicle_entries = []
    offset_acc = 0.0
    for v_idx, (v_slug, v_len, w_rad, shader_v_idx) in enumerate(roster):
        if v_idx > 0:
            offset_acc += 0.5 * roster[v_idx - 1][1] + 0.5 * v_len + 0.32
        v_objs = import_glb_prototype(
            v_slug,
            dyn_col,
            "train",
            win_em,
            join_static=False,
            region_id=region_id,
            train_livery=train_livery,
            vehicle_index=shader_v_idx,
        )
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

    # 6. Configure Cinematic Camera (Focal length and 3D position driven per camera mode)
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
        "water_z": water_z,
        "sample_z": sample_z,
        "track_y": track_y,
        "track_yaw": track_yaw,
        "vehicles": vehicle_entries,
        "consist_len": offset_acc,
        "is_electric": is_electric,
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
        half_travel = 3.75 * duration_sec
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

    puff_dt = 0.052
    n_puffs = len(ctx["steam_puffs"])
    cycle = n_puffs * puff_dt
    is_electric = bool(ctx.get("is_electric", False))
    for idx, p_obj in enumerate(ctx["steam_puffs"]):
        if is_electric:
            p_obj.hide_render = True
            p_obj.scale = (0.001, 0.001, 0.001)
            continue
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
    c_loc, c_rot, c_lens = _compute_camera_pose(
        spec,
        bridge_half,
        track_y,
        ctx["water_z"],
        ctx["sample_z"],
        u=u,
        lock_camera=lock_camera,
        head_x=head_x,
    )
    cam.location = c_loc
    cam.rotation_euler = c_rot
    cam.data.lens = c_lens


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
    eff_t_norm = float(spec.get("consist", {}).get("still_t_norm", t_norm)) if abs(t_norm - 0.45) < 1e-6 else t_norm
    set_world_state_at_time(ctx, t_sec=dur * eff_t_norm, duration_sec=dur, lock_camera=False)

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

    # Step 2: Tight-crop Cycles Shadow-Catcher dynamic train + steam pass with FlatShadowCatcher & tunnel/terrain holdouts
    vl.layer_collection.children[ctx["dyn_col"].name].exclude = False
    vl.layer_collection.children[ctx["env_col"].name].exclude = False
    for o in ctx["env_col"].objects:
        if o.type == "MESH" and (o.name == "AlpineGorgeTerrain" or o.name.startswith("TunnelPortal_")):
            o.hide_render = False
            o.is_holdout = True
            o.visible_camera = True
            o.visible_diffuse = False
            o.visible_glossy = False
            o.visible_transmission = False
            o.visible_volume_scatter = False
            o.visible_shadow = False
        else:
            o.hide_render = True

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
                for dx in (-6.2, 6.2):
                    for dy in (-4.0, 4.0):
                        for dz in (-1.2, 5.2):
                            pt = world_to_camera_view(scene, cam, Vector((vx + dx, vy + dy, dz)))
                            if pt.z > 0.1:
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
                            if pt.z > 0.1:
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
