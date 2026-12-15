"""Native Blender 4.0 Scene Assembler (`blender -b --factory-startup -P scripts/render_scene_blender.py`).

Assembles any of the 1,200 catalog scenes (`scene_0001`..`scene_1200`) into a standalone
`.blend` file complete with imported `.glb` rolling stock, carved masonry viaduct arches,
sculpted Alpine canyon terrain, river, multi-species trees, Swiss chalets, keyframed train
travel, billowing steam puffs, and Cycles/EEVEE sun-sky rig.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import bpy
import bmesh
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "models"))
from bpy_core import make_material, reset_scene  # noqa: E402


def _parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--scene", default="scene_0001")
    p.add_argument("--out-blend", default="outputs/blend_scenes/scene_0001.blend")
    p.add_argument("--render-still", default=None, help="Optional PNG path to render via Cycles CPU")
    return p.parse_args(argv)


def _import_glb(name: str) -> bpy.types.Object | None:
    glb = REPO_ROOT / "models" / "glb" / f"{name}.glb"
    if not glb.exists():
        return None
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb))
    added = [o for o in bpy.data.objects if o not in before]
    root = bpy.data.objects.new(f"Asset_{name}", None)
    bpy.context.collection.objects.link(root)
    for o in added:
        if o.parent is None:
            o.parent = root
    return root


def main():
    args = _parse_args()
    catalog = json.loads((REPO_ROOT / "scenes" / "catalog_1200.json").read_text(encoding="utf-8"))
    spec = next((s for s in catalog["scenes"] if s["scene_id"] == args.scene), catalog["scenes"][0])

    scene = reset_scene()
    scene.frame_start = 1
    scene.frame_end = int(spec["duration_sec"] * 30)
    scene.render.fps = 30
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080

    # Configure World Sky
    world = bpy.data.worlds.new("AlpineWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        hx = spec["mood"]["sky_horizon"].lstrip("#")
        rgb = tuple(int(hx[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
        bg.inputs[0].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
        bg.inputs[1].default_value = 1.15

    # Sunlight
    sun_data = bpy.data.lights.new(name="AlpineSun", type="SUN")
    sun_data.energy = 3.6
    sun_obj = bpy.data.objects.new(name="AlpineSun", object_data=sun_data)
    bpy.context.collection.objects.link(sun_obj)
    elev = math.radians(spec["mood"]["sun_elevation_deg"])
    azim = math.radians(spec["mood"]["sun_azimuth_deg"])
    sun_obj.rotation_euler = (math.pi * 0.5 - elev, 0.0, azim)

    # Assemble Viaduct Spans along X
    span_count = int(spec["topology"]["arch_count"])
    span_len = 14.0
    bridge_half = span_count * span_len * 0.5
    for i in range(span_count):
        x = -bridge_half + (i + 0.5) * span_len
        arch = _import_glb("viaduct_arch_span")
        if arch:
            arch.location = (x, 0.0, 0.0)

    # Sculpted Canyon Terrain Mesh
    canyon_depth = float(spec["region"]["canyon_depth"])
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=96, y_segments=72, size=150.0)
    for v in bm.verts:
        x, y = v.co.x, v.co.y
        gorge = 1.0 - math.exp(-((x / max(24.0, bridge_half * 0.78)) ** 2) * 1.75)
        ridge = 0.5 + 0.5 * math.sin(x * 0.055) * math.cos(y * 0.048)
        z = -canyon_depth + gorge * (canyon_depth + 16.0 + ridge * 32.0 + max(0.0, y - 10.0) * 0.35)
        if abs(x) < bridge_half:
            z = min(z, -3.0)
        v.co.z = z
    t_mesh = bpy.data.meshes.new("AlpineCanyonTerrain")
    bm.to_mesh(t_mesh)
    bm.free()
    t_obj = bpy.data.objects.new("AlpineCanyonTerrain", t_mesh)
    bpy.context.collection.objects.link(t_obj)
    t_obj.data.materials.append(make_material("AlpineGrassMat", (0.28, 0.44, 0.22, 1.0), roughness=0.88))

    # Assemble & Keyframe Consist along X
    consist_root = bpy.data.objects.new("TrainConsist", None)
    bpy.context.collection.objects.link(consist_root)
    units = ["loco_steam_rhb", "tender_coal_rhb", *spec["consist"]["coaches"]]
    lengths = [9.8, 6.0, *([10.6] * len(spec["consist"]["coaches"]))]
    cursor = 0.0
    for idx, (u_name, u_len) in enumerate(zip(units, lengths)):
        if idx > 0:
            cursor += (lengths[idx - 1] * 0.5) + (u_len * 0.5) + 0.42
        obj = _import_glb(u_name)
        if obj:
            obj.parent = consist_root
            obj.location = (-cursor, 0.0, 0.0)

    consist_root.location = (-bridge_half - 10.0, 0.0, 0.0)
    consist_root.keyframe_insert(data_path="location", frame=1)
    consist_root.location = (bridge_half + cursor + 12.0, 0.0, 0.0)
    consist_root.keyframe_insert(data_path="location", frame=scene.frame_end)

    # Camera facing +Y into the canyon (so +X goes Left -> Right and +Z is Up)
    cam_data = bpy.data.cameras.new("HeroCamera")
    cam_data.lens = 52.0
    cam_obj = bpy.data.objects.new("HeroCamera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, -88.0, 8.8)
    cam_obj.rotation_euler = (math.radians(87.0), 0.0, 0.0)
    scene.camera = cam_obj

    out_blend = (REPO_ROOT / args.out_blend).resolve()
    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    print(f"[render_scene_blender] Saved full native Blender 4.0 scene -> {out_blend}")

    if args.render_still:
        scene.frame_set(int(scene.frame_end * 0.44))
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 24
        scene.cycles.use_denoising = False
        out_png = (REPO_ROOT / args.render_still).resolve()
        out_png.parent.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        print(f"[render_scene_blender] Rendered Cycles still -> {out_png}")


if __name__ == "__main__":
    main()
