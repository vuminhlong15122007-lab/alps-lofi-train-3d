#!/usr/bin/env python3
"""Pure Blender 4.2 LTS Cycles + AgX + OIDN Studio Turntable Contact-Sheet Renderer for all 3D .GLB Assets."""
from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent

BLENDER_SCRIPT = r"""
import math, sys
from pathlib import Path
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
repo_root = Path(argv[0])
out_dir = Path(argv[1])
out_dir.mkdir(parents=True, exist_ok=True)

glbs = sorted((repo_root / "models" / "glb").glob("*.glb"))

for glb in glbs:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.samples = 10
    s.cycles.use_adaptive_sampling = True
    s.cycles.use_denoising = True
    s.cycles.denoiser = "OPENIMAGEDENOISE"
    s.cycles.max_bounces = 3
    s.render.resolution_x = 560
    s.render.resolution_y = 360
    s.view_settings.view_transform = "AgX"

    world = bpy.data.worlds.new("StudioWorld")
    s.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out_w = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    sky = nt.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "NISHITA"
    sky.sun_elevation = math.radians(36.0)
    sky.sun_rotation = math.radians(128.0)
    sky.sun_intensity = 0.65
    bg.inputs["Strength"].default_value = 0.115
    nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out_w.inputs["Surface"])

    # Soft matte studio backdrop plinth
    bpy.ops.mesh.primitive_plane_add(size=240.0, location=(0, 0, -28.0))
    ground = bpy.context.active_object
    gmat = bpy.data.materials.new("BackdropMat")
    gmat.use_nodes = True
    gmat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.16, 0.19, 0.18, 1.0)
    gmat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.92
    ground.data.materials.append(gmat)

    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb))
    added = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    bpy.context.view_layer.update()

    # Compute world bounding box
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    for o in added:
        for corner in o.bound_box:
            wc = o.matrix_world @ Vector(corner)
            mins.x, mins.y, mins.z = min(mins.x, wc.x), min(mins.y, wc.y), min(mins.z, wc.z)
            maxs.x, maxs.y, maxs.z = max(maxs.x, wc.x), max(maxs.y, wc.y), max(maxs.z, wc.z)

    center = (mins + maxs) * 0.5
    size = maxs - mins
    ground.location.z = mins.z - 0.02
    max_dim = max(size.x, size.y, size.z, 0.8)
    dist = max_dim * 1.72

    cam_d = bpy.data.cameras.new("TurntableCam")
    cam_d.lens = 52.0
    cam = bpy.data.objects.new("TurntableCam", cam_d)
    s.collection.objects.link(cam)
    s.camera = cam

    ang = math.radians(-32.0 if any(k in glb.stem for k in ("loco", "coach", "viaduct", "bridge")) else -42.0)
    cam.location = (
        center.x + math.sin(ang) * dist * 0.85,
        center.y - math.cos(ang) * dist * 0.95,
        center.z + dist * 0.34,
    )
    direction = center - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    s.render.image_settings.file_format = "JPEG"
    s.render.image_settings.quality = 92
    s.render.filepath = str(out_dir / f"{glb.stem}.jpg")
    bpy.ops.render.render(write_still=True)
"""


def main():
    from PIL import Image, ImageDraw

    b42 = Path("/home/antigravity/tools/blender42/blender")
    blender_bin = str(b42) if b42.is_file() else (shutil.which("blender") or "blender")
    tmp_cards = REPO_ROOT / "outputs" / "tmp" / "model_cards"
    tmp_script = REPO_ROOT / "outputs" / "tmp" / "_turntable.py"
    tmp_script.parent.mkdir(parents=True, exist_ok=True)
    tmp_script.write_text(BLENDER_SCRIPT, encoding="utf-8")

    subprocess.run([blender_bin, "-b", "-P", str(tmp_script), "--", str(REPO_ROOT), str(tmp_cards)], check=True)

    jpgs = sorted(tmp_cards.glob("*.jpg"))
    cols = 4
    rows = (len(jpgs) + cols - 1) // cols
    cw, ch = 480, 310
    sheet = Image.new("RGB", (cols * cw, rows * ch), (25, 29, 30))
    draw = ImageDraw.Draw(sheet)
    for idx, p in enumerate(jpgs):
        r, c = divmod(idx, cols)
        x0, y0 = c * cw, r * ch
        im = Image.open(p).convert("RGB").resize((cw - 6, ch - 6), Image.Resampling.LANCZOS)
        sheet.paste(im, (x0 + 3, y0 + 3))
        draw.rectangle([x0 + 8, y0 + 8, x0 + 270, y0 + 28], fill=(20, 24, 25))
        draw.text((x0 + 13, y0 + 12), p.stem, fill=(238, 234, 222))

    out_sheet = REPO_ROOT / "outputs" / "cycles_showcase" / "core_models_cycles_gallery.jpg"
    out_sheet.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_sheet, quality=92)
    shutil.rmtree(REPO_ROOT / "outputs" / "tmp", ignore_errors=True)
    print(f"[render_model_showcase] Saved Cycles 3D asset gallery -> {out_sheet}")


if __name__ == "__main__":
    main()
