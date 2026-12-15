"""Shared Blender 4.0 (bpy + bmesh) artisanal low-poly CAD & PBR material toolkit.

Used by all core model builders and all 24 distributed VM shard expansion builders
to construct clean, bevelled, hierarchically named 3D meshes with Principled BSDF
materials and export both native .blend and glTF 2.0 binary (.glb) assets.
"""
from __future__ import annotations

import math
from pathlib import Path
import bpy
import bmesh
from mathutils import Vector, Euler


def reset_scene() -> bpy.types.Scene:
    """Clear all objects, meshes, materials, and lights from the current Blender scene."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    return scene


def make_material(
    name: str,
    color: tuple[float, float, float, float] | tuple[float, float, float],
    roughness: float = 0.65,
    metallic: float = 0.0,
    emission_color: tuple[float, float, float] | None = None,
    emission_strength: float = 0.0,
    alpha: float = 1.0,
) -> bpy.types.Material:
    """Create or reuse a Blender 4.0 Principled BSDF PBR material."""
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    if bsdf is None:
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    rgba = (color[0], color[1], color[2], color[3] if len(color) > 3 else alpha)
    bsdf.inputs["Base Color"].default_value = rgba
    bsdf.inputs["Roughness"].default_value = float(roughness)
    bsdf.inputs["Metallic"].default_value = float(metallic)
    if alpha < 1.0:
        if "Alpha" in bsdf.inputs:
            bsdf.inputs["Alpha"].default_value = float(alpha)
        if hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"
    if emission_color is not None and emission_strength > 0.0:
        em_rgba = (emission_color[0], emission_color[1], emission_color[2], 1.0)
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = em_rgba
            bsdf.inputs["Emission Strength"].default_value = float(emission_strength)
        elif "Emission" in bsdf.inputs:
            bsdf.inputs["Emission"].default_value = em_rgba
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = float(emission_strength)
    return mat


def create_empty(name: str, location=(0.0, 0.0, 0.0), parent=None) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, None)
    obj.empty_display_size = 0.25
    obj.empty_display_type = "PLAIN_AXES"
    obj.location = location
    bpy.context.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    return obj


def assign_material(obj: bpy.types.Object, mat: bpy.types.Material) -> bpy.types.Object:
    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)
    return obj


def add_bevel(obj: bpy.types.Object, width: float = 0.02, segments: int = 2, angle_deg: float = 32.0):
    mod = obj.modifiers.new(name="ArtisanalBevel", type="BEVEL")
    mod.width = width
    mod.segments = segments
    mod.limit_method = "ANGLE"
    mod.angle_limit = math.radians(angle_deg)
    return obj


def set_shading(obj: bpy.types.Object, smooth: bool = False, auto_angle_deg: float = 38.0):
    mesh = obj.data
    for poly in mesh.polygons:
        poly.use_smooth = smooth
    if smooth and hasattr(mesh, "use_auto_smooth"):
        mesh.use_auto_smooth = True
        mesh.auto_smooth_angle = math.radians(auto_angle_deg)
    return obj


def make_box(
    name: str,
    size: tuple[float, float, float],
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    material: bpy.types.Material | None = None,
    parent: bpy.types.Object | None = None,
    bevel: float = 0.015,
    bevel_segments: int = 1,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    if bevel > 0.0:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=min(bevel, min(size) * 0.22),
            segments=bevel_segments,
            affect="EDGES",
        )
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = Euler(rotation, "XYZ")
    bpy.context.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    if material is not None:
        assign_material(obj, material)
    set_shading(obj, smooth=False)
    return obj


def make_cylinder(
    name: str,
    radius: float,
    depth: float,
    vertices: int = 20,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    material: bpy.types.Material | None = None,
    parent: bpy.types.Object | None = None,
    bevel: float = 0.01,
    smooth: bool = False,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=vertices,
        radius1=radius,
        radius2=radius,
        depth=depth,
    )
    if bevel > 0.0:
        cap_edges = [e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-4]
        if cap_edges:
            bmesh.ops.bevel(
                bm,
                geom=cap_edges,
                offset=min(bevel, radius * 0.25, depth * 0.25),
                segments=1,
                affect="EDGES",
            )
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = Euler(rotation, "XYZ")
    bpy.context.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    if material is not None:
        assign_material(obj, material)
    set_shading(obj, smooth=smooth)
    return obj


def make_cone(
    name: str,
    radius1: float,
    radius2: float,
    depth: float,
    vertices: int = 14,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    material: bpy.types.Material | None = None,
    parent: bpy.types.Object | None = None,
    jitter: float = 0.0,
    seed: int = 0,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=True,
        segments=vertices,
        radius1=radius1,
        radius2=radius2,
        depth=depth,
    )
    if jitter > 0.0:
        for idx, v in enumerate(bm.verts):
            if v.co.z < depth * 0.45:
                h = math.sin((idx + 1) * 12.9898 + seed * 78.233) * 43758.5453
                frac = h - math.floor(h)
                h2 = math.sin((idx + 5) * 39.346 + seed * 11.135) * 24634.6345
                frac2 = h2 - math.floor(h2)
                v.co.x *= 1.0 + (frac - 0.5) * 2.0 * jitter
                v.co.y *= 1.0 + (frac2 - 0.5) * 2.0 * jitter
                v.co.z += (frac - 0.5) * jitter * depth * 0.35
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = Euler(rotation, "XYZ")
    bpy.context.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    if material is not None:
        assign_material(obj, material)
    set_shading(obj, smooth=False)
    return obj


def make_icosphere(
    name: str,
    radius: float = 1.0,
    subdivisions: int = 2,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    material: bpy.types.Material | None = None,
    parent: bpy.types.Object | None = None,
    jitter: float = 0.0,
    seed: int = 0,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdivisions, radius=radius)
    for idx, v in enumerate(bm.verts):
        v.co.x *= scale[0]
        v.co.y *= scale[1]
        v.co.z *= scale[2]
        if jitter > 0.0:
            n = math.sin(v.co.x * 13.7 + v.co.y * 29.3 + v.co.z * 47.1 + seed * 19.9 + idx) * 43758.5453
            f = n - math.floor(n)
            factor = 1.0 + (f - 0.5) * 2.0 * jitter
            v.co *= factor
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = Euler(rotation, "XYZ")
    bpy.context.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    if material is not None:
        assign_material(obj, material)
    set_shading(obj, smooth=False)
    return obj


def make_prism_roof(
    name: str,
    width: float,
    length: float,
    height: float,
    overhang: float = 0.2,
    thickness: float = 0.12,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    material: bpy.types.Material | None = None,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    """Create a solid pitched Alpine chalet roof with eaves overhang and thickness."""
    hw = width * 0.5 + overhang
    hl = length * 0.5 + overhang
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    bm = bmesh.new()
    # Two sloped roof slabs meeting at ridge
    angle = math.atan2(height, hw)
    slope_len = math.hypot(hw, height)
    for side in (-1.0, 1.0):
        bm_part = bmesh.new()
        bmesh.ops.create_cube(bm_part, size=1.0)
        bmesh.ops.scale(bm_part, vec=Vector((slope_len + thickness * 0.4, hl * 2.0, thickness)), verts=bm_part.verts)
        rot = Euler((0.0, side * angle, 0.0), "XYZ").to_matrix()
        bmesh.ops.rotate(bm_part, cent=Vector((0, 0, 0)), matrix=rot, verts=bm_part.verts)
        bmesh.ops.translate(
            bm_part,
            vec=Vector((side * hw * 0.5, 0.0, height * 0.5)),
            verts=bm_part.verts,
        )
        # Merge into main bmesh
        vert_map = {}
        for v in bm_part.verts:
            vert_map[v.index] = bm.verts.new(v.co)
        for f in bm_part.faces:
            bm.faces.new([vert_map[v.index] for v in f.verts])
        bm_part.free()

    # Solid gable end-fill prism inside eaves so no hollow gap shows under ridge
    gw = max(0.2, width * 0.48)
    gl = max(0.2, length * 0.48)
    gh = max(0.15, height - thickness * 0.35)
    g_front = [bm.verts.new((-gw, -gl, 0.0)), bm.verts.new((gw, -gl, 0.0)), bm.verts.new((0.0, -gl, gh))]
    g_back = [bm.verts.new((-gw, gl, 0.0)), bm.verts.new((gw, gl, 0.0)), bm.verts.new((0.0, gl, gh))]
    bm.faces.new((g_front[0], g_front[1], g_front[2]))
    bm.faces.new((g_back[2], g_back[1], g_back[0]))
    for k in range(3):
        nk = (k + 1) % 3
        bm.faces.new((g_front[k], g_back[k], g_back[nk], g_front[nk]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    bpy.context.collection.objects.link(obj)
    if parent is not None:
        obj.parent = parent
    if material is not None:
        assign_material(obj, material)
    set_shading(obj, smooth=False)
    return obj


def export_asset(
    root_obj: bpy.types.Object,
    glb_path: Path | None = None,
    blend_path: Path | None = None,
) -> dict:
    """Export hierarchy rooted at root_obj to glTF 2.0 binary (.glb) and optional .blend."""
    bpy.context.view_layer.update()
    poly_count = 0
    vert_count = 0
    mesh_objs = []

    def _collect(o: bpy.types.Object):
        nonlocal poly_count, vert_count
        if o.type == "MESH":
            mesh_objs.append(o)
            poly_count += len(o.data.polygons)
            vert_count += len(o.data.vertices)
        for ch in o.children:
            _collect(ch)

    _collect(root_obj)

    if blend_path is not None:
        blend_path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))

    if glb_path is not None:
        glb_path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.object.select_all(action="DESELECT")
        root_obj.select_set(True)

        def _select_children(o: bpy.types.Object):
            for ch in o.children:
                ch.select_set(True)
                _select_children(ch)

        _select_children(root_obj)
        bpy.context.view_layer.objects.active = root_obj
        bpy.ops.export_scene.gltf(
            filepath=str(glb_path),
            export_format="GLB",
            use_selection=True,
            export_yup=True,
            export_apply=True,
            export_materials="EXPORT",
        )

    return {
        "name": root_obj.name,
        "meshes": len(mesh_objs),
        "vertices": vert_count,
        "polygons": poly_count,
        "glb": str(glb_path) if glb_path else None,
        "blend": str(blend_path) if blend_path else None,
    }
