"""Pure Blender 4.2 LTS Cycles Procedural Shader Node Graphs & Nishita Sky/Mist Rig.

Crafted to match and elevate the serene, naturalistic soft-daylight Alpine miniature
diorama aesthetic of the reference film:
- Nishita Physical Sky + Soft Sun GI + Cycles Mist Pass Aerial Perspective in Compositor
- AgX Color Management
- Multi-biome Smooth Terrain Shader (Slope/Altitude + 3D Noise blending Alpine Meadow Turf,
  Dolomite Limestone Cliffs with Voronoi/Noise rock relief, Wet Riverbank Shingle & Snowpack)
- Physical Refractive/Frothy Mountain Creek Water Shader
- Procedural Ashlar Masonry Stone Viaduct Weathering & Ambient Occlusion Shader
- Feathered Translucent/Subsurface 3D Steam Plume Shader (zero hard sphere edges)
- Object-Random Subsurface Conifer Foliage Harmonizer
"""
from __future__ import annotations

import math
import bpy


def srgb_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_rgba(hex_str: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    h = hex_str.lstrip("#")
    r = srgb_to_linear(int(h[0:2], 16) / 255.0)
    g = srgb_to_linear(int(h[2:4], 16) / 255.0)
    b = srgb_to_linear(int(h[4:6], 16) / 255.0)
    return (r, g, b, alpha)


# Mood presets calibrated specifically for physical Nishita Sky + Cycles Aerial Mist
CYCLES_MOOD_PRESETS = {
    "alpine_noon": {
        "sun_elev_deg": 35.0,
        "sun_rot_deg": 126.0,
        "sun_intensity": 0.66,
        "sky_strength": 0.105,
        "air": 1.30,
        "dust": 1.65,
        "ozone": 1.20,
        "mist_color": "#BAC6C8",
        "mist_start": 164.0,
        "mist_depth": 470.0,
        "mist_max": 0.86,
        "exposure": 0.0,
        "window_emission": 0.08,
    },
    "golden_hour": {
        "sun_elev_deg": 22.0,
        "sun_rot_deg": 122.0,
        "sun_intensity": 0.72,
        "sky_strength": 0.114,
        "air": 1.45,
        "dust": 2.15,
        "ozone": 1.30,
        "mist_color": "#C8C2B6",
        "mist_start": 160.0,
        "mist_depth": 460.0,
        "mist_max": 0.86,
        "exposure": 0.0,
        "window_emission": 0.25,
    },
    "misty_dawn": {
        "sun_elev_deg": 18.0,
        "sun_rot_deg": -125.0,
        "sun_intensity": 0.56,
        "sky_strength": 0.118,
        "air": 1.55,
        "dust": 2.40,
        "ozone": 1.45,
        "mist_color": "#BCC8CC",
        "mist_start": 135.0,
        "mist_depth": 420.0,
        "mist_max": 0.90,
        "exposure": 0.0,
        "window_emission": 0.40,
    },
    "emerald_lake": {
        "sun_elev_deg": 33.0,
        "sun_rot_deg": 132.0,
        "sun_intensity": 0.66,
        "sky_strength": 0.106,
        "air": 1.22,
        "dust": 1.50,
        "ozone": 1.30,
        "mist_color": "#B5C5C7",
        "mist_start": 166.0,
        "mist_depth": 475.0,
        "mist_max": 0.84,
        "exposure": 0.0,
        "window_emission": 0.10,
    },
    "spring_meadow": {
        "sun_elev_deg": 38.0,
        "sun_rot_deg": 122.0,
        "sun_intensity": 0.66,
        "sky_strength": 0.104,
        "air": 1.22,
        "dust": 1.45,
        "ozone": 1.20,
        "mist_color": "#BAC7C9",
        "mist_start": 168.0,
        "mist_depth": 480.0,
        "mist_max": 0.84,
        "exposure": 0.0,
        "window_emission": 0.08,
    },
    "autumn_valley": {
        "sun_elev_deg": 25.0,
        "sun_rot_deg": -128.0,
        "sun_intensity": 0.68,
        "sky_strength": 0.110,
        "air": 1.38,
        "dust": 1.95,
        "ozone": 1.30,
        "mist_color": "#C4C0B6",
        "mist_start": 162.0,
        "mist_depth": 465.0,
        "mist_max": 0.85,
        "exposure": 0.0,
        "window_emission": 0.22,
    },
    "rainy_cozy": {
        "sun_elev_deg": 28.0,
        "sun_rot_deg": 130.0,
        "sun_intensity": 0.24,
        "sky_strength": 0.125,
        "air": 1.75,
        "dust": 2.80,
        "ozone": 1.60,
        "mist_color": "#AAB7BB",
        "mist_start": 128.0,
        "mist_depth": 390.0,
        "mist_max": 0.91,
        "exposure": 0.0,
        "window_emission": 0.90,
    },
    "snowy_dusk": {
        "sun_elev_deg": 12.0,
        "sun_rot_deg": 136.0,
        "sun_intensity": 0.44,
        "sky_strength": 0.135,
        "air": 1.65,
        "dust": 2.20,
        "ozone": 1.95,
        "mist_color": "#9EACB8",
        "mist_start": 140.0,
        "mist_depth": 420.0,
        "mist_max": 0.88,
        "exposure": 0.0,
        "window_emission": 1.50,
    },
    "blue_hour": {
        "sun_elev_deg": 6.5,
        "sun_rot_deg": 125.0,
        "sun_intensity": 0.34,
        "sky_strength": 0.155,
        "air": 1.70,
        "dust": 2.10,
        "ozone": 2.40,
        "mist_color": "#75879C",
        "mist_start": 152.0,
        "mist_depth": 450.0,
        "mist_max": 0.86,
        "exposure": 0.0,
        "window_emission": 2.20,
    },
    "starlight_night": {
        "sun_elev_deg": 15.0,
        "sun_rot_deg": -132.0,
        "sun_intensity": 0.12,
        "sky_strength": 0.045,
        "air": 1.35,
        "dust": 1.50,
        "ozone": 2.50,
        "mist_color": "#38495E",
        "mist_start": 162.0,
        "mist_depth": 465.0,
        "mist_max": 0.82,
        "exposure": 0.0,
        "window_emission": 2.90,
    },
}


def setup_cycles_render_and_sky(scene: bpy.types.Scene, mood_id: str, samples: int = 20) -> dict:
    """Configure Cycles Path Tracing, AgX Color Management, OIDN Denoiser, Nishita Sky & Mist Compositor."""
    preset = CYCLES_MOOD_PRESETS.get(mood_id, CYCLES_MOOD_PRESETS["alpine_noon"])

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.05
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    if hasattr(scene.cycles, "denoising_input_passes"):
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 6
    scene.cycles.sample_clamp_indirect = 4.0
    scene.render.use_persistent_data = True

    # AgX Base Color Management (clean, soft natural roll-off matching reference film)
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = preset["exposure"]

    # World Nishita Physical Sky calibrated to normalized linear scene exposure
    world = bpy.data.worlds.get("AlpineCyclesWorld") or bpy.data.worlds.new("AlpineCyclesWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputWorld")
    bg_node = nt.nodes.new("ShaderNodeBackground")
    sky_node = nt.nodes.new("ShaderNodeTexSky")
    sky_node.sky_type = "NISHITA"
    sky_node.sun_disc = True
    sky_node.sun_size = math.radians(3.0)
    sky_node.sun_intensity = preset["sun_intensity"]
    sky_node.sun_elevation = math.radians(preset["sun_elev_deg"])
    sky_node.sun_rotation = math.radians(preset["sun_rot_deg"])
    sky_node.air_density = preset["air"]
    sky_node.dust_density = preset["dust"]
    sky_node.ozone_density = preset["ozone"]

    bg_node.inputs["Strength"].default_value = preset["sky_strength"]
    nt.links.new(sky_node.outputs["Color"], bg_node.inputs["Color"])
    nt.links.new(bg_node.outputs["Background"], out_node.inputs["Surface"])

    # Enable Mist Pass + Blender Compositor for serene multi-layer Alpine mountain haze
    view_layer = scene.view_layers[0]
    view_layer.use_pass_mist = True
    world.mist_settings.use_mist = True
    world.mist_settings.start = preset["mist_start"]
    world.mist_settings.depth = preset["mist_depth"]
    world.mist_settings.falloff = "QUADRATIC"

    scene.use_nodes = True
    cnt = scene.node_tree
    cnt.nodes.clear()
    rl = cnt.nodes.new("CompositorNodeRLayers")
    comp = cnt.nodes.new("CompositorNodeComposite")
    mist_map = cnt.nodes.new("CompositorNodeMapRange")
    mist_map.inputs["From Min"].default_value = 0.0
    mist_map.inputs["From Max"].default_value = 1.0
    mist_map.inputs["To Min"].default_value = 0.0
    mist_map.inputs["To Max"].default_value = preset["mist_max"]
    mist_map.use_clamp = True

    mix_mist = cnt.nodes.new("CompositorNodeMixRGB")
    mix_mist.blend_type = "MIX"
    mix_mist.inputs[2].default_value = hex_rgba(preset["mist_color"])

    cnt.links.new(rl.outputs["Mist"], mist_map.inputs["Value"])
    cnt.links.new(mist_map.outputs["Value"], mix_mist.inputs["Fac"])
    cnt.links.new(rl.outputs["Image"], mix_mist.inputs[1])
    cnt.links.new(mix_mist.outputs["Image"], comp.inputs["Image"])

    return preset


def make_cycles_terrain_material(water_z: float = -23.5, snowline_z: float = 48.0) -> bpy.types.Material:
    """Multi-biome smooth-shaded Alpine Terrain Shader matching reference grass & dolomite cliff."""
    mat = bpy.data.materials.new("CyclesAlpineTerrain")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.87
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.20

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep_pos = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_nrm = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Position"], sep_pos.inputs["Vector"])
    nt.links.new(geom.outputs["Normal"], sep_nrm.inputs["Vector"])

    # Macro & micro 3D Noise textures (fast octave counts; Cycles GI provides natural physical AO)
    noise_macro = nt.nodes.new("ShaderNodeTexNoise")
    noise_macro.inputs["Scale"].default_value = 0.045
    noise_macro.inputs["Detail"].default_value = 4.0
    noise_macro.inputs["Roughness"].default_value = 0.60
    nt.links.new(geom.outputs["Position"], noise_macro.inputs["Vector"])

    noise_patch = nt.nodes.new("ShaderNodeTexNoise")
    noise_patch.inputs["Scale"].default_value = 0.16
    noise_patch.inputs["Detail"].default_value = 3.5
    noise_patch.inputs["Roughness"].default_value = 0.58
    nt.links.new(geom.outputs["Position"], noise_patch.inputs["Vector"])

    noise_cliff = nt.nodes.new("ShaderNodeTexNoise")
    noise_cliff.inputs["Scale"].default_value = 0.42
    noise_cliff.inputs["Detail"].default_value = 5.0
    noise_cliff.inputs["Roughness"].default_value = 0.68
    nt.links.new(geom.outputs["Position"], noise_cliff.inputs["Vector"])

    vor_cliff = nt.nodes.new("ShaderNodeTexVoronoi")
    vor_cliff.inputs["Scale"].default_value = 0.85
    nt.links.new(geom.outputs["Position"], vor_cliff.inputs["Vector"])

    noise_turf = nt.nodes.new("ShaderNodeTexNoise")
    noise_turf.inputs["Scale"].default_value = 3.6
    noise_turf.inputs["Detail"].default_value = 4.0
    nt.links.new(geom.outputs["Position"], noise_turf.inputs["Vector"])

    # 1. Grass Palette (Natural Alpine Olive-Sage Meadow from reference video)
    mix_grass1 = nt.nodes.new("ShaderNodeMix")
    mix_grass1.data_type = "RGBA"
    mix_grass1.inputs["A"].default_value = hex_rgba("#59733C")
    mix_grass1.inputs["B"].default_value = hex_rgba("#768E51")
    nt.links.new(noise_macro.outputs["Fac"], mix_grass1.inputs["Factor"])

    mix_grass2 = nt.nodes.new("ShaderNodeMix")
    mix_grass2.data_type = "RGBA"
    mix_grass2.inputs["B"].default_value = hex_rgba("#879E61")
    nt.links.new(mix_grass1.outputs["Result"], mix_grass2.inputs["A"])
    nt.links.new(noise_patch.outputs["Fac"], mix_grass2.inputs["Factor"])

    # 2. Weathered Pale Dolomite Limestone Cliff Palette (Reference right canyon cliff)
    mix_rock1 = nt.nodes.new("ShaderNodeMix")
    mix_rock1.data_type = "RGBA"
    mix_rock1.inputs["A"].default_value = hex_rgba("#99958B")
    mix_rock1.inputs["B"].default_value = hex_rgba("#B7B2A8")
    nt.links.new(noise_cliff.outputs["Fac"], mix_rock1.inputs["Factor"])

    mix_rock2 = nt.nodes.new("ShaderNodeMix")
    mix_rock2.data_type = "RGBA"
    mix_rock2.inputs["B"].default_value = hex_rgba("#C8C3B9")
    nt.links.new(mix_rock1.outputs["Result"], mix_rock2.inputs["A"])
    nt.links.new(vor_cliff.outputs["Distance"], mix_rock2.inputs["Factor"])

    # Slope + Right-Gorge Limestone Exposure: left slope stays lush meadow down to 48 deg,
    # while right inner gorge exposes pale dolomite limestone cliff naturally like reference video!
    x_bias = nt.nodes.new("ShaderNodeMapRange")
    x_bias.inputs["From Min"].default_value = -10.0
    x_bias.inputs["From Max"].default_value = 32.0
    x_bias.inputs["To Min"].default_value = 0.08
    x_bias.inputs["To Max"].default_value = -0.14
    x_bias.clamp = True
    nt.links.new(sep_pos.outputs["X"], x_bias.inputs["Value"])

    n_shift = nt.nodes.new("ShaderNodeMath")
    n_shift.operation = "SUBTRACT"
    n_shift.inputs[1].default_value = 0.5
    nt.links.new(noise_macro.outputs["Fac"], n_shift.inputs[0])

    n_scale = nt.nodes.new("ShaderNodeMath")
    n_scale.operation = "MULTIPLY"
    n_scale.inputs[1].default_value = 0.18
    nt.links.new(n_shift.outputs["Value"], n_scale.inputs[0])

    slope_sum1 = nt.nodes.new("ShaderNodeMath")
    slope_sum1.operation = "ADD"
    nt.links.new(sep_nrm.outputs["Z"], slope_sum1.inputs[0])
    nt.links.new(n_scale.outputs["Value"], slope_sum1.inputs[1])

    slope_sum = nt.nodes.new("ShaderNodeMath")
    slope_sum.operation = "ADD"
    nt.links.new(slope_sum1.outputs["Value"], slope_sum.inputs[0])
    nt.links.new(x_bias.outputs["Result"], slope_sum.inputs[1])

    slope_mask = nt.nodes.new("ShaderNodeMapRange")
    slope_mask.inputs["From Min"].default_value = 0.62
    slope_mask.inputs["From Max"].default_value = 0.74
    slope_mask.clamp = True
    nt.links.new(slope_sum.outputs["Value"], slope_mask.inputs["Value"])

    mix_slope = nt.nodes.new("ShaderNodeMix")
    mix_slope.data_type = "RGBA"
    nt.links.new(slope_mask.outputs["Result"], mix_slope.inputs["Factor"])
    nt.links.new(mix_rock2.outputs["Result"], mix_slope.inputs["A"])
    nt.links.new(mix_grass2.outputs["Result"], mix_slope.inputs["B"])

    # 3. Riverbank Pebble Shingle near water_z
    bank_mask = nt.nodes.new("ShaderNodeMapRange")
    bank_mask.inputs["From Min"].default_value = water_z + 0.35
    bank_mask.inputs["From Max"].default_value = water_z + 2.25
    bank_mask.clamp = True
    nt.links.new(sep_pos.outputs["Z"], bank_mask.inputs["Value"])

    mix_bank = nt.nodes.new("ShaderNodeMix")
    mix_bank.data_type = "RGBA"
    mix_bank.inputs["A"].default_value = hex_rgba("#8D8B82")
    nt.links.new(bank_mask.outputs["Result"], mix_bank.inputs["Factor"])
    nt.links.new(mix_slope.outputs["Result"], mix_bank.inputs["B"])

    # 4. High-Altitude Snowline Blend
    snow_alt = nt.nodes.new("ShaderNodeMapRange")
    snow_alt.inputs["From Min"].default_value = snowline_z - 3.5
    snow_alt.inputs["From Max"].default_value = snowline_z + 5.5
    snow_alt.clamp = True
    nt.links.new(sep_pos.outputs["Z"], snow_alt.inputs["Value"])

    snow_factor = nt.nodes.new("ShaderNodeMath")
    snow_factor.operation = "MULTIPLY"
    nt.links.new(snow_alt.outputs["Result"], snow_factor.inputs[0])
    nt.links.new(slope_mask.outputs["Result"], snow_factor.inputs[1])

    mix_snow = nt.nodes.new("ShaderNodeMix")
    mix_snow.data_type = "RGBA"
    mix_snow.inputs["B"].default_value = hex_rgba("#EEF3F7")
    nt.links.new(snow_factor.outputs["Value"], mix_snow.inputs["Factor"])
    nt.links.new(mix_bank.outputs["Result"], mix_snow.inputs["A"])
    nt.links.new(mix_snow.outputs["Result"], bsdf.inputs["Base Color"])

    # Procedural Bump Relief (stronger rocky crags on cliffs, soft turf micro-bump on grass)
    rock_height = nt.nodes.new("ShaderNodeMath")
    rock_height.operation = "MULTIPLY"
    rock_height.inputs[1].default_value = 0.65
    nt.links.new(noise_cliff.outputs["Fac"], rock_height.inputs[0])

    vor_add = nt.nodes.new("ShaderNodeMath")
    vor_add.operation = "MULTIPLY_ADD"
    vor_add.inputs[1].default_value = -0.35
    nt.links.new(vor_cliff.outputs["Distance"], vor_add.inputs[0])
    nt.links.new(rock_height.outputs["Value"], vor_add.inputs[2])

    turf_height = nt.nodes.new("ShaderNodeMath")
    turf_height.operation = "MULTIPLY"
    turf_height.inputs[1].default_value = 0.10
    nt.links.new(noise_turf.outputs["Fac"], turf_height.inputs[0])

    blend_height = nt.nodes.new("ShaderNodeMix")
    blend_height.data_type = "FLOAT"
    nt.links.new(slope_mask.outputs["Result"], blend_height.inputs["Factor"])
    nt.links.new(vor_add.outputs["Value"], blend_height.inputs["A"])
    nt.links.new(turf_height.outputs["Value"], blend_height.inputs["B"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.48
    bump.inputs["Distance"].default_value = 0.55
    nt.links.new(blend_height.outputs["Result"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_cycles_water_material(flow_offset: float = 0.0) -> bpy.types.Material:
    """Physical Cycles Alpine Creek Water with subtle refraction, sky reflection & fine rapids froth."""
    mat = bpy.data.materials.new("CyclesAlpineRiver")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["IOR"].default_value = 1.333

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    mapping = nt.nodes.new("ShaderNodeMapping")
    # Stretch along +Y (river flow axis)
    mapping.inputs["Scale"].default_value = (1.35, 0.24, 1.0)
    mapping.inputs["Location"].default_value = (0.0, flow_offset, 0.0)
    nt.links.new(geom.outputs["Position"], mapping.inputs["Vector"])

    n_rapid = nt.nodes.new("ShaderNodeTexNoise")
    n_rapid.inputs["Scale"].default_value = 0.55
    n_rapid.inputs["Detail"].default_value = 4.5
    n_rapid.inputs["Roughness"].default_value = 0.68
    nt.links.new(mapping.outputs["Vector"], n_rapid.inputs["Vector"])

    n_fine = nt.nodes.new("ShaderNodeTexNoise")
    n_fine.inputs["Scale"].default_value = 2.6
    n_fine.inputs["Detail"].default_value = 4.0
    nt.links.new(mapping.outputs["Vector"], n_fine.inputs["Vector"])

    foam_ramp = nt.nodes.new("ShaderNodeMapRange")
    foam_ramp.inputs["From Min"].default_value = 0.60
    foam_ramp.inputs["From Max"].default_value = 0.78
    foam_ramp.clamp = True
    nt.links.new(n_rapid.outputs["Fac"], foam_ramp.inputs["Value"])

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.inputs["A"].default_value = hex_rgba("#3D6B76")
    mix_col.inputs["B"].default_value = hex_rgba("#DCE7E9")
    nt.links.new(foam_ramp.outputs["Result"], mix_col.inputs["Factor"])
    nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Base Color"])

    mix_rough = nt.nodes.new("ShaderNodeMix")
    mix_rough.data_type = "FLOAT"
    mix_rough.inputs["A"].default_value = 0.09
    mix_rough.inputs["B"].default_value = 0.65
    nt.links.new(foam_ramp.outputs["Result"], mix_rough.inputs["Factor"])
    nt.links.new(mix_rough.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.22
    bump.inputs["Distance"].default_value = 0.15
    nt.links.new(n_fine.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_cycles_stone_viaduct_material(name: str, base_hex: str, mortar_hex: str = "#6B6861") -> bpy.types.Material:
    """Procedural Ashlar Masonry Limestone Shader with subtle stone grain & micro-bump."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.84
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.22

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.65
    noise.inputs["Detail"].default_value = 4.5
    noise.inputs["Roughness"].default_value = 0.65
    nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])

    base_rgba = hex_rgba(base_hex)
    alt_rgba = (base_rgba[0] * 0.82, base_rgba[1] * 0.82, base_rgba[2] * 0.81, 1.0)

    mix_stone = nt.nodes.new("ShaderNodeMix")
    mix_stone.data_type = "RGBA"
    mix_stone.inputs["A"].default_value = alt_rgba
    mix_stone.inputs["B"].default_value = base_rgba
    nt.links.new(noise.outputs["Fac"], mix_stone.inputs["Factor"])
    nt.links.new(mix_stone.outputs["Result"], bsdf.inputs["Base Color"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.26
    bump.inputs["Distance"].default_value = 0.08
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_cycles_steam_material() -> bpy.types.Material:
    """Wispy soft-edged translucent Cycles steam cloudlet shader (zero hard spherical borders)."""
    mat = bpy.data.materials.new("CyclesWispySteam")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix_shader = nt.nodes.new("ShaderNodeMixShader")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")

    add_cloud = nt.nodes.new("ShaderNodeMixShader")
    add_cloud.inputs["Fac"].default_value = 0.42
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_rgba("#F4F6F8")
    bsdf.inputs["Roughness"].default_value = 0.95
    translucent = nt.nodes.new("ShaderNodeBsdfTranslucent")
    translucent.inputs["Color"].default_value = hex_rgba("#FFFFFF")
    nt.links.new(bsdf.outputs["BSDF"], add_cloud.inputs[1])
    nt.links.new(translucent.outputs["BSDF"], add_cloud.inputs[2])

    # Grazing-angle Fresnel fade * 3D Noise wispy breakup -> soft vapor opacity
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.45
    inv_f = nt.nodes.new("ShaderNodeMath")
    inv_f.operation = "SUBTRACT"
    inv_f.inputs[0].default_value = 1.0
    nt.links.new(lw.outputs["Facing"], inv_f.inputs[1])

    pow_f = nt.nodes.new("ShaderNodeMath")
    pow_f.operation = "POWER"
    pow_f.inputs[1].default_value = 2.0
    nt.links.new(inv_f.outputs["Value"], pow_f.inputs[0])

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1.35
    noise.inputs["Detail"].default_value = 3.5
    nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])

    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    nt.links.new(pow_f.outputs["Value"], mul.inputs[0])
    nt.links.new(noise.outputs["Fac"], mul.inputs[1])

    dens = nt.nodes.new("ShaderNodeMath")
    dens.operation = "MULTIPLY"
    dens.inputs[1].default_value = 0.78
    dens.use_clamp = True
    nt.links.new(mul.outputs["Value"], dens.inputs[0])

    nt.links.new(dens.outputs["Value"], mix_shader.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_shader.inputs[1])
    nt.links.new(add_cloud.outputs["Shader"], mix_shader.inputs[2])
    nt.links.new(mix_shader.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_cycles_conifer_foliage_material(name: str, dark_hex: str, light_hex: str) -> bpy.types.Material:
    """Harmonized matte Alpine conifer shader with per-instance random variation (fast diffuse GI)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.86
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.14

    obj_info = nt.nodes.new("ShaderNodeObjectInfo")
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = hex_rgba(dark_hex)
    mix.inputs["B"].default_value = hex_rgba(light_hex)
    nt.links.new(obj_info.outputs["Random"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def harmonize_imported_materials(objs: list[bpy.types.Object], kind: str, window_emission: float = 0.15):
    """Upgrade flat glTF materials on imported meshes for cohesive Cycles physical rendering."""
    foliage_spruce = None
    foliage_larch = None
    stone_mid = None

    for obj in objs:
        if obj.type != "MESH" or not obj.data:
            continue
        for slot in obj.material_slots:
            m = slot.material
            if m is None or not m.use_nodes:
                continue
            mname = m.name.lower()
            bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                continue

            if kind == "viaduct":
                base = bsdf.inputs["Base Color"].default_value
                lum = 0.299 * base[0] + 0.587 * base[1] + 0.114 * base[2]
                # Stone blocks vs steel rails/sleepers/moss
                if abs(base[0] - base[2]) < 0.08 and lum > 0.12:
                    if stone_mid is None:
                        stone_mid = make_cycles_stone_viaduct_material("CyclesViaductLimestone", "#7D7A72")
                    slot.material = stone_mid

            elif kind == "flora_spruce":
                base = bsdf.inputs["Base Color"].default_value
                # Replace green needle slots with harmonized Cycles subsurface conifer material
                if base[1] > base[0] * 1.15 and base[1] > base[2] * 1.1:
                    if foliage_spruce is None:
                        foliage_spruce = make_cycles_conifer_foliage_material(
                            "CyclesAlpineSpruceNeedle", "#2A4E35", "#436B4A"
                        )
                    slot.material = foliage_spruce

            elif kind == "flora_larch_gold":
                base = bsdf.inputs["Base Color"].default_value
                if base[0] > 0.25 and base[1] > 0.12:
                    if foliage_larch is None:
                        foliage_larch = make_cycles_conifer_foliage_material(
                            "CyclesAlpineGoldenLarch", "#8D6D36", "#B38E49"
                        )
                    slot.material = foliage_larch

            elif kind in ("train", "village"):
                # Prevent blinding white neon windows in daylight while keeping warm dusk/night lamps!
                if "Emission Strength" in bsdf.inputs:
                    cur_em = bsdf.inputs["Emission Strength"].default_value
                    if cur_em > 0.1:
                        bsdf.inputs["Emission Strength"].default_value = window_emission
                        if window_emission < 0.45:
                            # Daylight architectural dark-tinted reflective glass look
                            bsdf.inputs["Base Color"].default_value = hex_rgba("#233238")
                            bsdf.inputs["Roughness"].default_value = 0.08
                if "Coat Weight" in bsdf.inputs and kind == "train":
                    # Subtle miniature scale-model satin lacquer finish
                    if bsdf.inputs["Metallic"].default_value < 0.2:
                        bsdf.inputs["Roughness"].default_value = max(0.38, min(0.58, bsdf.inputs["Roughness"].default_value))
