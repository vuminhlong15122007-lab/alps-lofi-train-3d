"""Pure Blender 4.2 LTS Cycles Oil-Painting ("Tranh sơn dầu") Procedural Shader & Compositor Pipeline.

Converts pure 3D physical Cycles lighting + AgX color management into a lush, hand-painted
Impressionist oil-painting aesthetic with zero plastic glare:
- Dual-path Nishita World: physical sunlight/sky GI + Camera-Ray Oil-Painted Cloud Sky
- Sky-Preserving Atmospheric Mist Pass + Blender 4.2 Anisotropic Kuwahara Oil Brushwork
- Subtle Impasto Diamond-Sharpen & Warm-Cool Gallery Varnish Color Grading
- Zero Voronoi cobblestones: distorted directional bristle-stroke terrain, granite & cliffs
- Dedicated Multi-Tone Distant Alpine Mountain Ridge Oil Shader (shadow, pine, crag & snow)
- Warm Hand-Painted Limestone Ashlar Viaduct, Slate-Teal River, Pine Brushwork & Enamel Wear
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


# Painterly oil-palette & physical Nishita Sky presets across all Alpine mood biomes
CYCLES_MOOD_PRESETS = {
    "alpine_noon": {
        "sun_elev_deg": 29.0,
        "sun_rot_deg": 124.0,
        "sun_intensity": 0.56,
        "sky_strength": 0.142,
        "air": 1.32,
        "dust": 1.85,
        "ozone": 1.35,
        "mist_color": "#B8CCE0",
        "mist_start": 160.0,
        "mist_depth": 640.0,
        "mist_max": 0.54,
        "exposure": 0.0,
        "window_emission": 0.12,
        "sky_zenith": "#4A86B8",
        "sky_horizon": "#E2E4D6",
        "cloud_light": "#FFF8E8",
        "cloud_shadow": "#9CB2C8",
    },
    "golden_hour": {
        "sun_elev_deg": 21.0,
        "sun_rot_deg": 122.0,
        "sun_intensity": 0.64,
        "sky_strength": 0.136,
        "air": 1.45,
        "dust": 2.15,
        "ozone": 1.30,
        "mist_color": "#D4C6B4",
        "mist_start": 156.0,
        "mist_depth": 620.0,
        "mist_max": 0.82,
        "exposure": 0.0,
        "window_emission": 0.30,
        "sky_zenith": "#6C87A8",
        "sky_horizon": "#E9D1AE",
        "cloud_light": "#FCE5C1",
        "cloud_shadow": "#B99E9A",
    },
    "misty_dawn": {
        "sun_elev_deg": 18.0,
        "sun_rot_deg": -125.0,
        "sun_intensity": 0.50,
        "sky_strength": 0.138,
        "air": 1.55,
        "dust": 2.40,
        "ozone": 1.45,
        "mist_color": "#C7CFD3",
        "mist_start": 135.0,
        "mist_depth": 580.0,
        "mist_max": 0.86,
        "exposure": 0.0,
        "window_emission": 0.42,
        "sky_zenith": "#7B93AC",
        "sky_horizon": "#E2D5CF",
        "cloud_light": "#F8EAE1",
        "cloud_shadow": "#B2BAC4",
    },
    "emerald_lake": {
        "sun_elev_deg": 31.0,
        "sun_rot_deg": 130.0,
        "sun_intensity": 0.55,
        "sky_strength": 0.138,
        "air": 1.25,
        "dust": 1.55,
        "ozone": 1.30,
        "mist_color": "#B8CDD1",
        "mist_start": 162.0,
        "mist_depth": 640.0,
        "mist_max": 0.79,
        "exposure": 0.0,
        "window_emission": 0.12,
        "sky_zenith": "#6192B2",
        "sky_horizon": "#D4E0D9",
        "cloud_light": "#F5F1E3",
        "cloud_shadow": "#A8BBC7",
    },
    "spring_meadow": {
        "sun_elev_deg": 34.0,
        "sun_rot_deg": 122.0,
        "sun_intensity": 0.55,
        "sky_strength": 0.138,
        "air": 1.25,
        "dust": 1.50,
        "ozone": 1.25,
        "mist_color": "#BED0D3",
        "mist_start": 164.0,
        "mist_depth": 650.0,
        "mist_max": 0.79,
        "exposure": 0.0,
        "window_emission": 0.10,
        "sky_zenith": "#6697B9",
        "sky_horizon": "#DAE3D7",
        "cloud_light": "#F8F2E4",
        "cloud_shadow": "#AEBFCC",
    },
    "autumn_valley": {
        "sun_elev_deg": 24.0,
        "sun_rot_deg": -128.0,
        "sun_intensity": 0.58,
        "sky_strength": 0.136,
        "air": 1.38,
        "dust": 1.95,
        "ozone": 1.30,
        "mist_color": "#CFC8BA",
        "mist_start": 158.0,
        "mist_depth": 620.0,
        "mist_max": 0.81,
        "exposure": 0.0,
        "window_emission": 0.24,
        "sky_zenith": "#7393AD",
        "sky_horizon": "#E2D7C0",
        "cloud_light": "#FAEDD8",
        "cloud_shadow": "#B5B5BC",
    },
    "rainy_cozy": {
        "sun_elev_deg": 26.0,
        "sun_rot_deg": 130.0,
        "sun_intensity": 0.24,
        "sky_strength": 0.145,
        "air": 1.75,
        "dust": 2.80,
        "ozone": 1.60,
        "mist_color": "#B1BEC3",
        "mist_start": 128.0,
        "mist_depth": 540.0,
        "mist_max": 0.86,
        "exposure": 0.0,
        "window_emission": 0.95,
        "sky_zenith": "#6F8393",
        "sky_horizon": "#BCC7CA",
        "cloud_light": "#D7DFE1",
        "cloud_shadow": "#8D9BA6",
    },
    "snowy_dusk": {
        "sun_elev_deg": 13.0,
        "sun_rot_deg": 136.0,
        "sun_intensity": 0.38,
        "sky_strength": 0.150,
        "air": 1.65,
        "dust": 2.20,
        "ozone": 1.95,
        "mist_color": "#ABB5C2",
        "mist_start": 140.0,
        "mist_depth": 580.0,
        "mist_max": 0.84,
        "exposure": 0.0,
        "window_emission": 1.55,
        "sky_zenith": "#5E7292",
        "sky_horizon": "#D1C4C8",
        "cloud_light": "#F1DFD9",
        "cloud_shadow": "#8D95AC",
    },
    "blue_hour": {
        "sun_elev_deg": 7.5,
        "sun_rot_deg": 125.0,
        "sun_intensity": 0.30,
        "sky_strength": 0.165,
        "air": 1.70,
        "dust": 2.10,
        "ozone": 2.40,
        "mist_color": "#6E8299",
        "mist_start": 148.0,
        "mist_depth": 600.0,
        "mist_max": 0.82,
        "exposure": 0.0,
        "window_emission": 2.25,
        "sky_zenith": "#2F4A70",
        "sky_horizon": "#8C9AB0",
        "cloud_light": "#BFC6D6",
        "cloud_shadow": "#536785",
    },
    "starlight_night": {
        "sun_elev_deg": 15.0,
        "sun_rot_deg": -132.0,
        "sun_intensity": 0.12,
        "sky_strength": 0.055,
        "air": 1.35,
        "dust": 1.50,
        "ozone": 2.50,
        "mist_color": "#384B61",
        "mist_start": 158.0,
        "mist_depth": 620.0,
        "mist_max": 0.78,
        "exposure": 0.0,
        "window_emission": 2.95,
        "sky_zenith": "#1A2B45",
        "sky_horizon": "#455D7A",
        "cloud_light": "#7E94B0",
        "cloud_shadow": "#2C3E58",
    },
}


def configure_oil_painting_compositor(
    scene: bpy.types.Scene,
    preset: dict,
    stroke_size: float = 7.5,
):
    """Build sky-preserving Atmospheric Mist + Anisotropic Kuwahara Oil-Painting + Warm Varnish Compositor."""
    scene.use_nodes = True
    cnt = scene.node_tree
    cnt.nodes.clear()

    rl = cnt.nodes.new("CompositorNodeRLayers")
    comp = cnt.nodes.new("CompositorNodeComposite")

    # 1. Sky-Preserving Mist: remote hills get aerial perspective, while infinity sky (Mist >= 0.995) keeps painted clouds!
    mist_map = cnt.nodes.new("CompositorNodeMapRange")
    mist_map.inputs["From Min"].default_value = 0.0
    mist_map.inputs["From Max"].default_value = 1.0
    mist_map.inputs["To Min"].default_value = 0.0
    mist_map.inputs["To Max"].default_value = float(preset["mist_max"])
    mist_map.use_clamp = True
    cnt.links.new(rl.outputs["Mist"], mist_map.inputs["Value"])

    sky_keep = cnt.nodes.new("CompositorNodeMapRange")
    sky_keep.inputs["From Min"].default_value = 0.92
    sky_keep.inputs["From Max"].default_value = 0.995
    sky_keep.inputs["To Min"].default_value = 1.0
    sky_keep.inputs["To Max"].default_value = 0.0
    sky_keep.use_clamp = True
    cnt.links.new(rl.outputs["Mist"], sky_keep.inputs["Value"])

    mist_fac = cnt.nodes.new("CompositorNodeMath")
    mist_fac.operation = "MULTIPLY"
    cnt.links.new(mist_map.outputs["Value"], mist_fac.inputs[0])
    cnt.links.new(sky_keep.outputs["Value"], mist_fac.inputs[1])

    mix_mist = cnt.nodes.new("CompositorNodeMixRGB")
    mix_mist.blend_type = "MIX"
    mix_mist.inputs[2].default_value = hex_rgba(preset["mist_color"])
    cnt.links.new(mist_fac.outputs["Value"], mix_mist.inputs["Fac"])
    cnt.links.new(rl.outputs["Image"], mix_mist.inputs[1])

    # 2. Bold Blender 4.2 Anisotropic Kuwahara Brushstrokes (0.84 blend preserves 16% crisp train wheel detail)
    kuw = cnt.nodes.new("CompositorNodeKuwahara")
    kuw.variation = "ANISOTROPIC"
    kuw.uniformity = 4
    kuw.sharpness = 0.75
    kuw.eccentricity = 1.45
    kuw.inputs["Size"].default_value = max(2.5, float(stroke_size))
    cnt.links.new(mix_mist.outputs["Image"], kuw.inputs["Image"])

    mix_kuw = cnt.nodes.new("CompositorNodeMixRGB")
    mix_kuw.blend_type = "MIX"
    mix_kuw.inputs["Fac"].default_value = 0.84
    cnt.links.new(mix_mist.outputs["Image"], mix_kuw.inputs[1])
    cnt.links.new(kuw.outputs["Image"], mix_kuw.inputs[2])

    # 3. Crisp Impasto Bristle Ridges + Warm-Sunlit / Cool-Ultramarine Oil Varnish Balance
    sharp = cnt.nodes.new("CompositorNodeFilter")
    sharp.filter_type = "SHARPEN_DIAMOND"
    sharp.inputs["Fac"].default_value = 0.22
    cnt.links.new(mix_kuw.outputs["Image"], sharp.inputs["Image"])

    cb = cnt.nodes.new("CompositorNodeColorBalance")
    cb.correction_method = "LIFT_GAMMA_GAIN"
    cb.lift = (0.960, 0.985, 1.030)
    cb.gamma = (0.985, 0.980, 0.975)
    cb.gain = (1.050, 1.020, 0.950)
    cnt.links.new(sharp.outputs["Image"], cb.inputs["Image"])

    hs = cnt.nodes.new("CompositorNodeHueSat")
    hs.inputs["Hue"].default_value = 0.5
    hs.inputs["Saturation"].default_value = 1.20
    hs.inputs["Value"].default_value = 1.02
    cnt.links.new(cb.outputs["Image"], hs.inputs["Image"])
    cnt.links.new(hs.outputs["Image"], comp.inputs["Image"])


def setup_cycles_render_and_sky(
    scene: bpy.types.Scene,
    mood_id: str,
    samples: int = 16,
    stroke_size: float = 7.5,
) -> dict:
    """Configure Cycles, AgX, OIDN, Soft Nishita Sky GI + Oil-Painted Cloud Sky & Mist."""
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

    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = preset["exposure"]

    world = bpy.data.worlds.get("AlpineCyclesWorld") or bpy.data.worlds.new("AlpineCyclesWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputWorld")
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix_cam = nt.nodes.new("ShaderNodeMixShader")

    # Path A (Indirect GI, Shadows, Reflections): Soft Physical Nishita Sun & Sky
    bg_gi = nt.nodes.new("ShaderNodeBackground")
    sky_node = nt.nodes.new("ShaderNodeTexSky")
    sky_node.sky_type = "NISHITA"
    sky_node.sun_disc = True
    sky_node.sun_size = math.radians(10.5)  # Dreamy painterly shadow penumbra
    sky_node.sun_intensity = preset["sun_intensity"]
    sky_node.sun_elevation = math.radians(preset["sun_elev_deg"])
    sky_node.sun_rotation = math.radians(preset["sun_rot_deg"])
    sky_node.air_density = preset["air"]
    sky_node.dust_density = preset["dust"]
    sky_node.ozone_density = preset["ozone"]
    bg_gi.inputs["Strength"].default_value = preset["sky_strength"]
    nt.links.new(sky_node.outputs["Color"], bg_gi.inputs["Color"])

    # Path B (Direct Camera Sky): Oil-Painted Cerulean Gradient + Bold Cumulus Brushstrokes
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    ray_dir = nt.nodes.new("ShaderNodeVectorMath")
    ray_dir.operation = "SCALE"
    ray_dir.inputs["Scale"].default_value = -1.0  # Incoming -> outgoing ray direction (dx, dy, dz)
    nt.links.new(geom.outputs["Incoming"], ray_dir.inputs[0])

    sep_sky = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(ray_dir.outputs["Vector"], sep_sky.inputs["Vector"])

    grad_z = nt.nodes.new("ShaderNodeMapRange")
    grad_z.inputs["From Min"].default_value = 0.025
    grad_z.inputs["From Max"].default_value = 0.140
    grad_z.clamp = True
    nt.links.new(sep_sky.outputs["Z"], grad_z.inputs["Value"])

    mix_sky_grad = nt.nodes.new("ShaderNodeMix")
    mix_sky_grad.data_type = "RGBA"
    mix_sky_grad.inputs["A"].default_value = hex_rgba(preset.get("sky_horizon", "#E2E4D6"))
    mix_sky_grad.inputs["B"].default_value = hex_rgba(preset.get("sky_zenith", "#4A86B8"))
    nt.links.new(grad_z.outputs["Result"], mix_sky_grad.inputs["Factor"])

    cloud_map = nt.nodes.new("ShaderNodeMapping")
    cloud_map.inputs["Scale"].default_value = (4.2, 2.0, 14.0)
    cloud_map.inputs["Rotation"].default_value = (0.0, 0.06, 0.08)
    nt.links.new(ray_dir.outputs["Vector"], cloud_map.inputs["Vector"])

    n_cloud_main = nt.nodes.new("ShaderNodeTexNoise")
    n_cloud_main.inputs["Scale"].default_value = 1.8
    n_cloud_main.inputs["Detail"].default_value = 6.0
    n_cloud_main.inputs["Roughness"].default_value = 0.62
    n_cloud_main.inputs["Distortion"].default_value = 0.85
    nt.links.new(cloud_map.outputs["Vector"], n_cloud_main.inputs["Vector"])

    n_cloud_detail = nt.nodes.new("ShaderNodeTexNoise")
    n_cloud_detail.inputs["Scale"].default_value = 4.2
    n_cloud_detail.inputs["Detail"].default_value = 5.0
    n_cloud_detail.inputs["Roughness"].default_value = 0.68
    n_cloud_detail.inputs["Distortion"].default_value = 0.55
    nt.links.new(cloud_map.outputs["Vector"], n_cloud_detail.inputs["Vector"])

    cloud_val = nt.nodes.new("ShaderNodeMath")
    cloud_val.operation = "MULTIPLY_ADD"
    cloud_val.inputs[1].default_value = 0.32
    nt.links.new(n_cloud_detail.outputs["Fac"], cloud_val.inputs[0])
    nt.links.new(n_cloud_main.outputs["Fac"], cloud_val.inputs[2])

    cloud_density = nt.nodes.new("ShaderNodeMapRange")
    cloud_density.inputs["From Min"].default_value = 0.52
    cloud_density.inputs["From Max"].default_value = 0.76
    cloud_density.inputs["To Min"].default_value = 0.0
    cloud_density.inputs["To Max"].default_value = 0.94
    cloud_density.clamp = True
    nt.links.new(cloud_val.outputs["Value"], cloud_density.inputs["Value"])

    horiz_fade = nt.nodes.new("ShaderNodeMapRange")
    horiz_fade.inputs["From Min"].default_value = 0.032
    horiz_fade.inputs["From Max"].default_value = 0.075
    horiz_fade.clamp = True
    nt.links.new(sep_sky.outputs["Z"], horiz_fade.inputs["Value"])

    cloud_alpha = nt.nodes.new("ShaderNodeMath")
    cloud_alpha.operation = "MULTIPLY"
    nt.links.new(cloud_density.outputs["Result"], cloud_alpha.inputs[0])
    nt.links.new(horiz_fade.outputs["Result"], cloud_alpha.inputs[1])

    cloud_shade = nt.nodes.new("ShaderNodeMapRange")
    cloud_shade.inputs["From Min"].default_value = 0.48
    cloud_shade.inputs["From Max"].default_value = 0.80
    cloud_shade.clamp = True
    nt.links.new(cloud_val.outputs["Value"], cloud_shade.inputs["Value"])

    mix_cloud_col = nt.nodes.new("ShaderNodeMix")
    mix_cloud_col.data_type = "RGBA"
    mix_cloud_col.inputs["A"].default_value = hex_rgba(preset.get("cloud_shadow", "#9CB2C8"))
    mix_cloud_col.inputs["B"].default_value = hex_rgba(preset.get("cloud_light", "#FFF8E8"))
    nt.links.new(cloud_shade.outputs["Result"], mix_cloud_col.inputs["Factor"])

    mix_sky_final = nt.nodes.new("ShaderNodeMix")
    mix_sky_final.data_type = "RGBA"
    nt.links.new(cloud_alpha.outputs["Value"], mix_sky_final.inputs["Factor"])
    nt.links.new(mix_sky_grad.outputs["Result"], mix_sky_final.inputs["A"])
    nt.links.new(mix_cloud_col.outputs["Result"], mix_sky_final.inputs["B"])

    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Strength"].default_value = 1.18
    nt.links.new(mix_sky_final.outputs["Result"], bg_cam.inputs["Color"])

    nt.links.new(lp.outputs["Is Camera Ray"], mix_cam.inputs["Fac"])
    nt.links.new(bg_gi.outputs["Background"], mix_cam.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix_cam.inputs[2])
    nt.links.new(mix_cam.outputs["Shader"], out_node.inputs["Surface"])

    # Linear Aerial Mist Pass (sky excluded in compositor!)
    view_layer = scene.view_layers[0]
    view_layer.use_pass_mist = True
    world.mist_settings.use_mist = True
    world.mist_settings.start = preset["mist_start"]
    world.mist_settings.depth = preset["mist_depth"]
    world.mist_settings.falloff = "LINEAR"

    configure_oil_painting_compositor(scene, preset, stroke_size=stroke_size)
    return preset


def make_cycles_terrain_material(water_z: float = -23.5, snowline_z: float = 48.0) -> bpy.types.Material:
    """Impressionist Oil-Painted Alpine Meadow & Stratified Dolomite Terrain Shader (Zero Voronoi)."""
    mat = bpy.data.materials.new("CyclesAlpineTerrainOil")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.06

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep_pos = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_nrm = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Position"], sep_pos.inputs["Vector"])
    nt.links.new(geom.outputs["Normal"], sep_nrm.inputs["Vector"])

    # 3-Layer Distorted Painterly Oil Brushstroke Fields (Zero Voronoi!)
    noise_dab = nt.nodes.new("ShaderNodeTexNoise")
    noise_dab.inputs["Scale"].default_value = 0.042
    noise_dab.inputs["Detail"].default_value = 5.0
    noise_dab.inputs["Roughness"].default_value = 0.62
    noise_dab.inputs["Distortion"].default_value = 0.60
    nt.links.new(geom.outputs["Position"], noise_dab.inputs["Vector"])

    map_stroke = nt.nodes.new("ShaderNodeMapping")
    map_stroke.inputs["Scale"].default_value = (0.35, 0.14, 0.52)
    map_stroke.inputs["Rotation"].default_value = (0.12, 0.34, 0.18)
    nt.links.new(geom.outputs["Position"], map_stroke.inputs["Vector"])

    noise_stroke = nt.nodes.new("ShaderNodeTexNoise")
    noise_stroke.inputs["Scale"].default_value = 1.55
    noise_stroke.inputs["Detail"].default_value = 6.0
    noise_stroke.inputs["Roughness"].default_value = 0.68
    noise_stroke.inputs["Distortion"].default_value = 1.35
    nt.links.new(map_stroke.outputs["Vector"], noise_stroke.inputs["Vector"])

    noise_pigment = nt.nodes.new("ShaderNodeTexNoise")
    noise_pigment.inputs["Scale"].default_value = 3.6
    noise_pigment.inputs["Detail"].default_value = 5.0
    noise_pigment.inputs["Roughness"].default_value = 0.74
    noise_pigment.inputs["Distortion"].default_value = 0.45
    nt.links.new(geom.outputs["Position"], noise_pigment.inputs["Vector"])

    # 1. Impressionist Alpine Meadow Brushwork + Pale Limestone Scree Patches
    mix_g1 = nt.nodes.new("ShaderNodeMix")
    mix_g1.data_type = "RGBA"
    mix_g1.inputs["A"].default_value = hex_rgba("#254124")  # Deep viridian-pine shadow
    mix_g1.inputs["B"].default_value = hex_rgba("#536E40")  # Muted sage-olive meadow
    nt.links.new(noise_dab.outputs["Fac"], mix_g1.inputs["Factor"])

    ochre_fac = nt.nodes.new("ShaderNodeMapRange")
    ochre_fac.inputs["From Min"].default_value = 0.32
    ochre_fac.inputs["From Max"].default_value = 0.72
    ochre_fac.inputs["To Min"].default_value = 0.0
    ochre_fac.inputs["To Max"].default_value = 0.75
    ochre_fac.clamp = True
    nt.links.new(noise_stroke.outputs["Fac"], ochre_fac.inputs["Value"])

    mix_g2 = nt.nodes.new("ShaderNodeMix")
    mix_g2.data_type = "RGBA"
    mix_g2.inputs["B"].default_value = hex_rgba("#96A14D")  # Sunlit ochre-meadow brushstroke
    nt.links.new(ochre_fac.outputs["Result"], mix_g2.inputs["Factor"])
    nt.links.new(mix_g1.outputs["Result"], mix_g2.inputs["A"])

    # Patchy alpine gravel/scree flecks across hillsides so meadows never look like flat smooth paint
    scree_fac = nt.nodes.new("ShaderNodeMapRange")
    scree_fac.inputs["From Min"].default_value = 0.56
    scree_fac.inputs["From Max"].default_value = 0.74
    scree_fac.inputs["To Min"].default_value = 0.0
    scree_fac.inputs["To Max"].default_value = 0.62
    scree_fac.clamp = True
    nt.links.new(noise_dab.outputs["Fac"], scree_fac.inputs["Value"])

    mix_g3 = nt.nodes.new("ShaderNodeMix")
    mix_g3.data_type = "RGBA"
    mix_g3.inputs["B"].default_value = hex_rgba("#A9A596")  # Dusty weathered scree gravel
    nt.links.new(scree_fac.outputs["Result"], mix_g3.inputs["Factor"])
    nt.links.new(mix_g2.outputs["Result"], mix_g3.inputs["A"])

    # 2. Stratified Oil-Painted Dolomite / Granite Cliff Rock (cool slate -> limestone -> chalky ivory + moss wash)
    map_strata = nt.nodes.new("ShaderNodeMapping")
    map_strata.inputs["Scale"].default_value = (0.16, 0.16, 0.85)
    map_strata.inputs["Rotation"].default_value = (0.0, 0.26, 0.0)
    nt.links.new(geom.outputs["Position"], map_strata.inputs["Vector"])

    noise_strata = nt.nodes.new("ShaderNodeTexNoise")
    noise_strata.inputs["Scale"].default_value = 1.15
    noise_strata.inputs["Detail"].default_value = 7.0
    noise_strata.inputs["Roughness"].default_value = 0.72
    noise_strata.inputs["Distortion"].default_value = 1.55
    nt.links.new(map_strata.outputs["Vector"], noise_strata.inputs["Vector"])

    mix_r1 = nt.nodes.new("ShaderNodeMix")
    mix_r1.data_type = "RGBA"
    mix_r1.inputs["A"].default_value = hex_rgba("#5D666F")  # Cool blue-slate shadow rock
    mix_r1.inputs["B"].default_value = hex_rgba("#A39D8E")  # Warm weathered limestone
    nt.links.new(noise_strata.outputs["Fac"], mix_r1.inputs["Factor"])

    hi_fac = nt.nodes.new("ShaderNodeMapRange")
    hi_fac.inputs["From Min"].default_value = 0.45
    hi_fac.inputs["From Max"].default_value = 0.78
    hi_fac.inputs["To Min"].default_value = 0.0
    hi_fac.inputs["To Max"].default_value = 0.65
    hi_fac.clamp = True
    nt.links.new(noise_stroke.outputs["Fac"], hi_fac.inputs["Value"])

    mix_r2 = nt.nodes.new("ShaderNodeMix")
    mix_r2.data_type = "RGBA"
    mix_r2.inputs["B"].default_value = hex_rgba("#CAC4B5")  # Sunlit chalky ivory limestone
    nt.links.new(hi_fac.outputs["Result"], mix_r2.inputs["Factor"])
    nt.links.new(mix_r1.outputs["Result"], mix_r2.inputs["A"])

    moss_fac = nt.nodes.new("ShaderNodeMapRange")
    moss_fac.inputs["From Min"].default_value = 0.60
    moss_fac.inputs["From Max"].default_value = 0.82
    moss_fac.inputs["To Min"].default_value = 0.0
    moss_fac.inputs["To Max"].default_value = 0.35
    moss_fac.clamp = True
    nt.links.new(noise_dab.outputs["Fac"], moss_fac.inputs["Value"])

    mix_r3 = nt.nodes.new("ShaderNodeMix")
    mix_r3.data_type = "RGBA"
    mix_r3.inputs["B"].default_value = hex_rgba("#576846")  # Subtle crevice moss wash
    nt.links.new(moss_fac.outputs["Result"], mix_r3.inputs["Factor"])
    nt.links.new(mix_r2.outputs["Result"], mix_r3.inputs["A"])

    # Slope + Gentle Right-Gorge Exposure Blend (0 = Cliff Rock, 1 = Alpine Meadow)
    x_bias = nt.nodes.new("ShaderNodeMapRange")
    x_bias.inputs["From Min"].default_value = -10.0
    x_bias.inputs["From Max"].default_value = 34.0
    x_bias.inputs["To Min"].default_value = 0.08
    x_bias.inputs["To Max"].default_value = -0.14
    x_bias.clamp = True
    nt.links.new(sep_pos.outputs["X"], x_bias.inputs["Value"])

    n_shift = nt.nodes.new("ShaderNodeMath")
    n_shift.operation = "SUBTRACT"
    n_shift.inputs[1].default_value = 0.5
    nt.links.new(noise_dab.outputs["Fac"], n_shift.inputs[0])

    n_scale = nt.nodes.new("ShaderNodeMath")
    n_scale.operation = "MULTIPLY"
    n_scale.inputs[1].default_value = 0.22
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
    nt.links.new(mix_r3.outputs["Result"], mix_slope.inputs["A"])
    nt.links.new(mix_g3.outputs["Result"], mix_slope.inputs["B"])

    # 3. Speckled Painted Riverbank Shingle near water_z
    mix_pebble = nt.nodes.new("ShaderNodeMix")
    mix_pebble.data_type = "RGBA"
    mix_pebble.inputs["A"].default_value = hex_rgba("#6E706A")
    mix_pebble.inputs["B"].default_value = hex_rgba("#A39E92")
    nt.links.new(noise_pigment.outputs["Fac"], mix_pebble.inputs["Factor"])

    bank_mask = nt.nodes.new("ShaderNodeMapRange")
    bank_mask.inputs["From Min"].default_value = water_z + 0.20
    bank_mask.inputs["From Max"].default_value = water_z + 2.40
    bank_mask.clamp = True
    nt.links.new(sep_pos.outputs["Z"], bank_mask.inputs["Value"])

    mix_bank = nt.nodes.new("ShaderNodeMix")
    mix_bank.data_type = "RGBA"
    nt.links.new(bank_mask.outputs["Result"], mix_bank.inputs["Factor"])
    nt.links.new(mix_pebble.outputs["Result"], mix_bank.inputs["A"])
    nt.links.new(mix_slope.outputs["Result"], mix_bank.inputs["B"])

    # 4. High-Altitude Snowline Brushwork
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
    mix_snow.inputs["B"].default_value = hex_rgba("#ECEEEB")
    nt.links.new(snow_factor.outputs["Value"], mix_snow.inputs["Factor"])
    nt.links.new(mix_bank.outputs["Result"], mix_snow.inputs["A"])
    nt.links.new(mix_snow.outputs["Result"], bsdf.inputs["Base Color"])

    # Painterly Matte Oil Roughness [0.82 .. 0.96]
    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.inputs["From Min"].default_value = 0.25
    rough_map.inputs["From Max"].default_value = 0.75
    rough_map.inputs["To Min"].default_value = 0.82
    rough_map.inputs["To Max"].default_value = 0.96
    rough_map.clamp = True
    nt.links.new(noise_stroke.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    # Impasto Brushstroke + Fine Pigment Bump Chain
    bump_stroke = nt.nodes.new("ShaderNodeBump")
    bump_stroke.inputs["Strength"].default_value = 0.65
    bump_stroke.inputs["Distance"].default_value = 0.55
    nt.links.new(noise_stroke.outputs["Fac"], bump_stroke.inputs["Height"])

    bump_pigment = nt.nodes.new("ShaderNodeBump")
    bump_pigment.inputs["Strength"].default_value = 0.30
    bump_pigment.inputs["Distance"].default_value = 0.12
    nt.links.new(noise_pigment.outputs["Fac"], bump_pigment.inputs["Height"])
    nt.links.new(bump_stroke.outputs["Normal"], bump_pigment.inputs["Normal"])
    nt.links.new(bump_pigment.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_cycles_distant_mountain_material(
    name: str,
    shadow_hex: str,
    slope_hex: str,
    rock_hex: str,
    snow_hex: str,
    snow_z: float = 38.0,
) -> bpy.types.Material:
    """Palette-Knife Oil-Painted Alpine Mountain Shader (sunlit Normal.X facets vs cobalt shadows)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.90
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.05

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep_pos = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_nrm = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Position"], sep_pos.inputs["Vector"])
    nt.links.new(geom.outputs["Normal"], sep_nrm.inputs["Vector"])

    map_diag = nt.nodes.new("ShaderNodeMapping")
    map_diag.inputs["Scale"].default_value = (1.0, 0.75, 1.45)
    map_diag.inputs["Rotation"].default_value = (0.20, 0.35, 0.24)
    nt.links.new(geom.outputs["Position"], map_diag.inputs["Vector"])

    n_knife = nt.nodes.new("ShaderNodeTexNoise")
    n_knife.inputs["Scale"].default_value = 0.075
    n_knife.inputs["Detail"].default_value = 7.0
    n_knife.inputs["Roughness"].default_value = 0.76
    n_knife.inputs["Distortion"].default_value = 1.10
    nt.links.new(map_diag.outputs["Vector"], n_knife.inputs["Vector"])

    n_dab = nt.nodes.new("ShaderNodeTexNoise")
    n_dab.inputs["Scale"].default_value = 0.22
    n_dab.inputs["Detail"].default_value = 5.0
    n_dab.inputs["Roughness"].default_value = 0.68
    n_dab.inputs["Distortion"].default_value = 0.95
    nt.links.new(map_diag.outputs["Vector"], n_dab.inputs["Vector"])

    # Palette-knife base rock contrast: cobalt shadow rock vs pine/granite slope
    knife_mix = nt.nodes.new("ShaderNodeMapRange")
    knife_mix.inputs["From Min"].default_value = 0.34
    knife_mix.inputs["From Max"].default_value = 0.66
    knife_mix.clamp = True
    nt.links.new(n_knife.outputs["Fac"], knife_mix.inputs["Value"])

    mix_base = nt.nodes.new("ShaderNodeMix")
    mix_base.data_type = "RGBA"
    mix_base.inputs["A"].default_value = hex_rgba(shadow_hex)
    mix_base.inputs["B"].default_value = hex_rgba(slope_hex)
    nt.links.new(knife_mix.outputs["Result"], mix_base.inputs["Factor"])

    # Upper rocky crag strokes (weighted onto mid/upper rock ridges)
    alt_rock = nt.nodes.new("ShaderNodeMapRange")
    alt_rock.inputs["From Min"].default_value = snow_z - 24.0
    alt_rock.inputs["From Max"].default_value = snow_z + 2.0
    alt_rock.clamp = True
    nt.links.new(sep_pos.outputs["Z"], alt_rock.inputs["Value"])

    dab_sharp = nt.nodes.new("ShaderNodeMapRange")
    dab_sharp.inputs["From Min"].default_value = 0.38
    dab_sharp.inputs["From Max"].default_value = 0.68
    dab_sharp.clamp = True
    nt.links.new(n_dab.outputs["Fac"], dab_sharp.inputs["Value"])

    crag_blend = nt.nodes.new("ShaderNodeMath")
    crag_blend.operation = "MULTIPLY"
    nt.links.new(alt_rock.outputs["Result"], crag_blend.inputs[0])
    nt.links.new(dab_sharp.outputs["Result"], crag_blend.inputs[1])

    mix_rock = nt.nodes.new("ShaderNodeMix")
    mix_rock.data_type = "RGBA"
    mix_rock.inputs["B"].default_value = hex_rgba(rock_hex)
    nt.links.new(crag_blend.outputs["Value"], mix_rock.inputs["Factor"])
    nt.links.new(mix_base.outputs["Result"], mix_rock.inputs["A"])

    # Sunlit left-facing facets (Normal.X < 0) + palette-knife noise get bold sunlit snow impasto!
    # Right-facing shadowed facets (Normal.X > 0) stay deep cobalt-slate shadow rock!
    sun_facet = nt.nodes.new("ShaderNodeMapRange")
    sun_facet.inputs["From Min"].default_value = -0.35
    sun_facet.inputs["From Max"].default_value = 0.35
    sun_facet.inputs["To Min"].default_value = 1.0
    sun_facet.inputs["To Max"].default_value = 0.0
    sun_facet.clamp = True
    nt.links.new(sep_nrm.outputs["X"], sun_facet.inputs["Value"])

    knife_shift = nt.nodes.new("ShaderNodeMath")
    knife_shift.operation = "SUBTRACT"
    knife_shift.inputs[1].default_value = 0.5
    nt.links.new(n_knife.outputs["Fac"], knife_shift.inputs[0])

    knife_amp = nt.nodes.new("ShaderNodeMath")
    knife_amp.operation = "MULTIPLY"
    knife_amp.inputs[1].default_value = 0.65
    nt.links.new(knife_shift.outputs["Value"], knife_amp.inputs[0])

    sun_knife = nt.nodes.new("ShaderNodeMath")
    sun_knife.operation = "ADD"
    nt.links.new(sun_facet.outputs["Result"], sun_knife.inputs[0])
    nt.links.new(knife_amp.outputs["Value"], sun_knife.inputs[1])

    sun_knife_clamp = nt.nodes.new("ShaderNodeMapRange")
    sun_knife_clamp.inputs["From Min"].default_value = 0.35
    sun_knife_clamp.inputs["From Max"].default_value = 0.65
    sun_knife_clamp.clamp = True
    nt.links.new(sun_knife.outputs["Value"], sun_knife_clamp.inputs["Value"])

    snow_h = nt.nodes.new("ShaderNodeMapRange")
    snow_h.inputs["From Min"].default_value = snow_z - 12.0
    snow_h.inputs["From Max"].default_value = snow_z + 4.0
    snow_h.clamp = True
    nt.links.new(sep_pos.outputs["Z"], snow_h.inputs["Value"])

    snow_slope = nt.nodes.new("ShaderNodeMapRange")
    snow_slope.inputs["From Min"].default_value = 0.44
    snow_slope.inputs["From Max"].default_value = 0.72
    snow_slope.clamp = True
    nt.links.new(sep_nrm.outputs["Z"], snow_slope.inputs["Value"])

    snow_geo = nt.nodes.new("ShaderNodeMath")
    snow_geo.operation = "MULTIPLY"
    nt.links.new(snow_h.outputs["Result"], snow_geo.inputs[0])
    nt.links.new(snow_slope.outputs["Result"], snow_geo.inputs[1])

    snow_final = nt.nodes.new("ShaderNodeMath")
    snow_final.operation = "MULTIPLY"
    nt.links.new(snow_geo.outputs["Value"], snow_final.inputs[0])
    nt.links.new(sun_knife_clamp.outputs["Result"], snow_final.inputs[1])

    # Keep cool shadowed rock rich dark cobalt-slate instead of foggy grey
    mix_shadow_rock = nt.nodes.new("ShaderNodeMix")
    mix_shadow_rock.data_type = "RGBA"
    mix_shadow_rock.inputs["A"].default_value = hex_rgba(shadow_hex)
    nt.links.new(sun_knife_clamp.outputs["Result"], mix_shadow_rock.inputs["Factor"])
    nt.links.new(mix_rock.outputs["Result"], mix_shadow_rock.inputs["B"])

    mix_snow = nt.nodes.new("ShaderNodeMix")
    mix_snow.data_type = "RGBA"
    mix_snow.inputs["B"].default_value = hex_rgba(snow_hex)
    nt.links.new(snow_final.outputs["Value"], mix_snow.inputs["Factor"])
    nt.links.new(mix_shadow_rock.outputs["Result"], mix_snow.inputs["A"])
    nt.links.new(mix_snow.outputs["Result"], bsdf.inputs["Base Color"])

    bump_h = nt.nodes.new("ShaderNodeMath")
    bump_h.operation = "MULTIPLY_ADD"
    bump_h.inputs[1].default_value = 0.60
    nt.links.new(n_knife.outputs["Fac"], bump_h.inputs[0])
    nt.links.new(n_dab.outputs["Fac"], bump_h.inputs[2])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.95
    bump.inputs["Distance"].default_value = 2.40
    nt.links.new(bump_h.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_cycles_water_material(flow_offset: float = 0.0) -> bpy.types.Material:
    """Impressionist Slate-Teal Alpine River with Turquoise Brush Streaks & Warm Ivory Rapids."""
    mat = bpy.data.materials.new("CyclesAlpineRiver")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["IOR"].default_value = 1.333

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1.45, 0.24, 1.0)
    mapping.inputs["Location"].default_value = (0.0, flow_offset, 0.0)
    nt.links.new(geom.outputs["Position"], mapping.inputs["Vector"])

    n_rapid = nt.nodes.new("ShaderNodeTexNoise")
    n_rapid.inputs["Scale"].default_value = 0.65
    n_rapid.inputs["Detail"].default_value = 5.0
    n_rapid.inputs["Roughness"].default_value = 0.70
    n_rapid.inputs["Distortion"].default_value = 0.55
    nt.links.new(mapping.outputs["Vector"], n_rapid.inputs["Vector"])

    n_fine = nt.nodes.new("ShaderNodeTexNoise")
    n_fine.inputs["Scale"].default_value = 3.1
    n_fine.inputs["Detail"].default_value = 4.5
    nt.links.new(mapping.outputs["Vector"], n_fine.inputs["Vector"])

    foam_ramp = nt.nodes.new("ShaderNodeMapRange")
    foam_ramp.inputs["From Min"].default_value = 0.59
    foam_ramp.inputs["From Max"].default_value = 0.76
    foam_ramp.clamp = True
    nt.links.new(n_rapid.outputs["Fac"], foam_ramp.inputs["Value"])

    mix_deep = nt.nodes.new("ShaderNodeMix")
    mix_deep.data_type = "RGBA"
    mix_deep.inputs["A"].default_value = hex_rgba("#2A5260")
    mix_deep.inputs["B"].default_value = hex_rgba("#4E828E")
    nt.links.new(n_fine.outputs["Fac"], mix_deep.inputs["Factor"])

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.inputs["B"].default_value = hex_rgba("#ECEBE3")  # Warm ivory foam dabs
    nt.links.new(foam_ramp.outputs["Result"], mix_col.inputs["Factor"])
    nt.links.new(mix_deep.outputs["Result"], mix_col.inputs["A"])
    nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Base Color"])

    mix_rough = nt.nodes.new("ShaderNodeMix")
    mix_rough.data_type = "FLOAT"
    mix_rough.inputs["A"].default_value = 0.16
    mix_rough.inputs["B"].default_value = 0.74
    nt.links.new(foam_ramp.outputs["Result"], mix_rough.inputs["Factor"])
    nt.links.new(mix_rough.outputs["Result"], bsdf.inputs["Roughness"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.34
    bump.inputs["Distance"].default_value = 0.16
    nt.links.new(n_fine.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_cycles_stone_viaduct_material(name: str, base_hex: str = "#888276") -> bpy.types.Material:
    """Warm Hand-Painted Ashlar Limestone Viaduct Shader with Soft Umber Mortar & Ochre-Moss Wash."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.08

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])

    add_xy = nt.nodes.new("ShaderNodeMath")
    add_xy.operation = "ADD"
    nt.links.new(sep.outputs["X"], add_xy.inputs[0])
    nt.links.new(sep.outputs["Y"], add_xy.inputs[1])

    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(add_xy.outputs["Value"], comb.inputs["X"])
    nt.links.new(sep.outputs["Z"], comb.inputs["Y"])

    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.inputs["Scale"].default_value = 1.15
    brick.inputs["Mortar Size"].default_value = 0.018
    brick.inputs["Mortar Smooth"].default_value = 0.30
    brick.inputs["Bias"].default_value = 0.0
    brick.inputs["Brick Width"].default_value = 1.35
    brick.inputs["Row Height"].default_value = 0.55
    brick.inputs["Color1"].default_value = hex_rgba("#888276")
    brick.inputs["Color2"].default_value = hex_rgba("#A59E8E")
    brick.inputs["Mortar"].default_value = hex_rgba("#5F5B52")
    nt.links.new(comb.outputs["Vector"], brick.inputs["Vector"])

    map_streaks = nt.nodes.new("ShaderNodeMapping")
    map_streaks.inputs["Scale"].default_value = (1.4, 1.4, 0.16)
    nt.links.new(geom.outputs["Position"], map_streaks.inputs["Vector"])

    n_streaks = nt.nodes.new("ShaderNodeTexNoise")
    n_streaks.inputs["Scale"].default_value = 1.15
    n_streaks.inputs["Detail"].default_value = 5.0
    n_streaks.inputs["Distortion"].default_value = 1.0
    nt.links.new(map_streaks.outputs["Vector"], n_streaks.inputs["Vector"])

    n_grain = nt.nodes.new("ShaderNodeTexNoise")
    n_grain.inputs["Scale"].default_value = 5.8
    n_grain.inputs["Detail"].default_value = 5.0
    n_grain.inputs["Distortion"].default_value = 0.4
    nt.links.new(geom.outputs["Position"], n_grain.inputs["Vector"])

    # Gentle ochre-moss weathering wash so blocks harmonize like brush-washed sandstone
    grime_fac = nt.nodes.new("ShaderNodeMapRange")
    grime_fac.inputs["From Min"].default_value = 0.38
    grime_fac.inputs["From Max"].default_value = 0.74
    grime_fac.inputs["To Min"].default_value = 0.28
    grime_fac.inputs["To Max"].default_value = 0.0
    grime_fac.clamp = True
    nt.links.new(n_streaks.outputs["Fac"], grime_fac.inputs["Value"])

    mix_grime = nt.nodes.new("ShaderNodeMix")
    mix_grime.data_type = "RGBA"
    mix_grime.inputs["B"].default_value = hex_rgba("#6E6B58")
    nt.links.new(grime_fac.outputs["Result"], mix_grime.inputs["Factor"])
    nt.links.new(brick.outputs["Color"], mix_grime.inputs["A"])

    mix_grain_col = nt.nodes.new("ShaderNodeMix")
    mix_grain_col.data_type = "RGBA"
    mix_grain_col.inputs["B"].default_value = hex_rgba("#767267")
    grain_fac = nt.nodes.new("ShaderNodeMapRange")
    grain_fac.inputs["From Min"].default_value = 0.30
    grain_fac.inputs["From Max"].default_value = 0.70
    grain_fac.inputs["To Min"].default_value = 0.16
    grain_fac.inputs["To Max"].default_value = 0.0
    grain_fac.clamp = True
    nt.links.new(n_grain.outputs["Fac"], grain_fac.inputs["Value"])
    nt.links.new(grain_fac.outputs["Result"], mix_grain_col.inputs["Factor"])
    nt.links.new(mix_grime.outputs["Result"], mix_grain_col.inputs["A"])
    nt.links.new(mix_grain_col.outputs["Result"], bsdf.inputs["Base Color"])

    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.inputs["From Min"].default_value = 0.25
    rough_map.inputs["From Max"].default_value = 0.75
    rough_map.inputs["To Min"].default_value = 0.84
    rough_map.inputs["To Max"].default_value = 0.96
    rough_map.clamp = True
    nt.links.new(n_grain.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    inv_mortar = nt.nodes.new("ShaderNodeMath")
    inv_mortar.operation = "SUBTRACT"
    inv_mortar.inputs[0].default_value = 1.0
    nt.links.new(brick.outputs["Fac"], inv_mortar.inputs[1])

    mul_b = nt.nodes.new("ShaderNodeMath")
    mul_b.operation = "MULTIPLY"
    mul_b.inputs[1].default_value = 0.50
    nt.links.new(inv_mortar.outputs["Value"], mul_b.inputs[0])

    add_h = nt.nodes.new("ShaderNodeMath")
    add_h.operation = "MULTIPLY_ADD"
    add_h.inputs[1].default_value = 0.50
    nt.links.new(n_grain.outputs["Fac"], add_h.inputs[0])
    nt.links.new(mul_b.outputs["Value"], add_h.inputs[2])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.45
    bump.inputs["Distance"].default_value = 0.10
    nt.links.new(add_h.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_cycles_rock_outcrop_material(name: str = "CyclesRawAlpineRock") -> bpy.types.Material:
    """Oil-Painted Stratified Granite/Dolomite Outcrop Shader (Zero Voronoi)."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.06

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    map_tilt = nt.nodes.new("ShaderNodeMapping")
    map_tilt.inputs["Scale"].default_value = (0.75, 0.75, 1.55)
    map_tilt.inputs["Rotation"].default_value = (0.14, 0.28, 0.0)
    nt.links.new(geom.outputs["Position"], map_tilt.inputs["Vector"])

    n_strata = nt.nodes.new("ShaderNodeTexNoise")
    n_strata.inputs["Scale"].default_value = 1.65
    n_strata.inputs["Detail"].default_value = 6.0
    n_strata.inputs["Roughness"].default_value = 0.70
    n_strata.inputs["Distortion"].default_value = 1.45
    nt.links.new(map_tilt.outputs["Vector"], n_strata.inputs["Vector"])

    n_brush = nt.nodes.new("ShaderNodeTexNoise")
    n_brush.inputs["Scale"].default_value = 4.2
    n_brush.inputs["Detail"].default_value = 5.0
    n_brush.inputs["Distortion"].default_value = 0.75
    nt.links.new(geom.outputs["Position"], n_brush.inputs["Vector"])

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.inputs["A"].default_value = hex_rgba("#606870")  # Cool slate rock shadow
    mix_col.inputs["B"].default_value = hex_rgba("#A59F90")  # Warm granite midtone
    nt.links.new(n_strata.outputs["Fac"], mix_col.inputs["Factor"])

    hi_fac = nt.nodes.new("ShaderNodeMapRange")
    hi_fac.inputs["From Min"].default_value = 0.52
    hi_fac.inputs["From Max"].default_value = 0.80
    hi_fac.inputs["To Min"].default_value = 0.0
    hi_fac.inputs["To Max"].default_value = 0.58
    hi_fac.clamp = True
    nt.links.new(n_brush.outputs["Fac"], hi_fac.inputs["Value"])

    mix_hi = nt.nodes.new("ShaderNodeMix")
    mix_hi.data_type = "RGBA"
    mix_hi.inputs["B"].default_value = hex_rgba("#C9C3B4")  # Sunlit limestone highlight stroke
    nt.links.new(hi_fac.outputs["Result"], mix_hi.inputs["Factor"])
    nt.links.new(mix_col.outputs["Result"], mix_hi.inputs["A"])
    nt.links.new(mix_hi.outputs["Result"], bsdf.inputs["Base Color"])

    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.inputs["From Min"].default_value = 0.25
    rough_map.inputs["From Max"].default_value = 0.75
    rough_map.inputs["To Min"].default_value = 0.84
    rough_map.inputs["To Max"].default_value = 0.95
    rough_map.clamp = True
    nt.links.new(n_brush.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    bump_h = nt.nodes.new("ShaderNodeMath")
    bump_h.operation = "MULTIPLY_ADD"
    bump_h.inputs[1].default_value = 0.55
    nt.links.new(n_strata.outputs["Fac"], bump_h.inputs[0])
    nt.links.new(n_brush.outputs["Fac"], bump_h.inputs[2])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.55
    bump.inputs["Distance"].default_value = 0.18
    nt.links.new(bump_h.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_cycles_steam_material() -> bpy.types.Material:
    """Warm Cream-Ivory Sunlit Oil-Painted Translucent Steam Cloudlets."""
    mat = bpy.data.materials.new("CyclesWispySteam")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix_shader = nt.nodes.new("ShaderNodeMixShader")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")

    add_cloud = nt.nodes.new("ShaderNodeMixShader")
    add_cloud.inputs["Fac"].default_value = 0.48
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_rgba("#F7F2E6")
    bsdf.inputs["Roughness"].default_value = 0.96
    translucent = nt.nodes.new("ShaderNodeBsdfTranslucent")
    translucent.inputs["Color"].default_value = hex_rgba("#FFFDF8")
    nt.links.new(bsdf.outputs["BSDF"], add_cloud.inputs[1])
    nt.links.new(translucent.outputs["BSDF"], add_cloud.inputs[2])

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
    noise.inputs["Scale"].default_value = 1.45
    noise.inputs["Detail"].default_value = 3.5
    noise.inputs["Distortion"].default_value = 0.55
    nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])

    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    nt.links.new(pow_f.outputs["Value"], mul.inputs[0])
    nt.links.new(noise.outputs["Fac"], mul.inputs[1])

    dens = nt.nodes.new("ShaderNodeMath")
    dens.operation = "MULTIPLY"
    dens.inputs[1].default_value = 0.64
    dens.use_clamp = True
    nt.links.new(mul.outputs["Value"], dens.inputs[0])

    nt.links.new(dens.outputs["Value"], mix_shader.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_shader.inputs[1])
    nt.links.new(add_cloud.outputs["Shader"], mix_shader.inputs[2])
    nt.links.new(mix_shader.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_cycles_conifer_foliage_material(
    name: str,
    dark_hex: str = "#1D3729",
    light_hex: str = "#345739",
    sunlit_hex: str = "#527241",
) -> bpy.types.Material:
    """Rich Painterly Conifer Foliage Shader with Distorted Oil-Brush Dabs & Matte Sheen."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.90
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.05

    obj_info = nt.nodes.new("ShaderNodeObjectInfo")
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = hex_rgba(dark_hex)
    mix.inputs["B"].default_value = hex_rgba(light_hex)
    nt.links.new(obj_info.outputs["Random"], mix.inputs["Factor"])

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    n_dab = nt.nodes.new("ShaderNodeTexNoise")
    n_dab.inputs["Scale"].default_value = 3.2
    n_dab.inputs["Detail"].default_value = 5.0
    n_dab.inputs["Distortion"].default_value = 1.1
    nt.links.new(geom.outputs["Position"], n_dab.inputs["Vector"])

    # Warm sunlit brushstroke tips (#527241) mixed over deep pine shadow
    sun_fac = nt.nodes.new("ShaderNodeMapRange")
    sun_fac.inputs["From Min"].default_value = 0.50
    sun_fac.inputs["From Max"].default_value = 0.78
    sun_fac.inputs["To Min"].default_value = 0.0
    sun_fac.inputs["To Max"].default_value = 0.58
    sun_fac.clamp = True
    nt.links.new(n_dab.outputs["Fac"], sun_fac.inputs["Value"])

    mix_sun = nt.nodes.new("ShaderNodeMix")
    mix_sun.data_type = "RGBA"
    mix_sun.inputs["B"].default_value = hex_rgba(sunlit_hex)
    nt.links.new(sun_fac.outputs["Result"], mix_sun.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], mix_sun.inputs["A"])

    crevice_fac = nt.nodes.new("ShaderNodeMapRange")
    crevice_fac.inputs["From Min"].default_value = 0.25
    crevice_fac.inputs["From Max"].default_value = 0.55
    crevice_fac.inputs["To Min"].default_value = 0.28
    crevice_fac.inputs["To Max"].default_value = 0.0
    crevice_fac.clamp = True
    nt.links.new(n_dab.outputs["Fac"], crevice_fac.inputs["Value"])

    dark_rgba = hex_rgba(dark_hex)
    deep_shadow = (dark_rgba[0] * 0.48, dark_rgba[1] * 0.48, dark_rgba[2] * 0.48, 1.0)
    mix_mottle = nt.nodes.new("ShaderNodeMix")
    mix_mottle.data_type = "RGBA"
    mix_mottle.inputs["B"].default_value = deep_shadow
    nt.links.new(crevice_fac.outputs["Result"], mix_mottle.inputs["Factor"])
    nt.links.new(mix_sun.outputs["Result"], mix_mottle.inputs["A"])
    nt.links.new(mix_mottle.outputs["Result"], bsdf.inputs["Base Color"])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.42
    bump.inputs["Distance"].default_value = 0.12
    nt.links.new(n_dab.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _apply_weathered_enamel_wear(mat: bpy.types.Material, scale_rgb: float = 0.78):
    """Hand-painted oil-enamel brushstroke patina so locomotive & coaches belong to the canvas."""
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return
    base = tuple(bsdf.inputs["Base Color"].default_value)
    dark_col = (base[0] * scale_rgb, base[1] * scale_rgb, base[2] * scale_rgb, base[3])
    worn_col = (base[0] * scale_rgb * 0.76, base[1] * scale_rgb * 0.76, base[2] * scale_rgb * 0.76, base[3])

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.5
    noise.inputs["Detail"].default_value = 4.5
    noise.inputs["Distortion"].default_value = 1.15
    nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.inputs["A"].default_value = worn_col
    mix_col.inputs["B"].default_value = dark_col
    nt.links.new(noise.outputs["Fac"], mix_col.inputs["Factor"])
    nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Base Color"])

    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.inputs["From Min"].default_value = 0.25
    rough_map.inputs["From Max"].default_value = 0.75
    rough_map.inputs["To Min"].default_value = 0.58
    rough_map.inputs["To Max"].default_value = 0.80
    rough_map.clamp = True
    nt.links.new(noise.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.16

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.06
    bump.inputs["Distance"].default_value = 0.03
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])


def harmonize_imported_materials(objs: list[bpy.types.Object], kind: str, window_emission: float = 0.15):
    """Upgrade flat glTF materials on imported meshes for cohesive oil-painting Cycles rendering."""
    foliage_spruce = None
    foliage_larch = None
    stone_viaduct = None
    raw_rock = None
    processed_train_mats: set[str] = set()

    for obj in objs:
        if obj.type != "MESH" or not obj.data:
            continue
        for slot in obj.material_slots:
            m = slot.material
            if m is None or not m.use_nodes:
                continue
            bsdf = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf is None:
                continue

            if kind == "viaduct":
                base = bsdf.inputs["Base Color"].default_value
                lum = 0.299 * base[0] + 0.587 * base[1] + 0.114 * base[2]
                if abs(base[0] - base[2]) < 0.08 and lum > 0.12:
                    if stone_viaduct is None:
                        stone_viaduct = make_cycles_stone_viaduct_material("CyclesViaductLimestone", "#888276")
                    slot.material = stone_viaduct

            elif kind == "rock":
                base = bsdf.inputs["Base Color"].default_value
                if not (base[1] > base[0] * 1.15 and base[1] > base[2] * 1.15):
                    if raw_rock is None:
                        raw_rock = make_cycles_rock_outcrop_material("CyclesRawAlpineRock")
                    slot.material = raw_rock

            elif kind == "flora_spruce":
                base = bsdf.inputs["Base Color"].default_value
                if base[1] > base[0] * 1.15 and base[1] > base[2] * 1.1:
                    if foliage_spruce is None:
                        foliage_spruce = make_cycles_conifer_foliage_material(
                            "CyclesAlpineSpruceNeedle", "#163024", "#2E5536", "#5B7A3F"
                        )
                    slot.material = foliage_spruce

            elif kind == "flora_larch_gold":
                base = bsdf.inputs["Base Color"].default_value
                if base[0] > 0.25 and base[1] > 0.12:
                    if foliage_larch is None:
                        foliage_larch = make_cycles_conifer_foliage_material(
                            "CyclesAlpineGoldenLarch", "#7B5B28", "#AA813B", "#CCA14B"
                        )
                    slot.material = foliage_larch

            elif kind in ("train", "village"):
                cur_em = bsdf.inputs["Emission Strength"].default_value if "Emission Strength" in bsdf.inputs else 0.0
                alpha = bsdf.inputs["Alpha"].default_value if "Alpha" in bsdf.inputs else 1.0
                if cur_em > 0.1:
                    bsdf.inputs["Emission Strength"].default_value = window_emission
                    if window_emission < 0.45:
                        bsdf.inputs["Base Color"].default_value = hex_rgba("#233238")
                        bsdf.inputs["Roughness"].default_value = 0.08
                elif kind == "train" and alpha >= 0.95 and m.name not in processed_train_mats:
                    processed_train_mats.add(m.name)
                    metallic = bsdf.inputs["Metallic"].default_value
                    if metallic < 0.25:
                        _apply_weathered_enamel_wear(m, scale_rgb=0.78)
                    else:
                        bsdf.inputs["Roughness"].default_value = max(0.50, min(0.68, bsdf.inputs["Roughness"].default_value))
