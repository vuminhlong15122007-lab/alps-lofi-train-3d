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


# 12 Global Destination Oil-Painting Palettes (preserves swiss_alps_landwasser 100% identically)
BIOME_PALETTES = {
    "swiss_alps_landwasser": {
        "grass_shadow": "#254124",
        "grass_mid": "#536E40",
        "grass_sun": "#96A14D",
        "scree": "#A9A596",
        "cliff_shadow": "#5D666F",
        "cliff_mid": "#A39D8E",
        "cliff_hi": "#CAC4B5",
        "cliff_moss": "#576846",
        "pebble_a": "#6E706A",
        "pebble_b": "#A39E92",
        "snow_col": "#ECEEEB",
        "water_deep": "#2A5260",
        "water_mid": "#4E828E",
        "water_foam": "#ECEBE3",
        "viaduct_c1": "#888276",
        "viaduct_c2": "#A59E8E",
        "viaduct_mortar": "#5F5B52",
        "viaduct_wash": "#6E6B58",
        "viaduct_grain": "#767267",
        "rock_shadow": "#606870",
        "rock_mid": "#A59F90",
        "rock_hi": "#C9C3B4",
    },
    "japan_fuji_sakura": {
        "grass_shadow": "#234627",
        "grass_mid": "#4C743E",
        "grass_sun": "#8CA54E",
        "scree": "#B2A89C",
        "cliff_shadow": "#454E59",
        "cliff_mid": "#757B82",
        "cliff_hi": "#A4A7A4",
        "cliff_moss": "#46633D",
        "pebble_a": "#6A6D70",
        "pebble_b": "#9E9B94",
        "snow_col": "#F6F1EC",
        "water_deep": "#1F4964",
        "water_mid": "#3D7B91",
        "water_foam": "#F5EFE8",
        "viaduct_c1": "#7C7A75",
        "viaduct_c2": "#9A9790",
        "viaduct_mortar": "#504E49",
        "viaduct_wash": "#5B6154",
        "viaduct_grain": "#6B6A64",
        "rock_shadow": "#4B525C",
        "rock_mid": "#7E8388",
        "rock_hi": "#AAADA9",
    },
    "vietnam_haivan_terrace": {
        "terrace_gold": True,
        "grass_shadow": "#1D4422",
        "grass_mid": "#3E7033",
        "grass_sun": "#C99A32",
        "scree": "#A68C58",
        "cliff_shadow": "#5E5B4E",
        "cliff_mid": "#8D8672",
        "cliff_hi": "#B9AE92",
        "cliff_moss": "#436835",
        "pebble_a": "#8C7D60",
        "pebble_b": "#BCA97E",
        "snow_col": "#E5D39E",
        "water_deep": "#165768",
        "water_mid": "#30969E",
        "water_foam": "#F4F2EA",
        "viaduct_c1": "#8C7E69",
        "viaduct_c2": "#AA997D",
        "viaduct_mortar": "#594F41",
        "viaduct_wash": "#5E6846",
        "viaduct_grain": "#786C59",
        "rock_shadow": "#59574B",
        "rock_mid": "#8C8470",
        "rock_hi": "#B8AE94",
    },
    "scotland_glenfinnan": {
        "grass_shadow": "#3A2C3B",
        "grass_mid": "#5D4B51",
        "grass_sun": "#817245",
        "scree": "#7E7872",
        "cliff_shadow": "#444A52",
        "cliff_mid": "#6A7078",
        "cliff_hi": "#8D9296",
        "cliff_moss": "#4A523B",
        "pebble_a": "#5B5B57",
        "pebble_b": "#7E7C74",
        "snow_col": "#E4E8EC",
        "water_deep": "#1D3846",
        "water_mid": "#38606E",
        "water_foam": "#E2E8E9",
        "viaduct_c1": "#66635C",
        "viaduct_c2": "#817D74",
        "viaduct_mortar": "#45423D",
        "viaduct_wash": "#4D4E42",
        "viaduct_grain": "#595750",
        "rock_shadow": "#464B52",
        "rock_mid": "#6F7479",
        "rock_hi": "#95999B",
    },
    "norway_flam_fjord": {
        "grass_shadow": "#1D362C",
        "grass_mid": "#35543E",
        "grass_sun": "#5F784B",
        "scree": "#7A8288",
        "cliff_shadow": "#384452",
        "cliff_mid": "#626E7B",
        "cliff_hi": "#939DA5",
        "cliff_moss": "#3B5741",
        "pebble_a": "#586069",
        "pebble_b": "#858E96",
        "snow_col": "#ECF2F7",
        "water_deep": "#13324D",
        "water_mid": "#295D7B",
        "water_foam": "#E8F0F4",
        "viaduct_c1": "#6C7278",
        "viaduct_c2": "#8A9096",
        "viaduct_mortar": "#454A50",
        "viaduct_wash": "#4E5B58",
        "viaduct_grain": "#5D6369",
        "rock_shadow": "#3D4854",
        "rock_mid": "#6B7682",
        "rock_hi": "#9CA4AC",
    },
    "usa_grand_canyon": {
        "red_strata": True,
        "grass_shadow": "#6E5D40",
        "grass_mid": "#947952",
        "grass_sun": "#BA9865",
        "scree": "#A6825C",
        "cliff_shadow": "#5E4032",
        "cliff_mid": "#926147",
        "cliff_hi": "#C4976E",
        "cliff_moss": "#A48B68",
        "pebble_a": "#846148",
        "pebble_b": "#B78F6A",
        "snow_col": "#E5C69A",
        "water_deep": "#56483C",
        "water_mid": "#826C58",
        "water_foam": "#E2D5C5",
        "viaduct_c1": "#8E7560",
        "viaduct_c2": "#AD937B",
        "viaduct_mortar": "#5C4B3D",
        "viaduct_wash": "#735B46",
        "viaduct_grain": "#806855",
        "rock_shadow": "#5F4234",
        "rock_mid": "#906249",
        "rock_hi": "#BF956E",
    },
    "italy_amalfi_tuscany": {
        "grass_shadow": "#324D28",
        "grass_mid": "#637D3E",
        "grass_sun": "#A8A64E",
        "scree": "#9E9674",
        "cliff_shadow": "#5E574A",
        "cliff_mid": "#918771",
        "cliff_hi": "#BAB096",
        "cliff_moss": "#4B6634",
        "pebble_a": "#9E927C",
        "pebble_b": "#CEC1A6",
        "snow_col": "#EFE6D2",
        "water_deep": "#144D79",
        "water_mid": "#2783AD",
        "water_foam": "#F7F5EE",
        "viaduct_c1": "#A8977D",
        "viaduct_c2": "#C8B89C",
        "viaduct_mortar": "#746753",
        "viaduct_wash": "#87795E",
        "viaduct_grain": "#97876E",
        "rock_shadow": "#7B6F5F",
        "rock_mid": "#BAAC93",
        "rock_hi": "#DFD3B9",
    },
    "greece_santorini_aegean": {
        "grass_shadow": "#4B5B35",
        "grass_mid": "#758148",
        "grass_sun": "#A8A462",
        "scree": "#CFC2AF",
        "cliff_shadow": "#544943",
        "cliff_mid": "#8D7F72",
        "cliff_hi": "#CBC0AE",
        "cliff_moss": "#6E7551",
        "pebble_a": "#9A8F82",
        "pebble_b": "#CFC6B8",
        "snow_col": "#F4F2EC",
        "water_deep": "#114A85",
        "water_mid": "#1E7CAE",
        "water_foam": "#F7F8FA",
        "viaduct_c1": "#C7C2B6",
        "viaduct_c2": "#E3DED1",
        "viaduct_mortar": "#8E897E",
        "viaduct_wash": "#9E9688",
        "viaduct_grain": "#B3ADA1",
        "rock_shadow": "#584D46",
        "rock_mid": "#918376",
        "rock_hi": "#D1C5B2",
    },
    "egypt_sahara_oasis": {
        "desert_sand": True,
        "grass_shadow": "#2C5228",
        "grass_mid": "#5A7D3B",
        "grass_sun": "#D6AD60",
        "scree": "#E9C882",
        "cliff_shadow": "#9C713E",
        "cliff_mid": "#C99B56",
        "cliff_hi": "#E8C784",
        "cliff_moss": "#8A6D3B",
        "pebble_a": "#8C7853",
        "pebble_b": "#C8AA72",
        "snow_col": "#F3DFB2",
        "water_deep": "#1B5264",
        "water_mid": "#357B8A",
        "water_foam": "#EDE9DC",
        "viaduct_c1": "#B8935D",
        "viaduct_c2": "#D5B37B",
        "viaduct_mortar": "#7F623B",
        "viaduct_wash": "#9A7A49",
        "viaduct_grain": "#AA8753",
        "rock_shadow": "#99703E",
        "rock_mid": "#C99B57",
        "rock_hi": "#EAC985",
    },
    "china_guilin_karst": {
        "grass_shadow": "#1A3D2C",
        "grass_mid": "#33623F",
        "grass_sun": "#69894F",
        "scree": "#8D948A",
        "cliff_shadow": "#49535B",
        "cliff_mid": "#798287",
        "cliff_hi": "#B1B4AC",
        "cliff_moss": "#3D5E42",
        "pebble_a": "#69716B",
        "pebble_b": "#9CA198",
        "snow_col": "#DCE3DF",
        "water_deep": "#1D544C",
        "water_mid": "#3A8174",
        "water_foam": "#ECF1EB",
        "viaduct_c1": "#71756B",
        "viaduct_c2": "#909487",
        "viaduct_mortar": "#4E524A",
        "viaduct_wash": "#4D614B",
        "viaduct_grain": "#62675D",
        "rock_shadow": "#4A545C",
        "rock_mid": "#7C8489",
        "rock_hi": "#B2B6AE",
    },
    "siberia_aurora_birch": {
        "winter_snow": True,
        "grass_shadow": "#7D9AB8",
        "grass_mid": "#B4CCE0",
        "grass_sun": "#EBF2F8",
        "scree": "#98AEC4",
        "cliff_shadow": "#3B4756",
        "cliff_mid": "#657382",
        "cliff_hi": "#9DB0C4",
        "cliff_moss": "#5E7994",
        "pebble_a": "#6B7C8C",
        "pebble_b": "#B5C8DA",
        "snow_col": "#F4F8FB",
        "water_deep": "#1F425A",
        "water_mid": "#48748C",
        "water_foam": "#EAF2F7",
        "viaduct_c1": "#7A8189",
        "viaduct_c2": "#9CA4AD",
        "viaduct_mortar": "#4B525B",
        "viaduct_wash": "#5B6977",
        "viaduct_grain": "#6A727A",
        "rock_shadow": "#3E4A59",
        "rock_mid": "#6B7988",
        "rock_hi": "#AEC0D2",
    },
    "peru_andes_machupicchu": {
        "grass_shadow": "#1B4427",
        "grass_mid": "#386E37",
        "grass_sun": "#7B9B44",
        "scree": "#97988C",
        "cliff_shadow": "#50575E",
        "cliff_mid": "#7D8489",
        "cliff_hi": "#AFAFA8",
        "cliff_moss": "#3D6239",
        "pebble_a": "#696D68",
        "pebble_b": "#9C9E95",
        "snow_col": "#EFF2F4",
        "water_deep": "#255360",
        "water_mid": "#46818C",
        "water_foam": "#EEF3F3",
        "viaduct_c1": "#7A786E",
        "viaduct_c2": "#989589",
        "viaduct_mortar": "#4F4E47",
        "viaduct_wash": "#516147",
        "viaduct_grain": "#6A685F",
        "rock_shadow": "#525A61",
        "rock_mid": "#80878C",
        "rock_hi": "#B2B4AC",
    },
}

TRAIN_LIVERIES = {
    "swiss_crimson": None,  # Preserves original crimson RhB locomotive & multicolor Swiss coaches
    "japan_emerald_sakura": {"loco": "#1C4534", "coaches": ["#1F4D3A", "#D97C93", "#EAE3D3", "#265E46"]},
    "vietnam_coastal_navy": {"loco": "#1B3B59", "coaches": ["#244D73", "#D6A13C", "#9C3B2B", "#1F4762"]},
    "scotland_royal_scarlet": {"loco": "#8C221E", "coaches": ["#8C221E", "#C89F52", "#6E2024", "#45292D"]},
    "nordic_polar_blue": {"loco": "#234A72", "coaches": ["#244C74", "#D87C38", "#2B567C", "#B8C2CC"]},
    "western_iron_copper": {"loco": "#302D2A", "coaches": ["#9E4B2B", "#C88E3F", "#783924", "#8D5432"]},
    "mediterranean_teal_cream": {"loco": "#1C5A6C", "coaches": ["#1D5C6E", "#DFAB58", "#E6DFCE", "#266D7D"]},
    "desert_olive_brass": {"loco": "#475B35", "coaches": ["#485C36", "#C99642", "#9A6438", "#5E6E42"]},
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


def _blend_hex(hex_a: str, hex_b: str, t: float) -> str:
    ha = hex_a.lstrip("#")
    hb = hex_b.lstrip("#")
    ra, ga, ba = int(ha[0:2], 16), int(ha[2:4], 16), int(ha[4:6], 16)
    rb, gb, bb = int(hb[0:2], 16), int(hb[2:4], 16), int(hb[4:6], 16)
    r = int(round(ra * (1.0 - t) + rb * t))
    g = int(round(ga * (1.0 - t) + gb * t))
    b = int(round(ba * (1.0 - t) + bb * t))
    return f"#{r:02X}{g:02X}{b:02X}"


def setup_cycles_render_and_sky(
    scene: bpy.types.Scene,
    mood_id: str,
    samples: int = 16,
    stroke_size: float = 7.5,
    region_id: str = "swiss_alps_landwasser",
    has_aurora: bool = False,
    sun_azimuth_offset_deg: float = 0.0,
    mist_tint_hex: str | None = None,
    mist_scale: float = 1.0,
) -> dict:
    """Configure Cycles, AgX, OIDN, Soft Nishita Sky GI + Oil-Painted Cloud/Aurora Sky & Mist."""
    base_preset = CYCLES_MOOD_PRESETS.get(mood_id, CYCLES_MOOD_PRESETS["alpine_noon"])
    preset = dict(base_preset)
    if mist_tint_hex and mood_id not in ("starlight_night", "blue_hour"):
        preset["mist_color"] = _blend_hex(preset["mist_color"], mist_tint_hex, 0.38)
    m_scale = max(0.55, min(2.0, float(mist_scale)))
    preset["mist_start"] = float(preset["mist_start"]) * m_scale
    preset["mist_depth"] = float(preset["mist_depth"]) * m_scale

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
    sky_node.sun_rotation = math.radians(preset["sun_rot_deg"] + float(sun_azimuth_offset_deg))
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

    sky_col_out = mix_sky_final.outputs["Result"]

    # Painted Shimmering Aurora Borealis Ribbons for Polar/Fjord twilight & night scenes
    if has_aurora and mood_id in ("blue_hour", "snowy_dusk", "starlight_night", "misty_dawn"):
        aur_map = nt.nodes.new("ShaderNodeMapping")
        aur_map.inputs["Scale"].default_value = (7.5, 4.0, 0.85)
        aur_map.inputs["Rotation"].default_value = (0.0, 0.14, 0.22)
        nt.links.new(ray_dir.outputs["Vector"], aur_map.inputs["Vector"])

        n_aur1 = nt.nodes.new("ShaderNodeTexNoise")
        n_aur1.inputs["Scale"].default_value = 1.65
        n_aur1.inputs["Detail"].default_value = 5.0
        n_aur1.inputs["Distortion"].default_value = 1.45
        nt.links.new(aur_map.outputs["Vector"], n_aur1.inputs["Vector"])

        n_aur2 = nt.nodes.new("ShaderNodeTexNoise")
        n_aur2.inputs["Scale"].default_value = 3.2
        n_aur2.inputs["Detail"].default_value = 4.0
        n_aur2.inputs["Distortion"].default_value = 0.85
        nt.links.new(aur_map.outputs["Vector"], n_aur2.inputs["Vector"])

        aur_low = nt.nodes.new("ShaderNodeMapRange")
        aur_low.inputs["From Min"].default_value = 0.042
        aur_low.inputs["From Max"].default_value = 0.088
        aur_low.clamp = True
        nt.links.new(sep_sky.outputs["Z"], aur_low.inputs["Value"])

        aur_high = nt.nodes.new("ShaderNodeMapRange")
        aur_high.inputs["From Min"].default_value = 0.115
        aur_high.inputs["From Max"].default_value = 0.215
        aur_high.inputs["To Min"].default_value = 1.0
        aur_high.inputs["To Max"].default_value = 0.0
        aur_high.clamp = True
        nt.links.new(sep_sky.outputs["Z"], aur_high.inputs["Value"])

        aur_band = nt.nodes.new("ShaderNodeMath")
        aur_band.operation = "MULTIPLY"
        nt.links.new(aur_low.outputs["Result"], aur_band.inputs[0])
        nt.links.new(aur_high.outputs["Result"], aur_band.inputs[1])

        aur_rib = nt.nodes.new("ShaderNodeMapRange")
        aur_rib.inputs["From Min"].default_value = 0.46
        aur_rib.inputs["From Max"].default_value = 0.70
        aur_rib.inputs["To Min"].default_value = 0.0
        aur_rib.inputs["To Max"].default_value = 0.88
        aur_rib.clamp = True
        nt.links.new(n_aur1.outputs["Fac"], aur_rib.inputs["Value"])

        aur_fac = nt.nodes.new("ShaderNodeMath")
        aur_fac.operation = "MULTIPLY"
        nt.links.new(aur_band.outputs["Value"], aur_fac.inputs[0])
        nt.links.new(aur_rib.outputs["Result"], aur_fac.inputs[1])

        mix_aur_c1 = nt.nodes.new("ShaderNodeMix")
        mix_aur_c1.data_type = "RGBA"
        mix_aur_c1.inputs["A"].default_value = hex_rgba("#38E8A0")  # Vivid Aurora emerald-mint
        mix_aur_c1.inputs["B"].default_value = hex_rgba("#42B8F0")  # Cyan shimmer
        nt.links.new(n_aur2.outputs["Fac"], mix_aur_c1.inputs["Factor"])

        aur_vio_fac = nt.nodes.new("ShaderNodeMapRange")
        aur_vio_fac.inputs["From Min"].default_value = 0.56
        aur_vio_fac.inputs["From Max"].default_value = 0.80
        aur_vio_fac.clamp = True
        nt.links.new(n_aur1.outputs["Fac"], aur_vio_fac.inputs["Value"])

        mix_aur_c2 = nt.nodes.new("ShaderNodeMix")
        mix_aur_c2.data_type = "RGBA"
        mix_aur_c2.inputs["B"].default_value = hex_rgba("#9A5EE8")  # Upper violet aurora curtain
        nt.links.new(aur_vio_fac.outputs["Result"], mix_aur_c2.inputs["Factor"])
        nt.links.new(mix_aur_c1.outputs["Result"], mix_aur_c2.inputs["A"])

        mix_aur_sky = nt.nodes.new("ShaderNodeMix")
        mix_aur_sky.data_type = "RGBA"
        nt.links.new(aur_fac.outputs["Value"], mix_aur_sky.inputs["Factor"])
        nt.links.new(sky_col_out, mix_aur_sky.inputs["A"])
        nt.links.new(mix_aur_c2.outputs["Result"], mix_aur_sky.inputs["B"])
        sky_col_out = mix_aur_sky.outputs["Result"]

    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs["Strength"].default_value = 1.18
    nt.links.new(sky_col_out, bg_cam.inputs["Color"])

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


def make_cycles_terrain_material(
    water_z: float = -23.5,
    snowline_z: float = 48.0,
    region_id: str = "swiss_alps_landwasser",
) -> bpy.types.Material:
    """Impressionist Oil-Painted World Biome Terrain Shader (Zero Voronoi)."""
    pal = BIOME_PALETTES.get(region_id, BIOME_PALETTES["swiss_alps_landwasser"])
    mat = bpy.data.materials.new(f"CyclesTerrainOil_{region_id}")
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

    # 1. Impressionist Meadow / Foliage Brushwork + Patchy Scree
    mix_g1 = nt.nodes.new("ShaderNodeMix")
    mix_g1.data_type = "RGBA"
    mix_g1.inputs["A"].default_value = hex_rgba(pal["grass_shadow"])
    mix_g1.inputs["B"].default_value = hex_rgba(pal["grass_mid"])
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
    mix_g2.inputs["B"].default_value = hex_rgba(pal["grass_sun"])
    nt.links.new(ochre_fac.outputs["Result"], mix_g2.inputs["Factor"])
    nt.links.new(mix_g1.outputs["Result"], mix_g2.inputs["A"])

    meadow_out = mix_g2.outputs["Result"]

    if pal.get("terrace_gold"):
        # Vietnam golden terraced rice-paddy contour stripes following altitude Z
        wave_tr = nt.nodes.new("ShaderNodeTexWave")
        wave_tr.wave_type = "BANDS"
        wave_tr.bands_direction = "Z"
        wave_tr.inputs["Scale"].default_value = 0.46
        wave_tr.inputs["Distortion"].default_value = 3.2
        wave_tr.inputs["Detail"].default_value = 4.0
        nt.links.new(geom.outputs["Position"], wave_tr.inputs["Vector"])

        tr_mask = nt.nodes.new("ShaderNodeMapRange")
        tr_mask.inputs["From Min"].default_value = 0.35
        tr_mask.inputs["From Max"].default_value = 0.78
        tr_mask.inputs["To Min"].default_value = 0.0
        tr_mask.inputs["To Max"].default_value = 0.78
        tr_mask.clamp = True
        nt.links.new(wave_tr.outputs["Fac"], tr_mask.inputs["Value"])

        mix_tr = nt.nodes.new("ShaderNodeMix")
        mix_tr.data_type = "RGBA"
        mix_tr.inputs["B"].default_value = hex_rgba("#D6A83A")
        nt.links.new(tr_mask.outputs["Result"], mix_tr.inputs["Factor"])
        nt.links.new(meadow_out, mix_tr.inputs["A"])
        meadow_out = mix_tr.outputs["Result"]

    if pal.get("desert_sand"):
        # Keep green palm-oasis bank near water_z, transition above into warm Sahara sand dunes
        sand_alt = nt.nodes.new("ShaderNodeMapRange")
        sand_alt.inputs["From Min"].default_value = water_z + 1.8
        sand_alt.inputs["From Max"].default_value = water_z + 5.2
        sand_alt.clamp = True
        nt.links.new(sep_pos.outputs["Z"], sand_alt.inputs["Value"])

        mix_sand = nt.nodes.new("ShaderNodeMix")
        mix_sand.data_type = "RGBA"
        mix_sand.inputs["B"].default_value = hex_rgba(pal["cliff_mid"])
        nt.links.new(sand_alt.outputs["Result"], mix_sand.inputs["Factor"])
        nt.links.new(meadow_out, mix_sand.inputs["A"])
        meadow_out = mix_sand.outputs["Result"]

    scree_fac = nt.nodes.new("ShaderNodeMapRange")
    scree_fac.inputs["From Min"].default_value = 0.56
    scree_fac.inputs["From Max"].default_value = 0.74
    scree_fac.inputs["To Min"].default_value = 0.0
    scree_fac.inputs["To Max"].default_value = 0.62
    scree_fac.clamp = True
    nt.links.new(noise_dab.outputs["Fac"], scree_fac.inputs["Value"])

    mix_g3 = nt.nodes.new("ShaderNodeMix")
    mix_g3.data_type = "RGBA"
    mix_g3.inputs["B"].default_value = hex_rgba(pal["scree"])
    nt.links.new(scree_fac.outputs["Result"], mix_g3.inputs["Factor"])
    nt.links.new(meadow_out, mix_g3.inputs["A"])

    # 2. Stratified Oil-Painted Regional Cliff Rock
    map_strata = nt.nodes.new("ShaderNodeMapping")
    map_strata.inputs["Scale"].default_value = (0.16, 0.16, 0.85)
    map_strata.inputs["Rotation"].default_value = (0.0, 0.26, 0.0)
    nt.links.new(geom.outputs["Position"], map_strata.inputs["Vector"])

    noise_strata = nt.nodes.new("ShaderNodeTexNoise")
    noise_strata.inputs["Scale"].default_value = 1.15
    noise_strata.inputs["Detail"].default_value = 7.0
    noise_strata.inputs["Roughness"].default_value = 0.72
    noise_strata.inputs["Distortion"].default_value = 0.75 if pal.get("red_strata") else 1.55
    nt.links.new(map_strata.outputs["Vector"], noise_strata.inputs["Vector"])

    mix_r1 = nt.nodes.new("ShaderNodeMix")
    mix_r1.data_type = "RGBA"
    mix_r1.inputs["A"].default_value = hex_rgba(pal["cliff_shadow"])
    mix_r1.inputs["B"].default_value = hex_rgba(pal["cliff_mid"])
    nt.links.new(noise_strata.outputs["Fac"], mix_r1.inputs["Factor"])

    hi_fac = nt.nodes.new("ShaderNodeMapRange")
    hi_fac.inputs["From Min"].default_value = 0.45
    hi_fac.inputs["From Max"].default_value = 0.78
    hi_fac.inputs["To Min"].default_value = 0.0
    hi_fac.inputs["To Max"].default_value = 0.45 if pal.get("red_strata") else 0.65
    hi_fac.clamp = True
    nt.links.new(noise_stroke.outputs["Fac"], hi_fac.inputs["Value"])

    mix_r2 = nt.nodes.new("ShaderNodeMix")
    mix_r2.data_type = "RGBA"
    mix_r2.inputs["B"].default_value = hex_rgba(pal["cliff_hi"])
    nt.links.new(hi_fac.outputs["Result"], mix_r2.inputs["Factor"])
    nt.links.new(mix_r1.outputs["Result"], mix_r2.inputs["A"])

    cliff_out = mix_r2.outputs["Result"]

    if pal.get("red_strata"):
        # Broad natural Grand Canyon Navajo sandstone & Supai shale strata along Z (no thin zebra stripes)
        wave_st = nt.nodes.new("ShaderNodeTexWave")
        wave_st.wave_type = "BANDS"
        wave_st.bands_direction = "Z"
        wave_st.inputs["Scale"].default_value = 0.055
        wave_st.inputs["Distortion"].default_value = 1.6
        wave_st.inputs["Detail"].default_value = 5.0
        wave_st.inputs["Detail Scale"].default_value = 2.0
        nt.links.new(geom.outputs["Position"], wave_st.inputs["Vector"])

        st_mask = nt.nodes.new("ShaderNodeMapRange")
        st_mask.inputs["From Min"].default_value = 0.32
        st_mask.inputs["From Max"].default_value = 0.78
        st_mask.inputs["To Min"].default_value = 0.0
        st_mask.inputs["To Max"].default_value = 0.28
        st_mask.clamp = True
        nt.links.new(wave_st.outputs["Fac"], st_mask.inputs["Value"])

        mix_st = nt.nodes.new("ShaderNodeMix")
        mix_st.data_type = "RGBA"
        mix_st.inputs["B"].default_value = hex_rgba("#CAA780")
        nt.links.new(st_mask.outputs["Result"], mix_st.inputs["Factor"])
        nt.links.new(cliff_out, mix_st.inputs["A"])

        wave_st2 = nt.nodes.new("ShaderNodeTexWave")
        wave_st2.wave_type = "BANDS"
        wave_st2.bands_direction = "Z"
        wave_st2.inputs["Scale"].default_value = 0.026
        wave_st2.inputs["Distortion"].default_value = 1.4
        wave_st2.inputs["Detail"].default_value = 4.0
        nt.links.new(geom.outputs["Position"], wave_st2.inputs["Vector"])

        st2_mask = nt.nodes.new("ShaderNodeMapRange")
        st2_mask.inputs["From Min"].default_value = 0.40
        st2_mask.inputs["From Max"].default_value = 0.84
        st2_mask.inputs["To Min"].default_value = 0.0
        st2_mask.inputs["To Max"].default_value = 0.22
        st2_mask.clamp = True
        nt.links.new(wave_st2.outputs["Fac"], st2_mask.inputs["Value"])

        mix_st2 = nt.nodes.new("ShaderNodeMix")
        mix_st2.data_type = "RGBA"
        mix_st2.inputs["B"].default_value = hex_rgba("#6E4836")
        nt.links.new(st2_mask.outputs["Result"], mix_st2.inputs["Factor"])
        nt.links.new(mix_st.outputs["Result"], mix_st2.inputs["A"])
        cliff_out = mix_st2.outputs["Result"]

    moss_fac = nt.nodes.new("ShaderNodeMapRange")
    moss_fac.inputs["From Min"].default_value = 0.60
    moss_fac.inputs["From Max"].default_value = 0.82
    moss_fac.inputs["To Min"].default_value = 0.0
    moss_fac.inputs["To Max"].default_value = 0.35
    moss_fac.clamp = True
    nt.links.new(noise_dab.outputs["Fac"], moss_fac.inputs["Value"])

    mix_r3 = nt.nodes.new("ShaderNodeMix")
    mix_r3.data_type = "RGBA"
    mix_r3.inputs["B"].default_value = hex_rgba(pal["cliff_moss"])
    nt.links.new(moss_fac.outputs["Result"], mix_r3.inputs["Factor"])
    nt.links.new(cliff_out, mix_r3.inputs["A"])

    # Slope + Gentle Right-Gorge Exposure Blend (0 = Cliff Rock, 1 = Slope Turf)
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

    # 3. Speckled Painted Riverbank / Shore Shingle near water_z
    mix_pebble = nt.nodes.new("ShaderNodeMix")
    mix_pebble.data_type = "RGBA"
    mix_pebble.inputs["A"].default_value = hex_rgba(pal["pebble_a"])
    mix_pebble.inputs["B"].default_value = hex_rgba(pal["pebble_b"])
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

    # 4. Snowline / Winter Snow Brushwork
    s_min = (water_z + 0.8) if pal.get("winter_snow") else (snowline_z - 3.5)
    s_max = (water_z + 4.5) if pal.get("winter_snow") else (snowline_z + 5.5)
    snow_alt = nt.nodes.new("ShaderNodeMapRange")
    snow_alt.inputs["From Min"].default_value = s_min
    snow_alt.inputs["From Max"].default_value = s_max
    snow_alt.clamp = True
    nt.links.new(sep_pos.outputs["Z"], snow_alt.inputs["Value"])

    snow_factor = nt.nodes.new("ShaderNodeMath")
    snow_factor.operation = "MULTIPLY"
    nt.links.new(snow_alt.outputs["Result"], snow_factor.inputs[0])
    nt.links.new(slope_mask.outputs["Result"], snow_factor.inputs[1])

    mix_snow = nt.nodes.new("ShaderNodeMix")
    mix_snow.data_type = "RGBA"
    mix_snow.inputs["B"].default_value = hex_rgba(pal["snow_col"])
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


def make_cycles_water_material(flow_offset: float = 0.0, region_id: str = "swiss_alps_landwasser") -> bpy.types.Material:
    """Impressionist World River/Bay/Sea Shader with Painterly Brush Streaks & Ivory Rapids/Foam."""
    pal = BIOME_PALETTES.get(region_id, BIOME_PALETTES["swiss_alps_landwasser"])
    mat = bpy.data.materials.new(f"CyclesWater_{region_id}")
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
    mix_deep.inputs["A"].default_value = hex_rgba(pal["water_deep"])
    mix_deep.inputs["B"].default_value = hex_rgba(pal["water_mid"])
    nt.links.new(n_fine.outputs["Fac"], mix_deep.inputs["Factor"])

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.inputs["B"].default_value = hex_rgba(pal["water_foam"])  # Warm ivory foam dabs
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


def make_cycles_stone_viaduct_material(
    name: str,
    base_hex: str = "#888276",
    region_id: str = "swiss_alps_landwasser",
) -> bpy.types.Material:
    """Warm Hand-Painted Ashlar Viaduct/Masonry Shader tuned per world region."""
    pal = BIOME_PALETTES.get(region_id, BIOME_PALETTES["swiss_alps_landwasser"])
    c1_hex = pal["viaduct_c1"] if base_hex == "#888276" else base_hex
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
    brick.inputs["Color1"].default_value = hex_rgba(c1_hex)
    brick.inputs["Color2"].default_value = hex_rgba(pal["viaduct_c2"])
    brick.inputs["Mortar"].default_value = hex_rgba(pal["viaduct_mortar"])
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

    # Gentle regional patina wash so blocks harmonize like hand-washed stone
    grime_fac = nt.nodes.new("ShaderNodeMapRange")
    grime_fac.inputs["From Min"].default_value = 0.38
    grime_fac.inputs["From Max"].default_value = 0.74
    grime_fac.inputs["To Min"].default_value = 0.28
    grime_fac.inputs["To Max"].default_value = 0.0
    grime_fac.clamp = True
    nt.links.new(n_streaks.outputs["Fac"], grime_fac.inputs["Value"])

    mix_grime = nt.nodes.new("ShaderNodeMix")
    mix_grime.data_type = "RGBA"
    mix_grime.inputs["B"].default_value = hex_rgba(pal["viaduct_wash"])
    nt.links.new(grime_fac.outputs["Result"], mix_grime.inputs["Factor"])
    nt.links.new(brick.outputs["Color"], mix_grime.inputs["A"])

    mix_grain_col = nt.nodes.new("ShaderNodeMix")
    mix_grain_col.data_type = "RGBA"
    mix_grain_col.inputs["B"].default_value = hex_rgba(pal["viaduct_grain"])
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


def make_cycles_rock_outcrop_material(
    name: str = "CyclesRawAlpineRock",
    region_id: str = "swiss_alps_landwasser",
) -> bpy.types.Material:
    """Oil-Painted Stratified Granite/Sandstone/Basalt Outcrop Shader tuned per world region."""
    pal = BIOME_PALETTES.get(region_id, BIOME_PALETTES["swiss_alps_landwasser"])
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
    mix_col.inputs["A"].default_value = hex_rgba(pal["rock_shadow"])
    mix_col.inputs["B"].default_value = hex_rgba(pal["rock_mid"])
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
    mix_hi.inputs["B"].default_value = hex_rgba(pal["rock_hi"])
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


def _add_object_random_hsv(
    nt: bpy.types.NodeTree,
    color_socket: bpy.types.NodeSocket,
    hue_spread: float = 0.020,
    sat_range: tuple[float, float] = (0.88, 1.12),
    val_range: tuple[float, float] = (0.86, 1.14),
    seed_offset: float = 0.0,
) -> bpy.types.NodeSocket:
    """Apply subtle per-instance Hue/Saturation/Value shift driven by Object Info -> Random."""
    obj_info = nt.nodes.new("ShaderNodeObjectInfo")
    rand_socket = obj_info.outputs["Random"]
    if seed_offset != 0.0:
        add_seed = nt.nodes.new("ShaderNodeMath")
        add_seed.operation = "ADD"
        add_seed.inputs[1].default_value = seed_offset
        nt.links.new(rand_socket, add_seed.inputs[0])
        rand_socket = add_seed.outputs["Value"]

    wn = nt.nodes.new("ShaderNodeTexWhiteNoise")
    wn.noise_dimensions = "1D"
    nt.links.new(rand_socket, wn.inputs["W"])

    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.mode = "RGB"
    nt.links.new(wn.outputs["Color"], sep.inputs["Color"])

    hue_map = nt.nodes.new("ShaderNodeMapRange")
    hue_map.inputs["From Min"].default_value = 0.0
    hue_map.inputs["From Max"].default_value = 1.0
    hue_map.inputs["To Min"].default_value = 0.5 - hue_spread
    hue_map.inputs["To Max"].default_value = 0.5 + hue_spread
    hue_map.clamp = True
    nt.links.new(sep.outputs["Red"], hue_map.inputs["Value"])

    sat_map = nt.nodes.new("ShaderNodeMapRange")
    sat_map.inputs["From Min"].default_value = 0.0
    sat_map.inputs["From Max"].default_value = 1.0
    sat_map.inputs["To Min"].default_value = sat_range[0]
    sat_map.inputs["To Max"].default_value = sat_range[1]
    sat_map.clamp = True
    nt.links.new(sep.outputs["Green"], sat_map.inputs["Value"])

    val_map = nt.nodes.new("ShaderNodeMapRange")
    val_map.inputs["From Min"].default_value = 0.0
    val_map.inputs["From Max"].default_value = 1.0
    val_map.inputs["To Min"].default_value = val_range[0]
    val_map.inputs["To Max"].default_value = val_range[1]
    val_map.clamp = True
    nt.links.new(sep.outputs["Blue"], val_map.inputs["Value"])

    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.inputs["Fac"].default_value = 1.0
    nt.links.new(hue_map.outputs["Result"], hsv.inputs["Hue"])
    nt.links.new(sat_map.outputs["Result"], hsv.inputs["Saturation"])
    nt.links.new(val_map.outputs["Result"], hsv.inputs["Value"])
    nt.links.new(color_socket, hsv.inputs["Color"])
    return hsv.outputs["Color"]


def _add_canopy_height_gradient(
    nt: bpy.types.NodeTree,
    base_color_socket: bpy.types.NodeSocket,
    geom_pos_socket: bpy.types.NodeSocket,
    crown_tint_rgba: tuple[float, float, float, float],
    base_cool_rgba: tuple[float, float, float, float],
    z_min: float = 0.18,
    z_max: float = 0.95,
    crown_strength: float = 0.38,
    base_strength: float = 0.30,
    noise_scale: float = 1.6,
    noise_amp: float = 0.20,
) -> bpy.types.NodeSocket:
    """Blend Generated-Z + subtle noise into warmer sunlit crowns and cooler shaded canopy bases."""
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    sep_xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tex_coord.outputs["Generated"], sep_xyz.inputs["Vector"])

    grad_noise = nt.nodes.new("ShaderNodeTexNoise")
    grad_noise.inputs["Scale"].default_value = noise_scale
    grad_noise.inputs["Detail"].default_value = 3.2
    grad_noise.inputs["Distortion"].default_value = 0.45
    nt.links.new(geom_pos_socket, grad_noise.inputs["Vector"])

    noise_off = nt.nodes.new("ShaderNodeMapRange")
    noise_off.inputs["From Min"].default_value = 0.0
    noise_off.inputs["From Max"].default_value = 1.0
    noise_off.inputs["To Min"].default_value = -noise_amp
    noise_off.inputs["To Max"].default_value = noise_amp
    noise_off.clamp = True
    nt.links.new(grad_noise.outputs["Fac"], noise_off.inputs["Value"])

    z_pert = nt.nodes.new("ShaderNodeMath")
    z_pert.operation = "ADD"
    nt.links.new(sep_xyz.outputs["Z"], z_pert.inputs[0])
    nt.links.new(noise_off.outputs["Result"], z_pert.inputs[1])

    height_map = nt.nodes.new("ShaderNodeMapRange")
    height_map.inputs["From Min"].default_value = z_min
    height_map.inputs["From Max"].default_value = z_max
    height_map.inputs["To Min"].default_value = 0.0
    height_map.inputs["To Max"].default_value = 1.0
    height_map.clamp = True
    nt.links.new(z_pert.outputs["Value"], height_map.inputs["Value"])

    low_fac = nt.nodes.new("ShaderNodeMapRange")
    low_fac.inputs["From Min"].default_value = 0.0
    low_fac.inputs["From Max"].default_value = 0.52
    low_fac.inputs["To Min"].default_value = base_strength
    low_fac.inputs["To Max"].default_value = 0.0
    low_fac.clamp = True
    nt.links.new(height_map.outputs["Result"], low_fac.inputs["Value"])

    mix_low = nt.nodes.new("ShaderNodeMix")
    mix_low.data_type = "RGBA"
    mix_low.inputs["B"].default_value = base_cool_rgba
    nt.links.new(low_fac.outputs["Result"], mix_low.inputs["Factor"])
    nt.links.new(base_color_socket, mix_low.inputs["A"])

    top_fac = nt.nodes.new("ShaderNodeMapRange")
    top_fac.inputs["From Min"].default_value = 0.48
    top_fac.inputs["From Max"].default_value = 1.0
    top_fac.inputs["To Min"].default_value = 0.0
    top_fac.inputs["To Max"].default_value = crown_strength
    top_fac.clamp = True
    nt.links.new(height_map.outputs["Result"], top_fac.inputs["Value"])

    mix_top = nt.nodes.new("ShaderNodeMix")
    mix_top.data_type = "RGBA"
    mix_top.inputs["B"].default_value = crown_tint_rgba
    nt.links.new(top_fac.outputs["Result"], mix_top.inputs["Factor"])
    nt.links.new(mix_low.outputs["Result"], mix_top.inputs["A"])
    return mix_top.outputs["Result"]


def make_cycles_conifer_foliage_material(
    name: str,
    dark_hex: str = "#1D3729",
    light_hex: str = "#345739",
    sunlit_hex: str = "#527241",
    hue_spread: float = 0.022,
    sat_range: tuple[float, float] = (0.86, 1.14),
    val_range: tuple[float, float] = (0.84, 1.15),
) -> bpy.types.Material:
    """Rich Painterly Conifer Foliage Shader with Height Gradient, Per-Tree HSV & Matte Brushwork."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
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

    sr, sg, sb, _ = hex_rgba(sunlit_hex)
    crown_warm = (
        min(0.94, sr * 1.12 + 0.025),
        min(0.94, sg * 1.07 + 0.018),
        min(0.94, sb * 0.90),
        1.0,
    )
    dr, dg, db, _ = dark_rgba
    base_cool = (dr * 0.58, dg * 0.70, min(1.0, db * 0.86 + 0.008), 1.0)
    graded_col = _add_canopy_height_gradient(
        nt,
        mix_mottle.outputs["Result"],
        geom.outputs["Position"],
        crown_tint_rgba=crown_warm,
        base_cool_rgba=base_cool,
    )
    final_col = _add_object_random_hsv(
        nt,
        graded_col,
        hue_spread=hue_spread,
        sat_range=sat_range,
        val_range=val_range,
    )
    nt.links.new(final_col, bsdf.inputs["Base Color"])

    rough_map = nt.nodes.new("ShaderNodeMapRange")
    rough_map.inputs["From Min"].default_value = 0.25
    rough_map.inputs["From Max"].default_value = 0.75
    rough_map.inputs["To Min"].default_value = 0.82
    rough_map.inputs["To Max"].default_value = 0.95
    rough_map.clamp = True
    nt.links.new(n_dab.outputs["Fac"], rough_map.inputs["Value"])
    nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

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


def _apply_painterly_brush_finish(
    mat: bpy.types.Material,
    tint_spread: float = 0.16,
    bump_strength: float = 0.22,
    mode: str = "default",
):
    """Apply matte oil-paint brushstroke modulation + natural HSV, height & surface relief."""
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None or bsdf.inputs["Base Color"].is_linked:
        return

    base = tuple(bsdf.inputs["Base Color"].default_value)
    lum = 0.299 * base[0] + 0.587 * base[1] + 0.114 * base[2]
    m_lower = mat.name.lower()
    if mode == "architecture" and any(k in m_lower for k in ("waterfall", "foam", "stream")):
        mode = "default"

    lo = 1.0 - tint_spread
    hi = min(1.14, 1.0 + tint_spread * 0.72)
    dark_col = (base[0] * lo, base[1] * lo, base[2] * lo, base[3])
    light_col = (min(1.0, base[0] * hi), min(1.0, base[1] * hi), min(1.0, base[2] * hi), base[3])

    geom = nt.nodes.new("ShaderNodeNewGeometry")

    if mode == "flora":
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 2.8
        noise.inputs["Detail"].default_value = 4.5
        noise.inputs["Distortion"].default_value = 1.15
        nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])

        mix_col = nt.nodes.new("ShaderNodeMix")
        mix_col.data_type = "RGBA"
        mix_col.inputs["A"].default_value = dark_col
        mix_col.inputs["B"].default_value = light_col
        nt.links.new(noise.outputs["Fac"], mix_col.inputs["Factor"])

        crown_warm = (
            min(0.94, base[0] * 1.16 + 0.022),
            min(0.94, base[1] * 1.12 + 0.018),
            min(0.94, base[2] * 0.90),
            1.0,
        )
        base_cool = (base[0] * 0.60, base[1] * 0.72, min(1.0, base[2] * 0.86 + 0.008), 1.0)
        graded_col = _add_canopy_height_gradient(
            nt,
            mix_col.outputs["Result"],
            geom.outputs["Position"],
            crown_tint_rgba=crown_warm,
            base_cool_rgba=base_cool,
        )
        final_col = _add_object_random_hsv(
            nt,
            graded_col,
            hue_spread=0.022,
            sat_range=(0.86, 1.14),
            val_range=(0.84, 1.15),
        )
        nt.links.new(final_col, bsdf.inputs["Base Color"])

        rough_map = nt.nodes.new("ShaderNodeMapRange")
        rough_map.inputs["From Min"].default_value = 0.25
        rough_map.inputs["From Max"].default_value = 0.75
        rough_map.inputs["To Min"].default_value = 0.80
        rough_map.inputs["To Max"].default_value = 0.94
        rough_map.clamp = True
        nt.links.new(noise.outputs["Fac"], rough_map.inputs["Value"])
        nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.05

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = max(bump_strength, 0.28)
        bump.inputs["Distance"].default_value = 0.07
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    elif mode == "bark":
        mapping = nt.nodes.new("ShaderNodeMapping")
        mapping.vector_type = "POINT"
        mapping.inputs["Scale"].default_value = (3.0, 3.0, 0.65)
        nt.links.new(geom.outputs["Position"], mapping.inputs["Vector"])

        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 3.6
        noise.inputs["Detail"].default_value = 5.2
        noise.inputs["Distortion"].default_value = 1.35
        nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])

        mix_col = nt.nodes.new("ShaderNodeMix")
        mix_col.data_type = "RGBA"
        mix_col.inputs["A"].default_value = dark_col
        mix_col.inputs["B"].default_value = light_col
        nt.links.new(noise.outputs["Fac"], mix_col.inputs["Factor"])

        final_col = _add_object_random_hsv(
            nt,
            mix_col.outputs["Result"],
            hue_spread=0.012,
            sat_range=(0.90, 1.10),
            val_range=(0.88, 1.04) if lum > 0.55 else (0.84, 1.14),
        )
        nt.links.new(final_col, bsdf.inputs["Base Color"])

        rough_map = nt.nodes.new("ShaderNodeMapRange")
        rough_map.inputs["From Min"].default_value = 0.25
        rough_map.inputs["From Max"].default_value = 0.75
        rough_map.inputs["To Min"].default_value = 0.82
        rough_map.inputs["To Max"].default_value = 0.95
        rough_map.clamp = True
        nt.links.new(noise.outputs["Fac"], rough_map.inputs["Value"])
        nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.05

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = max(bump_strength, 0.28)
        bump.inputs["Distance"].default_value = 0.06
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    elif mode == "architecture":
        stone_keys = (
            "stone", "granite", "ashlar", "basalt", "limestone", "strata", "mesa",
            "cliff", "rock", "plinth", "coping", "masonry", "brick", "chimney", "basecourse",
        )
        roof_keys = ("roof", "tile", "shingle", "slate", "thatch", "dome")
        wood_keys = (
            "wood", "timber", "larch", "spruce", "teak", "cedar", "oak", "pine",
            "plank", "beam", "rafter", "shutter", "pier", "door", "bench", "post",
            "fence", "bamboo", "sign",
        )

        if any(k in m_lower for k in stone_keys):
            voro = nt.nodes.new("ShaderNodeTexVoronoi")
            voro.feature = "DISTANCE_TO_EDGE"
            voro.inputs["Scale"].default_value = 2.4
            nt.links.new(geom.outputs["Position"], voro.inputs["Vector"])

            voro_map = nt.nodes.new("ShaderNodeMapRange")
            voro_map.inputs["From Min"].default_value = 0.0
            voro_map.inputs["From Max"].default_value = 0.35
            voro_map.inputs["To Min"].default_value = 0.0
            voro_map.inputs["To Max"].default_value = 1.0
            voro_map.clamp = True
            nt.links.new(voro.outputs["Distance"], voro_map.inputs["Value"])

            noise = nt.nodes.new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = 3.6
            noise.inputs["Detail"].default_value = 5.5
            noise.inputs["Distortion"].default_value = 1.2
            nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])

            blend_fac = nt.nodes.new("ShaderNodeMix")
            blend_fac.data_type = "FLOAT"
            blend_fac.inputs["Factor"].default_value = 0.60
            nt.links.new(voro_map.outputs["Result"], blend_fac.inputs["A"])
            nt.links.new(noise.outputs["Fac"], blend_fac.inputs["B"])

            pattern_socket = blend_fac.outputs["Result"]
            rough_min, rough_max = 0.78, 0.96
            b_str, b_dist = max(bump_strength, 0.32), 0.075
            add_base_weather = False

        elif any(k in m_lower for k in roof_keys):
            wave = nt.nodes.new("ShaderNodeTexWave")
            wave.wave_type = "BANDS"
            wave.bands_direction = "Z"
            wave.wave_profile = "SAW"
            wave.inputs["Scale"].default_value = 3.8
            wave.inputs["Distortion"].default_value = 2.2
            wave.inputs["Detail"].default_value = 3.5
            nt.links.new(geom.outputs["Position"], wave.inputs["Vector"])

            noise = nt.nodes.new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = 3.2
            noise.inputs["Detail"].default_value = 4.5
            noise.inputs["Distortion"].default_value = 1.0
            nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])

            blend_fac = nt.nodes.new("ShaderNodeMix")
            blend_fac.data_type = "FLOAT"
            blend_fac.inputs["Factor"].default_value = 0.55
            nt.links.new(wave.outputs["Fac"], blend_fac.inputs["A"])
            nt.links.new(noise.outputs["Fac"], blend_fac.inputs["B"])

            pattern_socket = blend_fac.outputs["Result"]
            rough_min, rough_max = 0.72, 0.94
            b_str, b_dist = max(bump_strength, 0.30), 0.06
            add_base_weather = False

        elif any(k in m_lower for k in wood_keys):
            mapping = nt.nodes.new("ShaderNodeMapping")
            mapping.vector_type = "POINT"
            mapping.inputs["Scale"].default_value = (1.4, 1.4, 4.8)
            nt.links.new(geom.outputs["Position"], mapping.inputs["Vector"])

            noise = nt.nodes.new("ShaderNodeTexNoise")
            noise.inputs["Scale"].default_value = 3.0
            noise.inputs["Detail"].default_value = 5.0
            noise.inputs["Distortion"].default_value = 1.45
            nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])

            pattern_socket = noise.outputs["Fac"]
            rough_min, rough_max = 0.74, 0.92
            b_str, b_dist = max(bump_strength, 0.24), 0.045
            add_base_weather = False

        else:
            noise_coarse = nt.nodes.new("ShaderNodeTexNoise")
            noise_coarse.inputs["Scale"].default_value = 1.9
            noise_coarse.inputs["Detail"].default_value = 4.0
            noise_coarse.inputs["Distortion"].default_value = 1.2
            nt.links.new(geom.outputs["Position"], noise_coarse.inputs["Vector"])

            noise_fine = nt.nodes.new("ShaderNodeTexNoise")
            noise_fine.inputs["Scale"].default_value = 9.5
            noise_fine.inputs["Detail"].default_value = 5.0
            noise_fine.inputs["Distortion"].default_value = 0.4
            nt.links.new(geom.outputs["Position"], noise_fine.inputs["Vector"])

            blend_fac = nt.nodes.new("ShaderNodeMix")
            blend_fac.data_type = "FLOAT"
            blend_fac.inputs["Factor"].default_value = 0.35
            nt.links.new(noise_coarse.outputs["Fac"], blend_fac.inputs["A"])
            nt.links.new(noise_fine.outputs["Fac"], blend_fac.inputs["B"])

            pattern_socket = blend_fac.outputs["Result"]
            rough_min, rough_max = 0.78, 0.95
            b_str, b_dist = max(bump_strength, 0.25), 0.05
            add_base_weather = True

        mix_col = nt.nodes.new("ShaderNodeMix")
        mix_col.data_type = "RGBA"
        mix_col.inputs["A"].default_value = dark_col
        mix_col.inputs["B"].default_value = light_col
        nt.links.new(pattern_socket, mix_col.inputs["Factor"])
        arch_col = mix_col.outputs["Result"]

        if add_base_weather:
            tex_coord = nt.nodes.new("ShaderNodeTexCoord")
            sep_xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
            nt.links.new(tex_coord.outputs["Generated"], sep_xyz.inputs["Vector"])

            weather_fac = nt.nodes.new("ShaderNodeMapRange")
            weather_fac.inputs["From Min"].default_value = 0.0
            weather_fac.inputs["From Max"].default_value = 0.28
            weather_fac.inputs["To Min"].default_value = 0.16
            weather_fac.inputs["To Max"].default_value = 0.0
            weather_fac.clamp = True
            nt.links.new(sep_xyz.outputs["Z"], weather_fac.inputs["Value"])

            mix_w = nt.nodes.new("ShaderNodeMix")
            mix_w.data_type = "RGBA"
            mix_w.inputs["B"].default_value = dark_col
            nt.links.new(weather_fac.outputs["Result"], mix_w.inputs["Factor"])
            nt.links.new(arch_col, mix_w.inputs["A"])
            arch_col = mix_w.outputs["Result"]

        final_col = _add_object_random_hsv(
            nt,
            arch_col,
            hue_spread=0.011 if lum > 0.65 else 0.016,
            sat_range=(0.88, 1.12) if lum > 0.65 else (0.86, 1.14),
            val_range=(0.86, 1.03) if lum > 0.65 else (0.84, 1.14),
        )
        nt.links.new(final_col, bsdf.inputs["Base Color"])

        rough_map = nt.nodes.new("ShaderNodeMapRange")
        rough_map.inputs["From Min"].default_value = 0.20
        rough_map.inputs["From Max"].default_value = 0.80
        rough_map.inputs["To Min"].default_value = rough_min
        rough_map.inputs["To Max"].default_value = rough_max
        rough_map.clamp = True
        nt.links.new(pattern_socket, rough_map.inputs["Value"])
        nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.06

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = b_str
        bump.inputs["Distance"].default_value = b_dist
        nt.links.new(pattern_socket, bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    else:
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = 2.8
        noise.inputs["Detail"].default_value = 4.5
        noise.inputs["Distortion"].default_value = 1.15
        nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])

        mix_col = nt.nodes.new("ShaderNodeMix")
        mix_col.data_type = "RGBA"
        mix_col.inputs["A"].default_value = dark_col
        mix_col.inputs["B"].default_value = light_col
        nt.links.new(noise.outputs["Fac"], mix_col.inputs["Factor"])
        nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Base Color"])

        rough_map = nt.nodes.new("ShaderNodeMapRange")
        rough_map.inputs["From Min"].default_value = 0.25
        rough_map.inputs["From Max"].default_value = 0.75
        rough_map.inputs["To Min"].default_value = 0.78
        rough_map.inputs["To Max"].default_value = 0.94
        rough_map.clamp = True
        nt.links.new(noise.outputs["Fac"], rough_map.inputs["Value"])
        nt.links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.05

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = bump_strength
        bump.inputs["Distance"].default_value = 0.06
        nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])


def harmonize_imported_materials(
    objs: list[bpy.types.Object],
    kind: str,
    window_emission: float = 0.15,
    region_id: str = "swiss_alps_landwasser",
    train_livery: str = "swiss_crimson",
    vehicle_index: int = 0,
):
    """Upgrade flat glTF materials on imported meshes for cohesive World-Tour oil-painting Cycles rendering."""
    foliage_spruce = None
    foliage_larch = None
    foliage_sakura: dict[str, bpy.types.Material] = {}
    stone_viaduct = None
    raw_rock = None
    processed_mats: set[int] = set()
    cloned_map: dict[int, bpy.types.Material] = {}

    livery_spec = TRAIN_LIVERIES.get(train_livery)
    loco_prefixes = ("Mat_RhB_Crimson",)
    coach_body_keys = (
        "Mat_Alpine_Fir_Green",
        "Mat_Mustard_Ochre",
        "Mat_Swiss_Crimson",
        "Mat_Slate_Alpine_Teal",
        "Mat_Rich_Terracotta",
    )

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
                        stone_viaduct = make_cycles_stone_viaduct_material(
                            f"CyclesViaductLimestone_{region_id}",
                            "#888276",
                            region_id=region_id,
                        )
                    slot.material = stone_viaduct

            elif kind == "rock":
                base = bsdf.inputs["Base Color"].default_value
                if not (base[1] > base[0] * 1.15 and base[1] > base[2] * 1.15):
                    if raw_rock is None:
                        raw_rock = make_cycles_rock_outcrop_material(
                            f"CyclesRawRock_{region_id}",
                            region_id=region_id,
                        )
                    slot.material = raw_rock

            elif kind == "flora_spruce":
                base = bsdf.inputs["Base Color"].default_value
                if base[1] > base[0] * 1.15 and base[1] > base[2] * 1.1:
                    if foliage_spruce is None:
                        foliage_spruce = make_cycles_conifer_foliage_material(
                            "CyclesAlpineSpruceNeedle",
                            "#163024",
                            "#2E5536",
                            "#5B7A3F",
                            hue_spread=0.024,
                            sat_range=(0.86, 1.15),
                            val_range=(0.82, 1.16),
                        )
                    slot.material = foliage_spruce
                elif m.as_pointer() not in processed_mats:
                    processed_mats.add(m.as_pointer())
                    lum = 0.299 * base[0] + 0.587 * base[1] + 0.114 * base[2]
                    if lum < 0.45:
                        _apply_painterly_brush_finish(m, tint_spread=0.14, bump_strength=0.28, mode="bark")
                    else:
                        _apply_painterly_brush_finish(m, tint_spread=0.08, bump_strength=0.14, mode="default")

            elif kind == "flora_larch_gold":
                base = bsdf.inputs["Base Color"].default_value
                if base[0] > 0.25 and base[1] > 0.12:
                    if foliage_larch is None:
                        foliage_larch = make_cycles_conifer_foliage_material(
                            "CyclesAlpineGoldenLarch",
                            "#7B5B28",
                            "#AA813B",
                            "#CCA14B",
                            hue_spread=0.022,
                            sat_range=(0.88, 1.15),
                            val_range=(0.84, 1.15),
                        )
                    slot.material = foliage_larch
                elif m.as_pointer() not in processed_mats:
                    processed_mats.add(m.as_pointer())
                    _apply_painterly_brush_finish(m, tint_spread=0.14, bump_strength=0.28, mode="bark")

            elif kind == "flora_sakura":
                if "Sakura" in m.name:
                    tier = "deep" if "Deep" in m.name else ("pale" if "Pale" in m.name else "mid")
                    if tier not in foliage_sakura:
                        if tier == "deep":
                            foliage_sakura[tier] = make_cycles_conifer_foliage_material(
                                "CyclesSakuraDeep",
                                "#7B2643",
                                "#B8496B",
                                "#EB8BA4",
                                hue_spread=0.015,
                                sat_range=(0.88, 1.12),
                                val_range=(0.88, 1.08),
                            )
                        elif tier == "pale":
                            foliage_sakura[tier] = make_cycles_conifer_foliage_material(
                                "CyclesSakuraPale",
                                "#CF6D8B",
                                "#F3AFC3",
                                "#FCE6EE",
                                hue_spread=0.015,
                                sat_range=(0.88, 1.12),
                                val_range=(0.88, 1.08),
                            )
                        else:
                            foliage_sakura[tier] = make_cycles_conifer_foliage_material(
                                "CyclesSakuraMid",
                                "#A83E61",
                                "#DE7190",
                                "#FAC6D5",
                                hue_spread=0.015,
                                sat_range=(0.88, 1.12),
                                val_range=(0.88, 1.08),
                            )
                    slot.material = foliage_sakura[tier]
                elif m.as_pointer() not in processed_mats:
                    processed_mats.add(m.as_pointer())
                    _apply_painterly_brush_finish(m, tint_spread=0.16, bump_strength=0.28, mode="bark")

            elif kind == "world_flora":
                if m.as_pointer() not in processed_mats:
                    processed_mats.add(m.as_pointer())
                    metallic = bsdf.inputs["Metallic"].default_value
                    if metallic >= 0.25:
                        bsdf.inputs["Roughness"].default_value = max(0.45, min(0.72, bsdf.inputs["Roughness"].default_value))
                        if "Specular IOR Level" in bsdf.inputs:
                            bsdf.inputs["Specular IOR Level"].default_value = 0.18
                    else:
                        is_bark = any(k in m.name.lower() for k in ("bark", "trunk", "coconut", "wood"))
                        _apply_painterly_brush_finish(
                            m,
                            tint_spread=0.16,
                            bump_strength=0.28,
                            mode="bark" if is_bark else "flora",
                        )

            elif kind in ("world_landmark", "prop_boat", "desert_station", "prop_crossing_gate"):
                cur_em = bsdf.inputs["Emission Strength"].default_value if "Emission Strength" in bsdf.inputs else 0.0
                if cur_em > 0.1:
                    bsdf.inputs["Emission Strength"].default_value = max(0.28, window_emission)
                elif m.as_pointer() not in processed_mats:
                    processed_mats.add(m.as_pointer())
                    metallic = bsdf.inputs["Metallic"].default_value
                    if metallic >= 0.25:
                        bsdf.inputs["Roughness"].default_value = max(0.45, min(0.72, bsdf.inputs["Roughness"].default_value))
                        if "Specular IOR Level" in bsdf.inputs:
                            bsdf.inputs["Specular IOR Level"].default_value = 0.18
                    else:
                        is_arch = kind in ("world_landmark", "desert_station")
                        spread = 0.14 if kind in ("prop_boat", "desert_station", "prop_crossing_gate") else 0.16
                        bump = 0.18 if kind == "prop_boat" else (0.24 if is_arch else 0.22)
                        _apply_painterly_brush_finish(
                            m,
                            tint_spread=spread,
                            bump_strength=bump,
                            mode="architecture" if is_arch else "default",
                        )

            elif kind in ("train", "village"):
                cur_em = bsdf.inputs["Emission Strength"].default_value if "Emission Strength" in bsdf.inputs else 0.0
                alpha = bsdf.inputs["Alpha"].default_value if "Alpha" in bsdf.inputs else 1.0
                if cur_em > 0.1:
                    bsdf.inputs["Emission Strength"].default_value = window_emission
                    if window_emission < 0.45:
                        bsdf.inputs["Base Color"].default_value = hex_rgba("#233238")
                        bsdf.inputs["Roughness"].default_value = 0.08
                elif kind == "village" and m.as_pointer() not in processed_mats:
                    processed_mats.add(m.as_pointer())
                    metallic = bsdf.inputs["Metallic"].default_value
                    if metallic >= 0.25:
                        bsdf.inputs["Roughness"].default_value = max(0.45, min(0.72, bsdf.inputs["Roughness"].default_value))
                        if "Specular IOR Level" in bsdf.inputs:
                            bsdf.inputs["Specular IOR Level"].default_value = 0.18
                    else:
                        _apply_painterly_brush_finish(
                            m,
                            tint_spread=0.15,
                            bump_strength=0.22,
                            mode="architecture",
                        )
                elif kind == "train" and alpha >= 0.95:
                    src_ptr = m.as_pointer()
                    if src_ptr not in cloned_map:
                        m_copy = m.copy()
                        cloned_map[src_ptr] = m_copy
                    else:
                        m_copy = cloned_map[src_ptr]
                    slot.material = m_copy
                    if m_copy.as_pointer() not in processed_mats:
                        processed_mats.add(m_copy.as_pointer())
                        bsdf_c = next((n for n in m_copy.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                        if bsdf_c is not None:
                            metallic = bsdf_c.inputs["Metallic"].default_value
                            if metallic < 0.25:
                                if livery_spec is not None:
                                    if vehicle_index <= 1 and any(m.name.startswith(p) for p in loco_prefixes):
                                        col = hex_rgba(livery_spec["loco"])
                                        if "Dark" in m.name:
                                            col = (col[0] * 0.45, col[1] * 0.45, col[2] * 0.45, 1.0)
                                        bsdf_c.inputs["Base Color"].default_value = col
                                    elif vehicle_index >= 2 and any(k in m.name for k in coach_body_keys):
                                        coaches = livery_spec["coaches"]
                                        c_hex = coaches[(vehicle_index - 2) % len(coaches)]
                                        bsdf_c.inputs["Base Color"].default_value = hex_rgba(c_hex)
                                _apply_weathered_enamel_wear(m_copy, scale_rgb=0.80 if livery_spec else 0.78)
                            else:
                                bsdf_c.inputs["Roughness"].default_value = max(
                                    0.50, min(0.68, bsdf_c.inputs["Roughness"].default_value)
                                )
