"""Hair-only lights for the studio portrait in native Unreal centimetres."""

import unreal

import review_studio_groom as groom

SHARED = (
    "RectLight_Key",
    "RectLight_Fill",
    "RectLight_HairSoft",
    "PointLight_DeskLamp",
)
# Position, aim, emitter dimensions and cutoff distance in UE centimetres.
# The spot uses source and soft-source radii for its two dimensions.
SOURCES = {
    "top": ((-40, -15, 222), (5, 0, 150), 72, 32, 240),
    "shoulder_left": ((-21, 31, 124), (6, 7, 128), 13, 24, 63),
    "shoulder_right": ((-22, -24, 125), (5, -7, 128), 14, 26, 61),
    "neck_bounce": ((23, 29, 117), (8, 7, 130), 23, 30, 48),
    "temple": ((26, 39, 147), (8, 7, 145), 26, 22, 54),
    "frontal_bounce": ((65, -18, 151), (12, -1, 149), 43, 31, 94),
    "upper_left": ((-4, 17, 182), (10.9, 5.6, 151.75), 1.15, 2.4, 90),
    "wisp_edge": ((-18, 27, 138), (10.5, 12.5, 127.8), 0.55, 1.6, 68),
    "ear_fill": ((-2.5, 20.3, 129.8), (7.8, 9.1, 142.5), 3, 5, 37),
    "crest_return": ((15, -13, 153), (14.7, -2.15, 150.16), 2, 3.5, 24),
}
LABELS = {k: "RectLight_StudioLook_" + k for k in SOURCES}
LABELS["upper_left"] = "SpotLight_StudioLook_upper_left"
LABELS["wisp_edge"] = "SpotLight_StudioLook_wispEdge"
LABELS["ear_fill"] = "SpotLight_StudioLook_earFill"
LABELS["crest_return"] = "SpotLight_StudioLook_crestReturn"
UPPER_LEFT_CONES = (1.5, 7.5)
SPOT_CONES = {"upper_left": UPPER_LEFT_CONES, "wisp_edge": (1.8, 7.0),
              "ear_fill": (9.0, 19.5), "crest_return": (3.4, 9.5)}

FORELOCK43 = {
    "powers_cd": {
        "top": 2.10,
        "shoulder_left": 0.018,
        "shoulder_right": 0.031,
        "neck_bounce": 0.022,
        "temple": 0.16,
    },
    "rim_cd": 1.55,
    "front_cd": 2.35,
    "parameters": {
        "hairMelanin": 0.777,
        "HairRoughness": 0.488,
        "Roughness": 0.488,
        "RoughnessOverall": 0.544,
        "RoughnessTRT": 0.49,
        "Spec0": 0.306,
        "Spec1": 0.35,
        "RIntensity": 0.148,
        "TRTIntensity": 0.042,
        "Desat": 0.46,
        "RoughnessVariation": 0.31,
        "Scraggle": 0.104,
        "MelaninVariationFine": 0.22,
        "MelaninVariationRough": 0.12,
    },
}


SWEEP49 = {
    "powers_cd": {
        "top": 5.30,
        "shoulder_left": 0.33,
        "shoulder_right": 0.198,
        "neck_bounce": 0.060,
        "temple": 0.78,
        "frontal_bounce": 0.89,
    },
    "rim_cd": 1.55,
    "front_cd": 0.88,
    "parameters": {
        **FORELOCK43["parameters"],
        "hairMelanin": 0.79,
        "HairRoughness": 0.538,
        "Roughness": 0.538,
        "RoughnessOverall": 0.575,
        "RoughnessTRT": 0.525,
        "RIntensity": 0.126,
        "Spec0": 0.265,
        "Spec1": 0.31,
        "RoughnessVariation": 0.33,
    },
}


SWEEP50 = {
    **SWEEP49,
    "powers_cd": {
        **SWEEP49["powers_cd"],
        "top": 2.279,
        "shoulder_left": 0.3729,
        "shoulder_right": 0.29106,
        "upper_left": 2.4,
    },
    "response": {
        "upper_left": (1.0, 0.83),
        "shoulder_left": (1.0, 0.32),
        "shoulder_right": (1.0, 0.30),
    },
}

LAYERS54 = {
    **SWEEP50,
    "sources": {
        "shoulder_left": ((43, 28, 136), (8, 7, 128), 22, 30, 67),
        "shoulder_right": ((40, -27, 137), (9, -8, 127), 23, 32, 66),
    },
    "powers_cd": {**SWEEP50["powers_cd"], "shoulder_left": 6.3, "shoulder_right": 9.4},
    "response": {
        "shoulder_left": (1.0, 0.085),
        "shoulder_right": (1.0, 0.084),
        "upper_left": (1.0, 0.75),
    },
}


CROSS57 = {
    **LAYERS54,
    "parameters": {
        **LAYERS54["parameters"],
        "HairRoughness": 0.62,
        "Roughness": 0.62,
        "RoughnessOverall": 0.63,
        "RoughnessTRT": 0.566,
        "Rwidth": 0.072,
        "TRTwidth": 0.063,
        "RIntensity": 0.119,
        "Spec0": 0.252,
        "Spec1": 0.283,
        "hairMelanin": 0.742,
        "RoughnessVariation": 0.255,
        "MelaninVariationRough": 0.139,
        "MelaninVariationFine": 0.19,
    },
}


WISPS59 = {
    **CROSS57,
    "powers_cd": {**CROSS57["powers_cd"], "wisp_edge": 0.34},
    "response": {**CROSS57["response"], "wisp_edge": (1.0, 0.90)},
    "portrait_strand_depth": True,
}

CROWN_FOLDS63 = {
    **WISPS59,
    "sources": {
        **WISPS59["sources"],
        "upper_left": ((37, 14, 164), (11.1, 4.4, 150.9), 2.5, 4.5, 90),
        "top": ((10.2, -1.1, 158), (10.7, 0.4, 152.5), 4, 3, 8.6),
        "temple": ((6.8, 13.4, 142.4), (6.3, 8.7, 142.4), 3.6, 3.3, 8),
    },
    "powers_cd": {**WISPS59["powers_cd"], "upper_left": 11.4, "top": 0.25, "temple": 0.135},
    "response": {**WISPS59["response"], "upper_left": (1.0, 0.72), "top": (1.0, 0.86), "temple": (1.0, 0.18)},
    "spot_settings": {"upper_left": ((2.8, 6.4), (0.68, 0.78, 1.0))},
    "parameters": {
        **WISPS59["parameters"],
        "hairMelanin": 0.788,
        "TipMelanin": 0.742,
        "TipFadeStart": 0.22,
        "TipFadeEnd": 0.69,
        "HairRoughness": 0.50,
        "Roughness": 0.50,
        "RoughnessOverall": 0.54,
        "RoughnessTRT": 0.49,
        "Rwidth": 0.060,
        "TRTwidth": 0.053,
        "RoughnessVariation": 0.23,
    },
}


EAR_SWEEP65 = {
    **CROWN_FOLDS63,
    "sources": {
        **CROWN_FOLDS63["sources"],
        "top": ((10, -1.2, 158.1), (10.7, 0.4, 152.5), 5.6, 2.8, 8.85),
    },
    "powers_cd": {
        **CROWN_FOLDS63["powers_cd"], "temple": 0.0, "ear_fill": 0.30, "top": 0.262, "wisp_edge": 0.40,
    },
    "response": {
        **CROWN_FOLDS63["response"], "ear_fill": (1.0, 0.49), "top": (1.0, 0.84),
    },
    "spot_settings": {
        **CROWN_FOLDS63["spot_settings"], "wisp_edge": ((2.45, 9.5), (0.88, 0.94, 1.0)),
    },
    "parameters": {
        **CROWN_FOLDS63["parameters"], "HairRoughness": 0.573, "Roughness": 0.573,
        "TipMelanin": 0.735, "Scraggle": 0.06, "RoughnessVariation": 0.155,
    },
}


CREST69 = {
    **EAR_SWEEP65,
    "sources": {
        **EAR_SWEEP65["sources"],
        "top": ((8.7, 1.85, 163.15), (10.55, 1.7, 152.5), 6.5, 13.1, 16.1),
    },
    "powers_cd": {**EAR_SWEEP65["powers_cd"], "top": 0.55, "crest_return": 0.64},
    "response": {**EAR_SWEEP65["response"], "top": (1.0, 0.72), "crest_return": (1.0, 0.70)},
    "spot_settings": {
        **EAR_SWEEP65["spot_settings"],
        "crest_return": (SPOT_CONES["crest_return"], (0.81, 0.85, 1.0)),
    },
}


UNDERLOCK70 = {
    **CREST69,
    "blend_strand_background_depth": True,
    "sources": {
        **CREST69["sources"],
        "crest_return": ((15.45, -26, 156.4), (14.1, -2.5, 149.85), 3.5, 6.6, 41),
    },
    "powers_cd": {**CREST69["powers_cd"], "crest_return": 2.2},
    "response": {**CREST69["response"], "crest_return": (1.0, 0.68)},
    "spot_settings": {**CREST69["spot_settings"], "crest_return": ((5.4, 12.3), (0.81, 0.85, 1.0))},
}


def actor_or_none(label):
    return next(
        (
            a
            for a in groom.ACTORS.get_all_level_actors()
            if a.get_actor_label() == label
        ),
        None,
    )


def add_light(kind, source=None, spot_settings=None):
    label = LABELS[kind]
    actor = actor_or_none(label)
    loc, aim, width, height, radius = source or SOURCES[kind]
    position = unreal.Vector(*loc)
    rotation = unreal.MathLibrary.find_look_at_rotation(position, unreal.Vector(*aim))
    if actor is None:
        actor = groom.ACTORS.spawn_actor_from_class(
            unreal.SpotLight if kind in SPOT_CONES else unreal.RectLight,
            position,
            rotation,
        )
        actor.set_actor_label(label)
    item = actor.get_component_by_class(unreal.LightComponent)
    actor.modify()
    item.modify()
    item.set_mobility(unreal.ComponentMobility.MOVABLE)
    actor.set_actor_location_and_rotation(position, rotation, False, True)
    item.set_lighting_channels(False, True, False)
    if kind == "ear_fill":
        item.set_cast_shadows(False)
    if kind in SPOT_CONES:
        inner, outer = spot_settings[0] if spot_settings else SPOT_CONES[kind]
        item.set_outer_cone_angle(outer)
        item.set_inner_cone_angle(inner)
        item.set_source_radius(width)
        item.set_soft_source_radius(height)
    else:
        item.set_source_width(width)
        item.set_source_height(height)
    item.set_attenuation_radius(radius)
    item.set_editor_property("intensity_units", unreal.LightUnits.CANDELAS)
    color = {
        "frontal_bounce": (0.85, 0.90, 1.0),
        "upper_left": (0.79, 0.86, 1.0),
        "wisp_edge": (0.88, 0.94, 1.0),
    }.get(kind, (0.77, 0.87, 1.0))
    item.set_light_color(unreal.LinearColor(*(spot_settings[1] if spot_settings else color), 1), False)
    item.set_indirect_lighting_intensity(0)
    return item


def set_rig(rim_cd, front_cd, powers, response=None, sources=None, spot_settings=None):
    for label in SHARED:
        comp = groom.actor(label).get_component_by_class(unreal.LightComponent)
        comp.modify()
        comp.set_lighting_channels(True, True, comp.lighting_channels.channel2)
    source = groom.actor("RectLight_Rim")
    rim = actor_or_none("RectLight_StudioLook_rim")
    if rim is None:
        rim = groom.ACTORS.duplicate_actor(
            source, groom.EDITOR.get_editor_world(), unreal.Vector(0, 0, 0)
        )
        rim.set_actor_label("RectLight_StudioLook_rim")
    comp = rim.get_component_by_class(unreal.RectLightComponent)
    rim.modify()
    comp.modify()
    comp.set_lighting_channels(False, True, False)
    comp.set_visibility(True)
    comp.set_indirect_lighting_intensity(0)
    comp.set_intensity(rim_cd)
    crown = groom.actor("RectLight_CrownReflection").get_component_by_class(
        unreal.RectLightComponent
    )
    crown.modify()
    crown.set_intensity(front_cd)
    for kind in SOURCES:
        value = powers.get(kind, 0)
        if not value and actor_or_none(LABELS[kind]) is None:
            continue
        lamp = add_light(kind, (sources or {}).get(kind), (spot_settings or {}).get(kind))
        lamp.set_intensity(value)
        lamp.set_visibility(value > 0)
        diffuse, specular = (response or {}).get(kind, (1.0, 1.0))
        lamp.set_diffuse_scale(diffuse)
        lamp.set_specular_scale(specular)


def set_portrait_strand_depth(enabled, blend_strand_background_depth=False):
    actor = actor_or_none("CineCamera_BioFrame85mm")
    if actor is None:
        return
    lens = actor.get_cine_camera_component()
    tags = list(lens.component_tags)
    prefix = "StudioPriorPortraitHairDepth_"
    saved = next((t for t in tags if str(t).startswith(prefix)), None)
    if not enabled and saved is None:
        return
    actor.modify()
    lens.modify()
    pp = lens.post_process_settings
    if enabled:
        if saved is None:
            flags = f"{int(pp.override_depth_of_field_use_hair_depth)}{int(pp.depth_of_field_use_hair_depth)}"
            tags.append(unreal.Name(prefix + flags))
        # UE 5.8 blends the background depth into partially covered hair pixels
        # when this pass is enabled. Dense strands keep their own focus.
        pp.override_depth_of_field_use_hair_depth = True
        pp.depth_of_field_use_hair_depth = blend_strand_background_depth
    else:
        prior = str(saved)[len(prefix) :]
        pp.override_depth_of_field_use_hair_depth = prior[0] == "1"
        pp.depth_of_field_use_hair_depth = prior[1] == "1"
        tags.remove(saved)
    lens.post_process_settings = pp
    lens.component_tags = tags


def apply(
    hair,
    material,
    powers,
    rim_cd,
    front_cd,
    response=None,
    sources=None,
    portrait_strand_depth=False,
    spot_settings=None,
    blend_strand_background_depth=False,
):
    hair.modify()
    hair.set_lighting_channels(False, True, False)
    set_rig(rim_cd, front_cd, powers, response, sources, spot_settings)
    set_portrait_strand_depth(portrait_strand_depth, blend_strand_background_depth)
    for slot in range(hair.get_num_materials()):
        hair.set_material(slot, material)
    return material


def apply_profile(hair, material, profile, cast_shadow):
    hair.modify()
    hair.set_cast_shadow(cast_shadow)
    return apply(
        hair,
        material,
        profile["powers_cd"],
        profile["rim_cd"],
        profile["front_cd"],
        profile.get("response"),
        profile.get("sources"),
        profile.get("portrait_strand_depth", False),
        profile.get("spot_settings"),
        blend_strand_background_depth=profile.get("blend_strand_background_depth", False),
    )


def apply_forelock43(hair, material):
    return apply_profile(hair, material, FORELOCK43, False)


def apply_sweep49(hair, material):
    return apply_profile(hair, material, SWEEP49, True)


def apply_sweep50(hair, material):
    return apply_profile(hair, material, SWEEP50, True)


def apply_layers54(hair, material):
    return apply_profile(hair, material, LAYERS54, True)


def apply_cross57(hair, material):
    return apply_profile(hair, material, CROSS57, True)


def apply_wisps59(hair, material):
    return apply_profile(hair, material, WISPS59, True)


def apply_crown_folds63(hair, material):
    return apply_profile(hair, material, CROWN_FOLDS63, True)


def apply_ear_sweep65(hair, material):
    return apply_profile(hair, material, EAR_SWEEP65, True)


def apply_crest69(hair, material):
    return apply_profile(hair, material, CREST69, True)


def apply_underlock70(hair, material):
    return apply_profile(hair, material, UNDERLOCK70, True)


def restore_room_channels():
    set_portrait_strand_depth(False)
    rim = actor_or_none("RectLight_StudioLook_rim")
    if rim is None:
        return
    for source in [rim, *(actor_or_none(label) for label in LABELS.values())]:
        if source:
            component = source.get_component_by_class(unreal.LightComponent)
            component.modify()
            component.set_visibility(False)
    for label in SHARED:
        component = groom.actor(label).get_component_by_class(unreal.LightComponent)
        component.modify()
        component.set_lighting_channels(
            True, False, component.lighting_channels.channel2
        )
