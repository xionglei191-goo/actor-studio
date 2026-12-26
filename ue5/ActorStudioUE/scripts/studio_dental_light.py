"""Aperture-dependent occlusion for both dental arches of the portrait host."""

import unreal as ue

EDIT = ue.MaterialEditingLibrary
ROOT = "/Game/BioHuman/Mouth/PortraitTongue/Profile/M_teeth_unified"
FIELD = "/Game/BioHuman/Teeth/DentalArch/T_LowerArchVector"
STRENGTH = "PosteriorLightStrength"
DEFAULT = 1.0
LATERAL = "LateralLightStrength"
LATERAL_DEFAULT = 1.00
APERTURE = "EnamelApertureStrength"
APERTURE_DEFAULT = 1.00
# Keep the serialized node name for both earlier versions of the graph.
LABEL = "Lower side teeth through lip aperture"

# Coordinates are in world centimetres after RigLogic. The first mask is enamel,
# the second the same lower-arch support used by the host's displacement field.
CODE = """
float width = length(LeftCorner - RightCorner);
float separation = length(Upper - Lower);
if (Strength <= 0.0 || width < 1.0 || width > 9.0 || separation < 0.05)
    return float3(1,1,1);
float3 across = (LeftCorner - RightCorner) / width;
float3 forward = Lower - Arch;
forward -= across * dot(across, forward);
float basis = length(forward);
if (basis < 0.5 || basis > 6.0)
    return float3(1,1,1);
forward /= basis;
float3 center = (Upper + Lower) * 0.5;
float lateral = dot(P - center, across);
float3 corner = lateral > 0.0 ? LeftCorner : RightCorner;
float reach = max(abs(dot(corner - center, across)), 0.5);
float fraction = saturate(abs(lateral) / reach);
float3 portal = lerp(center, corner, fraction * fraction);
float recess = max(0.0, dot(portal - P, forward));
float side = smoothstep(0.34, 0.79, fraction);
float depth = smoothstep(0.32, 1.56, recess);
float area = smoothstep(0.08, 0.76, LowerMask) * smoothstep(0.12, 0.85, Enamel);
// A narrow smile gives a deeper shadow than the same width on an open vowel.
// Never black out a crown. Leave some diffuse and warm indirect light.
float opening = smoothstep(0.44, 1.32, separation - 1.34);
float exposure = lerp(0.073, 0.315, opening);
float coverage = area * saturate(0.34 * side + 0.66 * depth);
float factor = pow(lerp(1.0, exposure, coverage), clamp(Strength, 0.0, 2.0));
// The lower displacement mask fades in only behind the incisors. The lip
// corners also shade the upper arch. Estimate the solid angle of the local
// opening from the same finalized pose, independent of camera position.
// Use both distances so pursing alone cannot dim a central incisor.
float band = smoothstep(0.80, 1.68, abs(lateral)) * smoothstep(0.23, 0.55, fraction);
float gap = clamp(separation - 1.34, 0.0, 1.8);
float height = gap * (1.0 - fraction * fraction);
float radius = 0.16 + min(0.41 * height, max(0.0, reach - abs(lateral)));
float blocked = (recess * recess) / (recess * recess + radius * radius);
// A visible canine still receives fill light. The rear of the arch sees
// less of the room and should not form a flat grey patch on a turned head.
float loss = lerp(0.56, 0.82, smoothstep(0.67, 2.0, recess));
float shadow = saturate(Lateral * loss * band * blocked) *
               smoothstep(0.12, 0.85, Enamel) * saturate(Strength);
// Keep existing deep shadows from being counted twice. Retain indirect
// light on the sides of both arches even at full occlusion.
factor *= 1.0 - min(0.87, shadow) * (0.37 + 0.63 * factor);
// Cosine-weighted view of a long slit from each point on the enamel.
// Unlike an ambient scale on the entire set of teeth, this softens the part
// tucked under the lip even when the incisal edge is still in the light.
// Across and forward are orthonormal. A reversal of their cross product
// only exchanges the two limits of the symmetric integral.
float vertical = dot(P - portal, cross(forward, across));
float inset = max(0.24, recess - 0.25);
float2 edges = 0.5 * height + float2(vertical, -vertical);
float2 sine = edges * rsqrt(edges * edges + inset * inset);
float visible = saturate(0.5 * (sine.x + sine.y));
float indirect = 0.355;
float fill = lerp(indirect, 1.0, visible);
float weight = smoothstep(0.12, 0.85, Enamel) * smoothstep(0.0, 0.3, recess)
             * saturate(Strength) * clamp(Aperture, 0.0, 1.45);
// Existing deep occlusion already includes indirect light. Limit the new
// loss to enamel that is still brighter than the estimated aperture fill.
factor -= min(0.78 * factor, max(0.0, factor - fill) * weight);
return lerp(float3(1,1,1), float3(1.0, 0.965, 0.955), 1.0 - factor) *
       float3(factor + 0.065 * (1.0 - factor), factor, factor);
"""


def bind(mat):
    """Insert the optical factor once, downstream of the existing tongue field."""
    if mat.get_path_name().split(".")[0] != ROOT:
        raise ValueError("Unexpected portrait material")
    nodes = EDIT.get_material_expressions(mat)

    def param(n):
        return str(n.get_editor_property("parameter_name"))

    def create(cls, x, y):
        return EDIT.create_material_expression(mat, cls, x, y)

    def connect(src, channel, target, pin):
        if not EDIT.connect_material_expressions(src, channel, target, pin):
            raise RuntimeError((src, channel, target, pin))

    reroutes = {
        str(n.get_editor_property("name")): n
        for n in nodes
        if isinstance(n, ue.MaterialExpressionNamedRerouteDeclaration)
    }

    def source(key):
        dest = reroutes[key]
        (n,) = EDIT.get_inputs_for_material_expression(mat, dest)
        return n, EDIT.get_input_node_output_name_for_material_expression(dest, n)

    def scalar_control(name, value, y):
        control = create(ue.MaterialExpressionScalarParameter, 11800, y)
        control.set_editor_property("parameter_name", name)
        control.set_editor_property("default_value", value)
        return control

    extra = {
        "Lateral": (LATERAL, LATERAL_DEFAULT, -4100),
        "Aperture": (APERTURE, APERTURE_DEFAULT, -3890),
    }
    controls = {
        label: [
            n for n in nodes
            if isinstance(n, ue.MaterialExpressionScalarParameter) and param(n) == key
        ]
        for label, (key, _, _) in extra.items()
    }
    existing = [
        n for n in nodes if isinstance(n, ue.MaterialExpressionCustom)
        and str(n.get_editor_property("description")) == LABEL
    ]
    if existing:
        (field,) = existing
        (strength,) = [
            n for n in nodes
            if isinstance(n, ue.MaterialExpressionScalarParameter) and param(n) == STRENGTH
        ]

        def inputs(n):
            return EDIT.get_inputs_for_material_expression(mat, n)

        pins = list(field.get_editor_property("inputs"))
        names = [str(p.get_editor_property("input_name")) for p in pins]
        expected = ["Enamel", "LowerMask", "P", "Upper", "Lower", "LeftCorner", "RightCorner", "Arch", "Strength"]
        complete = expected + list(extra)
        if len(names) < len(expected) or names != complete[:len(names)]:
            raise RuntimeError("Unexpected dental light inputs")
        for name, matches in controls.items():
            if len(matches) != int(name in names) or (matches and matches[0] not in inputs(field)):
                raise RuntimeError("Unexpected dental light control " + name)

        color, _ = source("Basecolor Post Bake")
        specular, _ = source("Specular Post Bake")
        if (
            strength not in inputs(field)
            or len(inputs(field)) != len(pins)
            or field not in inputs(color)
            or not any(
                isinstance(n, ue.MaterialExpressionComponentMask) and field in inputs(n)
                for n in inputs(specular)
            )
        ):
            raise RuntimeError("Expected connected dental lighting on color and specular")
        missing = complete[len(names):]
        if missing:
            previous = list(inputs(field))
            for name in missing:
                pin = ue.CustomInput()
                pin.set_editor_property("input_name", name)
                pins.append(pin)
            field.set_editor_property("inputs", pins)
            for name in missing:
                node = scalar_control(*extra[name])
                controls[name].append(node)
                connect(node, "", field, name)
            attached = inputs(field)
            if len(attached) != len(complete) or any(
                n not in attached for n in previous + [v[0] for v in controls.values()]
            ):
                raise RuntimeError("Lost existing dental connections during upgrade")
        defaults = [(strength, DEFAULT)] + [
            (controls[name][0], spec[1]) for name, spec in extra.items()
        ]
        if (
            not missing and field.get_editor_property("code") == CODE
            and all(abs(n.get_editor_property("default_value") - v) < 1e-6 for n, v in defaults)
        ):
            return False
        for n, value in defaults:
            n.set_editor_property("default_value", value)
        field.set_editor_property("code", CODE)
    else:
        if any(controls.values()):
            raise RuntimeError("Unbound dental light control")
        # Reuse existing samples. No additional texture or UV set is needed.
        (arch,) = [
            n for n in nodes if isinstance(n, ue.MaterialExpressionTextureSample)
            and n.get_editor_property("texture")
            and n.get_editor_property("texture").get_path_name().split(".")[0] == FIELD
        ]
        ports = {
            "Enamel": source("Teeth Mask"),
            "LowerMask": (arch, "A"),
            "P": (create(ue.MaterialExpressionWorldPosition, 11800, -5250), ""),
        }
        for pin in ("Upper", "Lower"):
            (point,) = [
                n for n in nodes if isinstance(n, ue.MaterialExpressionVectorParameter)
                and param(n) == "Oral" + pin + "Center"
            ]
            ports[pin] = (point, "")
        for i, pin in enumerate(("LeftCorner", "RightCorner", "Arch")):
            point = create(ue.MaterialExpressionVectorParameter, 11800, -5030 + 230*i)
            point.set_editor_property("parameter_name", "Oral" + ("LowerArch" if pin == "Arch" else pin))
            point.set_editor_property("default_value", ue.LinearColor(0, 0, 0, 0))
            ports[pin] = (point, "")
        ports["Strength"] = (scalar_control(STRENGTH, DEFAULT, -4310), "")
        for name, spec in extra.items():
            ports[name] = (scalar_control(*spec), "")
        pins = []
        for name in ports:
            pin = ue.CustomInput()
            pin.set_editor_property("input_name", name)
            pins.append(pin)
        field = create(ue.MaterialExpressionCustom, 12200, -5110)
        field.set_editor_property("description", LABEL)
        field.set_editor_property("inputs", pins)
        field.set_editor_property("output_type", ue.CustomMaterialOutputType.CMOT_FLOAT3)
        field.set_editor_property("code", CODE)
        for name, (node, channel) in ports.items():
            connect(node, channel, field, name)
        scalar = create(ue.MaterialExpressionComponentMask, 12660, -4480)
        for channel in "rgba":
            scalar.set_editor_property(channel, channel == "g")
        connect(field, "", scalar, "")
        for idx, (key, factor) in enumerate((
            ("Basecolor Post Bake", field), ("Specular Post Bake", scalar)
        )):
            node, channel = source(key)
            mult = create(ue.MaterialExpressionMultiply, 13000, -5100 + idx*600)
            connect(node, channel, mult, "A")
            connect(factor, "", mult, "B")
            connect(mult, "", reroutes[key], "")
    EDIT.recompile_material(mat)
    return True


def apply_to_host():
    mat = ue.EditorAssetLibrary.load_asset(ROOT)
    if not mat:
        raise RuntimeError("Missing host material")
    if bind(mat) and not ue.EditorAssetLibrary.save_loaded_asset(mat, False):
        raise RuntimeError("Cannot save dental lighting")


if __name__ == "__main__":
    apply_to_host()
