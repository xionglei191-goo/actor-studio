"""Build the portrait tongue's aperture-dependent light attenuation."""

import unreal as ue

EDIT = ue.MaterialEditingLibrary
ROOT = "/Game/BioHuman/Mouth/PortraitTongue/Profile/M_teeth_unified"
UPPER = "OralUpperCenter"
LOWER = "OralLowerCenter"
STRENGTH = "OralLightFalloff"
LABEL = "Tongue light through lip aperture"
DEFAULT_STRENGTH = 0.55
CODE = """
float sep = length(Upper - Lower);
if (sep < 0.05 || Strength < 0.001) return 1.0;
// Mouth dimensions and positions are in centimetres. The mouth center
// joints are inside the lips, separated by ~1.4 cm at neutral contact.
float3 center = 0.5 * (Upper + Lower);
float d = length(P - center);
float gap = clamp(sep - 1.34, 0.0, 1.8);
float radius2 = 0.25 + 1.24 * gap;
float room = radius2 / (radius2 + d*d);
float shade = clamp(0.025 + 0.94 * room, 0.04, 1.0);
return lerp(1.0, pow(shade, max(0.0, Strength)), smoothstep(0.10, 0.90, Mask));
"""


def connect(src, output, dst, name):
    if not EDIT.connect_material_expressions(src, output, dst, name):
        raise ValueError((src, output, dst, name))


def bind(mat):
    if mat.get_path_name().split(".")[0] != ROOT:
        raise ValueError("Expected the portrait tongue master material")
    expr = EDIT.get_material_expressions(mat)
    reroutes = {
        str(n.get_editor_property("name")): n
        for n in expr
        if isinstance(n, ue.MaterialExpressionNamedRerouteDeclaration)
    }

    def source(name):
        dest = reroutes[name]
        (node,) = EDIT.get_inputs_for_material_expression(mat, dest)
        return node, EDIT.get_input_node_output_name_for_material_expression(dest, node)

    def node(cls, x, y):
        return EDIT.create_material_expression(mat, cls, x, y)

    existing = [
        n
        for n in expr
        if isinstance(n, ue.MaterialExpressionCustom)
        and str(n.get_editor_property("description")) == LABEL
    ]
    if existing:
        (field,) = existing
        (gain,) = [
            n
            for n in expr
            if isinstance(n, ue.MaterialExpressionScalarParameter)
            and str(n.get_editor_property("parameter_name")) == STRENGTH
        ]
        if (
            field.get_editor_property("code") == CODE
            and abs(gain.get_editor_property("default_value") - DEFAULT_STRENGTH)
            < 1.0e-6
        ):
            return False
        gain.set_editor_property("default_value", DEFAULT_STRENGTH)
        field.set_editor_property("code", CODE)
    else:
        mask = source("Tongue Mask")
        inputs = {
            "Mask": mask,
            "P": (node(ue.MaterialExpressionWorldPosition, 11800, -3440), ""),
        }
        for i, (label, param) in enumerate((("Upper", UPPER), ("Lower", LOWER))):
            vector = node(ue.MaterialExpressionVectorParameter, 11800, -3180 + i * 220)
            vector.set_editor_property("parameter_name", param)
            vector.set_editor_property("default_value", ue.LinearColor(0, 0, 0, 0))
            inputs[label] = (vector, "")
        gain = node(ue.MaterialExpressionScalarParameter, 11800, -2700)
        gain.set_editor_property("parameter_name", STRENGTH)
        gain.set_editor_property("default_value", DEFAULT_STRENGTH)
        inputs["Strength"] = (gain, "")
        pins = []
        for name in inputs:
            pin = ue.CustomInput()
            pin.set_editor_property("input_name", name)
            pins.append(pin)
        field = node(ue.MaterialExpressionCustom, 12200, -3400)
        field.set_editor_property("description", LABEL)
        field.set_editor_property("inputs", pins)
        field.set_editor_property(
            "output_type", ue.CustomMaterialOutputType.CMOT_FLOAT1
        )
        field.set_editor_property("code", CODE)
        for name, (src, output) in inputs.items():
            connect(src, output, field, name)
        for i, key in enumerate(("Basecolor Post Bake", "Specular Post Bake")):
            src, output = source(key)
            mult = node(ue.MaterialExpressionMultiply, 12650, -3400 + 520 * i)
            connect(src, output, mult, "A")
            connect(field, "", mult, "B")
            connect(mult, "", reroutes[key], "")
    EDIT.recompile_material(mat)

    return True


def apply_to_host():
    material = ue.EditorAssetLibrary.load_asset(ROOT)
    if not material:
        raise RuntimeError("Missing portrait tongue master material")
    if bind(material) and not ue.EditorAssetLibrary.save_loaded_asset(material, False):
        raise RuntimeError("Could not save tongue lighting")


if __name__ == "__main__":
    apply_to_host()
