"""Add root-to-tip pigment to a studio-owned copy of the MetaHuman strand shader."""

import unreal
import review_studio_groom as groom

LIB = unreal.MaterialEditingLibrary
PARENT = groom.CUSTOM + "/MI_StudioFineHair75"
BASE_SHADER = "/Game/BioHuman/MetaHumans/Common/Materials/M_hair_v4"
MASTER = "M_StudioRootTipHair"


def pigment_inputs(material):
    root = LIB.get_material_property_input_node(
        material, unreal.MaterialProperty.MP_MATERIAL_ATTRIBUTES
    )
    stack, visited, result = [root], set(), []
    while stack:
        node = stack.pop()
        if not node or node.get_name() in visited:
            continue
        visited.add(node.get_name())
        children = LIB.get_inputs_for_material_expression(material, node)
        stack.extend(children)
        if isinstance(node, unreal.MaterialExpressionMaterialFunctionCall):
            pins = LIB.get_material_expression_input_names(node)
            for pin, child in zip(pins, children):
                if str(pin) == "hairMelanin":
                    result.append((node, str(pin), child))
    return result


def verify_graph(material):
    inputs = pigment_inputs(material)
    assert len(inputs) == 2
    functions = {
        n.get_editor_property("material_function").get_name() for n, _, _ in inputs
    }
    blend = inputs[0][2]
    assert len(functions) == 2 and all(child == blend for _, _, child in inputs)
    assert isinstance(blend, unreal.MaterialExpressionLinearInterpolate)
    base, tip, ramp = LIB.get_inputs_for_material_expression(material, blend)
    assert (
        str(base.get_editor_property("parameter_name")) == "hairMelanin"
        and str(tip.get_editor_property("parameter_name")) == "TipMelanin"
    )
    assert isinstance(ramp, unreal.MaterialExpressionSmoothStep)
    lo, hi, attr = LIB.get_inputs_for_material_expression(material, ramp)
    assert (
        str(lo.get_editor_property("parameter_name")) == "TipFadeStart"
        and str(hi.get_editor_property("parameter_name")) == "TipFadeEnd"
    )
    assert isinstance(attr, unreal.MaterialExpressionHairAttributes)
    return sorted(functions)


def master(review):
    path = groom.CUSTOM + ("/Review/" if review else "/") + MASTER
    if groom.ASSETS.does_asset_exist(path):
        result = groom.ASSETS.load_asset(path)
        verify_graph(result)
        return result
    if not review:
        source = master(True)
        result = groom.ASSETS.duplicate_asset(source.get_path_name(), path)
        assert result and groom.ASSETS.save_loaded_asset(result, False)
        verify_graph(result)
        return result
    base = groom.ASSETS.load_asset(BASE_SHADER)
    if not base:
        raise ValueError(f"Missing MetaHuman strand shader {BASE_SHADER}")
    result = groom.ASSETS.duplicate_asset(base.get_path_name(), path)
    assert result and result != base
    inputs = pigment_inputs(result)
    assert len(inputs) == 2
    root = inputs[0][2]
    assert isinstance(root, unreal.MaterialExpressionScalarParameter)
    assert all(child == root for _, _, child in inputs)
    x, y = LIB.get_material_expression_node_position(root)

    def expression(kind, dx, dy):
        return LIB.create_material_expression(result, kind, x + dx, y + dy)

    def scalar(name, value, dy):
        node = expression(unreal.MaterialExpressionScalarParameter, 0, dy)
        node.set_editor_property("parameter_name", name)
        node.set_editor_property("default_value", value)
        return node

    tip = scalar("TipMelanin", 0.742, 170)
    lo = scalar("TipFadeStart", 0.32, 360)
    hi = scalar("TipFadeEnd", 0.72, 510)
    attr = expression(unreal.MaterialExpressionHairAttributes, -30, 690)
    ramp = expression(unreal.MaterialExpressionSmoothStep, 295, 455)
    blend = expression(unreal.MaterialExpressionLinearInterpolate, 540, 160)
    for a, output, b, pin in (
        (lo, "", ramp, "Min"),
        (hi, "", ramp, "Max"),
        (attr, "U", ramp, "Value"),
        (root, "", blend, "A"),
        (tip, "", blend, "B"),
        (ramp, "", blend, "Alpha"),
    ):
        if not LIB.connect_material_expressions(a, output, b, pin):
            raise RuntimeError(
                f"Could not connect {a.get_name()} to {b.get_name()}.{pin}"
            )
    for consumer, pin, _ in inputs:
        assert LIB.connect_material_expressions(blend, "", consumer, pin)
    LIB.recompile_material(result)
    verify_graph(result)
    assert groom.ASSETS.save_loaded_asset(result, False)
    return result


def instance(name, changes, review=True):
    directory = groom.CUSTOM + ("/Review/" if review else "/")
    path = directory + "MI_" + name
    mat = (
        groom.ASSETS.load_asset(path)
        if groom.ASSETS.does_asset_exist(path)
        else groom.ASSETS.duplicate_asset(PARENT, path)
    )
    parent = master(review)
    if mat.parent != parent:
        LIB.set_material_instance_parent(mat, parent)
    supported = set(map(str, LIB.get_scalar_parameter_names(mat)))
    assert set(changes) <= supported
    for param, value in changes.items():
        LIB.set_material_instance_scalar_parameter_value(mat, param, value)
    LIB.update_material_instance(mat)
    assert all(
        abs(LIB.get_material_instance_scalar_parameter_value(mat, k) - v) < 1e-5
        for k, v in changes.items()
    )
    assert groom.ASSETS.save_loaded_asset(mat, False)
    return mat
