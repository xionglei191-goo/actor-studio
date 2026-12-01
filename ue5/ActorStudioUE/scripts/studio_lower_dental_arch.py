"""Rebuild the portrait host's lower dental arch from its rest-pose displacement field."""

from pathlib import Path
import unreal

ASSETS = unreal.EditorAssetLibrary
EDITING = unreal.MaterialEditingLibrary
DESTINATION = "/Game/BioHuman/Teeth/DentalArch"
PORCELAIN_HOST = "/Game/BioHuman/Teeth/Portrait/MI_Teeth_Baked"
DROP_PARAMETER = "Posterior Drop cm"
MAX_DROP_CM = 0.125


def required(obj, label):
    if not obj:
        raise RuntimeError(label)
    return obj


def node(mat, cls, x, y):
    return required(EDITING.create_material_expression(mat, cls, x, y), str(cls))


def connect(source, output_name, target, input_name):
    if not EDITING.connect_material_expressions(source, output_name, target, input_name):
        raise RuntimeError(
            f"Cannot connect {source.get_name()}.{output_name} to "
            f"{target.get_name()}.{input_name}"
        )


def import_direction_field():
    path = (
        Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
        / "Staging/PortraitTeeth/T_LowerArchVector.png"
    )
    task = unreal.AssetImportTask()
    task.filename = str(path)
    task.destination_path = DESTINATION
    task.destination_name = "T_LowerArchVector"
    task.automated = True
    task.replace_existing = True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    t = required(ASSETS.load_asset(DESTINATION + "/T_LowerArchVector"), str(path))
    for k, v in dict(
        compression_settings=unreal.TextureCompressionSettings.TC_VECTOR_DISPLACEMENTMAP,
        srgb=False,
        never_stream=True,
        mip_gen_settings=unreal.TextureMipGenSettings.TMGS_NO_MIPMAPS,
        filter=unreal.TextureFilter.TF_BILINEAR,
    ).items():
        t.set_editor_property(k, v)
    required(ASSETS.save_loaded_asset(t, False), "Save lower-arch field")
    return t


def connect_displacement(mat, field):
    depth_parameters = [
        n
        for n in EDITING.get_material_expressions(mat)
        if isinstance(n, unreal.MaterialExpressionScalarParameter)
        and str(n.get_editor_property("parameter_name")) == DROP_PARAMETER
    ]
    if depth_parameters:
        if len(depth_parameters) != 1:
            raise RuntimeError("More than one posterior adjustment")
        depth_parameters[0].set_editor_property("default_value", MAX_DROP_CM)
        return
    # RGB is rest-pose downward in the skinned tangent frame. Alpha isolates lower dental vertices.
    sample = node(mat, unreal.MaterialExpressionTextureSample, -1380, 1280)
    sample.set_editor_property("texture", field)
    sample.set_editor_property(
        "sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR
    )
    sample.set_editor_property(
        "mip_value_mode", unreal.TextureMipValueMode.TMVM_MIP_LEVEL
    )
    sample.set_editor_property("const_mip_value", 0)
    depth = node(mat, unreal.MaterialExpressionScalarParameter, -1380, 1540)
    depth.set_editor_property("parameter_name", DROP_PARAMETER)
    depth.set_editor_property("default_value", MAX_DROP_CM)
    half = node(mat, unreal.MaterialExpressionSubtract, -1050, 1260)
    half.set_editor_property("const_b", 0.5)
    connect(sample, "RGB", half, "A")
    signed = node(mat, unreal.MaterialExpressionAdd, -830, 1240)
    connect(half, "", signed, "A")
    connect(half, "", signed, "B")
    skin = node(mat, unreal.MaterialExpressionTransform, -660, 1240)
    connect(signed, "", skin, "")
    skinned_dir = node(mat, unreal.MaterialExpressionNormalize, -470, 1240)
    connect(skin, "", skinned_dir, "")
    rest = node(mat, unreal.MaterialExpressionConstant3Vector, -870, 1640)
    rest.set_editor_property("constant", unreal.LinearColor(0.0, 0.0, -1.0, 1.0))
    down = node(mat, unreal.MaterialExpressionTransform, -640, 1660)
    down.set_editor_property(
        "transform_source_type",
        unreal.MaterialVectorCoordTransformSource.TRANSFORMSOURCE_LOCAL,
    )
    connect(rest, "", down, "")
    # Folded or shared UVs can disagree about the surface tangent. Fade those samples
    # towards component down so a grazing surface cannot turn the displacement upwards.
    alignment = node(mat, unreal.MaterialExpressionDotProduct, -280, 1530)
    connect(down, "", alignment, "A")
    connect(skinned_dir, "", alignment, "B")
    trust = node(mat, unreal.MaterialExpressionSmoothStep, -80, 1530)
    trust.set_editor_property("const_min", 0.70)
    trust.set_editor_property("const_max", 0.97)
    connect(alignment, "", trust, "Value")
    blend = node(mat, unreal.MaterialExpressionLinearInterpolate, 130, 1400)
    connect(down, "", blend, "A")
    connect(skinned_dir, "", blend, "B")
    connect(trust, "", blend, "Alpha")
    direction = node(mat, unreal.MaterialExpressionNormalize, 330, 1370)
    connect(blend, "", direction, "")
    coverage = node(mat, unreal.MaterialExpressionMultiply, 540, 1270)
    connect(direction, "", coverage, "A")
    connect(sample, "A", coverage, "B")
    amount = node(mat, unreal.MaterialExpressionMultiply, 740, 1230)
    connect(coverage, "", amount, "A")
    connect(depth, "", amount, "B")
    # Both quality paths retain the MetaHuman depth offset through this declaration.
    declarations = [
        n
        for n in EDITING.get_material_expressions(mat)
        if isinstance(n, unreal.MaterialExpressionNamedRerouteDeclaration)
        and str(n.get_editor_property("name")) == "WPO"
    ]
    if len(declarations) != 1:
        raise RuntimeError("Expected one MetaHuman WPO declaration")
    declaration = declarations[0]
    native_offset = EDITING.get_inputs_for_material_expression(mat, declaration)
    if len(native_offset) != 1:
        raise RuntimeError("Expected the native tooth depth offset")
    combine = node(mat, unreal.MaterialExpressionAdd, 60, 1120)
    connect(native_offset[0], "", combine, "A")
    connect(amount, "", combine, "B")
    connect(combine, "", declaration, "")


def build():
    field = import_direction_field()
    inst = required(ASSETS.load_asset(PORCELAIN_HOST), PORCELAIN_HOST)
    chain = [inst]
    while not isinstance(chain[-1], unreal.Material):
        chain.append(chain[-1].get_editor_property("parent"))
    if [x.get_name() for x in reversed(chain)] != [
        "M_teeth_unified",
        "MI_teeth_unified",
        "MI_teeth_unified_MH_preset",
        "MI_Teeth_Baked",
    ]:
        raise RuntimeError("Unexpected tooth shader hierarchy")
    # Preserve every parameter and static permutation in the native inheritance chain.
    parent = None
    for original in reversed(chain):
        path = DESTINATION + "/" + original.get_name()
        new = (
            ASSETS.load_asset(path)
            if ASSETS.does_asset_exist(path)
            else ASSETS.duplicate_asset(original.get_path_name().split(".")[0], path)
        )
        required(new, path)
        if parent is None:
            connect_displacement(new, field)
            EDITING.recompile_material(new)
        else:
            EDITING.set_material_instance_parent(new, parent)
            EDITING.update_material_instance(new)
        required(ASSETS.save_loaded_asset(new, False), "Save " + path)
        parent = new
    return parent


if __name__ == "__main__":
    build()
