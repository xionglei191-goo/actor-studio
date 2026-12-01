"""Set the studio host's eye appearance on its BioFrame-driven ocular materials."""

from hashlib import sha256
from pathlib import Path

import unreal


FOLDER = "/Game/BioHuman/Ocular/Materials/"
EYES = ("MI_BioOcular_MH_Left", "MI_BioOcular_MH_Right")
EYE_TEXTURES = "/Game/BioHuman/Ocular/Textures/"
ROOM = "/Game/BioFrame/Room/HDRI/T_BrownPhotoStudio_HDRI"
SCALARS = {
    "IrisMelanin": .80, "IrisAmber": .17, "IrisGain": .39,
    "ScleraGain": .36, "CatchlightGain": .045, "PupilScale": .89, "CorneaSpecular": .015,
    "StudioReflectionGain": .95,
}
TINTS = {"IrisBaseTint": (1.045, 1.005, 1.235), "ScleraBaseTint": (1.035, .982, 1.14)}
REFLECTION_OUTPUT = (
    "float3 roomLight = StudioReflectionCube.SampleLevel(StudioReflectionCubeSampler, roomRay.xyz, 2.75f).rgb;\n"
    "EmissiveCatchlight = catchCol + roomLight * (StudioReflectionGain * roomRay.w);"
)
EDIT = unreal.MaterialEditingLibrary
ASSETS = unreal.EditorAssetLibrary


def bind_portrait_inputs(material):
    """Connect the studio reflections, tissue tints and scleral atlas to the optical shader."""
    nodes = [node for node in unreal.ObjectIterator(unreal.MaterialExpression) if node.get_outer() == material]
    optical, = [node for node in nodes if isinstance(node, unreal.MaterialExpressionCustom)
                and "EvaluateBioOcularMetaHuman(" in node.get_editor_property("code")]
    code = optical.get_editor_property("code")
    previous_call = "baseCol, catchCol, roughVal);"
    tinted_call = "baseCol, catchCol, roughVal, IrisBaseTint, ScleraBaseTint);"
    if previous_call not in code and tinted_call not in code:
        raise RuntimeError("Unrecognized MetaHuman optical shader call")
    inputs = list(optical.get_editor_property("inputs"))
    input_names = {str(value.get_editor_property("input_name")) for value in inputs}
    parameters = {
        **{k: (unreal.MaterialExpressionVectorParameter, "default_value", unreal.LinearColor(1, 1, 1, 1)) for k in TINTS},
        "StudioReflectionGain": (unreal.MaterialExpressionScalarParameter, "default_value", 0.0),
        "StudioReflectionCube": (unreal.MaterialExpressionTextureObjectParameter, "texture", ASSETS.load_asset(ROOM)),
        "ScleraTex": (unreal.MaterialExpressionTextureObjectParameter, "texture",
                      ASSETS.load_asset(EYE_TEXTURES + "T_ScleraAtlas")),
    }
    new_names = [name for name in parameters if name not in input_names]
    if new_names:
        for name in new_names:
            pin = unreal.CustomInput()
            pin.set_editor_property("input_name", name)
            inputs.append(pin)
        optical.set_editor_property("inputs", inputs)
    types = tuple({spec[0] for spec in parameters.values()})
    existing = {str(n.get_editor_property("parameter_name")): n for n in nodes if isinstance(n, types)}
    pins = [str(pin.get_editor_property("input_name")) for pin in inputs]
    connections = dict(zip(pins, EDIT.get_inputs_for_material_expression(material, optical)))
    changed = bool(new_names)
    for i, (name, (klass, prop, default)) in enumerate(parameters.items()):
        node = existing.get(name)
        if node is None:
            if default is None:
                raise RuntimeError("Missing default for " + name)
            node = EDIT.create_material_expression(material, klass, -800, 1650 + i*140)
            node.set_editor_property("parameter_name", name)
            node.set_editor_property(prop, default)
            if name == "StudioReflectionCube":
                node.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)
        if connections.get(name) != node:
            if not EDIT.connect_material_expressions(node, "", optical, name):
                raise RuntimeError("Could not connect " + name)
            changed = True
            previous = connections.get(name)
            if (name == "ScleraTex" and isinstance(previous, unreal.MaterialExpressionTextureObject)
                    and not any(previous in EDIT.get_inputs_for_material_expression(material, item)
                                for item in nodes if item != previous)):
                EDIT.delete_material_expression(material, previous)
    authored = code.replace(previous_call, tinted_call)
    if "float4 roomRay =" not in authored:
        if "EmissiveCatchlight = catchCol;" not in authored:
            raise RuntimeError("Missing corneal reflection output")
        authored = authored.replace("EvaluateBioOcularMetaHuman(", "float4 roomRay = EvaluateBioOcularMetaHuman(")
        authored = authored.replace("EmissiveCatchlight = catchCol;", REFLECTION_OUTPUT)
    if authored != code:
        optical.set_editor_property("code", authored)
        changed = True
    if changed:
        errors = EDIT.recompile_material(material)
        if errors:
            raise RuntimeError("Ocular shader compilation failed: " + str(errors))
        if not ASSETS.save_loaded_asset(material, only_if_is_dirty=False):
            raise RuntimeError("Could not save the ocular material")
    if not set(TINTS).issubset({str(n) for n in EDIT.get_vector_parameter_names(material)}):
        raise RuntimeError("Missing ocular color inputs")


def portrait_reflections():
    folder = "/Game/BioHuman/Ocular/Textures"
    name = "T_StudioPortraitReflections"
    path = folder + "/" + name
    if not ASSETS.does_asset_exist(path):
        project_dir = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
        source = project_dir / "Staging/PortraitEyes" / (name + ".hdr")
        if not source.is_file():
            raise FileNotFoundError(source)
        task = unreal.AssetImportTask()
        task.filename = str(source)
        task.destination_path = folder
        task.destination_name = name
        task.automated = True
        task.save = False
        unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    cube = ASSETS.load_asset(path)
    if not isinstance(cube, unreal.TextureCube):
        raise RuntimeError("Missing studio portrait reflection cube")
    for key, value in {"compression_settings": unreal.TextureCompressionSettings.TC_HDR,
                       "srgb": False, "max_texture_size": 512}.items():
        if cube.get_editor_property(key) != value:
            cube.set_editor_property(key, value)
    if not ASSETS.save_loaded_asset(cube):
        raise RuntimeError("Could not save studio portrait reflections")
    return cube


def portrait_sclera(side):
    name = "T_StudioSclera_" + side
    path = EYE_TEXTURES + name
    project_dir = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    image = project_dir / "Staging/PortraitEyes" / (name + ".png")
    digest = sha256(image.read_bytes()).hexdigest()
    source_tag = "StudioScleraSourceSHA256"
    texture = ASSETS.load_asset(path) if ASSETS.does_asset_exist(path) else None
    if texture is None or ASSETS.get_metadata_tag(texture, source_tag) != digest:
        task = unreal.AssetImportTask()
        task.filename = str(image)
        task.destination_path = EYE_TEXTURES.rstrip("/")
        task.destination_name = name
        task.automated = True
        task.replace_existing = True
        task.save = False
        unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
        if not task.imported_object_paths:
            raise RuntimeError("Could not import " + str(image))
    texture = ASSETS.load_asset(path)
    original = ASSETS.load_asset(EYE_TEXTURES + "T_ScleraAtlas")
    if not isinstance(texture, unreal.Texture2D) or not original:
        raise RuntimeError("Missing scleral atlas for " + side)
    for key in ("srgb", "compression_settings", "compression_quality", "lod_group", "filter",
                "mip_gen_settings", "address_x", "address_y", "never_stream"):
        setting = original.get_editor_property(key)
        if texture.get_editor_property(key) != setting:
            texture.set_editor_property(key, setting)
    if ASSETS.get_metadata_tag(texture, source_tag) != digest:
        ASSETS.set_metadata_tag(texture, source_tag, digest)
    if not ASSETS.save_loaded_asset(texture):
        raise RuntimeError("Could not save " + name)
    return texture


def apply_to_host():
    parent = ASSETS.load_asset(FOLDER + "M_BioOcularMetaHuman")
    if not parent:
        raise RuntimeError("Missing studio ocular material")
    bind_portrait_inputs(parent)
    reflections = portrait_reflections()
    for name in EYES:
        eye = ASSETS.load_asset(FOLDER + name)
        if not eye or eye.parent != parent:
            raise RuntimeError("Unexpected studio eye material: " + name)
        sclera = portrait_sclera(name.rsplit("_", 1)[-1])
        if EDIT.get_material_instance_texture_parameter_value(eye, "ScleraTex") != sclera:
            EDIT.set_material_instance_texture_parameter_value(eye, "ScleraTex", sclera)
        if EDIT.get_material_instance_texture_parameter_value(eye, "ScleraTex") != sclera:
            raise RuntimeError("Could not bind scleral vessels to " + name)
        if EDIT.get_material_instance_texture_parameter_value(eye, "StudioReflectionCube") != reflections:
            EDIT.set_material_instance_texture_parameter_value(eye, "StudioReflectionCube", reflections)
        if EDIT.get_material_instance_texture_parameter_value(eye, "StudioReflectionCube") != reflections:
            raise RuntimeError("Could not bind studio portrait reflections to " + name)
        for key, value in SCALARS.items():
            if abs(EDIT.get_material_instance_scalar_parameter_value(eye, key) - value) > 1e-5:
                EDIT.set_material_instance_scalar_parameter_value(eye, key, value)
            if abs(EDIT.get_material_instance_scalar_parameter_value(eye, key) - value) > 1e-5:
                raise RuntimeError("Could not bind " + key)
        for key, rgb in TINTS.items():
            color = unreal.LinearColor(*rgb, 1)
            if EDIT.get_material_instance_vector_parameter_value(eye, key) != color:
                EDIT.set_material_instance_vector_parameter_value(eye, key, color)
            if EDIT.get_material_instance_vector_parameter_value(eye, key) != color:
                raise RuntimeError("Could not bind " + key)
        EDIT.update_material_instance(eye)
        if not ASSETS.save_loaded_asset(eye, only_if_is_dirty=False):
            raise RuntimeError("Could not save " + name)
