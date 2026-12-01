"""Author the portrait skin on the assembled studio MetaHuman in Unreal Editor."""

import json
from pathlib import Path

import unreal


HOST = "/Game/BioHuman/MetaHumans/MHC_EastAsian_Host/Face"
SKIN = HOST + "/Materials/MI_Face_Skin_Baked_LOD1"
BODY_SKIN = "/Game/BioHuman/MetaHumans/MHC_EastAsian_Host/Body/Materials/MI_Body_Baked"
PORTRAIT = "/Game/BioHuman/Skin/Portrait"
REGION_MASK = "/Game/BioHuman/MetaHumans/Common/Lookdev_UHM/Skin/Textures/Scalable_Normals/T_Pores_RegionMask"
MATERIAL = unreal.MaterialEditingLibrary
ASSETS = unreal.EditorAssetLibrary
MAPS = {
    "Basecolor Baked": ("BC", HOST + "/Baked/T_Head_LOD1_BC"),
    "SRMF Baked": ("SRMF", HOST + "/Baked/T_Head_LOD1_SRMF"),
    "Normal Baked": ("N", HOST + "/Baked/T_Head_LOD1_N"),
}

SCALARS = {
    "Micro Skin Normal Strength": .33,
    "Micro Skin Cavity Specular Multiply": .64,
    "Intensity Forehead": .39,
    "Intensity Glabellar": .28,
    "Intensity Maxilla": .50,
    "Intensity Nose": .56,
    "Intensity Philtrum": .27,
    "Intensity Chin": .41,
    "Intensity Eyelids": .14,
    "Intensity Lips": .18,
    "Intensity Ears": .25,
    "Intensity Neck": .23,
    "Intensity Body Connection": .10,
    "Intensity Neutral": .29,
    "Specular Concavity Multiply": .65,
    "Scatter Distance Global Multiply Post-Bake": .95,
}


def asset(path):
    obj = ASSETS.load_asset(path)
    if not obj:
        raise RuntimeError("Missing asset " + path)
    return obj


def export_inputs(directory):
    """Export the original texture sources required by tools/bake_portrait_skin.py."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, source in (("base", MAPS["Basecolor Baked"][1]), ("normal", MAPS["Normal Baked"][1]),
                         ("srmf", MAPS["SRMF Baked"][1]), ("region", REGION_MASK)):
        task = unreal.AssetExportTask()
        task.object = asset(source)
        task.filename = str(directory / (name + ".tga"))
        task.automated = True
        task.prompt = False
        task.replace_identical = True
        task.exporter = unreal.TextureExporterTGA()
        if not unreal.Exporter.run_asset_export_task(task):
            raise RuntimeError("Could not export " + source)


def import_maps(parameters=None):
    source_dir = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir())) / "Staging/PortraitSkin"
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    selected = MAPS if parameters is None else parameters
    for parameter in selected:
        suffix, original = MAPS[parameter]
        name = "T_StudioPortraitSkin_" + suffix
        png = source_dir / (name + ".png")
        if not png.is_file():
            raise FileNotFoundError(png)
        task = unreal.AssetImportTask()
        task.filename = str(png)
        task.destination_path = PORTRAIT
        task.destination_name = name
        task.automated = True
        task.replace_existing = True
        tools.import_asset_tasks([task])
        if not task.imported_object_paths:
            raise RuntimeError("Could not import " + str(png))
        texture = asset(PORTRAIT + "/" + name)
        source = asset(original)
        for key in ("lod_group", "compression_settings", "compression_quality", "compression_no_alpha", "srgb",
                    "flip_green_channel", "mip_gen_settings", "lod_bias", "max_texture_size", "filter", "address_x", "address_y"):
            value = source.get_editor_property(key)
            if texture.get_editor_property(key) != value:
                texture.set_editor_property(key, value)
        # Keep the host's 2K pigment available for the studio portrait cameras.
        if parameter == "Basecolor Baked":
            texture.set_editor_property("global_force_mip_levels_to_be_resident", True)
        if not ASSETS.save_loaded_asset(texture, only_if_is_dirty=False):
            raise RuntimeError("Could not save " + name)


def configure(material):
    for name in ("Use Micro Skin Details", "Use Scalable Normals"):
        if not MATERIAL.get_material_instance_static_switch_parameter_value(material, name):
            MATERIAL.set_material_instance_static_switch_parameter_value(material, name, True, update_material_instance=False)
    for name, (suffix, _) in MAPS.items():
        texture = asset(PORTRAIT + "/T_StudioPortraitSkin_" + suffix)
        if MATERIAL.get_material_instance_texture_parameter_value(material, name) != texture:
            MATERIAL.set_material_instance_texture_parameter_value(material, name, texture)
        if MATERIAL.get_material_instance_texture_parameter_value(material, name) != texture:
            raise RuntimeError("Missing texture parameter " + name)
    for name, value in SCALARS.items():
        if abs(MATERIAL.get_material_instance_scalar_parameter_value(material, name) - value) > 1e-5:
            MATERIAL.set_material_instance_scalar_parameter_value(material, name, value)
        if abs(MATERIAL.get_material_instance_scalar_parameter_value(material, name) - value) > 1e-5:
            raise RuntimeError("Missing scalar parameter " + name)
    MATERIAL.update_material_instance(material)
    for name in ("Use Micro Skin Details", "Use Scalable Normals", "Use Animated Maps"):
        if not MATERIAL.get_material_instance_static_switch_parameter_value(material, name):
            raise RuntimeError("Inactive material feature " + name)


def configure_body(material):
    path = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir())) / "Staging/PortraitSkin/profile.json"
    rgb = json.loads(path.read_text(encoding="utf-8"))["body_linear_tint"]
    key = "Basecolor Global Multiply Post-Bake"
    if not MATERIAL.get_material_instance_static_switch_parameter_value(material, "Use Global Adjustments Post-Bake"):
        raise RuntimeError("Body color adjustments are disabled")
    color = unreal.LinearColor(*rgb, 1)
    MATERIAL.set_material_instance_vector_parameter_value(material, key, color)
    actual = MATERIAL.get_material_instance_vector_parameter_value(material, key)
    if any(abs(getattr(actual, channel) - value) > 1e-5 for channel, value in zip("rgb", rgb)):
        raise RuntimeError("Could not set the skin tint at the body connection")


def apply_to_host():
    # Updating this host-specific instance preserves the expression-driven dynamic
    # instances that RigLogic creates on the face. The studio map needs no edits.
    material = asset(SKIN)
    configure(material)
    body = asset(BODY_SKIN)
    configure_body(body)
    if not ASSETS.save_loaded_asset(material, only_if_is_dirty=False):
        raise RuntimeError("Could not save studio portrait skin")
    if not ASSETS.save_loaded_asset(body, only_if_is_dirty=False):
        raise RuntimeError("Could not save studio body skin")
