"""Rebuild the studio host's enamel color without replacing its animated tooth material."""
from pathlib import Path

import unreal


HOST = "/Game/BioHuman/MetaHumans/MHC_EastAsian_Host/Face"
BASIS = HOST + "/Baked/T_Teeth_BC"
MASKS = "/Game/BioHuman/MetaHumans/Common/Lookdev_UHM/Teeth/Textures/T_Teeth_Masks_"
MATERIAL = HOST + "/Materials/MI_Teeth_Baked"
FOLDER = "/Game/BioHuman/Teeth/Portrait"
NAME = "T_StudioPortraitTeeth_BC"
PARAMETER = "Basecolor Baked"
ASSETS = unreal.EditorAssetLibrary
EDIT = unreal.MaterialEditingLibrary


def load(path):
    obj = ASSETS.load_asset(path)
    if not obj:
        raise RuntimeError("Missing " + path)
    return obj


def export_inputs(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, path in (("base", BASIS), ("masks1", MASKS + "001"), ("masks2", MASKS + "002")):
        task = unreal.AssetExportTask()
        task.object = load(path)
        task.filename = str(directory / (name + ".tga"))
        task.automated = True
        task.prompt = False
        task.replace_identical = True
        task.exporter = unreal.TextureExporterTGA()
        if not unreal.Exporter.run_asset_export_task(task):
            raise RuntimeError("Could not export " + path)


def import_enamel():
    project = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    source = project / "Staging/PortraitTeeth" / (NAME + ".png")
    if not source.is_file():
        raise FileNotFoundError(source)
    original = load(BASIS)
    task = unreal.AssetImportTask()
    task.filename = str(source)
    task.destination_path = FOLDER
    task.destination_name = NAME
    task.automated = True
    task.replace_existing = True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    if not task.imported_object_paths:
        raise RuntimeError("Failed to import the enamel atlas")
    texture = load(FOLDER + "/" + NAME)
    for key in ("lod_group", "compression_settings", "compression_quality", "compression_no_alpha",
                "srgb", "mip_gen_settings", "lod_bias", "max_texture_size", "filter", "address_x", "address_y"):
        value = original.get_editor_property(key)
        if texture.get_editor_property(key) != value:
            texture.set_editor_property(key, value)
    texture.set_editor_property("global_force_mip_levels_to_be_resident", True)
    if not ASSETS.save_loaded_asset(texture, only_if_is_dirty=False):
        raise RuntimeError("Could not save the enamel texture")
    return texture


def apply_to_host():
    # The studio remaps this one assembled host to a private copy. Reassembly
    # can still use its stock teeth and other MetaHumans keep their own materials.
    target = FOLDER + "/MI_Teeth_Baked"
    material = ASSETS.load_asset(target) if ASSETS.does_asset_exist(target) else ASSETS.duplicate_asset(MATERIAL, target)
    if not material or material.get_path_name().split(".")[0] != target:
        raise RuntimeError("Could not create the portrait tooth material")
    original = load(BASIS)
    if not EDIT.get_material_instance_static_switch_parameter_value(material, "Use Baked Material"):
        raise RuntimeError("This material does not use a baked color atlas")
    current = EDIT.get_material_instance_texture_parameter_value(material, PARAMETER)
    if current != original and (not current or current.get_path_name().split(".")[0] != FOLDER + "/" + NAME):
        raise RuntimeError("The host tooth material has a different color atlas")
    texture = import_enamel()
    EDIT.set_material_instance_texture_parameter_value(material, PARAMETER, texture)
    if EDIT.get_material_instance_texture_parameter_value(material, PARAMETER) != texture:
        raise RuntimeError("Failed to bind the enamel color")
    EDIT.update_material_instance(material)
    if not ASSETS.save_loaded_asset(material, only_if_is_dirty=False):
        raise RuntimeError("Could not save the host-specific material")

