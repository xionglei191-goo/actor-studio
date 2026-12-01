"""Bind the studio portrait eyelashes to the existing MetaHuman eyelids."""
import unreal


HOST = "/Game/BioHuman/MetaHumans/MHC_EastAsian_Host"
CATALOG = "/MetaHumanCharacter/Optional/Grooms"
GROOM = "/Game/BioHuman/Grooms/GA_StudioPortraitEyelashes"
BINDING = "/Game/BioHuman/Grooms/GB_StudioPortraitEyelashes"
MATERIAL = "/Game/BioHuman/Grooms/M_EastAsian_BrowLashStrand"
STAGE = "/Game/Maps/L_BioFrameStudio"
ASSETS = unreal.EditorAssetLibrary


def load_path(path):
    return unreal.load_object(None, path + "." + path.rsplit("/", 1)[-1])


def apply_to_host():
    levels = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    if world.get_path_name().split(".")[0] != STAGE:
        if not levels.load_level(STAGE):
            raise RuntimeError("Could not load the studio portrait stage")
    subjects = unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors()
    actors = {actor.get_actor_label(): actor for actor in subjects}
    lashes = actors["BioActor_MHC_Eyelashes"]
    component = lashes.get_component_by_class(unreal.GroomComponent)
    face = actors["BioActor_MHC_Face"].get_component_by_class(unreal.SkeletalMeshComponent)
    mesh = face.skeletal_mesh_asset
    if mesh.get_path_name().split(".")[0] != HOST + "/Face/SKM_MHC_EastAsian_Host_FaceMesh":
        raise RuntimeError("The studio eyelash binding requires the fitted host face")
    groom = ASSETS.load_asset(GROOM) if ASSETS.does_asset_exist(GROOM) else None
    binding = ASSETS.load_asset(BINDING) if ASSETS.does_asset_exist(BINDING) else None
    if not groom or not binding:
        name = "Eyelashes_L_ThickCurl"
        registry = unreal.AssetRegistryHelpers.get_asset_registry()
        registry.scan_paths_synchronous([CATALOG + "/Bindings/Eyelashes", CATALOG + "/GroomAssets/Eyelashes"], True)
        template = load_path(CATALOG + "/Bindings/Eyelashes/" + name + "_Binding")
        if not template:
            raise RuntimeError("The MetaHuman long curl eyelash source is missing")
        if not groom:
            groom = ASSETS.duplicate_loaded_asset(template.groom, GROOM)
            if not groom or not ASSETS.save_loaded_asset(groom, only_if_is_dirty=False):
                raise RuntimeError("Could not save the studio eyelash groom")
        if not binding:
            binding = unreal.GroomLibrary.create_new_groom_binding_asset_with_path(
                BINDING, groom, mesh, template.num_interpolation_points,
                template.source_skeletal_mesh, template.matching_section)
            if not binding or not ASSETS.save_loaded_asset(binding, only_if_is_dirty=False):
                raise RuntimeError("Could not save the studio eyelash binding")
    if binding.groom != groom or binding.target_skeletal_mesh != mesh:
        raise RuntimeError("The eyelash binding refers to a different face or groom")
    surface = ASSETS.load_asset(MATERIAL)
    if not surface:
        raise RuntimeError("Missing studio strand material")
    lashes.modify()
    component.modify()
    component.set_binding_asset(None)
    component.set_groom_asset(groom)
    component.set_binding_asset(binding)
    component.set_material(0, surface)
    component.set_hair_length_scale_enable(True)
    component.set_hair_length_scale(.70)
    if component.groom_asset != groom or component.binding_asset != binding:
        raise RuntimeError("The studio component rejected the new lashes")
    groups = component.get_editor_property("groom_groups_desc")
    if not groups or not all(group.hair_length_scale_override and abs(group.hair_length_scale - .70) < 1e-5
                             for group in groups):
        raise RuntimeError("The studio component rejected the lash length")
    if not levels.save_current_level():
        raise RuntimeError("Could not save the studio portrait stage")
