"""Import the authored portrait eyebrows and bind them to the studio host's face."""
import json
from pathlib import Path

import unreal


STAGE = "/Game/Maps/L_BioFrameStudio"
FOLDER = "/Game/BioHuman/Grooms"
NAME = "StudioPortraitEyebrows"
GROOM = FOLDER + "/GA_" + NAME
BINDING = FOLDER + "/GB_" + NAME
HOST = "/Game/BioHuman/MetaHumans/MHC_EastAsian_Host"
SOURCE = "/MetaHumanCharacter/Optional/Grooms/Bindings/Eyebrows/Eyebrows_M_Swept_Binding"
MATERIAL = HOST + "/Grooms/MI_WI_Eyebrows_M_SlightArch_Hair"
ASSETS = unreal.EditorAssetLibrary
DIAMETER_CM = .0055


def require(path):
    obj = unreal.load_object(None, path + "." + path.rsplit("/", 1)[-1])
    if not obj:
        raise RuntimeError(f"Missing eyebrow resource {path}")
    return obj


def import_groom(template):
    source = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
    source = source / "Staging" / "BioHumanGroom" / NAME / ("GA_" + NAME + ".abc")
    if not source.is_file():
        raise FileNotFoundError(source)
    options = unreal.GroomImportOptions()
    conversion = unreal.GroomConversionSettings()
    conversion.rotation = unreal.Vector(0, 0, 0)
    conversion.scale = unreal.Vector(1, 1, 1)
    options.conversion_settings = conversion
    task = unreal.AssetImportTask()
    task.filename = str(source)
    task.destination_path = FOLDER
    task.destination_name = "GA_" + NAME
    task.options = options
    task.automated = True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    groom = require(GROOM)
    groom.modify()
    for key in ("hair_groups_materials", "hair_groups_cards", "hair_groups_lod"):
        groom.set_editor_property(key, template.groom.get_editor_property(key))
    groups = list(template.groom.get_editor_property("hair_groups_rendering"))
    for index, group in enumerate(groups):
        geometry = group.get_editor_property("geometry_settings")
        geometry.set_editor_property("hair_width_override", True)
        geometry.set_editor_property("hair_width", DIAMETER_CM)
        geometry.set_editor_property("hair_root_scale", 1.)
        geometry.set_editor_property("hair_tip_scale", 1.)
        group.set_editor_property("geometry_settings", geometry)
        shadow = group.get_editor_property("shadow_settings")
        shadow.set_editor_property("hair_shadow_density", .74)
        shadow.set_editor_property("use_hair_raytracing_geometry", False)
        shadow.set_editor_property("voxelize", False)
        group.set_editor_property("shadow_settings", shadow)
        advanced = group.get_editor_property("advanced_settings")
        advanced.set_editor_property("use_stable_rasterization", True)
        group.set_editor_property("advanced_settings", advanced)
        groups[index] = group
    groom.set_editor_property("hair_groups_rendering", groups)
    installed = groom.get_editor_property("hair_groups_rendering")[0].get_editor_property("geometry_settings")
    if not installed.get_editor_property("hair_width_override") or abs(installed.get_editor_property("hair_width") - DIAMETER_CM) > 1e-6:
        raise RuntimeError("The imported eyebrow diameter differs from the authored diameter")
    if not ASSETS.save_loaded_asset(groom, only_if_is_dirty=False):
        raise RuntimeError("Could not save the portrait eyebrow groom")
    return groom


def apply_to_host():
    levels = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    if world.get_path_name().split(".")[0] != STAGE and not levels.load_level(STAGE):
        raise RuntimeError("Could not open the studio stage")
    subjects = unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors()
    actors = {actor.get_actor_label(): actor for actor in subjects}
    brow = actors["BioActor_MHC_Eyebrows"]
    component = brow.get_component_by_class(unreal.GroomComponent)
    face = actors["BioActor_MHC_Face"].get_component_by_class(unreal.SkeletalMeshComponent)
    mesh = face.skeletal_mesh_asset
    if mesh.get_path_name().split(".")[0] != HOST + "/Face/SKM_MHC_EastAsian_Host_FaceMesh":
        raise RuntimeError("The portrait eyebrow groom requires the fitted host face")
    template = require(SOURCE)
    groom = require(GROOM) if ASSETS.does_asset_exist(GROOM) else import_groom(template)
    if ASSETS.does_asset_exist(BINDING):
        binding = require(BINDING)
    else:
        binding = unreal.GroomLibrary.create_new_groom_binding_asset_with_path(
            BINDING, groom, mesh, template.num_interpolation_points,
            template.source_skeletal_mesh, template.matching_section)
        if not binding or not ASSETS.save_loaded_asset(binding, only_if_is_dirty=False):
            raise RuntimeError("Could not save the portrait eyebrow binding")
    if binding.groom != groom or binding.target_skeletal_mesh != mesh:
        raise RuntimeError("The eyebrow binding belongs to a different face or groom")
    material = require(MATERIAL)
    brow.modify()
    component.modify()
    component.set_binding_asset(None)
    component.set_groom_asset(None)
    component.set_groom_asset(groom)
    component.set_binding_asset(binding)
    component.set_material(0, material)
    if component.groom_asset != groom or component.binding_asset != binding or component.get_material(0) != material:
        raise RuntimeError("The live studio component rejected its eyebrows")
    if not levels.save_current_level():
        raise RuntimeError("Could not save the studio portrait stage")


def export_rest_surfaces(directory):
    """Write the two UV patches used by the offline strand-fitting script."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for key, style, low, high in (("01", "M_Swept", 147.7, 153.9), ("02", "M_Dense", 159., 168.)):
        resource = "/MetaHumanCharacter/Optional/Grooms/Bindings/Eyebrows/Eyebrows_" + style + "_Binding"
        source = require(resource).source_skeletal_mesh
        mesh, outcome = unreal.GeometryScript_AssetUtils.copy_mesh_from_skeletal_mesh(
            source, unreal.DynamicMesh(), unreal.GeometryScriptCopyMeshFromAssetOptions(),
            unreal.GeometryScriptMeshReadLOD())
        if outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
            raise RuntimeError(f"Could not extract the rest surface from {source.get_name()}")
        _, positions, _ = mesh.get_all_vertex_positions(False)
        _, indices, _ = mesh.get_all_triangle_indices(False)
        verts = [(v.x, v.y, v.z) for v in unreal.GeometryScript_List.convert_vector_list_to_array(positions)]
        triangles = unreal.GeometryScript_List.convert_triangle_list_to_array(indices)
        xyz, uvs = [], []
        for tid, tri in enumerate(triangles):
            if min(tri.x, tri.y, tri.z) < 0:
                continue
            points = (verts[tri.x], verts[tri.y], verts[tri.z])
            x, y, z = (sum(p[i] for p in points) / 3 for i in (0, 1, 2))
            if abs(x) > 7.6 or y < 6. or not low < z < high:
                continue
            a, b, c, found = mesh.get_triangle_u_vs(0, tid)
            if found:
                xyz.append(points)
                uvs.append([(v.x, v.y) for v in (a, b, c)])
        if len(xyz) < 120:
            raise RuntimeError(f"The brow surface on {source.get_name()} is incomplete")
        (directory / ("head" + key + ".json")).write_text(
            json.dumps({"xyz": xyz, "uv": uvs}, separators=(",", ":")), encoding="utf-8")

