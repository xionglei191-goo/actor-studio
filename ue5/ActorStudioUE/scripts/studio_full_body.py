"""Assemble the current portrait as a reusable full-body level and fit its studio floor."""

from uuid import uuid4

import unreal as u

STUDIO = "/Game/Maps/L_BioFrameStudio"
CHARACTER = "/Game/Characters/StudioHost/L_StudioHost_FullBody"
PARTS = tuple(
    "BioActor_MHC_" + part
    for part in ("Body", "Outfit", "Face", "Hair", "Eyebrows", "Eyelashes")
)
PLATFORM = "Room_RearPlatform"
# Minimum posed LOD0 vertex of both bare feet in body-local centimetres.
SOLE_LOCAL_Z = -0.05662


SOURCE_CHARACTER = "/Game/BioHuman/MetaHumans/MHC_EastAsian_Host"
DRESSED_BODY = SOURCE_CHARACTER + "/Body/SKM_MHC_EastAsian_Host_BodyMesh"
FULL_BODY = "/Game/Characters/StudioHost/SKM_StudioHost_BodyMesh"
FULL_TRIANGLES = (60816, 15196, 6632, 1952)


def read_geometry(asset, lod_index):
    mesh = u.DynamicMesh()
    read = u.GeometryScriptMeshReadLOD(
        lod_type=u.GeometryScriptLODType.SOURCE_MODEL, lod_index=lod_index
    )
    _, result = u.GeometryScript_AssetUtils.copy_mesh_from_skeletal_mesh(
        asset,
        mesh,
        u.GeometryScriptCopyMeshFromAssetOptions(request_tangents=True),
        read,
    )
    if result != u.GeometryScriptOutcomePins.SUCCESS or not mesh.get_triangle_count():
        raise RuntimeError(f"Missing source geometry at LOD {lod_index}")
    return mesh


def authoring_geometry():
    """Read the untrimmed body from the studio identity in a Slate-enabled UE editor."""
    character = u.load_asset(SOURCE_CHARACTER)
    subsystem = u.get_editor_subsystem(u.MetaHumanCharacterEditorSubsystem)
    opened_here = not subsystem.is_object_added_for_editing(character)
    if opened_here and not subsystem.try_add_object_to_edit(character):
        raise RuntimeError("Could not open the studio MetaHuman authoring asset")
    donor = None
    try:
        # A unique writable package keeps the export separate from user-authored assets.
        folder = "/Game/StudioBodySource_" + uuid4().hex
        params = u.MetaHumanGeometryExportParams(
            project_path=folder, body_skeletal_mesh=True
        )
        u.MetaHumanCharacterExportBlueprintLibrary.export_geometry(character, params)
        name = character.get_name() + "_Body"
        donor = u.find_object(None, f"{folder}/{name}.{name}")
        if not donor:
            raise RuntimeError("The MetaHuman editor did not export the body")
        return [read_geometry(donor, i) for i in range(len(FULL_TRIANGLES))]
    finally:
        if donor:
            u.EditorAssetLibrary.delete_loaded_asset(donor)
        if opened_here:
            subsystem.remove_object_to_edit(character)


def build_body_mesh(source_body=None):
    target = (
        u.load_asset(FULL_BODY)
        if u.EditorAssetLibrary.does_asset_exist(FULL_BODY)
        else None
    )
    if (
        target
        and tuple(
            read_geometry(target, i).get_triangle_count()
            for i in range(len(FULL_TRIANGLES))
        )
        == FULL_TRIANGLES
    ):
        return target
    parts = (
        [read_geometry(source_body, i) for i in range(len(FULL_TRIANGLES))]
        if source_body
        else authoring_geometry()
    )
    if tuple(mesh.get_triangle_count() for mesh in parts) != FULL_TRIANGLES:
        raise RuntimeError("Unexpected topology for the full studio host body")
    if not target:
        target = u.EditorAssetLibrary.duplicate_asset(DRESSED_BODY, FULL_BODY)
    if not target:
        raise RuntimeError("Could not create the studio body mesh")
    for index, mesh in enumerate(parts):
        # Retain the studio mesh's DNA, physics, skin material and body post-process.
        # The complete authoring geometry supplies the original bone weights and texture coordinates.
        options = u.GeometryScriptCopyMeshToAssetOptions(
            enable_recompute_normals=False,
            enable_recompute_tangents=False,
            bone_hierarchy_mismatch_handling=u.GeometryScriptBoneHierarchyMismatchHandling.REMAP_GEOMETRY_TO_REFERENCE_SKELETON,
        )
        _, outcome = u.GeometryScript_AssetUtils.copy_mesh_to_skeletal_mesh(
            mesh, target, options, u.GeometryScriptMeshWriteLOD(lod_index=index)
        )
        if (
            outcome != u.GeometryScriptOutcomePins.SUCCESS
            or read_geometry(target, index).get_triangle_count()
            != mesh.get_triangle_count()
        ):
            raise RuntimeError(f"Full-body geometry did not round trip at LOD {index}")
    if not u.EditorAssetLibrary.save_loaded_asset(target, only_if_is_dirty=False):
        raise RuntimeError("Could not save the full body mesh")
    return target


def bind_body(actors, mesh):
    body = verify_character(actors)
    if body.skeletal_mesh_asset != mesh:
        body.modify()
        body.set_skeletal_mesh_asset(mesh)
        actors[PARTS[1]].skeletal_mesh_component.set_leader_pose_component(body, True)
    if verify_character(actors).skeletal_mesh_asset != mesh:
        raise RuntimeError("The studio rig rejected the full body mesh")


def level_path(world):
    return world.get_path_name().split(".")[0]


def actor_table(world):
    return {
        a.get_actor_label(): a
        for a in u.GameplayStatics.get_all_actors_of_class(world, u.Actor)
    }


def verify_character(actors):
    body_actor, outfit_actor, face_actor, *grooms = [actors[name] for name in PARTS]
    body = body_actor.skeletal_mesh_component
    outfit = outfit_actor.skeletal_mesh_component
    face = face_actor.skeletal_mesh_component
    if not all(c.skeletal_mesh_asset and c.is_visible() for c in (body, face, outfit)):
        raise RuntimeError("A character mesh is missing or hidden")
    if face.get_attach_parent() != body or outfit.leader_pose_component != body:
        raise RuntimeError("Head or outfit disconnected from body")
    for groom in grooms:
        c = groom.get_component_by_class(u.GroomComponent)
        if (
            c.get_attach_parent() != face
            or not c.binding_asset
            or c.binding_asset.target_skeletal_mesh != face.skeletal_mesh_asset
        ):
            raise RuntimeError(
                "Missing groom-to-face binding on " + groom.get_actor_label()
            )
    for side in ("l", "r"):
        for joint in (
            "upperarm",
            "lowerarm",
            "hand",
            "index_03",
            "middle_03",
            "thumb_03",
            "pinky_03",
            "thigh",
            "calf",
            "foot",
            "ball",
        ):
            name = joint + "_" + side
            if body.get_bone_index(name) < 0:
                raise RuntimeError("Missing body joint " + name)
    return body


def open_level(path):
    levels = u.get_editor_subsystem(u.LevelEditorSubsystem)
    if not levels.load_level(path):
        raise RuntimeError("Could not open " + path)
    world = u.get_editor_subsystem(u.UnrealEditorSubsystem).get_editor_world()
    if level_path(world) != path:
        raise RuntimeError("Unexpected world " + world.get_path_name())
    return world


def build_character(body_mesh):
    levels = u.get_editor_subsystem(u.LevelEditorSubsystem)
    if u.EditorAssetLibrary.does_asset_exist(CHARACTER):
        world = open_level(CHARACTER)
        current = actor_table(world)
        if "Room_Floor" not in current and "CineCamera_BioFrame85mm" not in current:
            body = verify_character(current)
            if body.skeletal_mesh_asset != body_mesh:
                bind_body(current, body_mesh)
                if not levels.save_current_level():
                    raise RuntimeError("Could not save the full-body model")
            return
    else:
        if not levels.new_level_from_template(CHARACTER, STUDIO):
            raise RuntimeError("Could not create the full-body character level")
        world = u.get_editor_subsystem(u.UnrealEditorSubsystem).get_editor_world()
    if level_path(world) != CHARACTER:
        raise RuntimeError("Expected a separate character level before editing")
    editor = u.get_editor_subsystem(u.EditorActorSubsystem)
    actors = actor_table(world)
    bind_body(actors, body_mesh)
    body = verify_character(actors)
    # The template preserves the studio's component-level material overrides, groom
    # group lengths, bindings and facial post-process settings as one assembly.
    for actor in editor.get_all_level_actors():
        if actor.get_actor_label() in PARTS or isinstance(
            actor, (u.WorldSettings, u.Brush)
        ):
            continue
        if not editor.destroy_actor(actor):
            raise RuntimeError(
                "Could not remove a template actor from the new character level"
            )
    host = actors[PARTS[0]]
    outfit = actors[PARTS[1]]
    keep = u.AttachmentRule.KEEP_WORLD
    outfit.modify()
    if not outfit.attach_to_component(body, "None", keep, keep, keep, False):
        raise RuntimeError("Could not attach the outfit to the character root")
    outfit.skeletal_mesh_component.set_leader_pose_component(body, True)
    host.modify()
    host.set_actor_location(u.Vector(0, 0, -SOLE_LOCAL_Z), False, True)
    for name in PARTS:
        actors[name].set_folder_path("StudioHost")
    verify_character(actor_table(world))
    if not levels.save_current_level():
        raise RuntimeError("Could not save the full-body character level")


def fit_studio_floor(world, body_mesh):
    """Set floor contact while keeping the portrait, lighting and set dressing in place."""
    if level_path(world) != STUDIO:
        raise RuntimeError("Expected the studio")
    actors = actor_table(world)
    bind_body(actors, body_mesh)
    body = actors[PARTS[0]].skeletal_mesh_component
    floor = actors["Room_Floor"]
    center, extent = floor.get_actor_bounds(False)
    floor_z = (
        body.get_world_transform().transform_location(u.Vector(0, 0, SOLE_LOCAL_Z)).z
    )
    camera = actors["CineCamera_BioFrame85mm"]
    pose = camera.get_actor_transform()
    # The rear platform supports the console and plant at their original elevation.
    # The front edge clears the near edge of both props by at least ten centimetres.
    deck_top = 0.0
    if not -25.0 < floor_z < -5.0:
        raise RuntimeError("Unexpected foot height for this stage")
    floor.modify()
    floor.set_actor_location(
        u.Vector(center.x, center.y, floor_z - extent.z), False, True
    )
    if PLATFORM not in actors:
        deck = u.get_editor_subsystem(u.EditorActorSubsystem).spawn_actor_from_class(
            u.StaticMeshActor, u.Vector()
        )
        deck.set_actor_label(PLATFORM)
    else:
        deck = actors[PLATFORM]
    deck.modify()
    deck.static_mesh_component.set_static_mesh(floor.static_mesh_component.static_mesh)
    deck.static_mesh_component.set_material(
        0, floor.static_mesh_component.get_material(0)
    )
    rear = center.x - extent.x
    edge = -82.0
    deck.set_actor_scale3d(
        u.Vector((edge - rear) / 100, extent.y / 50, (deck_top - floor_z) / 100)
    )
    deck.set_actor_location(
        u.Vector((rear + edge) / 2, center.y, (deck_top + floor_z) / 2), False, True
    )
    for label in ("Room_SideWallL", "Room_SideWallR", "Room_FrontWall"):
        wall = actors[label]
        pos, half = wall.get_actor_bounds(False)
        top = pos.z + half.z
        bottom = floor_z - 1.0
        scale = wall.get_actor_scale3d()
        wall.modify()
        wall.set_actor_scale3d(u.Vector(scale.x, scale.y, (top - bottom) / 100))
        wall.set_actor_location(u.Vector(pos.x, pos.y, (top + bottom) / 2), False, True)
    pos, half = floor.get_actor_bounds(False)
    if abs(
        pos.z + half.z - floor_z
    ) > 0.01 or not camera.get_actor_transform().is_near_equal(pose):
        raise RuntimeError(
            f"Unexpected floor {pos.z + half.z} (target {floor_z}) or camera {camera.get_actor_transform()} (target {pose})"
        )
    if not u.get_editor_subsystem(u.LevelEditorSubsystem).save_current_level():
        raise RuntimeError("Could not save the fitted studio floor")
    return floor_z
