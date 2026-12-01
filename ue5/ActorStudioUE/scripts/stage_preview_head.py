"""Stage the isolated PrivateTen24 East Asian v8 head meshes inside L_BioFrameStudio for immediate UE 5.8 preview."""
from __future__ import annotations

import json
import unreal

MAP_PATH = "/Game/Maps/L_BioFrameStudio"
MESH_FOLDER = "/Game/PrivateTen24/Meshes/identity-fitted-head/StaticMeshes"
MESH_NAMES = (
    "Head",
    "Brows",
    "Lashes",
    "Eye_Wet",
    "Lens_Left",
    "Lens_Right",
    "Realtime_Eyeball_Left",
    "Realtime_Eyeball_Right",
    "Teeth",
    "Tongue",
)


def main() -> None:
    level_subsys = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    actor_subsys = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    level_subsys.load_level(MAP_PATH)

    # Remove any prior preview actors to keep idempotent
    for actor in actor_subsys.get_all_level_actors():
        lbl = actor.get_actor_label()
        if lbl.startswith("PreviewV8_") or lbl == "Studio_PlayerStart":
            actor_subsys.destroy_actor(actor)

    head_mesh = unreal.EditorAssetLibrary.load_asset(f"{MESH_FOLDER}/Head.Head")
    if head_mesh is None:
        raise RuntimeError(f"Could not load {MESH_FOLDER}/Head.Head")

    bounds = head_mesh.get_bounds()
    ext = bounds.box_extent
    origin = bounds.origin
    max_dim = max(ext.x, ext.y, ext.z) * 2.0
    # Ten24 calibrated head height is ~36.0 cm.
    # glTF stored in mm (~360) gets multiplied by 100 by UE glTF importer -> ~36,057 cm -> scale 0.001.
    if max_dim > 5000.0:
        scale_val = 0.001
    elif max_dim > 120.0:
        scale_val = 0.1
    elif max_dim < 5.0:
        scale_val = 100.0
    else:
        scale_val = 1.0

    # glTF +Z (face front) imports along UE5 +Y; rotate Yaw = -90 deg so face points along +X toward CineCamera at (112, 0, 144)
    target_center = unreal.Vector(0.0, 0.0, 144.0)
    # Rotate origin offset by Yaw = -90 deg: (x', y') = (y, -x)
    ox, oy, oz = origin.x * scale_val, origin.y * scale_val, origin.z * scale_val
    rot_ox, rot_oy = oy, -ox
    spawn_loc = unreal.Vector(
        target_center.x - rot_ox,
        target_center.y - rot_oy,
        target_center.z - oz,
    )
    spawn_rot = unreal.Rotator(0.0, -90.0, 0.0)
    scale_vec = unreal.Vector(scale_val, scale_val, scale_val)

    spawned = []
    for name in MESH_NAMES:
        mesh = unreal.EditorAssetLibrary.load_asset(f"{MESH_FOLDER}/{name}.{name}")
        if mesh is None:
            continue
        actor = actor_subsys.spawn_actor_from_class(unreal.StaticMeshActor, spawn_loc, spawn_rot)
        actor.set_actor_label(f"PreviewV8_{name}")
        actor.static_mesh_component.set_static_mesh(mesh)
        actor.set_actor_scale3d(scale_vec)
        spawned.append(name)

    # Create a clean matte dark-charcoal studio wall material so walls look like a film stage (not white grid)
    wall_mat_path = "/Game/BioFrame/M_StudioBackdrop"
    if unreal.EditorAssetLibrary.does_asset_exist(wall_mat_path):
        wall_mat = unreal.EditorAssetLibrary.load_asset(wall_mat_path)
    else:
        asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
        wall_mat = asset_tools.create_asset("M_StudioBackdrop", "/Game/BioFrame", unreal.Material, unreal.MaterialFactoryNew())
        mel = unreal.MaterialEditingLibrary
        col = mel.create_material_expression(wall_mat, unreal.MaterialExpressionConstant3Vector, -300, -100)
        col.set_editor_property("constant", unreal.LinearColor(0.035, 0.04, 0.045, 1.0))
        rough = mel.create_material_expression(wall_mat, unreal.MaterialExpressionConstant, -300, 120)
        rough.set_editor_property("r", 0.88)
        mel.connect_material_property(col, "", unreal.MaterialProperty.MP_BASE_COLOR)
        mel.connect_material_property(rough, "", unreal.MaterialProperty.MP_ROUGHNESS)
        mel.recompile_material(wall_mat)
        unreal.EditorAssetLibrary.save_loaded_asset(wall_mat)

    # Calibrate studio lights for natural film portrait exposure (avoid blowing out face) and apply matte backdrop
    for actor in actor_subsys.get_all_level_actors():
        lbl = actor.get_actor_label()
        if lbl.startswith("Studio_") and isinstance(actor, unreal.StaticMeshActor):
            actor.static_mesh_component.set_material(0, wall_mat)
        elif lbl == "RectLight_Key" and isinstance(actor, unreal.RectLight):
            loc = unreal.Vector(135.0, -110.0, 195.0)
            rot = unreal.MathLibrary.find_look_at_rotation(loc, unreal.Vector(0.0, 0.0, 144.0))
            actor.set_actor_location_and_rotation(loc, rot, False, True)
            actor.rect_light_component.set_intensity(18.0)
            actor.rect_light_component.set_light_color(unreal.LinearColor(1.0, 0.94, 0.88, 1.0))
        elif lbl == "RectLight_Fill" and isinstance(actor, unreal.RectLight):
            loc = unreal.Vector(120.0, 125.0, 165.0)
            rot = unreal.MathLibrary.find_look_at_rotation(loc, unreal.Vector(0.0, 0.0, 144.0))
            actor.set_actor_location_and_rotation(loc, rot, False, True)
            actor.rect_light_component.set_intensity(6.5)
            actor.rect_light_component.set_light_color(unreal.LinearColor(0.84, 0.91, 1.0, 1.0))
        elif lbl == "SkyLight_Ambient" and isinstance(actor, unreal.SkyLight):
            actor.light_component.set_intensity(0.18)

    # Spawn a PlayerStart at clean close portrait distance (50 cm) facing the head
    cam_loc = unreal.Vector(50.0, 0.0, 146.0)
    cam_rot = unreal.MathLibrary.find_look_at_rotation(cam_loc, unreal.Vector(0.0, 0.0, 144.0))
    ps = actor_subsys.spawn_actor_from_class(unreal.PlayerStart, cam_loc, cam_rot)
    ps.set_actor_label("Studio_PlayerStart")

    level_subsys.save_current_level()
    print(json.dumps({
        "status": "ok",
        "head_bounds_extent": [ext.x, ext.y, ext.z],
        "head_bounds_origin": [origin.x, origin.y, origin.z],
        "max_dim_raw": max_dim,
        "applied_scale": scale_val,
        "spawned": spawned,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
