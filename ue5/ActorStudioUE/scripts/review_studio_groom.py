"""Mount and photograph a groom on the studio character in a running UE editor."""
from pathlib import Path
import tempfile
import time

import unreal


PROJECT = Path(unreal.Paths.convert_relative_path_to_full(unreal.Paths.project_dir()))
EVIDENCE = PROJECT / "Saved" / "Screenshots" / "Groom"
CUSTOM = "/Game/BioHuman/Grooms"
STUDIO = "/Game/BioHuman/MetaHumans/MHC_EastAsian_Host"
CATALOG = "/MetaHumanCharacter/Optional/Grooms"
ACTORS = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
EDITOR = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem)
ASSETS = unreal.EditorAssetLibrary


def actor(label):
    return next(item for item in ACTORS.get_all_level_actors() if item.get_actor_label() == label)


def mount(asset, binding, material=None):
    component = actor("BioActor_MHC_Hair").get_component_by_class(unreal.GroomComponent)
    component.set_binding_asset(None)
    component.set_groom_asset(asset)
    component.set_binding_asset(binding)
    component.set_editor_property("override_materials", [])
    if material:
        for index in range(max(1, component.get_num_materials())):
            component.set_material(index, material)
    component.set_visibility(True, True)
    component.set_hidden_in_game(False, True)
    print("Mounted", asset.get_path_name(), binding.get_path_name())


def native_style(name):
    template = ASSETS.load_asset(f"{CATALOG}/Bindings/Hair/{name}_Binding")
    if not template:
        raise ValueError(name)
    face_mesh = actor("BioActor_MHC_Face").get_component_by_class(unreal.SkeletalMeshComponent).skeletal_mesh_asset
    bind_path = f"{CUSTOM}/Review/GB_{name}"
    if ASSETS.does_asset_exist(bind_path):
        binding = ASSETS.load_asset(bind_path)
    else:
        binding = unreal.GroomLibrary.create_new_groom_binding_asset_with_path(
            bind_path, template.groom, face_mesh, 100, template.target_skeletal_mesh, 0
        )
    if not binding:
        raise RuntimeError(f"Binding failed for {name}")
    material = ASSETS.load_asset(f"{STUDIO}/Grooms/MI_WI_Hair_L_Straight_Hair")
    mount(template.groom, binding, material)


def custom_style(abc, name, native_space=False, source_style=None, dynamics=False):
    groom_path = f"{CUSTOM}/Review/{name}"
    binding_path = f"{CUSTOM}/Review/GB_{name}"
    if not ASSETS.does_asset_exist(groom_path):
        task = unreal.AssetImportTask()
        task.filename = str(abc)
        task.destination_path = f"{CUSTOM}/Review"
        task.destination_name = name
        task.automated = True
        task.save = True
        options = unreal.GroomImportOptions()
        conversion = unreal.GroomConversionSettings()
        conversion.rotation = unreal.Vector(0 if native_space else 90, 0, 0)
        conversion.scale = unreal.Vector(1, 1, 1) if native_space else unreal.Vector(100, -100, 100)
        options.conversion_settings = conversion
        task.options = options
        unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    asset = ASSETS.load_asset(groom_path)
    if not asset:
        raise RuntimeError(f"Import failed for {abc}")
    if dynamics:
        groups = asset.get_editor_property("hair_groups_physics")
        if not all(g.get_editor_property("solver_settings").get_editor_property("enable_simulation") for g in groups):
            current = actor("BioActor_MHC_Hair").get_component_by_class(unreal.GroomComponent)
            if current.groom_asset == asset:
                current.set_binding_asset(None)
                current.set_groom_asset(None)
            shoulder_dynamics(asset)
    face_mesh = actor("BioActor_MHC_Face").get_component_by_class(unreal.SkeletalMeshComponent).skeletal_mesh_asset
    binding = ASSETS.load_asset(binding_path) if ASSETS.does_asset_exist(binding_path) else None
    if not binding:
        template = ASSETS.load_asset(f"{CATALOG}/Bindings/Hair/{source_style}_Binding") if source_style else None
        if source_style and not template:
            raise ValueError(f"Missing source binding for {source_style}")
        source_mesh = template.target_skeletal_mesh if template else None
        binding = unreal.GroomLibrary.create_new_groom_binding_asset_with_path(binding_path, asset, face_mesh, 100, source_mesh, 0)
        if not binding:
            raise RuntimeError(f"Binding failed for {name}")
        ASSETS.save_loaded_asset(binding)
    material = ASSETS.load_asset(f"{CUSTOM}/MI_StudioFineHair75")
    mount(asset, binding, material)


def softbox_lighting():
    target = unreal.Vector(8, 0, 138)
    # Broad frontal sources retain tonal detail in black hair. The practical
    # lights the wall without casting an orange specular streak across the head.
    lights = (
        ("RectLight_Key", (120, -91, 194), 20, 140, 106, (1.0, 0.97, 0.94), 0.8),
        ("RectLight_Fill", (122, 78, 153), 6.5, 160, 138, (0.88, 0.94, 1.0), 0.63),
        ("RectLight_Rim", (-69, 73, 192), 10, 118, 100, (0.86, 0.92, 1.0), 0.45),
    )
    for label, xyz, power, width, height, color, gloss in lights:
        lamp = actor(label)
        lamp.modify()
        c = lamp.get_component_by_class(unreal.RectLightComponent)
        c.modify()
        c.set_mobility(unreal.ComponentMobility.MOVABLE)
        location = unreal.Vector(*xyz)
        lamp.set_actor_location_and_rotation(location, unreal.MathLibrary.find_look_at_rotation(location, target), False, True)
        c.set_intensity(power)
        c.set_light_color(unreal.LinearColor(*color, 1), False)
        c.set_source_width(width)
        c.set_source_height(height)
        c.set_editor_property("specular_scale", gloss)
    desk = actor("PointLight_DeskLamp").get_component_by_class(unreal.PointLightComponent)
    desk.modify()
    desk.set_intensity(7.0)
    desk.set_editor_property("specular_scale", 0.25)


def neutral_hair():
    source = f"{CUSTOM}/MI_ModelRef_NaturalMHHair"
    dest = f"{CUSTOM}/Review/MI_Studio_DarkBrown"
    mat = ASSETS.load_asset(dest) if ASSETS.does_asset_exist(dest) else ASSETS.duplicate_asset(source, dest)
    editing = unreal.MaterialEditingLibrary
    values = {
        "hairMelanin": 0.84, "hairRedness": 0.045, "MelaninVariationFine": 0.12,
        "MelaninVariationRough": 0.045, "HairRoughness": 0.49, "Roughness": 0.49,
        "RoughnessOverall": 0.58, "RoughnessTRT": 0.48, "RIntensity": 0.14,
        "TRTIntensity": 0.040, "TRTSaturation": 0.3, "Spec0": 0.29, "Spec1": 0.38,
    }
    mat.modify()
    for name, value in values.items():
        editing.set_material_instance_scalar_parameter_value(mat, name, value)
        actual = editing.get_material_instance_scalar_parameter_value(mat, name)
        if abs(actual - value) > 0.0001:
            raise ValueError(f"Material parameter {name} read back as {actual}, expected {value}")
    editing.update_material_instance(mat)
    ASSETS.save_loaded_asset(mat)
    comp = actor("BioActor_MHC_Hair").get_component_by_class(unreal.GroomComponent)
    for i in range(max(1, comp.get_num_materials())):
        comp.set_material(i, mat)
    return mat


def portrait_hair_light():
    softbox_lighting()
    for label, intensity in (("RectLight_Key", 23.5), ("RectLight_Fill", 9.0), ("RectLight_Rim", 12.0)):
        actor(label).get_component_by_class(unreal.RectLightComponent).set_intensity(intensity)
    label = "RectLight_HairSoft"
    light = next((a for a in ACTORS.get_all_level_actors() if a.get_actor_label() == label), None)
    position = unreal.Vector(47, 35, 217)
    direction = unreal.MathLibrary.find_look_at_rotation(position, unreal.Vector(7, 0, 140))
    if not light:
        light = ACTORS.spawn_actor_from_class(unreal.RectLight, position, direction)
        light.set_actor_label(label)
    component = light.get_component_by_class(unreal.RectLightComponent)
    component.set_mobility(unreal.ComponentMobility.MOVABLE)
    light.set_actor_location_and_rotation(position, direction, False, True)
    component.set_source_width(91)
    component.set_source_height(32)
    component.set_editor_property("intensity_units", unreal.LightUnits.CANDELAS)
    component.set_intensity(1.6)
    component.set_light_color(unreal.LinearColor(0.84, 0.91, 1.0, 1.0), False)
    component.set_editor_property("specular_scale", 0.91)


def shoulder_dynamics(asset):
    if not asset.get_path_name().startswith(f"{CUSTOM}/Review/"):
        raise ValueError("Use the review groom when applying its physics settings")
    template = unreal.load_asset(f"{STUDIO}/Grooms/Hair_L_Straight.Hair_L_Straight")
    physics = template.get_editor_property("hair_groups_physics")
    if len(physics) != len(asset.get_editor_property("hair_groups_physics")):
        raise ValueError("Shoulder groom has different simulation groups")
    asset.modify()
    # Request interpolation data while the asset is detached. The renderer
    # needs these buffers before a Niagara solver can be registered.
    asset.set_editor_property("enable_global_interpolation", True)
    for index, group in enumerate(physics):
        solver = group.get_editor_property("solver_settings")
        solver.set_editor_property("enable_simulation", True)
        group.set_editor_property("solver_settings", solver)
        physics[index] = group
    asset.set_editor_property("hair_groups_physics", physics)
    if not all(g.get_editor_property("solver_settings").get_editor_property("enable_simulation")
               for g in asset.get_editor_property("hair_groups_physics")):
        raise RuntimeError("Simulation settings did not persist on the groom")
    ASSETS.save_loaded_asset(asset)


def fit_collarbone_dynamics(asset):
    """Keep the shorter cut supported above the collar during live simulation."""
    source = ASSETS.load_asset(f"{STUDIO}/Grooms/Hair_L_Straight")
    rod_system = ASSETS.load_asset("/HairStrands/Emitters/StableRodsSystem")
    physics = source.get_editor_property("hair_groups_physics")
    if len(physics) != 2 or len(asset.get_editor_property("hair_groups_physics")) != 2:
        raise ValueError("Expected the two imported guide groups for the collarbone cut")
    current = actor("BioActor_MHC_Hair").get_component_by_class(unreal.GroomComponent)
    if current.groom_asset == asset:
        raise RuntimeError("Detach the groom before rebuilding its simulation buffers")
    asset.modify()
    asset.set_editor_property("enable_global_interpolation", True)
    for index, group in enumerate(physics):
        solver = group.get_editor_property("solver_settings")
        solver.set_editor_property("enable_simulation", True)
        solver.set_editor_property("niagara_solver", unreal.GroomNiagaraSolvers.COSSERAT_RODS)
        solver.set_editor_property("custom_system", rod_system)
        solver.set_editor_property("gravity_preloading", 0.0)
        group.set_editor_property("solver_settings", solver)

        forces = group.get_editor_property("external_forces")
        forces.set_editor_property("gravity_vector", unreal.Vector(0, 0, -85))
        forces.set_editor_property("air_drag", 0.52)
        group.set_editor_property("external_forces", forces)

        constraints = group.get_editor_property("material_constraints")
        bend = constraints.get_editor_property("bend_constraint")
        bend.set_editor_property("bend_stiffness", 0.85)
        bend.set_editor_property("bend_damping", 0.11)
        bend.set_editor_property("project_bend", True)
        # The long source style releases almost all bend resistance after the
        # first quarter. The tucked section of this cut extends to mid-length.
        scale = bend.get_editor_property("bend_scale")
        last = 0.18 if index == 0 else 0.12
        keys = ((0, 1), (0.38, 0.82), (0.72, 0.42), (1, last))
        curve = ",".join(f"(InterpMode=RCIM_Cubic,Time={x},Value={y})" for x, y in keys)
        scale.import_text(f"(EditorCurveData=(Keys=({curve})),ExternalCurve=None)")
        bend.set_editor_property("bend_scale", scale)
        constraints.set_editor_property("bend_constraint", bend)
        collision = constraints.get_editor_property("collision_constraint")
        collision.set_editor_property("collision_radius", 0.35)
        constraints.set_editor_property("collision_constraint", collision)
        group.set_editor_property("material_constraints", constraints)
        strands = group.get_editor_property("strands_parameters")
        strands.set_editor_property("strands_size", unreal.GroomStrandsSize.SIZE32)
        strands.set_editor_property("strands_smoothing", 0.0)
        # Effective thickness of one motion guide representing a small bundle.
        # Rendered fibres retain the separate diameters stored in the Alembic.
        strands.set_editor_property("strands_thickness", 0.10)
        group.set_editor_property("strands_parameters", strands)
        physics[index] = group
    asset.set_editor_property("hair_groups_physics", physics)
    for group in asset.get_editor_property("hair_groups_physics"):
        forces = group.get_editor_property("external_forces")
        bend = group.get_editor_property("material_constraints").get_editor_property("bend_constraint")
        if abs(forces.get_editor_property("gravity_vector").z + 85) > 0.01 or (
            "Time=0.720000" not in bend.get_editor_property("bend_scale").export_text()
        ):
            raise RuntimeError("The collarbone simulation settings did not round-trip")
    if not ASSETS.save_loaded_asset(asset):
        raise RuntimeError("Could not save the groom simulation settings")


def portrait_groom_highlights(material=None, sculpted_crown=False):
    hair = actor("BioActor_MHC_Hair").get_component_by_class(unreal.GroomComponent)
    source = f"{CUSTOM}/Review/MI_Studio_DarkBrown"
    dest = f"{CUSTOM}/Review/MI_Studio_PortraitStrands"
    mat = material
    if mat is None:
        mat = ASSETS.load_asset(dest) if ASSETS.does_asset_exist(dest) else ASSETS.duplicate_asset(source,dest)
    edit = unreal.MaterialEditingLibrary
    values = {"hairMelanin":.82, "hairRedness":.019, "HairRoughness":.47,
              "Roughness":.47, "RoughnessOverall":.55, "RIntensity":.20,
              "TRTIntensity":.042, "Spec0":.35, "RoughnessVariation":.22}
    if sculpted_crown:
        values.update({"hairMelanin": .833, "HairRoughness": .432, "Roughness": .432,
                       "RoughnessOverall": .527, "RoughnessTRT": .451, "RIntensity": .177,
                       "TRTIntensity": .048, "Spec0": .339, "RoughnessVariation": .25,
                       "MelaninVariationFine": .16, "MelaninVariationRough": .073})
    for name, value in values.items():
        edit.set_material_instance_scalar_parameter_value(mat,name,value)
        if abs(edit.get_material_instance_scalar_parameter_value(mat,name)-value)>.0001:
            raise ValueError(f"Could not set {name} on the portrait groom")
    edit.update_material_instance(mat)
    ASSETS.save_loaded_asset(mat)
    hair.modify()
    hair.set_lighting_channels(True,True,False)
    for i in range(hair.get_num_materials()):
        hair.set_material(i,mat)
    label="RectLight_CrownReflection"
    position=unreal.Vector(14,29,214) if sculpted_crown else unreal.Vector(30,27,217)
    direction=unreal.MathLibrary.find_look_at_rotation(position,unreal.Vector(4,0,142))
    lamp=next((a for a in ACTORS.get_all_level_actors() if a.get_actor_label()==label),None)
    if not lamp:
        lamp=ACTORS.spawn_actor_from_class(unreal.RectLight,position,direction)
        lamp.set_actor_label(label)
    lamp.modify()
    component=lamp.get_component_by_class(unreal.RectLightComponent)
    component.set_mobility(unreal.ComponentMobility.MOVABLE)
    lamp.set_actor_location_and_rotation(position,direction,False,True)
    component.set_lighting_channels(False,True,False)
    component.set_source_width(64 if sculpted_crown else 79)
    component.set_source_height(24 if sculpted_crown else 29)
    component.set_editor_property("intensity_units",unreal.LightUnits.CANDELAS)
    component.set_intensity(3.45 if sculpted_crown else 4.9)
    component.set_indirect_lighting_intensity(0)
    component.set_light_color(unreal.LinearColor(.75,.85,1.0,1),False)
    return mat


def apply_collarbone_to_scene(style="StudioFineHair75"):
    """Use the verified studio groom, lighting and face collision in the open level."""
    import studio_forelock_lighting as lighting

    if style != "StudioFineHair75":
        raise ValueError(f"The retained studio groom is StudioFineHair75. Requested {style}.")
    asset = ASSETS.load_asset(f"{CUSTOM}/GA_{style}")
    binding = ASSETS.load_asset(f"{CUSTOM}/GB_{style}")
    target = actor("BioActor_MHC_Face").get_component_by_class(unreal.SkeletalMeshComponent).skeletal_mesh_asset
    if not asset or not binding or binding.groom != asset or binding.target_skeletal_mesh != target:
        raise ValueError("The studio groom needs its matching face binding")
    material = ASSETS.load_asset(f"{CUSTOM}/MI_{style}")
    if not material:
        raise ValueError("Could not load the studio strand material")
    hair_actor = actor("BioActor_MHC_Hair")
    hair = hair_actor.get_component_by_class(unreal.GroomComponent)
    hair_actor.modify()
    hair.modify()
    mount(asset, binding, material)
    hair.set_physics_asset(target.get_editor_property("physics_asset"))
    settings = hair.get_editor_property("simulation_settings")
    setup = settings.get_editor_property("simulation_setup")
    setup.set_editor_property("local_bone", "head")
    setup.set_editor_property("linear_velocity_scale", 0.65)
    setup.set_editor_property("angular_velocity_scale", 0.65)
    settings.set_editor_property("simulation_setup", setup)
    hair.set_editor_property("simulation_settings", settings)
    lighting.apply_underlock70(hair, material)
    return hair


def capture(label, view="front", width=1280):
    """Photograph the main viewport. SceneCapture2D can omit strand grooms."""
    world = EDITOR.get_editor_world()
    for command in ("r.HairStrands.Enable 1", "t.IdleWhenNotForeground 0", "r.HighResScreenshotDelay 12"):
        unreal.SystemLibrary.execute_console_command(world, command)
    camera = actor("CineCamera_BioFrame85mm")
    cine = camera.get_cine_camera_component()
    location, rotation, fov = camera.get_actor_location(), camera.get_actor_rotation(), cine.field_of_view
    subject = unreal.Vector(5, 0, 136.8)
    if view == "hairline":
        subject = unreal.Vector(9, 0, 145.8)
        location = unreal.Vector(130, 0, 148.5)
        rotation = unreal.MathLibrary.find_look_at_rotation(location, subject)
        fov = 16.5
    if view == "three-quarter":
        location = unreal.Vector(134, 82, 145)
        rotation = unreal.MathLibrary.find_look_at_rotation(location, subject)
        fov = 27.5
    if view in ("temple-left", "temple-right"):
        side = 1 if view == "temple-left" else -1
        subject = unreal.Vector(7, side * 2.2, 139.0)
        location = unreal.Vector(129, side * 67, 146)
        rotation = unreal.MathLibrary.find_look_at_rotation(location, subject)
        fov = 17.5
    if view in ("nape-left", "nape-right"):
        side = 1 if view == "nape-left" else -1
        subject = unreal.Vector(3, side * 3.6, 131.0)
        location = unreal.Vector(133, side * 82, 137.5)
        rotation = unreal.MathLibrary.find_look_at_rotation(location, subject)
        fov = 14.5
    if view == "crown":
        subject = unreal.Vector(6, 0, 146)
        location = unreal.Vector(89, -13, 209)
        rotation = unreal.MathLibrary.find_look_at_rotation(location, subject)
        fov = 16.5
    shot_camera = camera
    if view != "front":
        shot_camera = ACTORS.spawn_actor_from_class(unreal.CineCameraActor, location, rotation, transient=True)
        lens = shot_camera.get_cine_camera_component()
        lens.set_field_of_view(fov)
        focus = lens.focus_settings
        focus.manual_focus_distance = (location - subject).length()
        lens.focus_settings = focus
        lens.current_aperture = 8
        if cine.post_process_settings.override_depth_of_field_use_hair_depth:
            pp = lens.post_process_settings
            pp.override_depth_of_field_use_hair_depth = True
            pp.depth_of_field_use_hair_depth = cine.post_process_settings.depth_of_field_use_hair_depth
            lens.post_process_settings = pp
    directory = EVIDENCE / label
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"{view}.png"
    EDITOR.set_level_viewport_camera_info(location, rotation)
    task = unreal.AutomationLibrary.take_high_res_screenshot(
        width, round(width * 9 / 16), str(output), camera=shot_camera,
        mask_enabled=False, capture_hdr=False, delay=0.5,
    )
    if view != "front":
        def finish(_delta):
            if task.is_task_done():
                unreal.unregister_slate_post_tick_callback(handle)
                ACTORS.destroy_actor(shot_camera)
        handle = unreal.register_slate_post_tick_callback(finish)
    return task


def refresh_face_groom_bindings():
    # Reloading a map in the same editor can leave the eyebrow and lash render
    # resources empty even though their assets and binding pointers are valid.
    for subject in ACTORS.get_all_level_actors():
        if subject.get_actor_label() not in ("BioActor_MHC_Eyebrows", "BioActor_MHC_Eyelashes"):
            continue
        groom = subject.get_component_by_class(unreal.GroomComponent)
        if not groom or not groom.groom_asset or not groom.binding_asset:
            continue
        asset, binding = groom.groom_asset, groom.binding_asset
        materials = list(groom.get_editor_property("override_materials"))
        groom.set_binding_asset(None)
        groom.set_groom_asset(None)
        groom.set_groom_asset(asset)
        groom.set_binding_asset(binding)
        if list(groom.get_editor_property("override_materials")) != materials:
            groom.set_editor_property("override_materials", materials)


def capture_series(label, views, width=1920):
    """Warm up the first portrait view and wait for each image to reach disk."""
    views = tuple(views)
    if not views:
        return None
    refresh_face_groom_bindings()
    # A cold level viewport can omit strands on the first portrait exposure.
    warmup = tempfile.TemporaryDirectory(prefix="studio-groom-view-")
    shots = [(label, view) for view in views]
    shots.insert(0, (Path(warmup.name), views[0]))
    remaining = iter(shots)
    state = {"capturing": False, "task": None, "ready_at": time.monotonic() + 1}

    def tick(_delta):
        if state["capturing"] or time.monotonic() < state["ready_at"]:
            return
        task = state["task"]
        if task is not None:
            path = state["output"]
            if not task.is_task_done() or not path.is_file() or path.stat().st_mtime_ns == state["old_time"]:
                return
            state["task"] = None
            state["ready_at"] = time.monotonic() + 0.8
            return
        item = next(remaining, None)
        if item is None:
            unreal.unregister_slate_post_tick_callback(state["handle"])
            warmup.cleanup()
            return
        destination, view = item
        path = EVIDENCE / destination / f"{view}.png"
        state["output"] = path
        state["old_time"] = path.stat().st_mtime_ns if path.exists() else None
        # Import and resource initialization can tick Slate inside the screenshot call.
        state["capturing"] = True
        try:
            state["task"] = capture(destination, view, width)
        except Exception:
            unreal.unregister_slate_post_tick_callback(state["handle"])
            warmup.cleanup()
            raise
        finally:
            state["capturing"] = False

    state["handle"] = unreal.register_slate_post_tick_callback(tick)
    return state["handle"]
