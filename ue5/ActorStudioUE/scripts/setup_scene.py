"""UE5.6+ Editor Python script: build Lumen studio room /Game/Maps/L_BioFrameStudio, 85mm f/2.0 CineCamera, scan-v6 lighting, and BioFrame MPCs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

MAP_ASSET_PATH = "/Game/Maps/L_BioFrameStudio"
MPC_AFFECT_PATH = "/Game/BioFrame/MPC_BioFrameAffect"
MPC_OCULAR_PATH = "/Game/BioFrame/MPC_BioFrameOcular"

# Canonical scan-v6 lighting coordinates from web/scan-v6/optics.js (mm in glTF Y-up)
SCAN_V6_LIGHTS_GLTF_MM = {
    "key": {"pos_mm": (-220.0, 190.0, 280.0), "target_mm": (0.0, -20.0, 0.0), "size_cm": (135.0, 96.0), "intensity": 2.15},
    "fill": {"pos_mm": (200.0, 80.0, 260.0), "target_mm": (0.0, -20.0, 0.0), "size_cm": (185.0, 185.0), "intensity": 0.65},
}

CAMERA_CONFIG = {
    "name": "CineCamera_BioFrame85mm",
    "focal_length_mm": 85.0,
    "aperture_fstop": 2.0,
    "aperture_range": (1.8, 2.8),
    "sensor_width_mm": 36.0,
    "sensor_height_mm": 24.0,
    "presets": {
        "closeup": {"pos_gltf_m": (0.0, 1.44, 1.12), "target_gltf_m": (0.0, 1.42, 0.05), "focal_mm": 85.0, "fstop": 2.0},
        "wide": {"pos_gltf_m": (0.0, 1.38, 2.10), "target_gltf_m": (0.0, 1.28, 0.05), "focal_mm": 50.0, "fstop": 2.8},
        "eyes": {"pos_gltf_m": (0.0, 1.44, 0.58), "target_gltf_m": (0.0, 1.44, 0.06), "focal_mm": 85.0, "fstop": 1.8},
    },
}


def gltf_pos_to_ue5_cm(xyz_m: tuple[float, float, float]) -> tuple[float, float, float]:
    """Convert glTF RHS Y-up metres -> UE5 LHS Z-up cm: (Z*100, -X*100, Y*100)."""
    x, y, z = float(xyz_m[0]), float(xyz_m[1]), float(xyz_m[2])
    return (z * 100.0, -x * 100.0, y * 100.0)


def gltf_mm_to_ue5_cm_offset(xyz_mm: tuple[float, float, float], head_origin_ue5_cm: tuple[float, float, float] = (0.0, 0.0, 144.0)) -> tuple[float, float, float]:
    """Convert head-local glTF mm offset -> UE5 world cm."""
    dx, dy, dz = gltf_pos_to_ue5_cm((xyz_mm[0] / 1000.0, xyz_mm[1] / 1000.0, xyz_mm[2] / 1000.0))
    return (head_origin_ue5_cm[0] + dx, head_origin_ue5_cm[1] + dy, head_origin_ue5_cm[2] + dz)


MPC_AFFECT_DEFAULTS: dict[str, float] = {
    "Arousal": 0.25,
    "Valence": 0.15,
    "Restraint": 0.15,
    "BreathPhase": 0.0,
    "BreathHz": 0.24,
    "Vasodilation": 0.02,
    "Sweat": 0.08,
    "TearWetness": 0.35,
    "WrinkleBrowDown": 0.0,
    "WrinkleBrowInnerUp": 0.0,
    "WrinkleCheekSquint": 0.0,
    "WrinkleNoseSneer": 0.0,
    "WrinkleMouthSmile": 0.0,
}

MPC_OCULAR_DEFAULTS: dict[str, float] = {
    "PupilRadiusMm": 2.15,
    "TearFilm": 0.85,
    "MeniscusWetness": 0.72,
    "BlinkPulse": 0.0,
    "UpperLidL": 0.0,
    "UpperLidR": 0.0,
    "LowerLidL": 0.0,
    "LowerLidR": 0.0,
    "Closure": 0.0,
    "ScleraVasodilation": 0.0,
    "Melanin": 0.89,
    "Amber": 0.35,
    "Steps": 60.0,
}


def get_scene_manifest() -> dict[str, Any]:
    """Return deterministic scene geometry, Lumen PPV, camera, light, and MPC specification."""
    return {
        "map_path": MAP_ASSET_PATH,
        "lumen": {
            "dynamic_global_illumination": "LUMEN",
            "reflection_method": "LUMEN",
            "tone_curve": "ACES_FILMIC",
            "unbound_post_process": True,
        },
        "camera": CAMERA_CONFIG,
        "lights_ue5_cm": {
            k: {
                "location_cm": gltf_mm_to_ue5_cm_offset(tuple(v["pos_mm"])),  # type: ignore[arg-type]
                "target_cm": gltf_mm_to_ue5_cm_offset(tuple(v["target_mm"])),  # type: ignore[arg-type]
                "intensity": v["intensity"],
            }
            for k, v in SCAN_V6_LIGHTS_GLTF_MM.items()
        },
        "mpc_affect": {
            "path": MPC_AFFECT_PATH,
            "scalars": list(MPC_AFFECT_DEFAULTS.keys()),
        },
        "mpc_ocular": {
            "path": MPC_OCULAR_PATH,
            "scalars": list(MPC_OCULAR_DEFAULTS.keys()),
            "vectors": ["GazeDirL", "GazeDirR"],
        },
    }


def _create_mpc_asset(
    unreal_mod: Any,
    asset_path: str,
    scalars: list[str],
    vectors: list[str] | None = None,
    defaults: dict[str, float] | None = None,
) -> Any:
    package_path, asset_name = asset_path.rsplit("/", 1)
    asset_tools = unreal_mod.AssetToolsHelpers.get_asset_tools()
    if unreal_mod.EditorAssetLibrary.does_asset_exist(asset_path):
        mpc = unreal_mod.EditorAssetLibrary.load_asset(asset_path)
    else:
        factory = unreal_mod.MaterialParameterCollectionFactoryNew()
        mpc = asset_tools.create_asset(asset_name, package_path, unreal_mod.MaterialParameterCollection, factory)

    scalar_defaults = defaults or {}
    scalar_params = []
    for name in scalars:
        param = unreal_mod.CollectionScalarParameter()
        param.set_editor_property("parameter_name", name)
        param.set_editor_property("default_value", float(scalar_defaults.get(name, 0.0)))
        scalar_params.append(param)
    mpc.set_editor_property("scalar_parameters", scalar_params)

    if vectors:
        vec_params = []
        for name in vectors:
            param = unreal_mod.CollectionVectorParameter()
            param.set_editor_property("parameter_name", name)
            param.set_editor_property("default_value", unreal_mod.LinearColor(1.0, 0.0, 0.0, 1.0))
            vec_params.append(param)
        mpc.set_editor_property("vector_parameters", vec_params)

    unreal_mod.EditorAssetLibrary.save_loaded_asset(mpc)
    return mpc


def setup_scene() -> dict[str, Any]:
    """Create /Game/Maps/L_BioFrameStudio in UE5 Editor (or return manifest if run outside UE5)."""
    manifest = get_scene_manifest()
    try:
        import unreal  # type: ignore[import-not-found]
    except ImportError:
        print("[setup_scene] unreal module unavailable outside UE5 Editor; validated manifest:")
        print(json.dumps(manifest, indent=2))
        return manifest

    level_subsys = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    actor_subsys = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    level_subsys.new_level(MAP_ASSET_PATH)

    # 1. Material Parameter Collections for BioFrameAffect & BioFrameOcular
    _create_mpc_asset(unreal, MPC_AFFECT_PATH, manifest["mpc_affect"]["scalars"], defaults=MPC_AFFECT_DEFAULTS)
    _create_mpc_asset(
        unreal,
        MPC_OCULAR_PATH,
        manifest["mpc_ocular"]["scalars"],
        manifest["mpc_ocular"]["vectors"],
        defaults=MPC_OCULAR_DEFAULTS,
    )

    # 2. Scanned-grade interior studio room enclosure (floor, back wall, side walls, ceiling)
    cube_mesh = unreal.EditorAssetLibrary.load_asset("/Engine/BasicShapes/Cube.Cube")
    room_specs = [
        ("Studio_Floor", unreal.Vector(0.0, 0.0, -5.0), unreal.Vector(6.0, 6.0, 0.1)),
        ("Studio_BackWall", unreal.Vector(-220.0, 0.0, 160.0), unreal.Vector(0.1, 6.0, 3.4)),
        ("Studio_SideWallL", unreal.Vector(0.0, -280.0, 160.0), unreal.Vector(6.0, 0.1, 3.4)),
        ("Studio_SideWallR", unreal.Vector(0.0, 280.0, 160.0), unreal.Vector(6.0, 0.1, 3.4)),
        ("Studio_Ceiling", unreal.Vector(0.0, 0.0, 330.0), unreal.Vector(6.0, 6.0, 0.1)),
    ]
    for label, loc, scale in room_specs:
        wall = actor_subsys.spawn_actor_from_class(unreal.StaticMeshActor, loc)
        wall.set_actor_label(label)
        wall.static_mesh_component.set_static_mesh(cube_mesh)
        wall.set_actor_scale3d(scale)

    # 3. Unbound Lumen PostProcessVolume with ACES Filmic grading
    ppv = actor_subsys.spawn_actor_from_class(unreal.PostProcessVolume, unreal.Vector(0.0, 0.0, 150.0))
    ppv.set_actor_label("PPV_LumenStudio")
    ppv.set_editor_property("unbound", True)
    settings = ppv.get_editor_property("settings")
    settings.set_editor_property("override_dynamic_global_illumination_method", True)
    settings.set_editor_property("dynamic_global_illumination_method", unreal.DynamicGlobalIlluminationMethod.LUMEN)
    settings.set_editor_property("override_reflection_method", True)
    settings.set_editor_property("reflection_method", unreal.ReflectionMethod.LUMEN)
    ppv.set_editor_property("settings", settings)

    # 4. Scan-v6 Key & Fill RectLights converted from glTF mm -> UE5 cm + soft SkyLight
    for light_key, light_spec in manifest["lights_ue5_cm"].items():
        lx, ly, lz = light_spec["location_cm"]
        tx, ty, tz = light_spec["target_cm"]
        loc = unreal.Vector(lx, ly, lz)
        tgt = unreal.Vector(tx, ty, tz)
        rot = unreal.MathLibrary.find_look_at_rotation(loc, tgt)
        rect = actor_subsys.spawn_actor_from_class(unreal.RectLight, loc, rot)
        rect.set_actor_label(f"RectLight_{light_key.capitalize()}")
        comp = rect.rect_light_component
        comp.set_intensity(float(light_spec["intensity"]) * 450.0)
        raw_size = SCAN_V6_LIGHTS_GLTF_MM[light_key]["size_cm"]
        comp.set_source_width(float(raw_size[0]))
        comp.set_source_height(float(raw_size[1]))

    sky = actor_subsys.spawn_actor_from_class(unreal.SkyLight, unreal.Vector(0.0, 0.0, 260.0))
    sky.set_actor_label("SkyLight_Ambient")
    sky.light_component.set_intensity(0.32)

    # 5. ACineCameraActor: 85mm f/2.0 portrait shallow DOF targeting nasal bridge / eye plane
    cam_pos = gltf_pos_to_ue5_cm(CAMERA_CONFIG["presets"]["closeup"]["pos_gltf_m"])
    cam_tgt = gltf_pos_to_ue5_cm(CAMERA_CONFIG["presets"]["closeup"]["target_gltf_m"])
    cam_loc = unreal.Vector(*cam_pos)
    cam_rot = unreal.MathLibrary.find_look_at_rotation(cam_loc, unreal.Vector(*cam_tgt))
    cine_cam = actor_subsys.spawn_actor_from_class(unreal.CineCameraActor, cam_loc, cam_rot)
    cine_cam.set_actor_label(CAMERA_CONFIG["name"])
    cam_comp = cine_cam.get_cine_camera_component()
    cam_comp.set_editor_property("current_focal_length", 85.0)
    cam_comp.set_editor_property("current_aperture", 2.0)

    focus_settings = cam_comp.get_editor_property("focus_settings")
    focus_settings.set_editor_property("focus_method", unreal.CameraFocusMethod.MANUAL)
    focus_dist_cm = (unreal.Vector(*cam_tgt) - cam_loc).length()
    focus_settings.set_editor_property("manual_focus_distance", focus_dist_cm)
    cam_comp.set_editor_property("focus_settings", focus_settings)

    level_subsys.save_current_level()
    return manifest


if __name__ == "__main__":
    setup_scene()
