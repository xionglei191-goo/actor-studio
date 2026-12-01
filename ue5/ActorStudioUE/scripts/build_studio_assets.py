"""Import CC0 Poly Haven indoor room assets and rigged DetailedActor into UE 5.8."""
from __future__ import annotations

import json
from pathlib import Path
import unreal

UE5_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = UE5_ROOT.parents[1]
ROOM_STAGING = UE5_ROOT / "Staging" / "StudioRoom"
DETAILED_ACTOR_GLB = REPO_ROOT / "assets" / "detailed-actor.glb"

ROOM_PKG = "/Game/BioFrame/Room"
CHAR_PKG = "/Game/BioHuman/DetailedActor"


def _import_file(src: Path, dest_pkg: str, dest_name: str | None = None, automated: bool = True) -> None:
    if not src.is_file():
        unreal.log_warning(f"[build_studio_assets] Missing source: {src}")
        return
    task = unreal.AssetImportTask()
    task.filename = str(src)
    task.destination_path = dest_pkg
    if dest_name:
        task.destination_name = dest_name
    task.automated = automated
    task.save = True
    task.replace_existing = True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])


def _set_texture_flags(asset_path: str, srgb: bool, is_normal: bool = False) -> None:
    tex = unreal.EditorAssetLibrary.load_asset(asset_path)
    if tex is None:
        return
    if is_normal:
        tex.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_NORMALMAP)
        tex.set_editor_property("srgb", False)
    else:
        tex.set_editor_property("srgb", bool(srgb))
    unreal.EditorAssetLibrary.save_loaded_asset(tex)


def _build_pbr_material(mat_name: str, pkg_path: str, tex_prefix: str, tile_u: float = 2.0, tile_v: float = 2.0, tint=(1.0, 1.0, 1.0, 1.0), rough_mul: float = 1.0):
    full_path = f"{pkg_path}/{mat_name}"
    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    mel = unreal.MaterialEditingLibrary
    if unreal.EditorAssetLibrary.does_asset_exist(full_path):
        mat = unreal.EditorAssetLibrary.load_asset(full_path)
    else:
        mat = asset_tools.create_asset(mat_name, pkg_path, unreal.Material, unreal.MaterialFactoryNew())
    mel.delete_all_material_expressions(mat)

    uv = mel.create_material_expression(mat, unreal.MaterialExpressionTextureCoordinate, -900, 0)
    uv.set_editor_property("u_tiling", float(tile_u))
    uv.set_editor_property("v_tiling", float(tile_v))

    t_diff = unreal.EditorAssetLibrary.load_asset(f"{tex_prefix}_Diffuse")
    t_nor = unreal.EditorAssetLibrary.load_asset(f"{tex_prefix}_nor_dx")
    t_rough = unreal.EditorAssetLibrary.load_asset(f"{tex_prefix}_Rough")

    if t_diff is not None:
        s_diff = mel.create_material_expression(mat, unreal.MaterialExpressionTextureSample, -560, -240)
        s_diff.set_editor_property("texture", t_diff)
        mel.connect_material_expressions(uv, "", s_diff, "UVs")
        c_tint = mel.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -560, -420)
        c_tint.set_editor_property("constant", unreal.LinearColor(*tint))
        mul_d = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -260, -240)
        mel.connect_material_expressions(s_diff, "", mul_d, "A")
        mel.connect_material_expressions(c_tint, "", mul_d, "B")
        mel.connect_material_property(mul_d, "", unreal.MaterialProperty.MP_BASE_COLOR)

    if t_rough is not None:
        s_rough = mel.create_material_expression(mat, unreal.MaterialExpressionTextureSample, -560, 60)
        s_rough.set_editor_property("texture", t_rough)
        s_rough.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)
        mel.connect_material_expressions(uv, "", s_rough, "UVs")
        c_rm = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -560, 220)
        c_rm.set_editor_property("r", float(rough_mul))
        mul_r = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -260, 60)
        mel.connect_material_expressions(s_rough, "R", mul_r, "A")
        mel.connect_material_expressions(c_rm, "", mul_r, "B")
        mel.connect_material_property(mul_r, "", unreal.MaterialProperty.MP_ROUGHNESS)

    if t_nor is not None:
        s_nor = mel.create_material_expression(mat, unreal.MaterialExpressionTextureSample, -560, 340)
        s_nor.set_editor_property("texture", t_nor)
        s_nor.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL)
        mel.connect_material_expressions(uv, "", s_nor, "UVs")
        mel.connect_material_property(s_nor, "", unreal.MaterialProperty.MP_NORMAL)

    mel.recompile_material(mat)
    unreal.EditorAssetLibrary.save_loaded_asset(mat)
    return mat


def main() -> None:
    # 1. Import HDRI
    _import_file(ROOM_STAGING / "HDRI" / "brown_photostudio_02_2k.hdr", f"{ROOM_PKG}/HDRI", "T_BrownPhotoStudio_HDRI")

    # 2. Import CC0 PBR wall/floor/wood textures
    for tex_id in ("american_walnut_veneer", "beige_wall_001", "brown_planks_05"):
        tdir = ROOM_STAGING / "Textures" / tex_id
        for ch, srgb, is_norm in (("Diffuse", True, False), ("nor_dx", False, True), ("Rough", False, False)):
            src = tdir / f"{tex_id}_{ch}.jpg"
            if not src.is_file():
                src = tdir / f"{tex_id}_{ch}.png"
            dest_name = f"T_{tex_id}_{ch}"
            _import_file(src, f"{ROOM_PKG}/Textures", dest_name)
            _set_texture_flags(f"{ROOM_PKG}/Textures/{dest_name}", srgb=srgb, is_normal=is_norm)

    _build_pbr_material("M_Room_Walnut", f"{ROOM_PKG}/Materials", f"{ROOM_PKG}/Textures/T_american_walnut_veneer", tile_u=2.0, tile_v=2.0, tint=(0.55, 0.45, 0.38, 1.0), rough_mul=0.85)
    _build_pbr_material("M_Room_PlasterWall", f"{ROOM_PKG}/Materials", f"{ROOM_PKG}/Textures/T_beige_wall_001", tile_u=3.0, tile_v=2.0, tint=(0.48, 0.44, 0.39, 1.0), rough_mul=1.0)
    _build_pbr_material("M_Room_OakFloor", f"{ROOM_PKG}/Materials", f"{ROOM_PKG}/Textures/T_brown_planks_05", tile_u=4.0, tile_v=4.0, tint=(0.45, 0.38, 0.32, 1.0), rough_mul=0.78)

    # 3. Import CC0 3D furniture models (glTF)
    models_root = ROOM_STAGING / "Models"
    for model_dir in sorted(models_root.iterdir()):
        if not model_dir.is_dir():
            continue
        gltfs = list(model_dir.glob("*.gltf"))
        if gltfs:
            _import_file(gltfs[0], f"{ROOM_PKG}/Props/{model_dir.name}")

    # 4. Import rigged DetailedActor GLB (52 joints + 52 ARKit morphs + 33 bio-layered meshes)
    _import_file(DETAILED_ACTOR_GLB, CHAR_PKG)

    # Report imported assets cleanly
    reg = unreal.AssetRegistryHelpers.get_asset_registry()
    room_assets = reg.get_assets_by_path(ROOM_PKG, recursive=True)
    char_assets = reg.get_assets_by_path(CHAR_PKG, recursive=True)

    skel_meshes = []
    for a in char_assets:
        cls = str(a.asset_class_path.asset_name)
        if cls == "SkeletalMesh":
            sm = unreal.EditorAssetLibrary.load_asset(str(a.package_name))
            morphs = len(sm.get_editor_property("morph_targets")) if sm else 0
            b = sm.get_bounds() if sm else None
            skel_meshes.append({
                "path": str(a.package_name),
                "morphs": morphs,
                "bounds_origin": [b.origin.x, b.origin.y, b.origin.z] if b else None,
                "bounds_extent": [b.box_extent.x, b.box_extent.y, b.box_extent.z] if b else None,
            })

    summary = {
        "status": "ok",
        "room_asset_count": len(room_assets),
        "room_static_meshes": [str(a.package_name) for a in room_assets if str(a.asset_class_path.asset_name) == "StaticMesh"],
        "char_asset_count": len(char_assets),
        "char_classes": {},
        "char_skeletal_meshes": skel_meshes,
    }
    for a in char_assets:
        c = str(a.asset_class_path.asset_name)
        summary["char_classes"][c] = summary["char_classes"].get(c, 0) + 1

    Path(r"F:\tmp\studio_import_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("IMPORT_SUMMARY_OK:", json.dumps({k: v for k, v in summary.items() if k != "char_skeletal_meshes"}))
    print("SKEL_MESH_COUNT:", len(skel_meshes))


if __name__ == "__main__":
    main()
