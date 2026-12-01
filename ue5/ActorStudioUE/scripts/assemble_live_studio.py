"""Assemble the complete live UE 5.8 L_BioFrameStudio scene:
  1. Re-import sanitized detailed-actor-ue5.glb (52 joints, 51 ARKit morphs, 4-DOF tongue, 28 bio-layered meshes)
  2. Build M_BioActor_Skin (Substrate/Subsurface + BioSkinSubstrate.ush + MPC_BioFrameAffect) & M_BioActor_Cornea (MPC_BioFrameOcular)
  3. Build furnished CC0 Poly Haven indoor room (walnut slat backdrop, oak floor, plaster walls, console, vase, books, plant, warm desk lamp, 2K HDRI)
  4. Calibrate physical Lumen lighting + locked filmic exposure + 85mm f/2.0 CineCamera
  5. Spawn rigged DetailedActor layers + self-wiring ABioFrameLiveLinkBridgeActor
"""
from __future__ import annotations

import json
from pathlib import Path
import unreal

UE5_ROOT = Path(__file__).resolve().parents[1]
STAGED_GLB = UE5_ROOT / "Staging" / "DetailedActor" / "detailed-actor-ue5.glb"

MAP_PATH = "/Game/Maps/L_BioFrameStudio"
ROOM_PKG = "/Game/BioFrame/Room"
CHAR_PKG = "/Game/BioHuman/DetailedActor"
CHAR_MESH_DIR = f"{CHAR_PKG}/detailed-actor-ue5/SkeletalMeshes"

# Clean sculpted bio-layered skeletal meshes (omits Three.js vertex-alpha eyelid/margin/fringe overlay cards that render opaque black in UE5)
ACTIVE_CHAR_MESHES = (
    "DH_Skin",
    "DH_Dentition",
    "DH_OralVault",
    "DH_Tongue",
    "DH_Sclera_Left",
    "DH_Sclera_Right",
    "DH_Iris_Left",
    "DH_Iris_Right",
    "DH_Pupil_Left",
    "DH_Pupil_Right",
    "DH_Cornea_Left",
    "DH_Cornea_Right",
    "DH_LacrimalCaruncle_Left",
    "DH_LacrimalCaruncle_Right",
    "DH_Coiffure",
    "clothes-toigo_female_suit_2",
    "clothes-shoes01",
)


def _find_asset_by_substr(search_path: str, class_name: str, substr: str):
    reg = unreal.AssetRegistryHelpers.get_asset_registry()
    for a in reg.get_assets_by_path(search_path, recursive=True):
        if str(a.asset_class_path.asset_name) == class_name and substr.lower() in str(a.asset_name).lower():
            return unreal.EditorAssetLibrary.load_asset(str(a.package_name))
    return None


def _import_sanitized_character() -> None:
    existing_skin = unreal.EditorAssetLibrary.load_asset(f"{CHAR_MESH_DIR}/DH_Skin.DH_Skin")
    if existing_skin is not None and len(existing_skin.get_editor_property("morph_targets")) >= 50:
        b = existing_skin.get_bounds()
        if b.box_extent.z > 10.0:
            unreal.log(f"[assemble_live_studio] Reusing already-imported DH_Skin (extent_z={b.box_extent.z:.1f} cm)")
            return
    if not STAGED_GLB.is_file():
        raise RuntimeError(f"Missing sanitized GLB: {STAGED_GLB}")
    task = unreal.AssetImportTask()
    task.filename = str(STAGED_GLB)
    task.destination_path = CHAR_PKG
    task.automated = True
    task.save = True
    task.replace_existing = True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])


def _make_custom_inputs(names):
    out = []
    for n in names:
        ci = unreal.CustomInput()
        ci.set_editor_property("input_name", n)
        out.append(ci)
    return out


def _build_bio_actor_skin_material():
    """Build M_BioActor_Skin combining DetailedActor's portrait skin textures with BioSkinSubstrate.ush + MPC_BioFrameAffect."""
    pkg = "/Game/BioHuman/Skin/Materials"
    mat_path = f"{pkg}/M_BioActor_Skin"
    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    mel = unreal.MaterialEditingLibrary

    if unreal.EditorAssetLibrary.does_asset_exist(mat_path):
        mat = unreal.EditorAssetLibrary.load_asset(mat_path)
    else:
        mat = asset_tools.create_asset("M_BioActor_Skin", pkg, unreal.Material, unreal.MaterialFactoryNew())

    mel.delete_all_material_expressions(mat)
    # Soft dermal subsurface scattering for natural East Asian skin translucency
    try:
        mat.set_editor_property("shading_model", unreal.MaterialShadingModel.MSM_SUBSURFACE)
    except Exception:
        pass

    mpc_affect = unreal.EditorAssetLibrary.load_asset("/Game/BioFrame/MPC_BioFrameAffect")
    t_albedo = _find_asset_by_substr(CHAR_PKG, "Texture2D", "skin-identity")
    t_norm = _find_asset_by_substr(CHAR_PKG, "Texture2D", "skin-micro-normal")
    t_rough = _find_asset_by_substr(CHAR_PKG, "Texture2D", "skin-micro-roughness")

    if t_albedo is not None:
        s_alb = mel.create_material_expression(mat, unreal.MaterialExpressionTextureSample, -960, -320)
        s_alb.set_editor_property("texture", t_albedo)
        # Filmic tonal calibration so East Asian skin retains cheek/lip/brow modeling under Lumen GI
        c_tone = mel.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -960, -500)
        c_tone.set_editor_property("constant", unreal.LinearColor(0.72, 0.65, 0.61, 1.0))
        mul_alb = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -700, -340)
        mel.connect_material_expressions(s_alb, "", mul_alb, "A")
        mel.connect_material_expressions(c_tone, "", mul_alb, "B")
        base_alb_node = mul_alb
    else:
        c_alb = mel.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -760, -320)
        c_alb.set_editor_property("constant", unreal.LinearColor(0.56, 0.41, 0.34, 1.0))
        base_alb_node = c_alb

    if t_rough is not None:
        s_rgh = mel.create_material_expression(mat, unreal.MaterialExpressionTextureSample, -760, -60)
        s_rgh.set_editor_property("texture", t_rough)
        s_rgh.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)
        base_rgh_node = s_rgh
        base_rgh_pin = "R"
    else:
        c_rgh = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -760, -60)
        c_rgh.set_editor_property("r", 0.48)
        base_rgh_node = c_rgh
        base_rgh_pin = ""

    if t_norm is not None:
        s_nrm = mel.create_material_expression(mat, unreal.MaterialExpressionTextureSample, -900, 220)
        s_nrm.set_editor_property("texture", t_norm)
        s_nrm.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL)
        # Soften micro-pore normal amplitude (0.35) for smooth, natural portrait dermis
        c_flat = mel.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -900, 420)
        c_flat.set_editor_property("constant", unreal.LinearColor(0.0, 0.0, 1.0, 1.0))
        lerp_n = mel.create_material_expression(mat, unreal.MaterialExpressionLinearInterpolate, -620, 260)
        lerp_n.set_editor_property("const_alpha", 0.35)
        mel.connect_material_expressions(c_flat, "", lerp_n, "A")
        mel.connect_material_expressions(s_nrm, "", lerp_n, "B")
        mel.connect_material_property(lerp_n, "", unreal.MaterialProperty.MP_NORMAL)

    # Custom HLSL node driving hemoglobin vasodilation & micro-sweat roughness from BioSkinSubstrate.ush + MPC_BioFrameAffect
    custom_alb = mel.create_material_expression(mat, unreal.MaterialExpressionCustom, -260, -280)
    custom_alb.set_editor_property("output_type", unreal.CustomMaterialOutputType.CMOT_FLOAT3)
    custom_alb.set_editor_property("description", "BioSkinSubstrate Hemoglobin Flush")
    custom_alb.set_editor_property("include_file_paths", ["/Project/BioSkinSubstrate.ush"])
    in_names = ("BaseAlbedo", "Vasodilation", "VascularMask")
    custom_alb.set_editor_property("inputs", _make_custom_inputs(in_names))
    custom_alb.set_editor_property(
        "code",
        "return ApplyBeerLambertHemoglobin(BaseAlbedo, Vasodilation, VascularMask, 0.0f, 0.0f);",
    )
    mel.connect_material_expressions(base_alb_node, "", custom_alb, "BaseAlbedo")
    if mpc_affect is not None:
        p_vaso = mel.create_material_expression(mat, unreal.MaterialExpressionCollectionParameter, -560, -180)
        p_vaso.set_editor_property("collection", mpc_affect)
        p_vaso.set_editor_property("parameter_name", "Vasodilation")
        mel.connect_material_expressions(p_vaso, "", custom_alb, "Vasodilation")
    else:
        c_v = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -560, -180)
        c_v.set_editor_property("r", 0.04)
        mel.connect_material_expressions(c_v, "", custom_alb, "Vasodilation")
    c_vm = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -560, -100)
    c_vm.set_editor_property("r", 0.85)
    mel.connect_material_expressions(c_vm, "", custom_alb, "VascularMask")
    mel.connect_material_property(custom_alb, "", unreal.MaterialProperty.MP_BASE_COLOR)

    # Dynamic roughness modulation from MPC_BioFrameAffect.Sweat
    custom_rgh = mel.create_material_expression(mat, unreal.MaterialExpressionCustom, -260, -20)
    custom_rgh.set_editor_property("output_type", unreal.CustomMaterialOutputType.CMOT_FLOAT1)
    custom_rgh.set_editor_property("description", "BioSkinSubstrate Sweat Roughness")
    custom_rgh.set_editor_property("include_file_paths", ["/Project/BioSkinSubstrate.ush"])
    custom_rgh.set_editor_property("inputs", _make_custom_inputs(("BaseRoughness", "Sweat")))
    custom_rgh.set_editor_property(
        "code",
        "float cw = 0.0f; float cr = 0.0f; return clamp(ComputeMicroSweatRoughness(max(BaseRoughness, 0.36f), Sweat, 0.85f, 0.0f, 0.0f, cw, cr), 0.28f, 0.72f);",
    )
    mel.connect_material_expressions(base_rgh_node, base_rgh_pin, custom_rgh, "BaseRoughness")
    if mpc_affect is not None:
        p_sw = mel.create_material_expression(mat, unreal.MaterialExpressionCollectionParameter, -560, 40)
        p_sw.set_editor_property("collection", mpc_affect)
        p_sw.set_editor_property("parameter_name", "Sweat")
        mel.connect_material_expressions(p_sw, "", custom_rgh, "Sweat")
    else:
        c_sw = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -560, 40)
        c_sw.set_editor_property("r", 0.08)
        mel.connect_material_expressions(c_sw, "", custom_rgh, "Sweat")
    mel.connect_material_property(custom_rgh, "", unreal.MaterialProperty.MP_ROUGHNESS)

    # Specular 0.36 (natural skin F0 ~0.029) + subtle warm dermal SubsurfaceColor
    c_spec = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -260, 120)
    c_spec.set_editor_property("r", 0.36)
    mel.connect_material_property(c_spec, "", unreal.MaterialProperty.MP_SPECULAR)

    c_sss = mel.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -260, 240)
    c_sss.set_editor_property("constant", unreal.LinearColor(0.36, 0.12, 0.08, 1.0))
    mel.connect_material_property(c_sss, "", unreal.MaterialProperty.MP_SUBSURFACE_COLOR)

    c_op = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -260, 380)
    c_op.set_editor_property("r", 0.85)
    mel.connect_material_property(c_op, "", unreal.MaterialProperty.MP_OPACITY)

    mat.set_editor_property("used_with_skeletal_mesh", True)
    mat.set_editor_property("used_with_morph_targets", True)
    mel.recompile_material(mat)
    unreal.EditorAssetLibrary.save_loaded_asset(mat)
    return mat


def _build_hair_material():
    """Build clean double-sided opaque dark-espresso hair material for DH_Coiffure without translucent halo artifacts."""
    pkg = "/Game/BioHuman/Skin/Materials"
    mat_path = f"{pkg}/M_BioActor_Hair"
    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    mel = unreal.MaterialEditingLibrary

    if unreal.EditorAssetLibrary.does_asset_exist(mat_path):
        mat = unreal.EditorAssetLibrary.load_asset(mat_path)
    else:
        mat = asset_tools.create_asset("M_BioActor_Hair", pkg, unreal.Material, unreal.MaterialFactoryNew())

    mel.delete_all_material_expressions(mat)
    mat.set_editor_property("blend_mode", unreal.BlendMode.BLEND_OPAQUE)
    mat.set_editor_property("two_sided", True)

    t_hair = _find_asset_by_substr(CHAR_PKG, "Texture2D", "hair-observed-front")
    t_hnorm = _find_asset_by_substr(CHAR_PKG, "Texture2D", "hair-fiber-normal")

    if t_hair is not None:
        s_h = mel.create_material_expression(mat, unreal.MaterialExpressionTextureSample, -720, -220)
        s_h.set_editor_property("texture", t_hair)
        c_ht = mel.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -720, -380)
        c_ht.set_editor_property("constant", unreal.LinearColor(0.45, 0.38, 0.34, 1.0))
        m_h = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -380, -240)
        mel.connect_material_expressions(s_h, "", m_h, "A")
        mel.connect_material_expressions(c_ht, "", m_h, "B")
        mel.connect_material_property(m_h, "", unreal.MaterialProperty.MP_BASE_COLOR)
    else:
        c_h = mel.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -420, -220)
        c_h.set_editor_property("constant", unreal.LinearColor(0.035, 0.025, 0.020, 1.0))
        mel.connect_material_property(c_h, "", unreal.MaterialProperty.MP_BASE_COLOR)

    c_r = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -420, -40)
    c_r.set_editor_property("r", 0.44)
    mel.connect_material_property(c_r, "", unreal.MaterialProperty.MP_ROUGHNESS)

    c_s = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -420, 80)
    c_s.set_editor_property("r", 0.38)
    mel.connect_material_property(c_s, "", unreal.MaterialProperty.MP_SPECULAR)

    if t_hnorm is not None:
        s_hn = mel.create_material_expression(mat, unreal.MaterialExpressionTextureSample, -660, 220)
        s_hn.set_editor_property("texture", t_hnorm)
        s_hn.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL)
        mel.connect_material_property(s_hn, "", unreal.MaterialProperty.MP_NORMAL)

    mat.set_editor_property("used_with_skeletal_mesh", True)
    mat.set_editor_property("used_with_morph_targets", True)
    mel.recompile_material(mat)
    unreal.EditorAssetLibrary.save_loaded_asset(mat)
    return mat


def _build_cornea_material():
    """Build crystal-clear optical wet cornea shell driven by MPC_BioFrameOcular.TearFilm."""
    pkg = "/Game/BioHuman/Ocular/Materials"
    mat_path = f"{pkg}/M_BioActor_Cornea"
    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    mel = unreal.MaterialEditingLibrary

    if unreal.EditorAssetLibrary.does_asset_exist(mat_path):
        mat = unreal.EditorAssetLibrary.load_asset(mat_path)
    else:
        mat = asset_tools.create_asset("M_BioActor_Cornea", pkg, unreal.Material, unreal.MaterialFactoryNew())

    mel.delete_all_material_expressions(mat)
    mat.set_editor_property("blend_mode", unreal.BlendMode.BLEND_TRANSLUCENT)
    try:
        mat.set_editor_property("translucency_lighting_mode", unreal.TranslucencyLightingMode.TLM_SURFACE_PER_PIXEL_LIGHTING)
    except Exception:
        pass

    mpc_ocular = unreal.EditorAssetLibrary.load_asset("/Game/BioFrame/MPC_BioFrameOcular")

    c_col = mel.create_material_expression(mat, unreal.MaterialExpressionConstant3Vector, -400, -200)
    c_col.set_editor_property("constant", unreal.LinearColor(0.95, 0.97, 1.0, 1.0))
    mel.connect_material_property(c_col, "", unreal.MaterialProperty.MP_BASE_COLOR)

    c_spec = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -400, -40)
    c_spec.set_editor_property("r", 0.95)
    mel.connect_material_property(c_spec, "", unreal.MaterialProperty.MP_SPECULAR)

    # Low roughness modulated by TearFilm (higher tear film -> glossier catchlight)
    if mpc_ocular is not None:
        p_tf = mel.create_material_expression(mat, unreal.MaterialExpressionCollectionParameter, -640, 80)
        p_tf.set_editor_property("collection", mpc_ocular)
        p_tf.set_editor_property("parameter_name", "TearFilm")
        custom_r = mel.create_material_expression(mat, unreal.MaterialExpressionCustom, -360, 80)
        custom_r.set_editor_property("output_type", unreal.CustomMaterialOutputType.CMOT_FLOAT1)
        custom_r.set_editor_property("inputs", _make_custom_inputs(("TearFilm",)))
        custom_r.set_editor_property("code", "return lerp(0.09f, 0.025f, saturate(TearFilm));")
        mel.connect_material_expressions(p_tf, "", custom_r, "TearFilm")
        mel.connect_material_property(custom_r, "", unreal.MaterialProperty.MP_ROUGHNESS)
    else:
        c_r = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -400, 80)
        c_r.set_editor_property("r", 0.03)
        mel.connect_material_property(c_r, "", unreal.MaterialProperty.MP_ROUGHNESS)

    # Subtle Fresnel corneal opacity (transparent straight-on, crisp catchlight on glance)
    fres = mel.create_material_expression(mat, unreal.MaterialExpressionFresnel, -600, 240)
    fres.set_editor_property("exponent", 4.0)
    fres.set_editor_property("base_reflect_fraction", 0.025)
    c_op_scale = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -600, 360)
    c_op_scale.set_editor_property("r", 0.14)
    mul_op = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -360, 260)
    mel.connect_material_expressions(fres, "", mul_op, "A")
    mel.connect_material_expressions(c_op_scale, "", mul_op, "B")
    mel.connect_material_property(mul_op, "", unreal.MaterialProperty.MP_OPACITY)

    c_ior = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -400, 420)
    c_ior.set_editor_property("r", 1.376)
    mel.connect_material_property(c_ior, "", unreal.MaterialProperty.MP_REFRACTION)

    mat.set_editor_property("used_with_skeletal_mesh", True)
    mat.set_editor_property("used_with_morph_targets", True)
    mel.recompile_material(mat)
    unreal.EditorAssetLibrary.save_loaded_asset(mat)
    return mat


def _ensure_skeletal_material_ready(mat_interface, cloned_masters: dict[str, object]):
    """Ensure every Material / MIC assigned to a SkeletalMesh has bUsedWithSkeletalMesh & bUsedWithMorphTargets saved in /Game/."""
    if mat_interface is None:
        return None
    mel = unreal.MaterialEditingLibrary

    if isinstance(mat_interface, unreal.Material):
        mat_interface.set_editor_property("used_with_skeletal_mesh", True)
        mat_interface.set_editor_property("used_with_morph_targets", True)
        mel.recompile_material(mat_interface)
        unreal.EditorAssetLibrary.save_loaded_asset(mat_interface)
        return mat_interface

    if isinstance(mat_interface, unreal.MaterialInstanceConstant):
        # Walk parent chain up to base UMaterial (Interchange glTF MIC -> Engine MI -> Engine UMaterial)
        chain = []
        cur = mat_interface
        while isinstance(cur, unreal.MaterialInstanceConstant):
            chain.append(cur)
            cur = cur.get_editor_property("parent")
        base_mat = cur
        if not isinstance(base_mat, unreal.Material):
            return mat_interface

        base_path = base_mat.get_path_name()
        if base_path not in cloned_masters:
            base_pkg_path = base_mat.get_outer().get_path_name()
            if base_pkg_path.startswith("/Game/"):
                local_master = base_mat
            else:
                safe_name = "M_Skel_" + base_mat.get_name()
                dest_path = f"{CHAR_PKG}/SkelMasters/{safe_name}"
                if unreal.EditorAssetLibrary.does_asset_exist(dest_path):
                    local_master = unreal.EditorAssetLibrary.load_asset(dest_path)
                else:
                    local_master = unreal.EditorAssetLibrary.duplicate_asset(base_pkg_path, dest_path)
            if local_master is not None:
                local_master.set_editor_property("used_with_skeletal_mesh", True)
                local_master.set_editor_property("used_with_morph_targets", True)
                mel.recompile_material(local_master)
                unreal.EditorAssetLibrary.save_loaded_asset(local_master)
            cloned_masters[base_path] = local_master

        local_master = cloned_masters.get(base_path)
        if local_master is None:
            return mat_interface

        # Rebuild intermediate Engine MI copies under /Game/ if the parent chain crosses into /Engine/ or /Interchange/
        current_parent = local_master
        for mi in reversed(chain):
            mi_pkg = mi.get_outer().get_path_name()
            if not mi_pkg.startswith("/Game/"):
                safe_mi_name = "MI_Skel_" + mi.get_name()
                dest_mi = f"{CHAR_PKG}/SkelMasters/{safe_mi_name}"
                if unreal.EditorAssetLibrary.does_asset_exist(dest_mi):
                    local_mi = unreal.EditorAssetLibrary.load_asset(dest_mi)
                else:
                    local_mi = unreal.EditorAssetLibrary.duplicate_asset(mi_pkg, dest_mi)
                if local_mi is not None:
                    local_mi.set_editor_property("parent", current_parent)
                    mel.update_material_instance(local_mi)
                    unreal.EditorAssetLibrary.save_loaded_asset(local_mi)
                    current_parent = local_mi
            else:
                mi.set_editor_property("parent", current_parent)
                mel.update_material_instance(mi)
                unreal.EditorAssetLibrary.save_loaded_asset(mi)
                current_parent = mi
        return current_parent

    return mat_interface


def _spawn_prop(actor_subsys, label: str, mesh_path: str, loc: unreal.Vector, rot: unreal.Rotator, scale: unreal.Vector = unreal.Vector(1.0, 1.0, 1.0)):
    mesh = unreal.EditorAssetLibrary.load_asset(mesh_path)
    if mesh is None:
        unreal.log_warning(f"[assemble_live_studio] Missing prop mesh: {mesh_path}")
        return None
    a = actor_subsys.spawn_actor_from_class(unreal.StaticMeshActor, loc, rot)
    a.set_actor_label(label)
    a.static_mesh_component.set_static_mesh(mesh)
    a.set_actor_scale3d(scale)
    return a


def main() -> None:
    _import_sanitized_character()

    skin_mat = _build_bio_actor_skin_material()
    hair_mat = _build_hair_material()
    cornea_mat = _build_cornea_material()

    level_subsys = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    actor_subsys = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    if unreal.EditorAssetLibrary.does_asset_exist(MAP_PATH):
        level_subsys.load_level(MAP_PATH)
        # Cleanly purge all previous scene actors so L_BioFrameStudio has zero stale PreviewV8_* or duplicate lights
        removable_classes = (
            unreal.StaticMeshActor,
            unreal.SkeletalMeshActor,
            unreal.Light,
            unreal.SkyLight,
            unreal.PostProcessVolume,
            unreal.CineCameraActor,
            unreal.CameraActor,
            unreal.PlayerStart,
            unreal.BioFrameLiveLinkBridgeActor,
        )
        purged = 0
        for a in list(actor_subsys.get_all_level_actors()):
            if isinstance(a, removable_classes):
                actor_subsys.destroy_actor(a)
                purged += 1
        unreal.log(f"[assemble_live_studio] Purged {purged} prior level actors from {MAP_PATH}")
    else:
        level_subsys.new_level(MAP_PATH)

    # 1. Architectural indoor studio / living room with CC0 Poly Haven PBR materials
    cube_mesh = unreal.EditorAssetLibrary.load_asset("/Engine/BasicShapes/Cube.Cube")
    mat_floor = unreal.EditorAssetLibrary.load_asset(f"{ROOM_PKG}/Materials/M_Room_OakFloor")
    mat_wall = unreal.EditorAssetLibrary.load_asset(f"{ROOM_PKG}/Materials/M_Room_PlasterWall")
    mat_walnut = unreal.EditorAssetLibrary.load_asset(f"{ROOM_PKG}/Materials/M_Room_Walnut")

    room_shells = [
        ("Room_Floor", unreal.Vector(0.0, 0.0, -5.0), unreal.Vector(7.0, 7.0, 0.1), mat_floor),
        ("Room_BackWall", unreal.Vector(-215.0, 0.0, 155.0), unreal.Vector(0.15, 7.0, 3.3), mat_wall),
        ("Room_SideWallL", unreal.Vector(0.0, -290.0, 155.0), unreal.Vector(7.0, 0.15, 3.3), mat_wall),
        ("Room_SideWallR", unreal.Vector(0.0, 290.0, 155.0), unreal.Vector(7.0, 0.15, 3.3), mat_wall),
        ("Room_FrontWall", unreal.Vector(340.0, 0.0, 155.0), unreal.Vector(0.15, 7.0, 3.3), mat_wall),
        ("Room_Ceiling", unreal.Vector(0.0, 0.0, 320.0), unreal.Vector(7.0, 7.0, 0.1), mat_wall),
        # Walnut architectural slat wall behind subject for rich bokeh lines
        ("Room_WalnutBackdrop", unreal.Vector(-205.0, 0.0, 145.0), unreal.Vector(0.06, 2.2, 2.9), mat_walnut),
        ("Room_Baseboard", unreal.Vector(-206.0, 0.0, 6.0), unreal.Vector(0.08, 6.8, 0.12), mat_walnut),
    ]
    for label, loc, sc, mat in room_shells:
        a = actor_subsys.spawn_actor_from_class(unreal.StaticMeshActor, loc)
        a.set_actor_label(label)
        a.static_mesh_component.set_static_mesh(cube_mesh)
        a.set_actor_scale3d(sc)
        if mat is not None:
            a.static_mesh_component.set_material(0, mat)

    # Vertical architectural walnut slats on backdrop
    for idx in range(-9, 10):
        slat = actor_subsys.spawn_actor_from_class(unreal.StaticMeshActor, unreal.Vector(-200.0, idx * 11.0, 145.0))
        slat.set_actor_label(f"Room_WalnutSlat_{idx + 9:02d}")
        slat.static_mesh_component.set_static_mesh(cube_mesh)
        slat.set_actor_scale3d(unreal.Vector(0.04, 0.045, 2.85))
        if mat_walnut is not None:
            slat.static_mesh_component.set_material(0, mat_walnut)

    # 2. CC0 Living-Room Furniture Props (background bokeh depth at X ~ -165 cm)
    # NOTE: UE Python unreal.Rotator positional args are (roll, pitch, yaw)! Always use keyword args!
    console_path = f"{ROOM_PKG}/Props/chinese_console_table/chinese_console_table_1k/StaticMeshes/chinese_console_table_1k"
    console = _spawn_prop(actor_subsys, "Prop_ConsoleTable", console_path, unreal.Vector(-165.0, 0.0, 0.0), unreal.Rotator(pitch=0.0, yaw=-90.0, roll=0.0))
    table_top_z = 82.0
    if console is not None:
        origin, extent = console.get_actor_bounds(False)
        table_top_z = origin.z + extent.z

    vase_path = f"{ROOM_PKG}/Props/ceramic_vase_01/ceramic_vase_01_1k/StaticMeshes/ceramic_vase_01_1k"
    _spawn_prop(actor_subsys, "Prop_CeramicVase", vase_path, unreal.Vector(-162.0, -36.0, table_top_z), unreal.Rotator(pitch=0.0, yaw=20.0, roll=0.0), unreal.Vector(1.25, 1.25, 1.25))

    lamp_path = f"{ROOM_PKG}/Props/desk_lamp_arm_01/desk_lamp_arm_01_1k/StaticMeshes/desk_lamp_arm_01_1k"
    _spawn_prop(actor_subsys, "Prop_DeskLamp", lamp_path, unreal.Vector(-160.0, 44.0, table_top_z), unreal.Rotator(pitch=0.0, yaw=-130.0, roll=0.0), unreal.Vector(1.15, 1.15, 1.15))

    for bi in range(1, 9):
        bpath = f"{ROOM_PKG}/Props/book_encyclopedia_set_01/book_encyclopedia_set_01_1k/StaticMeshes/book_encyclopedia_set_01_book{bi:02d}"
        _spawn_prop(actor_subsys, f"Prop_Book_{bi:02d}", bpath, unreal.Vector(-164.0, -5.0 + bi * 3.8, table_top_z), unreal.Rotator(pitch=0.0, yaw=-90.0, roll=0.0))

    plant_parts = ("potted_plant_01_pot", "potted_plant_01_pebbles", "potted_plant_01_stem", "potted_plant_01_leaves")
    for part in plant_parts:
        ppath = f"{ROOM_PKG}/Props/potted_plant_01/potted_plant_01_1k/StaticMeshes/{part}"
        _spawn_prop(actor_subsys, f"Prop_Plant_{part.split('_')[-1]}", ppath, unreal.Vector(-142.0, -92.0, 0.0), unreal.Rotator(pitch=0.0, yaw=25.0, roll=0.0), unreal.Vector(1.5, 1.5, 1.5))

    # 3. Unbound Lumen PostProcessVolume with calibrated indoor EV100 Filmic Exposure (ExtendDefaultLuminanceRange=True)
    ppv = actor_subsys.spawn_actor_from_class(unreal.PostProcessVolume, unreal.Vector(0.0, 0.0, 150.0))
    ppv.set_actor_label("PPV_LumenStudio")
    ppv.set_editor_property("unbound", True)
    s = ppv.get_editor_property("settings")
    s.set_editor_property("override_dynamic_global_illumination_method", True)
    s.set_editor_property("dynamic_global_illumination_method", unreal.DynamicGlobalIlluminationMethod.LUMEN)
    s.set_editor_property("override_reflection_method", True)
    s.set_editor_property("reflection_method", unreal.ReflectionMethod.LUMEN)
    s.set_editor_property("override_auto_exposure_method", True)
    s.set_editor_property("auto_exposure_method", unreal.AutoExposureMethod.AEM_HISTOGRAM)
    # Under ExtendDefaultLuminanceRange=True, min/max brightness are EV100 (indoor portrait studio = EV100 5.0..7.5)
    s.set_editor_property("override_auto_exposure_min_brightness", True)
    s.set_editor_property("auto_exposure_min_brightness", 5.4)
    s.set_editor_property("override_auto_exposure_max_brightness", True)
    s.set_editor_property("auto_exposure_max_brightness", 7.8)
    s.set_editor_property("override_auto_exposure_bias", True)
    s.set_editor_property("auto_exposure_bias", -0.85)
    s.set_editor_property("override_bloom_intensity", True)
    s.set_editor_property("bloom_intensity", 0.12)
    s.set_editor_property("override_vignette_intensity", True)
    s.set_editor_property("vignette_intensity", 0.30)
    ppv.set_editor_property("settings", s)

    # 4. Calibrated Rembrandt Cinema Portrait Lighting (4:1 Key/Fill + Warm Rim + Practical Desk Lamp + 2K HDRI SkyLight)
    key_loc = unreal.Vector(120.0, -108.0, 188.0)
    key_rot = unreal.MathLibrary.find_look_at_rotation(key_loc, unreal.Vector(10.0, 0.0, 138.0))
    key_light = actor_subsys.spawn_actor_from_class(unreal.RectLight, key_loc, key_rot)
    key_light.set_actor_label("RectLight_Key")
    kc = key_light.rect_light_component
    kc.set_intensity_units(unreal.LightUnits.LUMENS)
    kc.set_intensity(920.0)
    kc.set_source_width(135.0)
    kc.set_source_height(105.0)
    kc.set_light_color(unreal.LinearColor(1.0, 0.94, 0.88, 1.0))

    # Fill Light (broad cool-neutral fill from viewer-right for soft cheek contour)
    fill_loc = unreal.Vector(115.0, 135.0, 162.0)
    fill_rot = unreal.MathLibrary.find_look_at_rotation(fill_loc, unreal.Vector(10.0, 0.0, 138.0))
    fill_light = actor_subsys.spawn_actor_from_class(unreal.RectLight, fill_loc, fill_rot)
    fill_light.set_actor_label("RectLight_Fill")
    fc = fill_light.rect_light_component
    fc.set_intensity_units(unreal.LightUnits.LUMENS)
    fc.set_intensity(220.0)
    fc.set_source_width(185.0)
    fc.set_source_height(185.0)
    fc.set_light_color(unreal.LinearColor(0.84, 0.91, 1.0, 1.0))

    # Hair / Shoulder Rim Light (warm separation from back-right)
    rim_loc = unreal.Vector(-95.0, 95.0, 198.0)
    rim_rot = unreal.MathLibrary.find_look_at_rotation(rim_loc, unreal.Vector(0.0, 0.0, 142.0))
    rim_light = actor_subsys.spawn_actor_from_class(unreal.RectLight, rim_loc, rim_rot)
    rim_light.set_actor_label("RectLight_Rim")
    rc = rim_light.rect_light_component
    rc.set_intensity_units(unreal.LightUnits.LUMENS)
    rc.set_intensity(720.0)
    rc.set_source_width(75.0)
    rc.set_source_height(55.0)
    rc.set_light_color(unreal.LinearColor(1.0, 0.85, 0.68, 1.0))

    # Practical warm desk lamp glow in background bokeh
    lamp_light = actor_subsys.spawn_actor_from_class(unreal.PointLight, unreal.Vector(-148.0, 38.0, table_top_z + 42.0))
    lamp_light.set_actor_label("PointLight_DeskLamp")
    lc = lamp_light.point_light_component
    lc.set_intensity_units(unreal.LightUnits.LUMENS)
    lc.set_intensity(420.0)
    lc.set_attenuation_radius(260.0)
    lc.set_source_radius(8.0)
    lc.set_light_color(unreal.LinearColor(1.0, 0.74, 0.44, 1.0))

    # SkyLight with CC0 Brown Photo Studio 2K HDRI for realistic eye catchlights & ambient fill
    sky = actor_subsys.spawn_actor_from_class(unreal.SkyLight, unreal.Vector(0.0, 0.0, 270.0))
    sky.set_actor_label("SkyLight_Ambient")
    hdri_tex = unreal.EditorAssetLibrary.load_asset(f"{ROOM_PKG}/HDRI/T_BrownPhotoStudio_HDRI")
    if hdri_tex is not None:
        sky.light_component.set_editor_property("source_type", unreal.SkyLightSourceType.SLS_SPECIFIED_CUBEMAP)
        sky.light_component.set_editor_property("cubemap", hdri_tex)
    sky.light_component.set_intensity(0.35)

    # Also flag standalone BioOcularEye & BioSkinSubstrate for SkeletalMesh + MorphTargets
    for extra_mat_path in ("/Game/BioHuman/Ocular/Materials/M_BioOcularEye", "/Game/BioHuman/Skin/Materials/M_BioSkinSubstrate"):
        em = unreal.EditorAssetLibrary.load_asset(extra_mat_path)
        if isinstance(em, unreal.Material):
            em.set_editor_property("used_with_skeletal_mesh", True)
            em.set_editor_property("used_with_morph_targets", True)
            unreal.MaterialEditingLibrary.recompile_material(em)
            unreal.EditorAssetLibrary.save_loaded_asset(em)

    # 5. Spawn all 29 active bio-layered rigged SkeletalMeshes of DetailedActor upright facing +X (Yaw = -90 deg!)
    char_loc = unreal.Vector(0.0, 0.0, 0.0)
    char_rot = unreal.Rotator(pitch=0.0, yaw=-90.0, roll=0.0)
    spawned_meshes = []
    missing_meshes = []
    cloned_masters = {}

    for mesh_name in ACTIVE_CHAR_MESHES:
        m_asset = unreal.EditorAssetLibrary.load_asset(f"{CHAR_MESH_DIR}/{mesh_name}.{mesh_name}")
        if m_asset is None:
            # Fallback to original import path if needed
            m_asset = unreal.EditorAssetLibrary.load_asset(f"{CHAR_PKG}/detailed-actor/SkeletalMeshes/{mesh_name}.{mesh_name}")
        if m_asset is None:
            missing_meshes.append(mesh_name)
            continue

        sa = actor_subsys.spawn_actor_from_class(unreal.SkeletalMeshActor, char_loc, char_rot)
        sa.set_actor_label(f"BioActor_{mesh_name}")
        sa.tags = ["BioFrameCharacter"]
        comp = sa.skeletal_mesh_component
        comp.set_skeletal_mesh_asset(m_asset)

        # Apply BioSkinSubstrate to DH_Skin, clean opaque hair to DH_Coiffure, wet optical cornea to DH_Cornea_*, and ensure SkeletalMesh flags on all other slots!
        if mesh_name == "DH_Skin" and skin_mat is not None:
            comp.set_material(0, skin_mat)
        elif mesh_name == "DH_Coiffure" and hair_mat is not None:
            comp.set_material(0, hair_mat)
        elif mesh_name in ("DH_Cornea_Left", "DH_Cornea_Right") and cornea_mat is not None:
            comp.set_material(0, cornea_mat)
        else:
            num_mats = comp.get_num_materials()
            for slot_idx in range(num_mats):
                orig_m = comp.get_material(slot_idx)
                fixed_m = _ensure_skeletal_material_ready(orig_m, cloned_masters)
                if fixed_m is not None:
                    comp.set_material(slot_idx, fixed_m)

        spawned_meshes.append({
            "name": mesh_name,
            "morphs": len(m_asset.get_editor_property("morph_targets")),
        })

    # 6. 85mm f/2.0 CineCamera framed at classic head-and-shoulders cinema portrait distance with clean headroom
    # Eye plane is at world (+12.5, 0.0, 140.75) after Yaw=-90 deg
    cam_loc = unreal.Vector(178.0, 0.0, 140.5)
    cam_tgt = unreal.Vector(12.5, 0.0, 138.0)
    cam_rot = unreal.MathLibrary.find_look_at_rotation(cam_loc, cam_tgt)
    cine_cam = actor_subsys.spawn_actor_from_class(unreal.CineCameraActor, cam_loc, cam_rot)
    cine_cam.set_actor_label("CineCamera_BioFrame85mm")
    cine_cam.tags = ["BioFramePortraitCam"]
    cam_comp = cine_cam.get_cine_camera_component()
    cam_comp.set_editor_property("current_focal_length", 85.0)
    cam_comp.set_editor_property("current_aperture", 2.0)
    focus = cam_comp.get_editor_property("focus_settings")
    focus.set_editor_property("focus_method", unreal.CameraFocusMethod.MANUAL)
    focus.set_editor_property("manual_focus_distance", (cam_tgt - cam_loc).length())
    cam_comp.set_editor_property("focus_settings", focus)

    # PlayerStart aligned with CineCamera as backup
    ps = actor_subsys.spawn_actor_from_class(unreal.PlayerStart, cam_loc, cam_rot)
    ps.set_actor_label("Studio_PlayerStart")

    # 7. Spawn self-wiring C++ ABioFrameLiveLinkBridgeActor (auto-connects WS/UDP + MPCs + Camera + AnimInstance!)
    bridge_cls = unreal.BioFrameLiveLinkBridgeActor
    bridge = actor_subsys.spawn_actor_from_class(bridge_cls, unreal.Vector(0.0, 0.0, 150.0))
    bridge.set_actor_label("BioFrame_LiveLinkBridge")
    bridge.set_editor_property("web_socket_url", "ws://127.0.0.1:8764/api/bioframe")
    bridge.set_editor_property("udp_port", 9765)
    bridge.set_editor_property("live_link_subject_name", "BioFrameActor")
    bridge.set_editor_property("auto_connect_on_begin_play", True)
    bridge.set_editor_property("auto_lock_portrait_camera", True)
    bridge.set_editor_property("affect_mpc", unreal.EditorAssetLibrary.load_asset("/Game/BioFrame/MPC_BioFrameAffect"))
    bridge.set_editor_property("ocular_mpc", unreal.EditorAssetLibrary.load_asset("/Game/BioFrame/MPC_BioFrameOcular"))

    level_subsys.save_current_level()

    dh_skin_asset = unreal.EditorAssetLibrary.load_asset(f"{CHAR_MESH_DIR}/DH_Skin.DH_Skin")
    dh_skin_ext = dh_skin_asset.get_bounds().box_extent if dh_skin_asset else unreal.Vector(0, 0, 0)
    report = {
        "status": "ok",
        "map": MAP_PATH,
        "spawned_character_layers": len(spawned_meshes),
        "missing_character_layers": missing_meshes,
        "dh_skin_morphs": next((x["morphs"] for x in spawned_meshes if x["name"] == "DH_Skin"), -1),
        "dh_skin_extent_cm": [round(dh_skin_ext.x, 2), round(dh_skin_ext.y, 2), round(dh_skin_ext.z, 2)],
        "dh_tongue_morphs": next((x["morphs"] for x in spawned_meshes if x["name"] == "DH_Tongue"), -1),
        "bridge_actor": bridge.get_actor_label(),
        "camera_focus_cm": round((cam_tgt - cam_loc).length(), 2),
    }
    Path(r"F:\tmp\assemble_studio_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("ASSEMBLE_STUDIO_OK:", json.dumps(report))


if __name__ == "__main__":
    main()
