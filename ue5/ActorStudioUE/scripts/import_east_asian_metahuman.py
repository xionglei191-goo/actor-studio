"""
UE5.6+ East Asian Mesh-to-MetaHuman, Substrate Skin & HairStrands Groom Import Pipeline.

LICENSE BOUNDARY NOTICE (assets/private/ten24-head/README.md:32):
  The Ten24 / 3D Scan Store raw files in assets/private/ten24-head/ are licensed
  strictly for PERSONAL NON-COMMERCIAL R&D and rendering. Commercial products,
  enterprise R&D, redistribution of originals/derived textures, or inclusion in
  public open-source repositories are STRICTLY PROHIBITED.
  All intermediate staging files MUST stay in ue5/ActorStudioUE/Staging/ and all
  imported UE5 assets MUST stay exclusively inside Content/PrivateTen24/ (NEVER
  in public Content/).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

UE5_PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = UE5_PROJECT_ROOT.parents[1]

TEN24_DIR = REPO_ROOT / "assets" / "private" / "ten24-head"
V8_IDENTITY_GLB = TEN24_DIR / "runtime" / "v8" / "identity-fitted-head.glb"
V8_HAIR_GLB = TEN24_DIR / "runtime" / "v8" / "identity-hair.glb"
V8_FIT_JSON = TEN24_DIR / "runtime" / "v8" / "identity-fit.json"
V8_COLOR_JSON = TEN24_DIR / "runtime" / "v8" / "identity-color.json"

RAW_FBX_HEAD = TEN24_DIR / "FBX" / "Head.fbx"
RAW_FBX_BROWS = TEN24_DIR / "FBX" / "Brows.fbx"
RAW_FBX_LASHES = TEN24_DIR / "FBX" / "Lashes.fbx"

FACE_TEXTURES = {
    "albedo": TEN24_DIR / "Textures" / "JPG" / "Face" / "Face_Albedo.jpg",
    "normal": TEN24_DIR / "Textures" / "JPG" / "Face" / "Face_Normal.jpg",
    "roughness": TEN24_DIR / "Textures" / "JPG" / "Face" / "Face_Roughness.jpg",
    "specular": TEN24_DIR / "Textures" / "JPG" / "Face" / "Face_Specular.jpg",
    "displacement": TEN24_DIR / "Textures" / "Displacement" / "Face_Displacement.tif",
    "micro_normal": TEN24_DIR / "Textures" / "JPG" / "Masks" / "Face_Micro Normal.jpg",
    "details_mask": TEN24_DIR / "Textures" / "JPG" / "Masks" / "Face_Details_Mask.jpg",
    "scatter_map": TEN24_DIR / "Textures" / "JPG" / "Masks" / "Face_Scatter map.jpg",
}

STAGING_DIR = UE5_PROJECT_ROOT / "Staging" / "PrivateTen24"
PRIVATE_CONTENT_ROOT = "/Game/PrivateTen24"

# Ten24 Blender Scene.blend vs standalone Head.fbx scale note (README.md:22):
# Head height normalized to ~34.0 cm and inter-pupillary distance (IPD) ~5.934 cm in UE5 cm space.
CM_NORMALIZATION = {
    "target_unit": "cm",
    "head_height_cm": 34.0,
    "ipd_cm": 5.934,
    "blender_scene_scale": 100.0,
    "standalone_fbx_scale": 0.01,
    "normalization_factor_from_metres": 100.0,
}

GROOM_ALEMBIC_EXPORTS = {
    "scalp_hair": {"source": V8_HAIR_GLB, "abc_out": STAGING_DIR / "Groom_ScalpHair.abc", "ue_asset": f"{PRIVATE_CONTENT_ROOT}/Groom/GA_EastAsian_Hair"},
    "brows": {"source": RAW_FBX_BROWS, "abc_out": STAGING_DIR / "Groom_Brows.abc", "ue_asset": f"{PRIVATE_CONTENT_ROOT}/Groom/GA_EastAsian_Brows"},
    "lashes": {"source": RAW_FBX_LASHES, "abc_out": STAGING_DIR / "Groom_Lashes.abc", "ue_asset": f"{PRIVATE_CONTENT_ROOT}/Groom/GA_EastAsian_Lashes"},
}


def verify_isolation_target(ue_content_path: str) -> None:
    """Reject any attempt to write Ten24-derived assets outside Content/PrivateTen24/."""
    normalized = ue_content_path.replace("\\", "/")
    if not (normalized.startswith("/Game/PrivateTen24/") or "/Content/PrivateTen24/" in normalized):
        raise ValueError(
            f"Ten24 license boundary violation: '{ue_content_path}' must target PrivateTen24/ (never public Content/)"
        )


def build_pipeline_plan() -> dict[str, Any]:
    """Assemble verified paths, scale normalization, Substrate skin, and HairStrands Groom plan."""
    verify_isolation_target(f"{PRIVATE_CONTENT_ROOT}/MetaHuman/MH_EastAsian_Identity")
    return {
        "license_notice": "Ten24 Personal Non-Commercial R&D Only (assets/private/ten24-head/README.md:32)",
        "isolation_root": PRIVATE_CONTENT_ROOT,
        "staging_dir": str(STAGING_DIR),
        "sources": {
            "identity_fitted_head_glb": str(V8_IDENTITY_GLB),
            "identity_fitted_head_exists": V8_IDENTITY_GLB.is_file(),
            "identity_hair_glb": str(V8_HAIR_GLB),
            "identity_hair_exists": V8_HAIR_GLB.is_file(),
            "raw_head_fbx_exists": RAW_FBX_HEAD.is_file(),
            "textures_present": {k: p.is_file() for k, p in FACE_TEXTURES.items()},
        },
        "cm_normalization": CM_NORMALIZATION,
        "metahuman_identity": {
            "asset_path": f"{PRIVATE_CONTENT_ROOT}/MetaHuman/MH_EastAsian_Identity",
            "staged_head_fbx": str(STAGING_DIR / "v8_east_asian_head_cm.fbx"),
            "riglogic_dna_path": f"{PRIVATE_CONTENT_ROOT}/MetaHuman/DNA_EastAsian_Head",
        },
        "substrate_skin": {
            "shader_include": "Shaders/BioSkinSubstrate.ush",
            "material_path": f"{PRIVATE_CONTENT_ROOT}/Materials/M_BioSkin_Substrate",
            "mpc_affect": "/Game/BioFrame/MPC_BioFrameAffect",
            "textures_target": f"{PRIVATE_CONTENT_ROOT}/Textures/Face",
        },
        "groom_hair_strands": {
            "plugin": "HairStrands",
            "assets": {k: {"source": str(v["source"]), "abc": str(v["abc_out"]), "ue_asset": v["ue_asset"]} for k, v in GROOM_ALEMBIC_EXPORTS.items()},
        },
    }


def stage_private_assets(copy_textures: bool = False) -> dict[str, Any]:
    """Stage manifests/textures into ue5/ActorStudioUE/Staging/PrivateTen24 (never public Content/)."""
    plan = build_pipeline_plan()
    STAGING_DIR.mkdir(parents=True, exist_ok=True)
    (STAGING_DIR / "LICENSE_BOUNDARY.txt").write_text(
        "PRIVATE TEN24 ASSETS - PERSONAL NON-COMMERCIAL R&D ONLY.\n"
        "See assets/private/ten24-head/README.md:32.\n"
        "UE5 import target MUST remain /Game/PrivateTen24/.\n",
        encoding="utf-8",
    )
    if copy_textures:
        tex_stage = STAGING_DIR / "Textures"
        tex_stage.mkdir(parents=True, exist_ok=True)
        for key, src in FACE_TEXTURES.items():
            if src.is_file():
                shutil.copy2(src, tex_stage / src.name)
    return plan


def import_into_unreal() -> dict[str, Any]:
    """Execute MetaHuman Identity + Substrate + HairStrands Groom import inside UE5 Editor."""
    plan = stage_private_assets(copy_textures=False)
    try:
        import unreal  # type: ignore[import-not-found]
    except ImportError:
        print("[import_east_asian_metahuman] unreal module unavailable outside UE5 Editor; staged plan:")
        print(json.dumps(plan, indent=2))
        return plan

    verify_isolation_target(plan["metahuman_identity"]["asset_path"])
    verify_isolation_target(plan["substrate_skin"]["material_path"])
    for item in plan["groom_hair_strands"]["assets"].values():
        verify_isolation_target(item["ue_asset"])

    asset_tools = unreal.AssetToolsHelpers.get_asset_tools()
    tasks = []

    # Import 8K Face textures strictly into /Game/PrivateTen24/Textures/Face
    for key, src_path in FACE_TEXTURES.items():
        if src_path.is_file():
            task = unreal.AssetImportTask()
            task.filename = str(src_path)
            task.destination_path = plan["substrate_skin"]["textures_target"]
            task.automated = True
            task.save = True
            tasks.append(task)

    # Import staged cm-normalized head FBX (or calibrated v8 identity GLB) & HairStrands Groom .abc files
    staged_head = Path(plan["metahuman_identity"]["staged_head_fbx"])
    head_src = staged_head if staged_head.is_file() else (V8_IDENTITY_GLB if V8_IDENTITY_GLB.is_file() else None)
    if head_src is not None:
        head_task = unreal.AssetImportTask()
        head_task.filename = str(head_src)
        head_task.destination_path = f"{PRIVATE_CONTENT_ROOT}/Meshes"
        head_task.automated = True
        head_task.save = True
        head_task.replace_existing = True
        tasks.append(head_task)

    for groom_info in GROOM_ALEMBIC_EXPORTS.values():
        abc_path = groom_info["abc_out"]
        if abc_path.is_file():
            abc_task = unreal.AssetImportTask()
            abc_task.filename = str(abc_path)
            abc_task.destination_path = f"{PRIVATE_CONTENT_ROOT}/Groom"
            abc_task.automated = True
            abc_task.save = True
            tasks.append(abc_task)

    if tasks:
        asset_tools.import_asset_tasks(tasks)

    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description="Ten24 East Asian MetaHuman / Substrate / Groom UE5 import pipeline")
    parser.add_argument("--dry-run", action="store_true", help="Verify Ten24 license boundary and print staging plan")
    args = parser.parse_args()
    if args.dry_run:
        plan = build_pipeline_plan()
        print(json.dumps(plan, indent=2))
        return 0
    import_into_unreal()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
