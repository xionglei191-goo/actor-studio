"""UE5.6+ Editor Python script wiring BioTongueMapping.json onto MetaHuman Face ControlRig."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

UE5_PROJECT_ROOT = Path(__file__).resolve().parents[1]
TONGUE_MAPPING_PATH = UE5_PROJECT_ROOT / "ControlRig" / "BioTongueMapping.json"
CONTROL_RIG_ASSET_PATH = "/Game/MetaHumans/Common/Face/CR_MetaHuman_BioFrame"


def load_tongue_mapping(path: Path = TONGUE_MAPPING_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_tongue_and_bilabial(
    tongue_in: dict[str, float],
    bilabial_seal: float,
    jaw_open: float,
    mouth_close: float,
    mapping: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Reference evaluator for 4-DOF hydrostatic tongue + bilabial seal -> MetaHuman ControlRig controls."""
    cfg = mapping or load_tongue_mapping()

    drop = max(0.0, min(1.0, float(tongue_in.get("tongueDrop", 0.0))))
    tip = max(0.0, min(1.0, float(tongue_in.get("tongueTipUp", 0.0))))
    blade = max(0.0, min(1.0, float(tongue_in.get("tongueBladeArch", 0.0))))
    retract = max(0.0, min(1.0, float(tongue_in.get("tongueBackRetract", 0.0))))

    elev = max(tip, blade)
    drop = max(0.0, min(1.0, min(drop, 1.05 - 0.72 * elev)))
    body_sum = blade + retract
    if body_sum > 1.15:
        scale = 1.15 / body_sum
        blade = max(0.0, min(1.0, blade * scale))
        retract = max(0.0, min(1.0, retract * scale))

    dofs = {
        "tongueDrop": drop,
        "tongueTipUp": tip,
        "tongueBladeArch": blade,
        "tongueBackRetract": retract,
    }

    controls: dict[str, float] = {}
    for dof_name, dof_cfg in cfg["tongue_dof_mappings"].items():
        val = dofs[dof_name]
        for tgt in dof_cfg["targets"]:
            ctrl = tgt["control"]
            controls[ctrl] = controls.get(ctrl, 0.0) + val * float(tgt["weight"])
    for ctrl in list(controls.keys()):
        controls[ctrl] = max(-1.0, min(1.0, controls[ctrl]))

    sb = max(0.0, min(1.0, float(bilabial_seal)))
    bi_cfg = cfg["bilabial_seal"]
    threshold = float(bi_cfg["threshold"])
    eff_jaw = max(0.0, min(1.0, float(jaw_open)))
    eff_close = max(0.0, min(1.0, float(mouth_close)))
    if sb > threshold:
        eff_jaw = min(eff_jaw, float(bi_cfg["jaw_open_clamp_max"]))
        seal_floor = eff_jaw * (0.94 + 0.14 * sb) + 0.025 * sb
        eff_close = max(eff_close, min(1.0, seal_floor))
        controls[bi_cfg["controls"]["lips_together_upper"]] = 1.0
        controls[bi_cfg["controls"]["lips_together_lower"]] = 1.0
    else:
        controls[bi_cfg["controls"]["lips_together_upper"]] = 0.0
        controls[bi_cfg["controls"]["lips_together_lower"]] = 0.0
    controls[bi_cfg["controls"]["jaw_open_control"]] = eff_jaw

    return {
        "tongue": dofs,
        "bilabial_seal": sb,
        "jawOpen": eff_jaw,
        "mouthClose": eff_close,
        "controls": controls,
    }


def setup_tongue_rig() -> dict[str, Any]:
    """Wire BioTongueMapping.json parameters onto MetaHuman Face ControlRig inside UE5 Editor."""
    cfg = load_tongue_mapping()
    try:
        import unreal  # type: ignore[import-not-found]
    except ImportError:
        print("[setup_tongue_rig] unreal module unavailable outside UE5 Editor; verified BioTongueMapping.json:")
        print(json.dumps({"target_control_rig": cfg["target_control_rig"], "dofs": list(cfg["tongue_dof_mappings"].keys())}, indent=2))
        return cfg

    if unreal.EditorAssetLibrary.does_asset_exist(CONTROL_RIG_ASSET_PATH):
        rig_bp = unreal.EditorAssetLibrary.load_asset(CONTROL_RIG_ASSET_PATH)
        controller = rig_bp.get_hierarchy_controller()
        for dof_name in cfg["tongue_dof_mappings"].keys():
            if not rig_bp.find_variable_by_name(dof_name):
                rig_bp.add_member_variable(dof_name, "float")
        if not rig_bp.find_variable_by_name("bilabial_seal"):
            rig_bp.add_member_variable("bilabial_seal", "float")
        unreal.EditorAssetLibrary.save_loaded_asset(rig_bp)
        _ = controller

    return cfg


if __name__ == "__main__":
    setup_tongue_rig()
