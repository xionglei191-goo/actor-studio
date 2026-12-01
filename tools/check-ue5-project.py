#!/usr/bin/env python3
"""Static validator for ue5/ActorStudioUE project structure, plugins, CVars, C++ BioFrameLiveLink, 42-joint map, 4-DOF tongue, shaders, and Ten24 isolation."""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UE5_DIR = REPO_ROOT / "ue5" / "ActorStudioUE"

REQUIRED_PLUGINS = (
    "PixelStreaming2",
    "LiveLink",
    "RigLogic",
    "MetaHuman",
    "HairStrands",
    "AppleARKitFaceSupport",
    "BioFrameLiveLink",
    "PythonScriptPlugin",
    "ControlRig",
)

REQUIRED_ENGINE_INI_SETTINGS = (
    "r.Substrate=True",
    "r.DynamicGlobalIlluminationMethod=1",
    "r.ReflectionMethod=1",
    "r.Shadow.Virtual.Enable=1",
    "r.AntiAliasingMethod=4",
    "r.Streaming.PoolSize=2500",
    "SampleRate=24000",
)

REQUIRED_BUILD_CS_MODULES = (
    "LiveLinkInterface",
    "WebSockets",
    "Networking",
    "Sockets",
    "Json",
    "JsonUtilities",
    "ControlRig",
    "AnimGraphRuntime",
    "HTTP",
)

REQUIRED_TONGUE_KEYS = (
    "tongueDrop",
    "tongueTipUp",
    "tongueBladeArch",
    "tongueBackRetract",
    "bilabial_seal",
)

REQUIRED_TONGUE_CONTROLS = (
    "CTRL_C_tongue_upDown",
    "CTRL_C_tongue_tip_upDown",
    "CTRL_C_tongue_inOut",
    "CTRL_C_tongue_roll",
    "CTRL_C_mouth_lipsTogether",
)


def _parse_project_dir(argv: list[str]) -> Path:
    args = list(argv)
    if not args:
        return DEFAULT_UE5_DIR

    positional: str | None = None
    flag_dir: str | None = None
    i = 0
    while i < len(args):
        tok = args[i]
        if tok in ("--project-dir", "--project", "--ue5-dir"):
            if i + 1 >= len(args):
                raise ValueError(f"Missing directory argument after {tok}")
            flag_dir = args[i + 1]
            i += 2
            continue
        if tok.startswith("--"):
            for prefix in ("--project-dir=", "--project=", "--ue5-dir="):
                if tok.startswith(prefix):
                    flag_dir = tok[len(prefix) :]
                    break
            else:
                raise ValueError(f"Unsupported argument: {tok}")
            i += 1
            continue
        positional = tok
        i += 1

    chosen = flag_dir or positional
    if not chosen:
        return DEFAULT_UE5_DIR
    p = Path(chosen)
    if p.is_file() and p.suffix.lower() == ".uproject":
        return p.parent
    return p


def _load_canonical_joints() -> list[str]:
    rig_path = REPO_ROOT / "assets" / "rig.json"
    if not rig_path.is_file():
        raise FileNotFoundError(f"Missing canonical rig contract: {rig_path}")
    rig = json.loads(rig_path.read_text(encoding="utf-8"))
    return ["Head", *rig["joints"]]


def validate_ue5_project(ue5_dir: Path) -> list[str]:
    errors: list[str] = []

    if not ue5_dir.is_dir():
        return [f"UE5 project directory does not exist: {ue5_dir}"]

    # 1. ActorStudio.uproject
    uproj_path = ue5_dir / "ActorStudio.uproject"
    if not uproj_path.is_file():
        errors.append(f"Missing {uproj_path}")
    else:
        try:
            uproj = json.loads(uproj_path.read_text(encoding="utf-8"))
            assoc = str(uproj.get("EngineAssociation", ""))
            m_ver = re.match(r"^(\d+)\.(\d+)", assoc)
            if not m_ver or (int(m_ver.group(1)), int(m_ver.group(2))) < (5, 6):
                errors.append(f"ActorStudio.uproject EngineAssociation must target 5.6+, got {uproj.get('EngineAssociation')!r}")
            enabled = {p.get("Name") for p in uproj.get("Plugins", []) if isinstance(p, dict) and p.get("Enabled", False)}
            for plugin in REQUIRED_PLUGINS:
                if plugin not in enabled:
                    errors.append(f"ActorStudio.uproject missing enabled plugin: {plugin}")
        except (OSError, ValueError, TypeError) as exc:
            errors.append(f"Invalid ActorStudio.uproject JSON: {exc}")

    # 2. Config/DefaultEngine.ini
    ini_path = ue5_dir / "Config" / "DefaultEngine.ini"
    if not ini_path.is_file():
        errors.append(f"Missing {ini_path}")
    else:
        ini_txt = ini_path.read_text(encoding="utf-8", errors="replace")
        for setting in REQUIRED_ENGINE_INI_SETTINGS:
            if setting not in ini_txt:
                errors.append(f"DefaultEngine.ini missing required setting: {setting}")

    # 3. BioFrameLiveLink C++ plugin
    plugin_dir = ue5_dir / "Plugins" / "BioFrameLiveLink"
    if not plugin_dir.is_dir():
        errors.append(f"Missing BioFrameLiveLink plugin directory: {plugin_dir}")
    else:
        build_cs = next(plugin_dir.rglob("*BioFrameLiveLink.Build.cs"), None)
        if build_cs is None:
            errors.append("Missing BioFrameLiveLink.Build.cs")
        else:
            cs_txt = build_cs.read_text(encoding="utf-8", errors="replace")
            for mod in REQUIRED_BUILD_CS_MODULES:
                if mod not in cs_txt:
                    errors.append(f"BioFrameLiveLink.Build.cs missing dependency: {mod}")

        cpp_files = list(plugin_dir.rglob("*.h")) + list(plugin_dir.rglob("*.cpp"))
        if not cpp_files:
            errors.append("Missing C++ .h/.cpp files under Plugins/BioFrameLiveLink")
        else:
            combined = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in cpp_files)
            for sym in (
                "FBioFramePacketParser",
                "FBioFrameCoordConvert",
                "bioframe.v1",
                "l1_body",
                "l2_face",
                "l3_organs",
                "51",
                "ApplyEyelidAuthorityRule",
                "FBioFrameSeqTracker",
                "BioFrameBoneMap",
                "neutral",
            ):
                if sym not in combined:
                    errors.append(f"BioFrameLiveLink C++ sources missing required symbol/token: {sym}")

            if not re.search(r"\b100(?:\.0+)?f?\b", combined):
                errors.append("FBioFrameCoordConvert missing metre->cm scale 100")
            for axis_pat, axis_name in (
                (r"-\s*[A-Za-z_][A-Za-z0-9_]*(?:\.X|\[0\]|_?x)\b", "-X"),
                (r"-\s*[A-Za-z_][A-Za-z0-9_]*(?:\.Y|\[1\]|_?y)\b", "-Y"),
                (r"-\s*[A-Za-z_][A-Za-z0-9_]*(?:\.Z|\[2\]|_?z)\b", "-Z"),
            ):
                if not re.search(axis_pat, combined):
                    errors.append(f"FBioFrameCoordConvert missing negated axis sign {axis_name}")

        # 4. BioFrameBoneMap.json (42 canonical joints)
        bone_map_path = plugin_dir / "Config" / "BioFrameBoneMap.json"
        if not bone_map_path.is_file():
            errors.append(f"Missing {bone_map_path}")
        else:
            try:
                bone_map = json.loads(bone_map_path.read_text(encoding="utf-8"))
                mapping = bone_map.get("joints", bone_map.get("bone_map", bone_map))
                for joint in _load_canonical_joints():
                    if joint not in mapping or not str(mapping[joint]).strip():
                        errors.append(f"BioFrameBoneMap.json missing joint: {joint}")
            except (OSError, ValueError, TypeError) as exc:
                errors.append(f"Invalid BioFrameBoneMap.json: {exc}")

    # 5. ControlRig/BioTongueMapping.json
    tongue_path = ue5_dir / "ControlRig" / "BioTongueMapping.json"
    if not tongue_path.is_file():
        errors.append(f"Missing {tongue_path}")
    else:
        try:
            tongue_txt = tongue_path.read_text(encoding="utf-8")
            tongue_data = json.loads(tongue_txt)
            raw = json.dumps(tongue_data, ensure_ascii=False)
            for key in REQUIRED_TONGUE_KEYS:
                if key not in raw:
                    errors.append(f"BioTongueMapping.json missing required key: {key}")
            if "0.5" not in raw:
                errors.append("BioTongueMapping.json missing bilabial_seal threshold 0.5")
            if not any(tok in raw.lower() for tok in ("clamp", "min", "max")):
                errors.append("BioTongueMapping.json missing clamping bounds")
            for ctrl in REQUIRED_TONGUE_CONTROLS:
                if ctrl not in raw:
                    errors.append(f"BioTongueMapping.json missing MetaHuman control: {ctrl}")
        except (OSError, ValueError, TypeError) as exc:
            errors.append(f"Invalid BioTongueMapping.json: {exc}")

    # 6. Editor Python scripts AST validation
    for script_name in ("setup_scene.py", "setup_lumen_room.py", "import_east_asian_metahuman.py", "setup_tongue_rig.py"):
        script_path = ue5_dir / "scripts" / script_name
        if not script_path.is_file():
            errors.append(f"Missing Editor script: {script_path}")
        else:
            try:
                ast.parse(script_path.read_text(encoding="utf-8"), filename=str(script_path))
            except SyntaxError as exc:
                errors.append(f"SyntaxError in {script_name}: {exc}")

    # 7. Shaders presence (BioOcularEye.ush & BioSkinSubstrate.ush)
    for shader_name in ("BioOcularEye.ush", "BioSkinSubstrate.ush"):
        shader_path = ue5_dir / "Shaders" / shader_name
        if not shader_path.is_file():
            errors.append(f"Missing required shader: {shader_path}")

    # 8. Ten24 PrivateTen24 license isolation check
    content_dir = ue5_dir / "Content"
    if content_dir.is_dir():
        for p in content_dir.rglob("*"):
            if p.is_file() and "ten24" in p.name.lower():
                if "privateten24" not in str(p).lower():
                    errors.append(f"Ten24 asset placed in public Content/ outside PrivateTen24/: {p}")
    import_script = ue5_dir / "scripts" / "import_east_asian_metahuman.py"
    if import_script.is_file() and "PrivateTen24" not in import_script.read_text(encoding="utf-8", errors="replace"):
        errors.append("import_east_asian_metahuman.py missing Content/PrivateTen24 isolation guard")

    return errors


def main(argv: list[str] | None = None) -> int:
    try:
        ue5_dir = _parse_project_dir(sys.argv[1:] if argv is None else argv)
    except ValueError as exc:
        print(f"[check-ue5-project] CLI error: {exc}", file=sys.stderr)
        return 1

    errors = validate_ue5_project(ue5_dir)
    if errors:
        print(f"[check-ue5-project] FAIL ({len(errors)} issue(s)) in {ue5_dir}:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"[check-ue5-project] PASS: {ue5_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
