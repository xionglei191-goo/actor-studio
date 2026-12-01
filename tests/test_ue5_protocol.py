"""Cross-protocol verification suite for UE5 ActorStudioUE project, BioFrameLiveLink C++ math, 42-joint map, 4-DOF tongue, and Ten24 isolation."""
from __future__ import annotations

import ast
import importlib.util
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.articulation import JawRefiner
from runtime.bioframe import (
    FACE_CHANNELS,
    JOINT_NAMES,
    BioFrame,
    gltf_pos_to_ue5_cm,
    gltf_quat_to_ue5,
    neutral_delta_quat,
    suppress_eyelid_blink,
    tongue_dict_from_array,
    ue5_pos_cm_to_gltf,
    ue5_quat_to_gltf,
)
from runtime.phonetics import _hydrostat_constrain
from tools.measure_lip_projection import measure_track

UE5_DIR = ROOT / "ue5" / "ActorStudioUE"
PLUGIN_DIR = UE5_DIR / "Plugins" / "BioFrameLiveLink"
COORD_H = PLUGIN_DIR / "Source" / "BioFrameLiveLink" / "Public" / "BioFrameCoordConvert.h"
PROTO_H = PLUGIN_DIR / "Source" / "BioFrameLiveLink" / "Public" / "BioFrameProtocol.h"
PROTO_CPP = PLUGIN_DIR / "Source" / "BioFrameLiveLink" / "Private" / "BioFrameProtocol.cpp"
CHECKER_PY = ROOT / "tools" / "check-ue5-project.py"


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _extract_fn_return(section: str, fn_name: str, ctor_pat: str) -> tuple[str, ...]:
    m_fn = re.search(rf"{fn_name}\([^)]*\)\s*\{{(.*?)(?=static\s+FORCEINLINE|/\*\*|\}};\s*$)", section, re.S)
    assert m_fn, f"Failed to locate function body for {fn_name}"
    matches = re.findall(ctor_pat, m_fn.group(1), re.S)
    assert matches, f"Failed to locate return expression for {fn_name}"
    return tuple(g.strip() for g in matches[-1])


def _parse_cpp_coord_formulas(header_text: str) -> dict[str, tuple[str, str, str] | tuple[str, str, str, str]]:
    """Extract exact return expressions from BioFrameCoordConvert.h and verify C++ formula parity."""
    idx = header_text.find("struct BIOFRAMELIVELINK_API FBioFrameCoordConvert")
    assert idx != -1, "Missing FBioFrameCoordConvert struct"
    section = header_text[idx:]
    vec_pat = r"return\s+FVector\(\s*([^,]+),\s*([^,]+),\s*([^)]+)\s*\);"
    quat_pat = r"return\s+FQuat\(\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*([^)]+)\s*\)\.GetNormalized\(\);"
    return {
        "pos": _extract_fn_return(section, "GltfPosToUe5Cm", vec_pat),
        "pos_inv": _extract_fn_return(section, "Ue5CmToGltfPos", vec_pat),
        "quat": _extract_fn_return(section, "GltfQuatToUe5", quat_pat),
        "quat_inv": _extract_fn_return(section, "Ue5QuatToGltf", quat_pat),
    }


def _eval_cpp_vec_expr(exprs: tuple[str, ...], var_name: str, values: tuple[float, ...]) -> tuple[float, ...]:
    ns = {
        f"{var_name}_X": float(values[0]),
        f"{var_name}_Y": float(values[1]),
        f"{var_name}_Z": float(values[2]),
    }
    if len(values) == 4:
        ns[f"{var_name}_W"] = float(values[3])
    out = []
    for expr in exprs:
        py_expr = expr.replace(f"{var_name}.", f"{var_name}_")
        out.append(float(eval(py_expr, {"__builtins__": {}}, ns)))
    return tuple(out)


class TestUE5ProjectAndProtocol(unittest.TestCase):
    def test_lip_projection_measurement_follows_the_head(self) -> None:
        rest = np.array([[0., 9., 0.], [-1., 9., 0.], [0., 8., -2.], [0., 8., 2.]])
        speaking = rest.copy()
        speaking[0, 1] += .5
        speaking[1, :2] += [-.8, .3]
        names = ("FACIAL_C_LipUpper", "FACIAL_C_LipLower", "FACIAL_L_LipCorner", "FACIAL_R_LipCorner")
        rows = []
        for i, pose in enumerate((rest, rest, speaking)):
            rotation = Rotation.from_euler("zyx", [35*i, 12*i, -7*i], degrees=True)
            head = np.array([10*i, -3*i, 140.])
            bones = dict(zip(names, rotation.apply(pose) + head))
            rows.append({"head_q": rotation.as_quat(), "bones": {**bones, "head": head}})
        np.testing.assert_allclose(measure_track(rows, 0), [[0, 0, 40], [0, 0, 40], [5, 3, 40]], atol=1e-9)

    def test_rounded_vowels_reach_both_mouth_corners(self) -> None:
        config = UE5_DIR / "Config" / "MetaHumanRigLogicMap.json"
        poses = json.loads(config.read_text(encoding="utf-8"))["poses"]
        for side in ("L", "R"):
            self.assertGreater(poses["mouthPucker"]["CTRL_expressions_mouthCornerNarrow" + side], 0.)
            for lip in ("U", "D"):
                self.assertGreater(poses["mouthFunnel"]["CTRL_expressions_mouthCornerRounder" + lip + side], 0.)

    def test_uproject_and_ini_settings(self) -> None:
        uproj = json.loads((UE5_DIR / "ActorStudio.uproject").read_text(encoding="utf-8"))
        assoc = str(uproj.get("EngineAssociation", ""))
        m_ver = re.match(r"^(\d+)\.(\d+)", assoc)
        self.assertIsNotNone(m_ver, f"Invalid EngineAssociation: {assoc!r}")
        self.assertGreaterEqual((int(m_ver.group(1)), int(m_ver.group(2))), (5, 6))
        enabled = {p["Name"] for p in uproj["Plugins"] if p.get("Enabled")}
        for req in (
            "PixelStreaming2",
            "LiveLink",
            "RigLogic",
            "MetaHuman",
            "HairStrands",
            "AppleARKitFaceSupport",
            "BioFrameLiveLink",
            "PythonScriptPlugin",
            "EditorScriptingUtilities",
            "ControlRig",
        ):
            self.assertIn(req, enabled)

        ini = (UE5_DIR / "Config" / "DefaultEngine.ini").read_text(encoding="utf-8")
        for cvar in (
            "r.Substrate=True",
            "r.DynamicGlobalIlluminationMethod=1",
            "r.ReflectionMethod=1",
            "r.Shadow.Virtual.Enable=1",
            "r.AntiAliasingMethod=4",
            "r.Streaming.PoolSize=2500",
            "SampleRate=24000",
            "H264",
            "ws://127.0.0.1:8764/api/bioframe",
            "UdpPort=9765",
        ):
            self.assertIn(cvar, ini)

    def test_bone_map_42_joints_and_neutral_delta(self) -> None:
        bone_map = json.loads((PLUGIN_DIR / "Config" / "BioFrameBoneMap.json").read_text(encoding="utf-8"))
        joints = bone_map["joints"]
        self.assertEqual(len(joints), 42)
        self.assertEqual(set(joints.keys()), set(JOINT_NAMES))
        self.assertEqual(joints["Head"], "head")
        self.assertEqual(joints["Spine"], "spine_01")
        self.assertEqual(joints["LeftShoulder"], "clavicle_l")
        self.assertEqual(joints["RightHandThumb3"], "thumb_03_r")

        neutral = json.loads((ROOT / "web" / "neutral.json").read_text(encoding="utf-8"))
        self.assertEqual(set(neutral.keys()), set(JOINT_NAMES))
        for jname, qn in neutral.items():
            dq = neutral_delta_quat(qn, qn)
            self.assertLess(np.linalg.norm(np.array(dq) - np.array([0.0, 0.0, 0.0, 1.0])), 1e-6, jname)

        # Verify conjugation preserves rotation angle and unit norm
        q_delta_ue = np.array(gltf_quat_to_ue5(neutral_delta_quat([0.1, 0.2, -0.3, 0.9], neutral["LeftArm"])))
        r_delta = Rotation.from_quat(q_delta_ue)
        r_world = Rotation.from_euler("xyz", [25.0, -40.0, 15.0], degrees=True)
        r_local = r_world.inv() * r_delta * r_world
        self.assertAlmostEqual(r_local.magnitude(), r_delta.magnitude(), places=6)

    def test_cpp_coord_convert_formula_parity_with_bioframe_py(self) -> None:
        header_txt = COORD_H.read_text(encoding="utf-8")
        formulas = _parse_cpp_coord_formulas(header_txt)

        rng = np.random.default_rng(42)
        test_positions = [(0.0, 0.0, 0.0), (0.25, 1.40, -0.50)] + [tuple(rng.uniform(-3.0, 3.0, 3)) for _ in range(12)]
        for pos in test_positions:
            py_ue = gltf_pos_to_ue5_cm(pos)
            cpp_ue = _eval_cpp_vec_expr(formulas["pos"], "PosM", pos)
            for a, b in zip(py_ue, cpp_ue):
                self.assertLess(abs(a - b), 1e-6)
            cpp_back = _eval_cpp_vec_expr(formulas["pos_inv"], "PosCm", cpp_ue)
            py_back = ue5_pos_cm_to_gltf(py_ue)
            for a, b in zip(py_back, cpp_back):
                self.assertLess(abs(a - b), 1e-6)

        edge_quats = [
            (0.0, 0.0, 0.0, 1.0),
            (0.0, 0.0, 0.0, -1.0),
            (1.0, 0.0, 0.0, 0.0),
            (0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5)),
        ] + [tuple(Rotation.random(random_state=rng).as_quat()) for _ in range(12)]
        for q in edge_quats:
            py_q = gltf_quat_to_ue5(q)
            cpp_q = _eval_cpp_vec_expr(formulas["quat"], "Q", q)
            for a, b in zip(py_q, cpp_q):
                self.assertLess(abs(a - b), 1e-6)
            cpp_back = _eval_cpp_vec_expr(formulas["quat_inv"], "Q", cpp_q)
            py_back = ue5_quat_to_gltf(py_q)
            for a, b in zip(py_back, cpp_back):
                self.assertLess(abs(a - b), 1e-6)

        # Verify against deterministic BioFrame instance
        bf = BioFrame(seq=3, timestamp_ms=50.0)
        bf_gaze = gltf_pos_to_ue5_cm(bf.l3_organs.gaze_target_world)
        cpp_gaze = _eval_cpp_vec_expr(formulas["pos"], "PosM", tuple(bf.l3_organs.gaze_target_world))
        for a, b in zip(bf_gaze, cpp_gaze):
            self.assertLess(abs(a - b), 1e-6)

    def test_cpp_protocol_eyelid_authority_and_channels(self) -> None:
        proto_h = PROTO_H.read_text(encoding="utf-8")
        proto_cpp = PROTO_CPP.read_text(encoding="utf-8")
        self.assertIn("EyeBlinkLeftIndex = 8", proto_h)
        self.assertIn("EyeBlinkRightIndex = 9", proto_h)
        self.assertEqual(FACE_CHANNELS[8], "eyeBlinkLeft")
        self.assertEqual(FACE_CHANNELS[9], "eyeBlinkRight")
        for j in JOINT_NAMES:
            self.assertIn(f'TEXT("{j}")', proto_cpp)
        for ch in FACE_CHANNELS:
            self.assertIn(f'TEXT("{ch}")', proto_cpp)

        # Verify Python suppress_eyelid_blink matches C++ ApplyEyelidAuthorityRule semantics
        face = [0.5] * 51
        suppressed = suppress_eyelid_blink(face)
        self.assertEqual(suppressed[8], 0.0)
        self.assertEqual(suppressed[9], 0.0)
        self.assertEqual(suppressed[24], 0.5)

    def test_tongue_mapping_hydrostat_and_bilabial_seal(self) -> None:
        mapping = json.loads((UE5_DIR / "ControlRig" / "BioTongueMapping.json").read_text(encoding="utf-8"))
        for key in ("tongueDrop", "tongueTipUp", "tongueBladeArch", "tongueBackRetract"):
            self.assertIn(key, mapping["tongue_dof_mappings"])
            self.assertTrue(mapping["tongue_dof_mappings"][key]["clamp"])
        self.assertEqual(mapping["bilabial_seal"]["threshold"], 0.5)

        rig_mod = _load_module_from_path("setup_tongue_rig", UE5_DIR / "scripts" / "setup_tongue_rig.py")
        # Out-of-range inputs + hydrostatic saturation + jawOpen=0.8 vs bilabial_seal=0.95
        res = rig_mod.evaluate_tongue_and_bilabial(
            {"tongueDrop": 1.4, "tongueTipUp": 0.9, "tongueBladeArch": 0.9, "tongueBackRetract": 0.8},
            bilabial_seal=0.95,
            jaw_open=0.80,
            mouth_close=0.05,
        )
        t_dict = res["tongue"]
        # Compare against runtime.phonetics._hydrostat_constrain
        arr_constrained = _hydrostat_constrain(np.array([0.9, 0.9, 0.8, 1.0], dtype=np.float32))
        ref_dict = tongue_dict_from_array(arr_constrained)
        for k in ref_dict:
            self.assertAlmostEqual(t_dict[k], ref_dict[k], places=5)
        self.assertLessEqual(res["jawOpen"], 0.15)
        self.assertGreaterEqual(res["mouthClose"], res["jawOpen"] * 0.94)
        self.assertEqual(res["controls"]["CTRL_C_mouth_lipsTogetherU"], 1.0)
        self.assertEqual(res["controls"]["CTRL_C_mouth_lipsTogetherD"], 1.0)

    def test_editor_scripts_ast_and_ten24_isolation(self) -> None:
        for script_name in ("setup_scene.py", "setup_lumen_room.py", "import_east_asian_metahuman.py", "setup_tongue_rig.py"):
            path = UE5_DIR / "scripts" / script_name
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            self.assertIsNotNone(tree)

        scene_mod = _load_module_from_path("setup_scene", UE5_DIR / "scripts" / "setup_scene.py")
        manifest = scene_mod.get_scene_manifest()
        self.assertEqual(manifest["camera"]["focal_length_mm"], 85.0)
        self.assertEqual(manifest["camera"]["aperture_fstop"], 2.0)
        self.assertEqual(manifest["lumen"]["dynamic_global_illumination"], "LUMEN")
        key_loc = manifest["lights_ue5_cm"]["key"]["location_cm"]
        self.assertEqual(len(key_loc), 3)

        mh_mod = _load_module_from_path("import_east_asian_metahuman", UE5_DIR / "scripts" / "import_east_asian_metahuman.py")
        plan = mh_mod.build_pipeline_plan()
        self.assertEqual(plan["isolation_root"], "/Game/PrivateTen24")
        self.assertIn("PrivateTen24", plan["metahuman_identity"]["asset_path"])
        with self.assertRaises(ValueError):
            mh_mod.verify_isolation_target("/Game/Characters/PublicHead")

    def test_check_ue5_project_negative_behavior(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "ActorStudioUE"
            shutil.copytree(UE5_DIR, dst)
            # Ensure shaders exist in temp copy if Worker 2 hasn't written them yet
            shaders_dir = dst / "Shaders"
            shaders_dir.mkdir(parents=True, exist_ok=True)
            for sh in ("BioOcularEye.ush", "BioSkinSubstrate.ush"):
                if not (shaders_dir / sh).is_file():
                    (shaders_dir / sh).write_text("// test stub\n", encoding="utf-8")

            ok_proc = subprocess.run(
                [sys.executable, str(CHECKER_PY), "--ue5-dir", str(dst)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok_proc.returncode, 0, ok_proc.stdout + ok_proc.stderr)

            # Break PixelStreaming2 -> must return exit code 1 (never 0 or 2)
            uproj = json.loads((dst / "ActorStudio.uproject").read_text(encoding="utf-8"))
            uproj["Plugins"] = [p for p in uproj["Plugins"] if p["Name"] != "PixelStreaming2"]
            (dst / "ActorStudio.uproject").write_text(json.dumps(uproj, indent=2), encoding="utf-8")

            fail_proc = subprocess.run(
                [sys.executable, str(CHECKER_PY), "--ue5-dir", str(dst)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(fail_proc.returncode, 1, fail_proc.stdout + fail_proc.stderr)
            self.assertIn("PixelStreaming2", fail_proc.stdout + fail_proc.stderr)

    def test_mpc_schema_and_map_alignment(self) -> None:
        expected_affect_path = "/Game/BioFrame/MPC_BioFrameAffect"
        expected_ocular_path = "/Game/BioFrame/MPC_BioFrameOcular"
        expected_affect_scalars = {
            "Arousal",
            "Valence",
            "Restraint",
            "BreathPhase",
            "BreathHz",
            "Vasodilation",
            "Sweat",
            "TearWetness",
            "WrinkleBrowDown",
            "WrinkleBrowInnerUp",
            "WrinkleCheekSquint",
            "WrinkleNoseSneer",
            "WrinkleMouthSmile",
        }
        expected_ocular_scalars = {
            "PupilRadiusMm",
            "TearFilm",
            "MeniscusWetness",
            "BlinkPulse",
            "UpperLidL",
            "UpperLidR",
            "LowerLidL",
            "LowerLidR",
            "Closure",
            "ScleraVasodilation",
            "Melanin",
            "Amber",
            "Steps",
        }
        expected_ocular_vectors = {"GazeDirL", "GazeDirR"}

        scene_mod = _load_module_from_path("setup_scene", UE5_DIR / "scripts" / "setup_scene.py")
        manifest = scene_mod.get_scene_manifest()
        self.assertEqual(manifest["mpc_affect"]["path"], expected_affect_path)
        self.assertEqual(manifest["mpc_ocular"]["path"], expected_ocular_path)
        self.assertEqual(set(manifest["mpc_affect"]["scalars"]), expected_affect_scalars)
        self.assertEqual(set(manifest["mpc_ocular"]["scalars"]), expected_ocular_scalars)
        self.assertEqual(set(manifest["mpc_ocular"]["vectors"]), expected_ocular_vectors)

        # Verify build_ocular_material.py uses the exact same /Game/BioFrame/* MPC paths & superset schema
        mat_path = UE5_DIR / "scripts" / "build_ocular_material.py"
        mat_src = mat_path.read_text(encoding="utf-8")
        self.assertNotIn("/Game/BioHuman/MPC", mat_src)
        mat_tree = ast.parse(mat_src, filename=str(mat_path))
        mat_mod = _load_module_from_path("build_ocular_material", mat_path)

        def _resolve_ast_obj(node: ast.AST, locals_map: dict[str, object] | None = None):
            if isinstance(node, ast.Constant):
                return node.value
            if isinstance(node, ast.Name):
                if locals_map and node.id in locals_map:
                    return locals_map[node.id]
                if node.id in mat_mod.__dict__:
                    return mat_mod.__dict__[node.id]
                if node.id in scene_mod.__dict__:
                    return scene_mod.__dict__[node.id]
            if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
                return [_resolve_ast_obj(elt, locals_map) for elt in node.elts]
            if isinstance(node, ast.Dict):
                return {
                    _resolve_ast_obj(k, locals_map): _resolve_ast_obj(v, locals_map)
                    for k, v in zip(node.keys, node.values)
                    if k is not None
                }
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "keys":
                obj = _resolve_ast_obj(node.func.value, locals_map)
                if isinstance(obj, dict):
                    return list(obj.keys())
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "get_scene_manifest":
                return manifest
            if isinstance(node, ast.Subscript):
                base = _resolve_ast_obj(node.value, locals_map)
                idx = _resolve_ast_obj(node.slice, locals_map)
                if isinstance(base, (dict, list, tuple)):
                    return base[idx]
            return None

        local_vars: dict[str, object] = {}
        for fn in ast.walk(mat_tree):
            if isinstance(fn, ast.FunctionDef) and fn.name == "build_ue5_materials":
                for stmt in fn.body:
                    if isinstance(stmt, ast.Assign):
                        val = _resolve_ast_obj(stmt.value, local_vars)
                        if val is not None:
                            for tgt in stmt.targets:
                                if isinstance(tgt, ast.Name):
                                    local_vars[tgt.id] = val
                    elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                        val = _resolve_ast_obj(stmt.value, local_vars)
                        if val is not None:
                            local_vars[stmt.target.id] = val

        extracted_mpcs: dict[str, dict[str, set[str]]] = {}
        for node in ast.walk(mat_tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_create_or_load_mpc":
                pos = [_resolve_ast_obj(a, local_vars) for a in node.args]
                kw = {k.arg: _resolve_ast_obj(k.value, local_vars) for k in node.keywords if k.arg}
                # Support both (pkg_path, asset_name, scalars, vectors) and (full_asset_path, scalars, vectors)
                if len(pos) >= 2 and isinstance(pos[0], str) and isinstance(pos[1], str):
                    mpc_path = f"{pos[0].rstrip('/')}/{pos[1].lstrip('/')}"
                    scalars_obj = kw.get("scalars", pos[2] if len(pos) > 2 else None)
                    vectors_obj = kw.get("vectors", pos[3] if len(pos) > 3 else None)
                else:
                    mpc_path = kw.get("asset_path", pos[0] if pos else "")
                    scalars_obj = kw.get("scalars", pos[1] if len(pos) > 1 else None)
                    vectors_obj = kw.get("vectors", pos[2] if len(pos) > 2 else None)
                scalars = set(scalars_obj.keys()) if isinstance(scalars_obj, dict) else set(scalars_obj or ())
                vectors = set(vectors_obj.keys()) if isinstance(vectors_obj, dict) else set(vectors_obj or ())
                extracted_mpcs[str(mpc_path)] = {"scalars": scalars, "vectors": vectors}

        self.assertIn(expected_affect_path, extracted_mpcs, f"Missing {expected_affect_path} in build_ocular_material.py")
        self.assertIn(expected_ocular_path, extracted_mpcs, f"Missing {expected_ocular_path} in build_ocular_material.py")
        self.assertEqual(extracted_mpcs[expected_affect_path]["scalars"], expected_affect_scalars)
        self.assertEqual(extracted_mpcs[expected_ocular_path]["scalars"], expected_ocular_scalars)
        self.assertEqual(extracted_mpcs[expected_ocular_path]["vectors"], expected_ocular_vectors)

        # Verify map alignment across setup_scene.py, DefaultEngine.ini, and launch_ps2.ps1
        expected_map = "/Game/Maps/L_BioFrameStudio"
        self.assertEqual(scene_mod.MAP_ASSET_PATH, expected_map)
        self.assertEqual(manifest["map_path"], expected_map)

        ini_txt = (UE5_DIR / "Config" / "DefaultEngine.ini").read_text(encoding="utf-8")
        self.assertIn(f"EditorStartupMap={expected_map}.L_BioFrameStudio", ini_txt)
        self.assertIn(f"GameDefaultMap={expected_map}.L_BioFrameStudio", ini_txt)

        ps2_txt = (UE5_DIR / "scripts" / "launch_ps2.ps1").read_text(encoding="utf-8")
        self.assertNotIn("/Game/Maps/ActorStudioRoom", ps2_txt)
        self.assertRegex(ps2_txt, rf"\$Map\s*=\s*['\"]{re.escape(expected_map)}['\"]")

    def test_cpp_receiver_and_neutral_pose_hardening(self) -> None:
        proto_cpp = PROTO_CPP.read_text(encoding="utf-8")
        neutral_idx = proto_cpp.find("FBioFramePacketParser::LoadNeutralPoseJson")
        self.assertNotEqual(neutral_idx, -1)
        neutral_body = proto_cpp[neutral_idx:]
        self.assertIn("Arr[i].IsValid()", neutral_body)
        self.assertIn("EJson::Number", neutral_body)
        self.assertIn("FMath::IsFinite(Arr[i]->AsNumber())", neutral_body)

        udp_cpp = (PLUGIN_DIR / "Source" / "BioFrameLiveLink" / "Private" / "BioFrameUdpReceiver.cpp").read_text(encoding="utf-8")
        self.assertIn("Ring.Num() - 2; i >= 0; --i", udp_cpp)
        self.assertIn("UtteranceId", udp_cpp)
        self.assertIn("Ring.Reset()", udp_cpp)
        self.assertIn("FMath::Fmod", udp_cpp)

    def test_tier5_n1_n4_n5_a12_ue5_and_articulation_parity(self) -> None:
        # N1: FBioFrameWebSocketClient::SendPerform serializes "text", "model", "history", "seed"
        ws_cpp = (PLUGIN_DIR / "Source" / "BioFrameLiveLink" / "Private" / "BioFrameWebSocketClient.cpp").read_text(encoding="utf-8")
        send_idx = ws_cpp.find("FBioFrameWebSocketClient::SendPerform")
        self.assertNotEqual(send_idx, -1)
        send_body = ws_cpp[send_idx : ws_cpp.find("FBioFrameWebSocketClient::SendStop")]
        self.assertIn('TEXT("text")', send_body)
        self.assertIn('TEXT("model")', send_body)
        self.assertIn('TEXT("history")', send_body)
        self.assertIn('TEXT("seed")', send_body)
        self.assertNotIn('TEXT("line")', send_body)
        self.assertNotIn('TEXT("mode")', send_body)

        # N4: Unified SyncBuffer sequence dedup/restart + GameThread WebSockets loading
        udp_cpp = (PLUGIN_DIR / "Source" / "BioFrameLiveLink" / "Private" / "BioFrameUdpReceiver.cpp").read_text(encoding="utf-8")
        push_idx = udp_cpp.find("FBioFrameAudioSyncBuffer::Push")
        self.assertNotEqual(push_idx, -1)
        push_body = udp_cpp[push_idx : udp_cpp.find("FBioFrameAudioSyncBuffer::Num")]
        self.assertIn("Packet.Seq <= Prev.Seq", push_body)
        self.assertIn("bStreamRestarted", push_body)
        self.assertIn("IsInGameThread()", ws_cpp)
        self.assertIn("ENamedThreads::GameThread", ws_cpp)
        ll_cpp = (PLUGIN_DIR / "Source" / "BioFrameLiveLink" / "Private" / "BioFrameLiveLinkSource.cpp").read_text(encoding="utf-8")
        self.assertIn("IsInGameThread()", ll_cpp)
        self.assertIn("FWebSocketsModule", ll_cpp)

        # N5: BioFrameProtocol.cpp double-precision breath_phase < BioFrameTau + integer sample_index/sample_rate
        proto_cpp = PROTO_CPP.read_text(encoding="utf-8")
        self.assertIn("double MinVal", proto_cpp)
        self.assertIn("double MaxVal", proto_cpp)
        self.assertIn('TEXT("breath_phase"), 0.0, BioFrameTau', proto_cpp)
        self.assertNotIn("static_cast<float>(BioFrameTau)", proto_cpp)
        self.assertIn("FMath::Frac(SampleIndexD) != 0.0", proto_cpp)
        self.assertIn("FMath::Frac(SampleRateD) != 0.0", proto_cpp)

        # A12 MPCs: Wrinkle* on AffectMpc and Closure/ScleraVasodilation on OcularMpc
        anim_cpp = (PLUGIN_DIR / "Source" / "BioFrameLiveLink" / "Private" / "BioFrameAnimInstance.cpp").read_text(encoding="utf-8")
        for src_name, src_txt in (("BioFrameLiveLinkSource.cpp", ll_cpp), ("BioFrameAnimInstance.cpp", anim_cpp)):
            for mpc_key in (
                "WrinkleBrowDown",
                "WrinkleBrowInnerUp",
                "WrinkleCheekSquint",
                "WrinkleNoseSneer",
                "WrinkleMouthSmile",
                "Closure",
                "ScleraVasodilation",
            ):
                self.assertIn(f'TEXT("{mpc_key}")', src_txt, f"Missing {mpc_key} in {src_name}")

        # A12 Bilabial JawRefiner parity: jawOpen <= 0.15 when s_bi > 0.50 (matching UE5 ConstrainTongueAndBilabial)
        from runtime.features import AUDIO_DIM
        from runtime.phonetics import ORAL_INDEX

        n_frames = 36
        aud = np.zeros((n_frames, AUDIO_DIM), dtype=np.float32)
        aud[:, 64] = -0.25  # active speech gate
        track = np.zeros((n_frames, 51 + 42 * 4), dtype=np.float32)
        track[:, 51 + 3 :: 4] = 1.0
        track[:, FACE_CHANNELS.index("jawOpen")] = 0.80
        track[:, FACE_CHANNELS.index("mouthClose")] = 0.05

        refiner = JawRefiner(text="爸爸妈妈", valence=0.2, arousal=0.5)
        refined, _ = refiner.push_with_tongue(aud, track, final=True)
        bi = refiner.last_bilabial
        high_bi = bi > 0.50
        self.assertTrue(bool(np.any(high_bi)), "Expected high bilabial stiffness frames for '爸爸妈妈'")
        jaw_idx = FACE_CHANNELS.index("jawOpen")
        close_idx = FACE_CHANNELS.index("mouthClose")
        self.assertLessEqual(float(np.max(refined[high_bi, jaw_idx])), 0.15 + 1e-6)
        self.assertTrue(
            bool(np.all(refined[high_bi, close_idx] >= refined[high_bi, jaw_idx] * 0.94 - 1e-6)),
            f"Bilabial lip seal violated: {ORAL_INDEX}",
        )

    def test_tier5_n6_websocket_client_thread_safety(self) -> None:
        ws_h = (PLUGIN_DIR / "Source" / "BioFrameLiveLink" / "Public" / "BioFrameWebSocketClient.h").read_text(encoding="utf-8")
        ws_cpp = (PLUGIN_DIR / "Source" / "BioFrameLiveLink" / "Private" / "BioFrameWebSocketClient.cpp").read_text(encoding="utf-8")
        ll_h = (PLUGIN_DIR / "Source" / "BioFrameLiveLink" / "Public" / "BioFrameLiveLinkSource.h").read_text(encoding="utf-8")
        ll_cpp = (PLUGIN_DIR / "Source" / "BioFrameLiveLink" / "Private" / "BioFrameLiveLinkSource.cpp").read_text(encoding="utf-8")

        # 1. Header synchronization primitives and thread-safe shared pointer modes
        self.assertIn("TSharedFromThis<FBioFrameWebSocketClient, ESPMode::ThreadSafe>", ws_h)
        self.assertIn("TSharedPtr<IWebSocket, ESPMode::ThreadSafe> Socket;", ws_h)
        self.assertIn("mutable FCriticalSection Mutex;", ws_h)
        self.assertRegex(ws_h, r"\bFThreadSafeBool\s+bShouldReconnect\b")
        self.assertRegex(ws_h, r"\bFThreadSafeBool\s+bConnected\b")
        self.assertIn("bConnectPending", ws_h)
        self.assertIn("ConnectGeneration", ws_h)
        self.assertIn("TSharedPtr<FBioFrameWebSocketClient, ESPMode::ThreadSafe> WsClient;", ll_h)
        self.assertIn("MakeShared<FBioFrameWebSocketClient, ESPMode::ThreadSafe>", ll_cpp)

        # 2. Never dereference Socket directly in .cpp; always copy to LocalSocket / NewSocket
        self.assertNotRegex(ws_cpp, r"(?<![A-Za-z0-9_])Socket\s*->")

        def _extract_cpp_method(src: str, signature_prefix: str) -> str:
            start = src.find(signature_prefix)
            self.assertNotEqual(start, -1, f"Missing method {signature_prefix}")
            brace_open = src.find("{", start)
            self.assertNotEqual(brace_open, -1, f"Missing '{{' for {signature_prefix}")
            depth = 0
            for idx in range(brace_open, len(src)):
                ch = src[idx]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return src[brace_open : idx + 1]
            self.fail(f"Unbalanced braces for {signature_prefix}")
            return ""

        def _assert_unlocked_before_calls(method_body: str, call_tokens: tuple[str, ...]) -> None:
            lock_idx = method_body.find("FScopeLock Lock(&Mutex)")
            self.assertNotEqual(lock_idx, -1, f"Missing FScopeLock Lock(&Mutex) in:\n{method_body}")
            # Find the closing '}' of the block containing FScopeLock Lock(&Mutex)
            block_open = method_body.rfind("{", 0, lock_idx)
            self.assertNotEqual(block_open, -1)
            depth = 0
            block_close = -1
            for idx in range(block_open, len(method_body)):
                if method_body[idx] == "{":
                    depth += 1
                elif method_body[idx] == "}":
                    depth -= 1
                    if depth == 0:
                        block_close = idx
                        break
            self.assertNotEqual(block_close, -1)
            for tok in call_tokens:
                call_idx = method_body.find(tok)
                self.assertNotEqual(call_idx, -1, f"Missing {tok} in method")
                self.assertGreater(
                    call_idx,
                    block_close,
                    f"{tok} must occur AFTER FScopeLock block closes to avoid lock-order deadlock",
                )

        # 3. Disconnect copies/moves Socket under Mutex and clears delegates + closes outside Mutex
        disconnect_body = _extract_cpp_method(ws_cpp, "void FBioFrameWebSocketClient::Disconnect()")
        self.assertIn("TSharedPtr<IWebSocket, ESPMode::ThreadSafe> LocalSocket;", disconnect_body)
        self.assertIn("LocalSocket = MoveTemp(Socket);", disconnect_body)
        _assert_unlocked_before_calls(
            disconnect_body,
            ("LocalSocket->OnConnected().Clear()", "LocalSocket->OnClosed().Clear()", "LocalSocket->Close()"),
        )

        # 4. IsConnected copies LocalSocket under Mutex and calls LocalSocket->IsConnected() outside Mutex
        is_conn_body = _extract_cpp_method(ws_cpp, "bool FBioFrameWebSocketClient::IsConnected() const")
        self.assertIn("TSharedPtr<IWebSocket, ESPMode::ThreadSafe> LocalSocket;", is_conn_body)
        self.assertIn("LocalSocket = Socket;", is_conn_body)
        _assert_unlocked_before_calls(is_conn_body, ("LocalSocket->IsConnected()",))

        # 5. SendJsonString copies LocalSocket under Mutex and calls IsConnected/Send outside Mutex
        send_json_body = _extract_cpp_method(ws_cpp, "bool FBioFrameWebSocketClient::SendJsonString(const FString& Payload)")
        self.assertIn("TSharedPtr<IWebSocket, ESPMode::ThreadSafe> LocalSocket;", send_json_body)
        self.assertIn("LocalSocket = Socket;", send_json_body)
        _assert_unlocked_before_calls(send_json_body, ("LocalSocket->IsConnected()", "LocalSocket->Send("))

        # 6. Connect / TickReconnect / DispatchConnectOnGameThread coalesce pending GameThread connects
        connect_body = _extract_cpp_method(ws_cpp, "void FBioFrameWebSocketClient::Connect()")
        self.assertIn("bConnectPending", connect_body)
        self.assertIn("DispatchConnectOnGameThread", connect_body)

        tick_body = _extract_cpp_method(ws_cpp, "void FBioFrameWebSocketClient::TickReconnect(float DeltaSeconds)")
        self.assertIn("FScopeLock Lock(&Mutex)", tick_body)
        self.assertIn("!bShouldReconnect || bConnectPending", tick_body)
        self.assertIn("bConnectPending = true", tick_body)

        dispatch_body = _extract_cpp_method(ws_cpp, "void FBioFrameWebSocketClient::DispatchConnectOnGameThread(uint64 ScheduledGeneration)")
        self.assertIn("ENamedThreads::GameThread", dispatch_body)
        self.assertIn("Pinned->ConnectGeneration == ScheduledGeneration", dispatch_body)
        self.assertIn("Pinned->bShouldReconnect", dispatch_body)
        self.assertIn("Pinned->bConnectPending = false", dispatch_body)

        connect_gt_body = _extract_cpp_method(ws_cpp, "void FBioFrameWebSocketClient::ConnectOnGameThread()")
        self.assertIn("TSharedPtr<IWebSocket, ESPMode::ThreadSafe> LocalSocket;", connect_gt_body)
        self.assertIn("TSharedPtr<IWebSocket, ESPMode::ThreadSafe> NewSocket", connect_gt_body)
        _assert_unlocked_before_calls(connect_gt_body, ("LocalSocket->IsConnected()", "LocalSocket->Close()", "NewSocket->Connect()"))


if __name__ == "__main__":
    unittest.main()
