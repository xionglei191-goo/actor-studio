"""Unit tests for BioFrame v1 schema, pure-Python validation, serialization, and glTF<->UE5 transforms."""
from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
from scipy.spatial.transform import Rotation

from runtime.articulation import JawRefiner
from runtime.bioframe import (
    BIOFRAME_VERSION,
    FACE_CHANNELS,
    GLTF_TO_UE5_BASIS,
    JOINT_NAMES,
    UDP_MAX_BYTES,
    BioFrame,
    BioFrameOrgans,
    gltf_pos_to_ue5_cm,
    gltf_quat_to_ue5,
    motion_frame_to_l1_l2,
    neutral_delta_quat,
    suppress_eyelid_blink,
    tongue_array_from_dict,
    tongue_dict_from_array,
    ue5_pos_cm_to_gltf,
    ue5_quat_to_gltf,
    validate_bioframe,
)
from runtime.features import AudioFrames
from runtime.phonetics import TONGUE_NAMES
from runtime.rig import FACE, JOINTS, OUTPUT_DIM, ROOT


class TestBioFrameV1(unittest.TestCase):
    def test_optional_tongue_height_distinguishes_rest_from_an_older_packet(self):
        frame = BioFrame()
        self.assertNotIn("tongue_tip_height_mm", frame.to_dict()["l3_organs"])
        self.assertIsNone(BioFrame.from_dict(frame.to_dict()).l3_organs.tongue_tip_height_mm)
        for height in (-8., 0., 6.5):
            frame.l3_organs.tongue_tip_height_mm = height
            payload = json.loads(frame.to_json_bytes())
            self.assertTrue(validate_bioframe(payload))
            self.assertEqual(BioFrame.from_dict(payload).l3_organs.tongue_tip_height_mm, height)
        for invalid in (-8.1, 9., float("nan"), None):
            payload["l3_organs"]["tongue_tip_height_mm"] = invalid
            with self.assertRaises(ValueError):
                validate_bioframe(payload)

    def test_optional_tongue_side_signal_roundtrips_both_directions(self):
        frame = BioFrame(seq=0,timestamp_ms=0.)
        old = frame.to_dict()
        self.assertNotIn("tongue_lateral_aperture",old["l3_organs"])
        self.assertEqual(BioFrame.from_dict(old).l3_organs.tongue_lateral_aperture,0.)
        for value in (-.7,.65):
            frame.l3_organs.tongue_lateral_aperture = value
            packet = json.loads(frame.to_json_bytes())
            self.assertTrue(validate_bioframe(packet))
            self.assertAlmostEqual(BioFrame.from_dict(packet).l3_organs.tongue_lateral_aperture,value,places=3)
            self.assertEqual(set(packet["l3_organs"]["tongue"]),set(old["l3_organs"]["tongue"]))
        packet["l3_organs"]["tongue_lateral_aperture"] = 1.1
        with self.assertRaises(ValueError):
            validate_bioframe(packet)

    def test_schema_file_matches_rig_contract(self) -> None:
        schema_path = ROOT / "schemas" / "bioframe_v1.schema.json"
        self.assertTrue(schema_path.is_file())
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.assertEqual(schema["$schema"], "https://json-schema.org/draft/2020-12/schema")
        self.assertEqual(schema["properties"]["version"]["const"], BIOFRAME_VERSION)
        self.assertEqual(schema["properties"]["l1_body"]["required"], ["Head", *JOINTS])
        self.assertEqual(len(JOINT_NAMES), 42)
        self.assertEqual(schema["properties"]["l2_face"]["minItems"], len(FACE))
        self.assertEqual(schema["properties"]["l2_face"]["maxItems"], 51)
        self.assertEqual(
            schema["properties"]["clock"]["properties"]["stage"]["enum"],
            ["listening", "pre_speech", "speaking", "post_speech"],
        )
        self.assertEqual(schema["properties"]["l0_affect"]["properties"]["breath_hz"]["minimum"], 0.0001)
        self.assertNotIn("exclusiveMinimum", schema["properties"]["l0_affect"]["properties"]["breath_hz"])

    def test_frame_validation_and_udp_size_budget(self) -> None:
        frame = BioFrame(seq=12, timestamp_ms=200.0)
        self.assertTrue(validate_bioframe(frame))
        payload = frame.to_json_bytes()
        self.assertLessEqual(len(payload), UDP_MAX_BYTES)
        self.assertLess(len(payload), 4500)
        decoded = json.loads(payload.decode("utf-8"))
        self.assertTrue(validate_bioframe(decoded))
        rebuilt = BioFrame.from_dict(decoded)
        self.assertEqual(rebuilt.seq, 12)
        self.assertEqual(len(rebuilt.l1_body), 42)
        self.assertEqual(len(rebuilt.l2_face), 51)

    def test_validation_rejects_invalid_frames(self) -> None:
        base = BioFrame(seq=1, timestamp_ms=16.67).to_dict()

        bad_ver = dict(base, version="bioframe.v0")
        with self.assertRaises(ValueError):
            validate_bioframe(bad_ver)

        bad_body = json.loads(json.dumps(base))
        del bad_body["l1_body"]["Head"]
        with self.assertRaises(ValueError):
            validate_bioframe(bad_body)

        bad_quat = json.loads(json.dumps(base))
        bad_quat["l1_body"]["Spine"] = [0.0, 0.0, 0.0, 0.2]
        with self.assertRaises(ValueError):
            validate_bioframe(bad_quat)

        bad_face = json.loads(json.dumps(base))
        bad_face["l2_face"] = bad_face["l2_face"][:50]
        with self.assertRaises(ValueError):
            validate_bioframe(bad_face)

        for bad_pupil in (1.2, 9.0, float("nan")):
            bad_org = json.loads(json.dumps(base))
            bad_org["l3_organs"]["pupil_mm"] = bad_pupil
            with self.assertRaises(ValueError):
                validate_bioframe(bad_org)

        bad_stage = json.loads(json.dumps(base))
        bad_stage["clock"]["stage"] = "yawning"
        with self.assertRaises(ValueError):
            validate_bioframe(bad_stage)

        bad_phase = json.loads(json.dumps(base))
        bad_phase["l0_affect"]["breath_phase"] = 2.0 * math.pi
        with self.assertRaises(ValueError):
            validate_bioframe(bad_phase)

    def test_tongue_names_explicit_index_mapping(self) -> None:
        self.assertEqual(
            TONGUE_NAMES,
            ("tongueTipUp", "tongueBladeArch", "tongueBackRetract", "tongueDrop"),
        )
        arr = np.array([0.11, 0.22, 0.33, 0.44], dtype=np.float32)
        mapped = tongue_dict_from_array(arr)
        self.assertAlmostEqual(mapped["tongueTipUp"], 0.11, places=6)
        self.assertAlmostEqual(mapped["tongueBladeArch"], 0.22, places=6)
        self.assertAlmostEqual(mapped["tongueBackRetract"], 0.33, places=6)
        self.assertAlmostEqual(mapped["tongueDrop"], 0.44, places=6)
        roundtrip = tongue_array_from_dict(mapped)
        np.testing.assert_allclose(roundtrip, arr, atol=1e-6)

    def test_eyelid_authority_suppression_helper(self) -> None:
        l2 = [0.15] * len(FACE_CHANNELS)
        suppressed = suppress_eyelid_blink(l2)
        self.assertEqual(suppressed[FACE_CHANNELS.index("eyeBlinkLeft")], 0.0)
        self.assertEqual(suppressed[FACE_CHANNELS.index("eyeBlinkRight")], 0.0)
        self.assertEqual(suppressed[FACE_CHANNELS.index("jawOpen")], 0.15)
        frame = BioFrame(
            l2_face=l2,
            l3_organs=BioFrameOrgans(upper_lid_l=0.82, upper_lid_r=0.82, lower_lid_l=0.58, lower_lid_r=0.58),
        )
        d = frame.to_dict(suppress_face_blink=True)
        self.assertEqual(d["l2_face"][FACE_CHANNELS.index("eyeBlinkLeft")], 0.0)
        self.assertEqual(d["l2_face"][FACE_CHANNELS.index("eyeBlinkRight")], 0.0)
        self.assertEqual(d["l3_organs"]["upper_lid_l"], 0.82)

    def test_motion_frame_conversion_219_and_303(self) -> None:
        frame_303 = np.zeros(OUTPUT_DIM, dtype=np.float32)
        frame_303[24] = 0.42
        l2_303, l1_303 = motion_frame_to_l1_l2(frame_303)
        self.assertEqual(len(l2_303), 51)
        self.assertAlmostEqual(l2_303[24], 0.42, places=6)
        self.assertEqual(set(l1_303.keys()), set(JOINT_NAMES))
        for q in l1_303.values():
            self.assertAlmostEqual(np.linalg.norm(q), 1.0, places=5)

        frame_219 = np.zeros(51 + 42 * 4, dtype=np.float32)
        frame_219[51 + 3 :: 4] = 1.0
        l2_219, l1_219 = motion_frame_to_l1_l2(frame_219)
        self.assertEqual(len(l2_219), 51)
        self.assertAlmostEqual(l1_219["Head"][3], 1.0, places=5)

    def test_gltf_to_ue5_coord_and_quaternion_math(self) -> None:
        pos = (0.15, 1.42, -0.35)
        pos_ue = gltf_pos_to_ue5_cm(pos)
        self.assertEqual(pos_ue, (-35.0, -15.0, 142.0))
        pos_rt = ue5_pos_cm_to_gltf(pos_ue)
        np.testing.assert_allclose(pos_rt, pos, atol=1e-9)

        rng = np.random.default_rng(1234)
        for _ in range(50):
            rot = Rotation.random(random_state=rng)
            q_gltf = rot.as_quat()
            q_ue = gltf_quat_to_ue5(q_gltf)
            r_gltf = rot.as_matrix()
            r_expected = GLTF_TO_UE5_BASIS @ r_gltf @ GLTF_TO_UE5_BASIS.T
            r_from_q_ue = Rotation.from_quat(q_ue).as_matrix()
            err = float(np.linalg.norm(r_expected - r_from_q_ue, ord="fro"))
            self.assertLess(err, 1e-5)
            q_back = ue5_quat_to_gltf(q_ue)
            self.assertGreater(abs(float(np.dot(q_gltf, q_back))), 1.0 - 1e-6)

    def test_neutral_delta_quat_with_neutral_json(self) -> None:
        neutral = json.loads((ROOT / "web" / "neutral.json").read_text(encoding="utf-8"))
        q_head = neutral["Head"]
        delta = neutral_delta_quat(q_head, q_head)
        np.testing.assert_allclose(delta, [0.0, 0.0, 0.0, 1.0], atol=1e-6)

    def test_jaw_refiner_exposes_last_bilabial(self) -> None:
        rate = 24000
        t = np.linspace(0.0, 0.8, int(rate * 0.8), endpoint=False, dtype=np.float32)
        pcm = 0.25 * np.sin(2.0 * math.pi * 180.0 * t)
        frames = AudioFrames(rate).push(pcm)
        track = np.zeros((len(frames), 51 + 42 * 4), dtype=np.float32)
        track[:, 51 + 3 :: 4] = 1.0

        refiner = JawRefiner(text="爸爸妈妈", valence=0.2, arousal=0.3)
        ready, tongue4 = refiner.push_with_tongue(frames, track, final=True)
        self.assertEqual(len(ready), len(frames))
        self.assertEqual(tongue4.shape, (len(frames), 4))
        self.assertEqual(refiner.last_bilabial.shape, (len(frames),))
        self.assertTrue(np.all(np.isfinite(refiner.last_bilabial)))
        self.assertGreater(float(np.max(refiner.last_bilabial)), 0.1)

    def test_to_json_bytes_low_precision_preserves_breath_hz_minimum(self) -> None:
        frame = BioFrame(seq=7, timestamp_ms=100.0)
        frame.l0_affect.breath_hz = 0.0001
        payload = frame.to_json_bytes(float_digits=3)
        decoded = json.loads(payload.decode("utf-8"))
        self.assertGreaterEqual(decoded["l0_affect"]["breath_hz"], 1e-4)
        self.assertTrue(validate_bioframe(decoded))


if __name__ == "__main__":
    unittest.main()
