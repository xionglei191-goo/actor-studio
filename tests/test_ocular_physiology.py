"""Unit tests for OcularPhysiology (1:1 JS port parity, 240 Hz determinism, 4-term pupil, lids, tear film, L0 stages)."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path

import numpy as np

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from runtime.ocular_physiology import (
    DEG,
    EYE_CENTERS_MM,
    HZ,
    RAD,
    BinocularOcularSystem,
    Mulberry32,
    OcularPhysiology,
    compute_eyelid_aperture,
    light_adapted_pupil,
    solve_binocular_target,
    solve_eye_aim,
)
from runtime.rig import ROOT

H = 1.0 / HZ


def _intersect_plane(center, direction, z):
    t = (z - center[2]) / direction[2]
    return [center[i] + direction[i] * t for i in range(3)]


def _vdist(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


class TestOcularPhysiology(unittest.TestCase):
    def test_delivery_modulates_only_the_spontaneous_speaking_clock(self) -> None:
        eye = BinocularOcularSystem(seed=91)
        eye.left.speech_blink_wait = 20.
        reference = BinocularOcularSystem(seed=91)
        reference.left.speech_blink_wait = 20.
        for voiced, scale in [(True, .83), (True, 1.), (False, .91)]:
            start, start_ref = eye.left.speech_blink_wait, reference.left.speech_blink_wait
            eye.step_stage(.125, stage="speaking", speech_active=voiced, speech_blink_scale=scale)
            reference.step_stage(.125, stage="speaking", speech_active=voiced)
            self.assertAlmostEqual(start-eye.left.speech_blink_wait,
                                   scale*(start_ref-reference.left.speech_blink_wait), places=10)
        eye.step_stage(.125, stage="speaking", speech_active=True, speech_blink_scale=.83, blink_rebound=.8)
        self.assertEqual(eye.left.blink_kind, "rebound")
        eye.step_stage(.05, stage="listening", speech_active=True, speech_blink_scale=.83)
        self.assertEqual(eye.left.speech_blink_scale, 1.)
        self.assertIsNone(eye.left.speech_active)

    def test_spoken_blinks_follow_observed_voice_without_restarting_at_packet_edges(self) -> None:
        def trajectory(ticks, seed):
            eye = OcularPhysiology(seed=seed)
            samples, starts = [], []
            for voiced, seconds in [(True, 3), (False, 1), (True, 6)] * 4:
                for _ in range(seconds * 30):
                    for _ in range(ticks):
                        result = eye.step(1/(30*ticks), {"speechActive": voiced})
                    samples.append(result["blink"])
                    if result["blinkCount"] > len(starts):
                        starts.append(eye.last_blink)
            return np.array(samples), np.array(starts)

        regular, starts = trajectory(1, 71)
        fine, fine_starts = trajectory(4, 71)
        np.testing.assert_allclose(regular, fine, atol=1e-7)
        np.testing.assert_allclose(starts, fine_starts, atol=1e-7)
        self.assertTrue(np.any(np.diff(starts) < 1.))
        self.assertTrue(np.any(np.diff(starts) > 3.))
        self.assertFalse(np.array_equal(regular, trajectory(1, 23)[0]))

    def test_listening_releases_speech_timing_and_keeps_manual_lid_control(self) -> None:
        system = BinocularOcularSystem(seed=91)
        system.step_stage(.1, stage="speaking", speech_active=False)
        self.assertIs(system.left.speech_active, False)
        system.step_stage(.25, stage="listening", speech_active=True, blink_override=1.)
        self.assertIsNone(system.left.speech_active)
        self.assertGreater(system.left.blink, .98)

    def test_multirate_invariance_24_to_144hz(self) -> None:
        def trajectory(fps: int):
            eye = OcularPhysiology(seed=7535, initial_luminance=8.0)
            samples = []
            for s in range(10):
                if s < 2:
                    target = [0, 0, 700]
                elif s < 4:
                    target = [160, 37, 700]
                elif s < 6:
                    target = [-210, -35, 510]
                elif s < 8:
                    target = [0, 0, 580]
                else:
                    target = None
                lum = 8.0 if s < 3 else (210.0 if s < 7 else 1.0)
                for i in range(fps):
                    snap = eye.step(1.0 / fps, {"target": target, "eyeCenter": [22, 0, 0], "luminance": lum, "age": 38})
                    if (i + 1) % (fps // 6) == 0:
                        samples.append(snap)
            return samples

        ref = trajectory(60)
        for rate in (24, 30, 60, 120, 144):
            test = trajectory(rate)
            self.assertEqual(len(test), len(ref))
            max_diff = 0.0
            for a, b in zip(ref, test):
                for k in ("yaw", "pitch", "blink", "pupilDiameter", "time"):
                    max_diff = max(max_diff, abs(a[k] - b[k]))
                for k in ("state", "blinkPhase", "saccadeCount", "blinkCount", "microSaccadeCount"):
                    self.assertEqual(a[k], b[k])
            self.assertLess(max_diff, 1e-10)

    def test_js_to_python_numerical_parity(self) -> None:
        node = shutil.which("node")
        if node is None:
            self.skipTest("node executable not available for JS parity cross-check")

        js_script = r"""
        import { createPhysiology } from './web/ocular/physiology.js';
        const eye = createPhysiology({ seed: 7535, initialLuminance: 8 });
        const out = [];
        for (let s = 0; s < 10; s++) {
          const target = s < 2 ? [0,0,700] : s < 4 ? [160,37,700] : s < 6 ? [-210,-35,510] : s < 8 ? [0,0,580] : null;
          const lum = s < 3 ? 8 : s < 7 ? 210 : 1;
          const cog = s < 2 ? 'listening' : s < 5 ? 'thinking' : s < 8 ? 'speaking' : 'yielding';
          for (let i = 0; i < 60; i++) {
            const snap = eye.step(1/60, { target, eyeCenter: [22,0,0], luminance: lum, age: 38, arousal: s*0.09, restraint: 0.65, cognitiveState: cog });
            if ((i + 1) % 10 === 0) out.push(snap);
          }
        }
        console.log(JSON.stringify(out));
        """
        proc = subprocess.run(
            [node, "--input-type=module", "-e", js_script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        js_samples = json.loads(proc.stdout)

        py_eye = OcularPhysiology(seed=7535, initial_luminance=8.0)
        py_samples = []
        for s in range(10):
            target = [0, 0, 700] if s < 2 else ([160, 37, 700] if s < 4 else ([-210, -35, 510] if s < 6 else ([0, 0, 580] if s < 8 else None)))
            lum = 8.0 if s < 3 else (210.0 if s < 7 else 1.0)
            cog = "listening" if s < 2 else ("thinking" if s < 5 else ("speaking" if s < 8 else "yielding"))
            for i in range(60):
                snap = py_eye.step(
                    1.0 / 60.0,
                    {
                        "target": target,
                        "eyeCenter": [22, 0, 0],
                        "luminance": lum,
                        "age": 38,
                        "arousal": s * 0.09,
                        "restraint": 0.65,
                        "cognitiveState": cog,
                    },
                )
                if (i + 1) % 10 == 0:
                    py_samples.append(snap)

        self.assertEqual(len(js_samples), len(py_samples))
        max_num_diff = 0.0
        for js_s, py_s in zip(js_samples, py_samples):
            for k in (
                "time",
                "yaw",
                "pitch",
                "blink",
                "pupilDiameter",
                "arousalDilation",
                "vergenceMiosis",
                "tearFilm",
                "meniscusWetness",
            ):
                max_num_diff = max(max_num_diff, abs(js_s[k] - py_s[k]))
            for k in ("state", "blinkPhase", "blinkKind", "saccadeCount", "blinkCount", "microSaccadeCount", "gazeAverted"):
                self.assertEqual(js_s[k], py_s[k])
        self.assertLess(max_num_diff, 1e-10)

    def test_saccade_main_sequence_and_binocular_convergence(self) -> None:
        controlled = {"seed": 211, "fixation": False, "spontaneous_blinks": False, "hippus_amplitude": 0.0}

        def trial(amp_deg: float):
            e = OcularPhysiology(**controlled)
            e.step(1.0, target=[0.0, 0.0, 700.0])
            dest = [700.0 * math.tan(amp_deg * RAD), 0.0, 700.0]
            rows = [e.step(H, target=dest) for _ in range(150)]
            sacc_indices = [i for i, x in enumerate(rows) if x["state"] == "saccade"]
            self.assertTrue(len(sacc_indices) > 2)
            first, last = sacc_indices[0], sacc_indices[-1]
            peak_vel = max(x["angularSpeed"] * DEG for x in rows)
            self.assertLess(abs(rows[-1]["yaw"] * DEG - amp_deg), 1e-3)
            return (last - first + 1) * H, peak_vel

        dur3, vel3 = trial(3.0)
        dur18, vel18 = trial(18.0)
        dur30, vel30 = trial(30.0)
        self.assertGreater(dur30, dur18)
        self.assertGreater(dur18, dur3)
        self.assertGreater(vel30, vel18)
        self.assertGreater(vel18, vel3)

        near_target = [0.0, 0.0, 300.0]
        pair = solve_binocular_target(near_target, EYE_CENTERS_MM["L"], EYE_CENTERS_MM["R"])
        self.assertTrue(pair["reachable"])
        self.assertLess(pair["left"]["direction"][0], 0.0)
        self.assertGreater(pair["right"]["direction"][0], 0.0)
        for center, key in ((EYE_CENTERS_MM["L"], "left"), (EYE_CENTERS_MM["R"], "right")):
            hit = _intersect_plane(center, pair[key]["direction"], near_target[2])
            self.assertLess(_vdist(hit, near_target), 1e-6)
        self.assertFalse(solve_eye_aim([200.0, 0.0, -500.0])["reachable"])

    def test_pupil_four_terms(self) -> None:
        # 1. Light reflex latency & asymmetric constriction/dilation + age
        p = OcularPhysiology(seed=211, fixation=False, spontaneous_blinks=False, hippus_amplitude=0.0, initial_luminance=1.0)
        p.step(2.0, luminance=1.0)
        start = p.get_state()["pupilDiameter"]
        first_change = None
        half_c = None
        goal_c = light_adapted_pupil(220.0)
        for i in range(6 * HZ):
            st = p.step(H, luminance=220.0)
            if first_change is None and abs(st["pupilDiameter"] - start) > 0.001:
                first_change = (i + 1) * H
            if half_c is None and abs(st["pupilDiameter"] - start) >= 0.5 * abs(goal_c - start):
                half_c = (i + 1) * H
        self.assertIsNotNone(first_change)
        self.assertGreaterEqual(first_change, 0.195)
        self.assertLess(first_change, 0.22)

        start_d = p.get_state()["pupilDiameter"]
        goal_d = light_adapted_pupil(1.0)
        half_d = None
        for i in range(6 * HZ):
            st = p.step(H, luminance=1.0)
            if half_d is None and abs(st["pupilDiameter"] - start_d) >= 0.5 * abs(goal_d - start_d):
                half_d = (i + 1) * H
        self.assertIsNotNone(half_d)
        self.assertGreater(half_d, half_c + 0.25)
        self.assertLess(light_adapted_pupil(10.0, age=65.0), light_adapted_pupil(10.0, age=25.0))

        # 2. Near-triad vergence miosis
        far_e = OcularPhysiology(seed=11, fixation=False, spontaneous_blinks=False, hippus_amplitude=0.0, initial_luminance=35.0)
        near_e = OcularPhysiology(seed=11, fixation=False, spontaneous_blinks=False, hippus_amplitude=0.0, initial_luminance=35.0)
        far_st = far_e.step(3.0, target=[0.0, 0.0, 600.0], luminance=35.0)
        near_st = near_e.step(3.0, target=[0.0, 0.0, 150.0], luminance=35.0)
        self.assertLess(near_st["pupilDiameter"], far_st["pupilDiameter"] - 0.28)

        # 3. Delayed sympathetic arousal dilation
        calm_e = OcularPhysiology(seed=11, fixation=False, spontaneous_blinks=False, hippus_amplitude=0.0, initial_luminance=64.0)
        aroused_e = OcularPhysiology(seed=11, fixation=False, spontaneous_blinks=False, hippus_amplitude=0.0, initial_luminance=64.0)
        calm_st = calm_e.step(3.0, target=[0.0, 0.0, 700.0], arousal=0.0, luminance=64.0)
        aroused_st = aroused_e.step(3.0, target=[0.0, 0.0, 700.0], arousal=0.9, luminance=64.0)
        self.assertGreater(aroused_st["pupilDiameter"] - calm_st["pupilDiameter"], 0.35)
        self.assertGreaterEqual(aroused_st["pupilDiameter"], 1.8)
        self.assertLessEqual(aroused_st["pupilDiameter"], 8.5)

        # 4. Hippus steady-state peak-to-peak
        hip = OcularPhysiology(seed=529, fixation=False, spontaneous_blinks=False, hippus_amplitude=0.035, initial_luminance=35.0)
        hip.step(3.0, target=[0.0, 0.0, 700.0], luminance=35.0)
        vals = [hip.step(1.0 / 60.0, target=[0.0, 0.0, 700.0], luminance=35.0)["pupilDiameter"] for _ in range(360)]
        ptp = max(vals) - min(vals)
        self.assertGreater(ptp, 0.008)
        self.assertLess(ptp, 0.09)

    def test_tear_film_and_asymmetric_lids(self) -> None:
        up05, lo05 = compute_eyelid_aperture(0.5, 0.0)
        self.assertGreater(up05, lo05)
        up_down, _ = compute_eyelid_aperture(0.0, -0.3)
        up_zero, _ = compute_eyelid_aperture(0.0, 0.0)
        self.assertGreater(up_down, up_zero)

        oc = BinocularOcularSystem(seed=529)
        t0 = oc.step_stage(0.5, stage="listening")["tear_film"]
        # Decay while open
        t_later = oc.step_stage(2.0, stage="listening", blink_override=0.0)["tear_film"]
        self.assertLess(t_later, t0)
        # Blink wipe replenishment
        wiped = oc.step_stage(0.3, stage="listening", blink_override=1.0)
        self.assertAlmostEqual(wiped["tear_film"], 1.0, places=6)
        self.assertAlmostEqual(wiped["blink_pulse"], 1.0, places=6)
        self.assertLess(abs(wiped["left"]["blink"] - wiped["right"]["blink"]), 1e-12)

    def test_dialogue_4stage_coupling(self) -> None:
        oc = BinocularOcularSystem(seed=7535)
        # listening holds mutual gaze
        for _ in range(30):
            st = oc.step_stage(1.0 / 60.0, stage="listening", arousal=0.25, restraint=0.80)
        self.assertFalse(st["gaze_averted"])

        # pre_speech locks mutual gaze even with high restraint
        for _ in range(18):
            st = oc.step_stage(1.0 / 60.0, stage="pre_speech", arousal=0.60, restraint=0.85)
        self.assertFalse(st["gaze_averted"])
        self.assertEqual(st["cognitive_mode"], "neutral")

        # speaking with hesitation & high restraint triggers 8-16 deg cognitive aversion
        averted = False
        for _ in range(90):
            st = oc.step_stage(
                1.0 / 60.0,
                stage="speaking",
                arousal=0.55,
                restraint=0.84,
                discourse_cues={"hesitation": True, "subtext_conflict": True},
                jaw_open=0.02,
            )
            if st["gaze_averted"]:
                averted = True
                break
        self.assertTrue(averted)
        av_deg = math.hypot(oc.left.aversion_yaw, oc.left.aversion_pitch) * DEG
        self.assertGreaterEqual(av_deg, 8.0 - 1e-6)
        self.assertLessEqual(av_deg, 16.0 + 1e-6)

        # emphasizing snaps back immediately
        emph = oc.step_stage(1.0 / 60.0, stage="speaking", arousal=0.75, restraint=0.84, jaw_open=0.35)
        self.assertEqual(emph["cognitive_mode"], "emphasizing")
        self.assertFalse(emph["gaze_averted"])

        # post_speech yielding cancels aversion
        oc.step_stage(1.0 / 60.0, stage="speaking", arousal=0.5, restraint=0.84, discourse_cues={"hesitation": True}, jaw_open=0.01)
        yld = oc.step_stage(1.0 / 60.0, stage="post_speech", arousal=0.4, restraint=0.84)
        self.assertEqual(yld["cognitive_mode"], "yielding")
        self.assertFalse(yld["gaze_averted"])

    def test_mulberry32_determinism(self) -> None:
        r1 = Mulberry32(7361, 0)
        r2 = Mulberry32(7361, 0)
        self.assertEqual([r1() for _ in range(8)], [r2() for _ in range(8)])
        r3 = Mulberry32(7361, 1)
        self.assertNotEqual(Mulberry32(7361, 0)(), r3())

    def test_tier5_bounded_dt_and_nonfinite_luminance(self) -> None:
        eye = OcularPhysiology(seed=7535, initial_luminance=35.0)
        t0 = time.perf_counter()
        st = eye.step(1e6, target=[0.0, 0.0, 700.0])
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 2.0)
        self.assertLessEqual(st["time"], 30.5)
        for key in ("yaw", "pitch", "blink", "pupilDiameter", "tearFilm", "meniscusWetness", "time"):
            self.assertTrue(math.isfinite(st[key]), f"{key} not finite: {st[key]}")

        oc = BinocularOcularSystem(seed=7535, initial_luminance=35.0)
        oc.step_stage(1.0 / 60.0, stage="listening", luminance=42.0)
        self.assertAlmostEqual(oc.left.light, 42.0, places=6)
        self.assertAlmostEqual(oc.right.light, 42.0, places=6)
        for bad_lum in (float("nan"), float("inf"), float("-inf"), True):
            with self.assertRaises(ValueError):
                oc.step_stage(1.0 / 60.0, stage="listening", luminance=bad_lum)
            self.assertAlmostEqual(oc.left.light, 42.0, places=6)
            self.assertAlmostEqual(oc.right.light, 42.0, places=6)

        st_big = oc.step_stage(1e6, stage="listening")
        self.assertTrue(math.isfinite(st_big["pupil_mm"]))
        self.assertTrue(all(math.isfinite(x) for x in st_big["left_eye_dir"]))
        self.assertTrue(all(math.isfinite(x) for x in st_big["right_eye_dir"]))


if __name__ == "__main__":
    unittest.main()
