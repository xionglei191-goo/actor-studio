"""Cross-source behavior, including quiet holds, conflicts and no acoustic lookahead."""
import asyncio
import unittest
from unittest.mock import patch

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from scipy.spatial.transform import Rotation
from starlette.websockets import WebSocketDisconnect

from runtime.attention import attach_to_broadcaster
from runtime.bioframe import BioFrame, validate_bioframe
from runtime.bioframe_stream import AudioPlayoutClock, BioFrameBroadcaster, _wait_for_display
from runtime.dialogue_motion import DialogueMotion
from runtime.ocular_physiology import head_mm_to_world_m
from runtime.reaction_api import router_for
from runtime.rig import FACE
from runtime.serve import _validate_affect_params

BROW = FACE.index("browInnerUp")
SMILE = FACE.index("mouthSmileLeft")
CHEEK = FACE.index("cheekSquintLeft")
DT = 1 / 60
PLAN = {"affect": [0.] * 14, "arousal": .25, "valence": .1, "restraint": .15}
SESSION = dict(performance_session="conversation", dialogue_profile="generic")


def reaction(i):
    f = BioFrame(seq=i, timestamp_ms=i * DT * 1000)
    f.l1_body["Head"] = Rotation.from_euler("y", 9., degrees=True).as_quat().tolist()
    f.l2_face[SMILE] = f.l2_face[SMILE+1] = .22
    f.l2_face[CHEEK] = .15
    return f


class TestDialogue(unittest.TestCase):
    def test_clock_wait_uses_remaining_time_without_replaying_expired_deadlines(self):
        with patch("runtime.bioframe_stream.time.perf_counter", side_effect=[1., 1.1]), \
                patch("runtime.bioframe_stream.time.sleep") as sleeper:
            _wait_for_display(1.012)
            _wait_for_display(1.02)
            sleeper.assert_called_once()
            self.assertAlmostEqual(sleeper.call_args.args[0], .012)

    def test_clock_worker_stops_and_restarts_without_a_second_publisher(self):
        async def check():
            bc = BioFrameBroadcaster(udp_enabled=False)
            for coarse in (True, False):
                with patch("runtime.bioframe_stream._COARSE_CLOCK", coarse):
                    q = bc.register_client()
                    bc.start()
                    await asyncio.wait_for(q.get(), 2.)
                    await asyncio.wait_for(q.get(), 2.)
                    await bc.stop()
                    count = bc._seq
                    await asyncio.sleep(.04)
                    self.assertEqual(bc._seq, count)
                    self.assertIsNone(bc._task)
                    bc.unregister_client(q)
        asyncio.run(check())

    def test_listener_memory_is_causal_directional_and_transient(self):
        def run(mood):
            motion = DialogueMotion("generic", 23)
            for i in range(36):
                raw = reaction(i)
                motion.commit(motion.compose(raw), raw, live=True)
            result = []
            for i in range(36, 240):
                f = BioFrame(seq=i, timestamp_ms=i*1000*DT)
                f.clock.stage = "pre_speech" if i < 72 else "speaking"
                f.l0_affect.valence = mood if i >= 72 else .0
                f.l2_face[FACE.index("jawOpen")] = .41
                f.l3_organs.bilabial_seal = .72
                f.l3_organs.tongue.tongueDrop = .66
                f.l3_organs.blink_pulse = .88
                output = motion.compose(f)
                self.assertIs(f.l3_organs, output.l3_organs)
                self.assertEqual(f.l2_face[CHEEK], 0.)
                self.assertEqual(output.l2_face[FACE.index("jawOpen")], .41)
                self.assertEqual(output.l2_face[SMILE], .0)
                motion.commit(output, f, live=False)
                result.append(output.l2_face[CHEEK])
            return result
        keep, reverse = run(0.), run(-.8)
        self.assertEqual(keep[:36], reverse[:36])
        self.assertGreater(keep[40], .045)
        self.assertLess(reverse[40], .0001)
        self.assertEqual(keep[-1], 0.)

    def test_head_is_resolved_before_eyes_even_through_interruption(self):
        for spatial in (True, False):
            bc = BioFrameBroadcaster(udp_enabled=False)
            if spatial:
                attach_to_broadcaster(bc)
            bc.open_listener("mic", **SESSION)
            t = bc._stream_start_mono + 1.
            heads = []
            for i in range(96):
                now = t + i * DT
                if i == 36:
                    bc.start_utterance("reply", PLAN, audio_playout=AudioPlayoutClock(), **SESSION)
                if i == 66:
                    bc.interrupt("reply")
                if i < 36 and i % 2 == 0:
                    with patch("runtime.bioframe_stream.time.perf_counter", return_value=now):
                        self.assertTrue(bc.append_listener("mic", [reaction(i), reaction(i+1)]))
                f = bc.emit_tick(DT, now)
                heads.append(f.l1_body["Head"])
                validate_bioframe(f.to_dict())
                o = f.l3_organs
                world = head_mm_to_world_m(o.gaze_target_mm, head_quat_xyzw=heads[-1])
                np.testing.assert_allclose(world, o.gaze_target_world, atol=1.e-5)
                self.assertEqual(f.clock.sample_index, 0)
            r = Rotation.from_quat(heads)
            self.assertLess(np.degrees((r[:-1].inv()*r[1:]).magnitude()).max(), 1.)

    def test_long_wait_does_not_consume_speech_or_restart_quiet_motion(self):
        def wait(seed, profile, fps):
            bc = BioFrameBroadcaster(fps=fps, udp_enabled=False)
            opts = dict(SESSION, dialogue_profile=profile)
            bc.open_listener("live", seed=seed, **opts)
            state = bc._turns.dialogue
            responses = []
            for tick in range(5*fps):
                if tick == fps:
                    bc.start_utterance("reply", PLAN, audio_playout=AudioPlayoutClock(), **opts)
                    self.assertIs(bc._turns.dialogue, state)
                f = bc.emit_tick(1/fps, bc._stream_start_mono + tick/fps)
                self.assertEqual(f.clock.sample_index, 0)
                responses.append([f.l2_face[BROW], *f.l1_body["Head"]])
            bc.open_listener("other", performance_session="other", dialogue_profile=profile)
            self.assertIsNot(state, bc._turns.dialogue)
            self.assertIsNone(bc._turns.dialogue.last_ms)
            return np.array(responses)
        for fps in (30, 60):
            a = wait(11, "generic", fps)
            np.testing.assert_allclose(a, wait(11, "generic", fps))
            self.assertGreater(a[2*fps:, 0].std(), .001)
            self.assertGreater(abs(a-wait(19, "generic", fps)).max(), .003)
            self.assertGreater(abs(a-wait(11, "beat-03", fps)).max(), 1.e-6)

    def test_wait_preserves_quiet_neck_motion_without_accelerating_posture(self):
        def trace(hz, wait, *, shift=False):
            state = DialogueMotion("generic", 23)
            if shift:
                state.quiet.sample = lambda dt: np.zeros(21)
            result = []
            for i in range(5 * hz):
                holding = wait and i >= 2 * hz
                frame = BioFrame(seq=i, timestamp_ms=1000*i/hz)
                frame.clock.stage = "pre_speech" if holding else "listening"
                if shift and holding:
                    frame.l1_body["Head"] = Rotation.from_euler("y", 6., degrees=True).as_quat().tolist()
                frame.l1_body = state.prepare_body(frame.l1_body, 1/hz, frame.clock.stage, live_reply=holding)
                state.commit(frame, frame, live=not holding)
                result.append(frame.l1_body["Head"])
            return np.degrees(Rotation.from_quat(result).as_rotvec())

        for hz in (30, 60):
            listening = trace(hz, False)
            waiting = trace(hz, True)
            np.testing.assert_allclose(listening[:2*hz], waiting[:2*hz], atol=1.e-6)
            self.assertLess(np.linalg.norm(np.diff(waiting, axis=0), axis=1).max() * hz, 4.)
            self.assertLess(np.sqrt(np.mean((waiting[3*hz:] - listening[3*hz:])**2)), .02)
            # A deliberate change in posture keeps the slow time constant.
            shift = trace(hz, True, shift=True)
            self.assertLess(shift[2*hz+hz//5, 1], 2.)
            self.assertGreater(shift[-1, 1], 5.5)

    def test_invalid_profiles_and_socket_scope(self):
        self.assertIsNone(_validate_affect_params(SESSION))
        for options in (dict(dialogue_profile="generic"), dict(SESSION, dialogue_profile="invalid"),
                        dict(SESSION, response_profile="beat-03"), dict(SESSION, dialogue_profile=[])):
            self.assertEqual(_validate_affect_params(options), "invalid dialogue_profile")
        bc = BioFrameBroadcaster(udp_enabled=False)
        app = FastAPI()
        app.include_router(router_for(bc))
        path = "/api/reactions/listen?dialogue_profile=generic"
        with TestClient(app) as client:
            with self.assertRaises(WebSocketDisconnect):
                with client.websocket_connect(path):
                    pass
            self.assertIsNone(bc._turns)
            with client.websocket_connect(path + "&performance_session=local") as ws:
                self.assertEqual(ws.receive_json()["rate"], 16000)
                self.assertEqual(bc._turns.dialogue.profile, "generic")
        bc.start_utterance("legacy", PLAN)
        self.assertIsNone(bc._turns)

    def test_failure_does_not_learn_unpublished_reaction(self):
        bc = BioFrameBroadcaster(udp_enabled=False)
        bc.open_listener("m", **SESSION)
        now = bc._stream_start_mono + 1.
        bc._recording[1].append([reaction(i) for i in range(4)], now)
        with patch.object(bc, "publish_frame", side_effect=ValueError), self.assertRaises(ValueError):
            bc.emit_tick(DT, now + .05)
        d = bc._turns.dialogue
        self.assertIsNone(d.last_heard_ms)
        self.assertIsNone(d.previous)
        self.assertIsNone(d.last_ms)

    def test_handoff_retains_the_lower_spine_and_limbs(self):
        from runtime.turn_continuity import TurnContinuity
        motion = DialogueMotion("generic", 23)
        turns = TurnContinuity("live", motion)
        first = reaction(0)
        for joint in ("Spine", "RightForeArm", "LeftHand"):
            first.l1_body[joint] = Rotation.from_euler("x", 20, degrees=True).as_quat().tolist()
        turns.commit(turns.compose(first, "speech"))
        next_pose = BioFrame(seq=1, timestamp_ms=1000/60)
        result = turns.compose(next_pose, "live")
        for joint in first.l1_body:
            if joint in motion.joints:
                self.assertEqual(result.l1_body[joint], next_pose.l1_body[joint])
            else:
                diff = Rotation.from_quat(first.l1_body[joint]).inv() * Rotation.from_quat(result.l1_body[joint])
                self.assertLess(np.degrees(diff.magnitude()), .2)
