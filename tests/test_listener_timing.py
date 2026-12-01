import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient

from runtime import reaction_api
from runtime.bioframe_stream import BioFrameBroadcaster
from runtime.reaction_control import TimedReactionController, load_decoder
from runtime.reaction_replay import make_take, render_take
from runtime.reaction_spec import FACE_DIM
from runtime.reaction_timing import DuplexActivity, ListeningClock, duplex_activity, load_timing
from runtime.rig import FACE
from training.mandarin_review import turns
from training.reaction_events import face_events


class ListenerTiming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_label_is_one_excursion_not_a_held_face_or_tracking_spike(self):
        face = np.zeros((120,FACE_DIM), "f")
        face[10,0] = .23
        face[27:36,2] = [.01,.04,.09,.15,.17,.15,.09,.04,.01]
        face[27:36,3] = .8*face[27:36,2]
        face[65:,6] = .55
        events,quiet = face_events(face)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].channel, 2)
        self.assertLess(events[0].onset, events[0].peak)
        self.assertLess(events[0].peak, events[0].offset)
        self.assertTrue(quiet[50])
        self.assertTrue(quiet[-1])
        self.assertFalse(quiet[events[0].peak])

    def test_diarization_and_packets_ignore_audio_after_current_hop(self):
        path = (Path(__file__).parent/"fixtures/speech")/"zh-01-partner.wav"
        a, sr = sf.read(path, dtype="float32")
        b = np.zeros_like(a)
        n = sr*2
        np.testing.assert_array_equal(duplex_activity(a[:n],b[:n]),duplex_activity(a,b)[:60])
        self.assertFalse(duplex_activity(a,b)[:,1].any())
        for mode in ("small-timing", "small-duplex"):
            first = make_take((a[:n],sr), words=([],[]))
            longer = make_take((a[:n+4000],sr), words=([],[]))
            frames, _, trace = render_take(first, mode)
            future = render_take(longer, mode)[0]
            self.assertEqual([f.to_dict() for f in frames],[f.to_dict() for f in future[:len(frames)]])
            self.assertTrue(all(f.l2_face[FACE.index("jawOpen")] == 0 for f in frames))
            self.assertLessEqual(trace[:,8].max(), .1)

    def test_original_onset_and_duplex_cancellation(self):
        config = dict(load_timing(), policy="original-onset")
        clock = ListeningClock(config,23)
        x = np.zeros(len(config["weights"]))
        self.assertFalse(clock.propose(0,x,True))
        self.assertTrue(clock.propose(4,x,True,anchor=True))
        self.assertEqual(clock.envelope(4),0)
        self.assertAlmostEqual(clock.envelope(4+clock.peak),1)
        self.assertEqual(clock.envelope(clock.end),0)
        clock.cancel(6)
        self.assertEqual(clock.envelope(6),0)
        c = TimedReactionController(load_decoder("small"),dict(config,policy="duplex"),seed=23)
        acoustic = np.zeros(67,"f")
        c.clock.start_event(0,x)
        c.observe(acoustic,acoustic,voice=(True,True))
        np.testing.assert_array_equal(c.sample(3)[2],0)
        c.observe(acoustic,acoustic,voice=(False,False))
        self.assertEqual(c.clock.envelope(1),0)

    def test_microphone_chunks_keep_the_same_sample_clock_and_bounded_history(self):
        partner, rate = sf.read((Path(__file__).parent/"fixtures/speech")/"zh-01-partner.wav", dtype="float32")
        own, _ = sf.read((Path(__file__).parent/"fixtures/speech")/"zh-01-own.wav", dtype="float32")
        n = rate * 2 + 251
        expected = duplex_activity(partner[:n], own[:n])
        cuts = np.r_[0, 1, 159, 160, 532, 533, 534, np.arange(600, n, 479), n]
        live = DuplexActivity()
        result = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            result.extend(live.push(partner[a:b], own[a:b]))
            self.assertEqual(len(result), ((b + 1) * 30 - 1) // rate)
            self.assertLessEqual(live.buffer.shape[1], live.history_samples + 3)
        np.testing.assert_array_equal(result, expected)

    def test_annotated_speaker_excludes_room_noise(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"track.txt"
            path.write_text("[0,1] 0 none [ENS]\n[1,2] A Male 对。[+]\n[2,3] A Male [SYSTEM]\n",encoding="utf8")
            self.assertEqual(turns(path,speaker="A"),[(1.,2.,"对。[+]")])
            self.assertEqual(len(turns(path)),3)

    def test_final_listener_catalogue_and_missing_weights(self):
        app = FastAPI()
        app.include_router(reaction_api.router_for(BioFrameBroadcaster(udp_enabled=False)))
        with TestClient(app) as client:
            info = client.get("/api/reactions").json()
            self.assertEqual(info["conditions"], ["small-timing"])
            self.assertEqual(info["preferred"], "small-timing")
            self.assertEqual(info["recordings"], [])
            self.assertEqual(client.post("/api/reactions/votes", json={}).status_code, 404)
            with patch.object(reaction_api, "timing_available", return_value=False):
                self.assertEqual(client.get("/api/reactions").json()["conditions"], [])
                self.assertEqual(client.post("/api/reactions/prepare", json={"partner": "input"}).status_code, 503)


if __name__ == "__main__":
    unittest.main()
