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
from runtime.bioframe import BioFrame, validate_bioframe
from runtime.bioframe_stream import BioFrameBroadcaster
from runtime.reaction_control import ReactionController
from runtime.reaction_model import ReactionModel
from runtime.reaction_replay import make_take, render_take
from runtime.reaction_spec import Appraisal, INPUT_DIM
from runtime.rig import FACE


class Reactions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.decoder = ReactionModel("small").eval()
        cls.quiet = np.zeros(67,"f")
        cls.quiet[64] = -3
        cls.soft = cls.quiet.copy()
        cls.soft[64] = .35

    def test_transformer_and_appraisal_do_not_see_the_future(self):
        x = torch.randn(1,19,INPUT_DIM)
        y = x.clone()
        y[:,12:] = 4
        with torch.inference_mode():
            for a,b in zip(self.decoder(x),self.decoder(y)):
                torch.testing.assert_close(a[:,:12],b[:,:12])
        state = Appraisal((.3,-.4,.8))
        state.step(self.soft,self.quiet,[.8,.9,.2])
        self.assertLess(state.goal[1],0)
        self.assertGreater(state.partner[1],0)

    def test_forward_then_reverse_recruitment_requires_outside_cues(self):
        c = ReactionController(self.decoder)
        c.observe(self.soft,self.quiet,[.9,-.8,.3])
        self.assertGreater(c.recruitment[0],c.recruitment[1])
        self.assertEqual(c.recruitment[2],0)
        for _ in range(7):
            c.observe(self.soft,self.quiet)
        self.assertGreater(c.recruitment[1],c.recruitment[2])
        d = ReactionController(self.decoder)
        for i in range(8):
            d.observe(self.soft,self.quiet)
        self.assertGreater(d.recruitment[2],d.recruitment[1])
        self.assertEqual(d.feedback[1],0)
        for i in range(60):
            d.observe(self.soft,self.quiet)
            d.sample(2*i)
        self.assertGreater(d.feedback[1],0)
        for i in range(150):
            d.observe(self.quiet,self.quiet)
            d.sample(2*i)
        self.assertLess(max(d.feedback),.001)
        calls = d.calls
        for i in range(100):
            d.observe(self.quiet,self.quiet)
        self.assertEqual(d.calls,calls)

    def test_skip_is_before_forward(self):
        c = ReactionController(self.decoder)
        with patch.object(self.decoder,"forward",wraps=self.decoder.forward) as call:
            for i in range(60):
                c.observe(self.quiet,self.quiet)
                c.sample(2*i)
                c.sample(2*i+1)
            self.assertEqual(call.call_count,0)
        self.assertEqual(c.updates.tolist(),[30,60,120])
        self.assertEqual(c.idle_slots,15)

    def test_low_probability_listener_events_remain_possible_and_bounded(self):
        model = ReactionModel("small").eval()
        with torch.no_grad():
            model.output.weight.zero_()
            model.output.bias.zero_()
            # One quarter of eligible proposals, including scores below a fixed threshold.
            model.output.bias[-7] = torch.logit(torch.tensor(.25))
        c = ReactionController(model,seed=23)
        for i in range(360):
            c.observe(self.soft,self.quiet)
            c.sample(2*i)
        self.assertGreater(c.micro_events,0)
        self.assertLessEqual(c.micro_events,16)
        events = c.micro_events
        for i in range(120):
            c.observe(self.soft,self.soft)
        self.assertEqual(c.micro_events,events)

    def test_listener_keeps_own_mouth_and_bioframe_clock(self):
        t = np.arange(16000)/16000
        wave = (.16*np.sin(2*np.pi*184*t)).astype("f")
        take = make_take((wave,16000),words=([],[]))
        with patch("runtime.reaction_replay.load_decoder",return_value=self.decoder):
            frames,stats,tr = render_take(take,"small")
            future = make_take((np.r_[wave, wave*.3],16000),words=([],[]))
            extended = render_take(future,"small")[0]
        for a,b in zip(frames,extended):
            validate_bioframe(a.to_dict())
            self.assertEqual(a.to_dict(),b.to_dict())
            self.assertEqual(a.l2_face[FACE.index("eyeBlinkLeft")],0)
            self.assertEqual(a.l2_face[FACE.index("jawOpen")],0)
            self.assertEqual(a.clock.stage,"listening")
        self.assertLessEqual(max(tr[:,8]),.1)
        self.assertGreater(stats["model_calls"],0)

    def test_one_packet_for_both_transports_and_stale_stop(self):
        bc = BioFrameBroadcaster(udp_enabled=False)
        b = [BioFrame(seq=i) for i in range(60)]
        with patch("runtime.bioframe_stream.time.perf_counter",return_value=bc._stream_start_mono+2):
            bc.start_recording("old",b)
            bc.start_recording("current",b)
        bc.stop_recording("old")
        f = bc.playback_frame(bc._stream_start_mono+2.4)
        self.assertEqual(f.clock.utterance_id,"current")
        self.assertEqual(f.seq,0)
        self.assertEqual(b[24].clock.utterance_id,None)
        self.assertGreater(bc.playback_frame(bc._stream_start_mono+2.45).seq,f.seq)
        self.assertIsNone(bc.playback_frame(bc._stream_start_mono+3.1))

    def test_upload_playback_and_reject_retired_modes(self):
        bc = BioFrameBroadcaster(udp_enabled=False)
        app = FastAPI()
        app.include_router(reaction_api.router_for(bc))
        client = TestClient(app)
        self.assertEqual(client.post("/api/reactions/audio",content=b"bad").status_code,422)
        wav = io.BytesIO()
        sf.write(wav,np.zeros(3200),16000,format="WAV")
        token = client.post("/api/reactions/audio",content=wav.getvalue()).json()["id"]
        with patch("runtime.reaction_replay.recognize_commits",return_value=[]):
            prep = client.post("/api/reactions/prepare",json={"partner":token,"condition":"small-timing"})
        self.assertEqual(prep.status_code,200,prep.text)
        key=prep.json()["id"]
        self.assertEqual(client.get(prep.json()["audio"]).content[:4],b"RIFF")
        self.assertEqual(client.post(f"/api/reactions/{key}/play").json()["playing"],key)
        self.assertEqual(client.post(f"/api/reactions/{key}/stop").status_code,200)
        self.assertEqual(prep.json()["metrics"]["micro_events"], 0)
        for name in ("legacy", "large", "small-duplex", "small-turns", "small-hold", "small-pause"):
            self.assertEqual(client.post("/api/reactions/prepare", json={"partner": token, "condition": name}).status_code, 422)


if __name__=="__main__":
    unittest.main()
