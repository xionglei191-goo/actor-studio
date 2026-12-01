import json
import subprocess
import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import soundfile as sf
from starlette.websockets import WebSocketDisconnect
import torch

from runtime.bioframe_stream import BioFrameBroadcaster, LiveFrameBuffer
from runtime.reaction_api import router_for
from runtime.reaction_live import LiveListener
from runtime.reaction_replay import make_take, render_take
from runtime.reaction_spec import DEFAULT_INTENT
from runtime.rig import ROOT


class LiveReaction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_browser_microphone_resamples_to_exact_twenty_ms_blocks(self):
        check="""
const fs=require('node:fs'), vm=require('node:vm')
const rates=[16000,44100,48000], results=[]
for (const rate of rates) {
  let Processor, packets=[]
  class Worklet { constructor() {this.port={postMessage:b=>packets.push(new Int16Array(b))}} }
  vm.runInNewContext(fs.readFileSync('web/reaction-mic-worklet.js','utf8'), {
    AudioWorkletProcessor:Worklet,sampleRate:rate,registerProcessor:(name,klass)=>{Processor=klass}
  })
  const unit=new Processor()
  for(let i=0;i<rate;i+=128) {
    const input=new Float32Array(Math.min(128,rate-i))
    for(let j=0;j<input.length;j++) input[j]=i+j<rate/2 ? .5 : -.25
    unit.process([[input]])
  }
  results.push([packets.length,packets.every(x=>x.length===320),
                packets.slice(0,25).every(x=>x.every(v=>v===16384)),
                packets.slice(25).every(x=>x.every(v=>v===-8192))])
}
process.stdout.write(JSON.stringify(results))
"""
        result=subprocess.run(["node","-e",check],cwd=ROOT,capture_output=True,text=True,check=True)
        self.assertEqual(json.loads(result.stdout),[[50,True,True,True]]*3)

    def test_microphone_and_audio_only_replay_match_through_chunk_boundaries(self):
        pcm,rate=sf.read((ROOT/"tests/fixtures/speech")/"zh-04-partner.wav",dtype="int16")
        audio=(pcm[:rate*4+251]/32768).astype("f")
        take=make_take((audio,rate),words=([],[]))
        offline=render_take(take,"small-timing",utterance_id="parity")[0]
        listener=LiveListener("small-timing",23,DEFAULT_INTENT,"parity")
        got=[]
        for chunk in np.array_split(audio,np.r_[1,159,160,533,534,np.arange(761,len(audio),739)]):
            got.extend(listener.push(chunk))
            self.assertLessEqual(len(listener.pending),1)
        self.assertEqual(len(got),len(offline))
        for a,b in zip(got,offline):
            self.assertEqual(a.clock,b.clock)
            self.assertEqual(a.seq,b.seq)
            np.testing.assert_allclose(a.l2_face,b.l2_face,atol=2e-6)
            np.testing.assert_allclose(list(a.l1_body.values()),list(b.l1_body.values()),atol=2e-6)
        self.assertGreater(listener.ctrl.calls,0)

    def test_websocket_validation_new_ownership_and_stale_stop(self):
        bc=BioFrameBroadcaster(udp_enabled=False)
        app=FastAPI()
        app.include_router(router_for(bc))
        with TestClient(app) as client:
            with self.assertRaises(WebSocketDisconnect):
                with client.websocket_connect("/api/reactions/listen",headers={"Origin":"https://elsewhere.test"}):
                    pass
            with client.websocket_connect("/api/reactions/listen?mode=small-timing") as first:
                token=first.receive_json()["id"]
                with client.websocket_connect("/api/reactions/listen?mode=small-timing") as second:
                    current=second.receive_json()["id"]
                    first.send_bytes(bytes(640))
                    self.assertEqual(first.receive()["type"],"websocket.close")
                    self.assertFalse(bc.append_listener(token,[]))
                    self.assertTrue(bc.append_listener(current,[]))
                    second.send_bytes(bytes(1))
                    self.assertEqual(second.receive()["code"],1003)
            self.assertFalse(bc.append_listener(current,[]))

    def test_starvation_resumes_at_new_clock_and_buffer_is_bounded(self):
        from runtime.bioframe import BioFrame
        buf=LiveFrameBuffer()
        buf.append([BioFrame(seq=i) for i in range(20)],2)
        self.assertLessEqual(len(buf.frames),12)
        self.assertIsNone(buf.at(2.4))
        buf.append([BioFrame(seq=20),BioFrame(seq=21)],5)
        self.assertIsNone(buf.at(5))
        self.assertEqual(buf.at(5.04).seq,20)
        self.assertEqual(buf.at(5.06).seq,21)
