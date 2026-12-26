import json
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from runtime import head_stage_v6_server, serve
from runtime.action_director import ActionPlan
from runtime.bioframe import validate_bioframe
from runtime.bioframe_stream import BioFrameBroadcaster
from runtime.rig import ROOT


class _FakeVoice:
    def stream(self, text, history="", seed=23, instruct_override=None):
        pcm = np.zeros(1600, dtype=np.float32)
        yield pcm, 24000


class _FakeSemantics:
    def encode(self, text, history=""):
        return np.zeros(512, dtype=np.float32)


class _FakeRunner:
    def run(self, _names, inputs):
        audio = inputs["audio"]
        t_len = audio.shape[1]
        out = np.zeros((1, t_len, 51 + 42 * 6), dtype=np.float32)
        for j in range(42):
            base = 51 + j * 6
            out[:, :, base + 0] = 1.0
            out[:, :, base + 4] = 1.0
        state = np.zeros_like(inputs["state"])
        return out, state


class _FakeUpstreamWS:
    def __init__(self, messages):
        self._messages = list(messages)
        self.sent = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def send(self, payload):
        self.sent.append(payload)

    def __aiter__(self):
        self._iter = iter(self._messages)
        return self

    async def __anext__(self):
        try:
            return next(self._iter)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


class TestWebBioFrame(unittest.TestCase):
    def test_dom_and_lazy_ps2_contracts(self) -> None:
        html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
        for dom_id in (
            'id="line"',
            'id="history"',
            'id="model"',
            'id="seed"',
            'id="play"',
            'id="stop"',
            'id="stage"',
            'id="canvas"',
            'id="closeup"',
            'id="wide"',
            'id="detailed"',
            'id="detail-blink"',
            'id="detail-jaw"',
            'id="detail-pupil"',
            'id="detail-graph"',
            'id="render-mode"',
            'id="ps2-video"',
            'id="ps2-status"',
            'id="ps2-telemetry"',
        ):
            self.assertIn(dom_id, html)
        for retired in ("stage-sample-choice", "ue5-sample", "savevotes", "/samples/", "/?review="):
            self.assertNotIn(retired, html)

        studio_src = (ROOT / "web" / "studio.js").read_text(encoding="utf-8")
        self.assertIn("include_bioframe:mirrorFrames", studio_src.replace(" ", ""))
        self.assertIn("mirrorFrames=renderMode==='threejs'||!bioframeStats.connected", studio_src.replace(" ", ""))
        self.assertIn("newURL('./pixel-streaming.js',import.meta.url)", studio_src.replace(" ", ""))
        self.assertIn("mountPixelStreamingViewport", studio_src)
        self.assertNotIn("import('./pixel-streaming.js')", studio_src)

        worker_src = (ROOT / "web" / "speech-worker.js").read_text(encoding="utf-8")
        self.assertIn("bioframe:message.bioframe??null", worker_src.replace(" ", ""))

    def test_node_ocular_eyelid_authority_and_pupil_override(self) -> None:
        script = r"""
import * as THREE from 'three';
import { prepareOcularFace } from './web/ocular/actor-bridge.js';
import { updateEyeOptics } from './web/eye-optics.js';
import { createPhysiology } from './web/ocular/physiology.js';
import rig from './assets/rig.json' with { type: 'json' };

const names = rig.face;
const face = new Float32Array(names.length);
face[names.indexOf('eyeBlinkLeft')] = 0.9;
face[names.indexOf('eyeBlinkRight')] = 0.85;

const makeEye = (side) => ({
  side,
  enabled: true,
  spec: { center: [side === 'Left' ? 0.03 : -0.03, 1.55, 0.08], pupilRadius: 0.00175, pupilRadiusDelta: 0.0011 },
  mesh: { material: null, matrixWorld: new THREE.Matrix4(), bindMatrix: new THREE.Matrix4(), bindMatrixInverse: new THREE.Matrix4(), skeleton: { bones: [ { matrixWorld: new THREE.Matrix4() } ], boneInverses: [ new THREE.Matrix4() ] } },
  head: 0,
  material: null,
  parts: [],
  translation: new THREE.Matrix4().makeTranslation(side === 'Left' ? 0.03 : -0.03, 1.55, 0.08),
  rotation: new THREE.Matrix4(),
  euler: new THREE.Euler(),
  uniforms: { eyeBlink: { value: 0 }, pupilRadius: { value: 0.00175 } },
  rigidYaw: null,
  rigidPitch: null,
});

const system = {
  enabled: true,
  lookAtCamera: true,
  owner: { updateMatrixWorld() {} },
  target: new THREE.Vector3(),
  eyes: ['Left', 'Right'].map(side => {
    const old = makeEye(side);
    return {
      old,
      physiology: createPhysiology({ seed: 672 }),
      local: new THREE.Matrix4(),
      inverse: new THREE.Matrix4(),
      pupil: 3.5,
      state: null,
    };
  }),
};

const cam = new THREE.PerspectiveCamera(45, 1, 0.1, 10);
cam.position.set(0, 1.55, 1.0);
cam.updateMatrixWorld(true);

const res = prepareOcularFace(system, face, names, cam, 1/60, {
  manual: false,
  bioframe: {
    pupilMm: 6.1,
    gazeTargetWorld: [0.35, 1.55, 0.92],
    upperLidL: 0.9,
    upperLidR: 0.22,
    blinkPulse: 1,
    suppressFaceBlink: true,
  },
});

if (face[names.indexOf('eyeBlinkLeft')] !== 0 || face[names.indexOf('eyeBlinkRight')] !== 0) {
  throw new Error('Eyelid Authority failed: face blink not zeroed');
}
if (Math.abs(system.eyes[0].pupil - 6.1) > 0.05) {
  throw new Error('Pupil override lag/mismatch: ' + system.eyes[0].pupil);
}
if (Math.abs(system.target.x - 0.35) > 1e-6) {
  throw new Error('gazeTargetWorld not applied to system.target');
}

const optics = { eyes: system.eyes.map(e => e.old) };
updateEyeOptics(optics, face, names, 0, { blinkLeft: res.blinkLeft, blinkRight: res.blinkRight, pupilMm: res.pupilMm });
if (optics.eyes[0].uniforms.eyeBlink.value < 0.85) {
  throw new Error('updateEyeOptics did not preserve l3_organs blink: ' + optics.eyes[0].uniforms.eyeBlink.value);
}
if (Math.abs(res.blinkLeft - 0.9) > 1e-5 || Math.abs(res.blinkRight - 0.22) > 1e-5
    || Math.abs(optics.eyes[1].uniforms.eyeBlink.value - 0.22) > 1e-5) {
  throw new Error('Shared tear-film pulse overwrote the individual lid trajectories');
}

// Verify manual override remains authoritative
face[names.indexOf('eyeBlinkLeft')] = 0.77;
prepareOcularFace(system, face, names, cam, 1/60, { manual: true, pupil: 0.5, bioframe: { pupilMm: 2.0, suppressFaceBlink: true } });
if (Math.abs(face[names.indexOf('eyeBlinkLeft')] - 0.77) > 1e-5) {
  throw new Error('Manual mode overwritten by bioframe');
}
console.log('NODE_OCULAR_CONTRACT_OK');
"""
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"Node check failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
        self.assertIn("NODE_OCULAR_CONTRACT_OK", proc.stdout)

    def test_perform_include_bioframe_and_v6_relay(self) -> None:
        fake_plan = ActionPlan(
            objective="欢迎",
            arousal=0.3,
            valence=0.2,
            restraint=0.1,
            tts_instruct="",
            archetype="calm_routine",
            confidence=0.9,
            breathing_hz=0.25,
            discourse_cues={},
        )
        fake_director = SimpleNamespace(direct=lambda *a, **kw: fake_plan)
        isolated_bc = BioFrameBroadcaster(udp_port=0, udp_enabled=False)
        with (
            patch.object(serve, "warm", lambda: None),
            patch.object(serve, "Semantics", _FakeSemantics),
            patch.object(serve, "configured_voice", _FakeVoice),
            patch.object(serve, "encoder", _FakeSemantics()),
            patch.object(serve, "voice", _FakeVoice()),
            patch.object(serve, "director", fake_director),
            patch.object(serve, "session", lambda _report: _FakeRunner()),
            patch.object(serve, "bioframe_broadcaster", isolated_bc),
            TestClient(serve.app) as client,
        ):
            model_name = client.get("/api/meta").json()["default"]
            with client.websocket_connect("/api/perform") as ws:
                ws.send_json({
                    "text": "你好。",
                    "history": "",
                    "model": model_name,
                    "seed": 23,
                    "include_bioframe": True,
                })
                start_pkt = ws.receive_json()
                self.assertEqual(start_pkt["type"], "start")
                chunks = []
                while True:
                    pkt = ws.receive_json()
                    if pkt["type"] == "chunk":
                        chunks.append(pkt)
                    elif pkt["type"] in ("end", "error"):
                        self.assertEqual(pkt["type"], "end", msg=pkt)
                        break
                self.assertGreaterEqual(len(chunks), 1)
                all_bfs = [bf for c in chunks for bf in (c.get("bioframe") or [])]
                self.assertGreaterEqual(len(all_bfs), 1)
                self.assertTrue(validate_bioframe(all_bfs[0]))

                # Relay valid upstream BioFrame message through head_stage_v6_server
                sample_payload = json.dumps(all_bfs[0])
                with TestClient(head_stage_v6_server.app) as v6_client:
                    with (
                        patch.object(
                            head_stage_v6_server,
                            "connect",
                            lambda *_a, **_kw: _FakeUpstreamWS([sample_payload]),
                        ),
                        v6_client.websocket_connect("/api/bioframe?fps=60") as relay_ws,
                    ):
                        relayed = relay_ws.receive_json()
                        self.assertTrue(validate_bioframe(relayed))

                    # Offline upstream returns clean error JSON without crashing server
                    def _offline_connect(*_a, **_kw):
                        raise OSError("connection refused")

                    with (
                        patch.object(head_stage_v6_server, "connect", _offline_connect),
                        v6_client.websocket_connect("/api/bioframe") as err_ws,
                    ):
                        err_msg = err_ws.receive_json()
                        self.assertEqual(err_msg["type"], "error")

    def test_speech_worker_adaptive_prebuffer_and_worklet_underrun_integrity(self) -> None:
        script = r"""
import fs from 'node:fs';
import vm from 'node:vm';

const workerSrc = fs.readFileSync('web/speech-worker.js', 'utf8');
const workletSrc = fs.readFileSync('web/audio-worklet.js', 'utf8');

// 1. Exercise AudioWorkletProcessor: updates startBuffer while !running, preserves underrun counting
let RegisteredCls = null;
class BaseProcessor { constructor() { this.port = { onmessage: null, postMessage() {} }; } }
vm.runInNewContext(workletSrc, {
  AudioWorkletProcessor: BaseProcessor,
  registerProcessor(_name, cls) { RegisteredCls = cls; },
  sampleRate: 24000,
  Int16Array,
});
const proc = new RegisteredCls();
const pcmChunk = new Int16Array(7680); // 320 ms @ 24kHz
proc.port.onmessage({ data: { rate: 24000, startBuffer: 1.85, pcm: pcmChunk.buffer.slice(0) } });
if (Math.abs(proc.startBuffer - 1.85) > 1e-6) throw new Error('Worklet failed to accept startBuffer while !running');
const outBuf = [new Float32Array(128)];
proc.process([], [outBuf]);
if (proc.running) throw new Error('Worklet started before 1.85s startBuffer was buffered');

// Update startBuffer while !running
proc.port.onmessage({ data: { rate: 24000, startBuffer: 2.15, pcm: pcmChunk.buffer.slice(0) } });
if (Math.abs(proc.startBuffer - 2.15) > 1e-6) throw new Error('Worklet failed to update startBuffer while !running');

// Force running via eof=false + enough queued, then starve to verify underruns still increments
for (let i = 0; i < 6; i++) {
  proc.port.onmessage({ data: { rate: 24000, startBuffer: 2.15, pcm: pcmChunk.buffer.slice(0) } });
}
proc.process([], [outBuf]);
if (!proc.running) throw new Error('Worklet did not start once queued >= startBuffer');
// Running now: higher startBuffer must NOT override while running
proc.port.onmessage({ data: { rate: 24000, startBuffer: 0.38, pcm: pcmChunk.buffer.slice(0) } });
if (Math.abs(proc.startBuffer - 2.15) > 1e-6) throw new Error('Worklet changed startBuffer while running');
// Drain until underrun occurs
for (let step = 0; step < 800 && proc.underruns === 0; step++) {
  proc.process([], [outBuf]);
}
if (proc.underruns !== 1) throw new Error('Worklet underrun integrity broken: ' + proc.underruns);

// 2. Exercise speech-worker.js adaptive pre-buffering on slow vs fast arrivals
function runWorkerTrace(arrivalMsList, request={}) {
  let now = 1000;
  let lastWs = null;
  const speakerMsgs = [];
  const ctx = {
    performance: { now: () => now },
    atob: s => Buffer.from(s, 'base64').toString('binary'),
    postMessage() {},
    Uint8Array, Int16Array, Float32Array, Math, JSON, Number,
    WebSocket: class FakeWS {
      constructor() { lastWs = this; }
      send() {}
      close() {}
    },
  };
  vm.runInNewContext(workerSrc, ctx);
  ctx.onmessage({
    data: {
      url: 'ws://127.0.0.1:8764/api/perform',
      request,
      speaker: { postMessage(msg) { speakerMsgs.push(msg); } },
    },
  });
  const pcmB64 = Buffer.from(new Int16Array(7680).buffer).toString('base64');
  const motB64 = Buffer.from(new Float32Array(219 * 10).buffer).toString('base64');
  for (let i = 0; i < arrivalMsList.length; i++) {
    now = 1000 + arrivalMsList[i];
    lastWs.onmessage({
      data: JSON.stringify({
        type: 'chunk',
        frame: i * 10,
        sample: i * 7680,
        rate: 24000,
        count: 10,
        pcm: pcmB64,
        motion: motB64,
      }),
    });
  }
  return speakerMsgs;
}

const fastMsgs = runWorkerTrace([0, 140, 280, 420]);
if (Math.abs(fastMsgs[1].startBuffer - 0.38) > 1e-6) {
  throw new Error('Expected fast 0.38s startBuffer when generationRatio < 0.57, got ' + fastMsgs[1].startBuffer);
}

const slowMsgs = runWorkerTrace([0, 528, 883, 1170, 1432, 1880, 2197, 2595, 4063]);
if (!(slowMsgs[1].startBuffer > 1.5 && slowMsgs[1].startBuffer <= 2.4)) {
  throw new Error('Expected adaptive startBuffer in (1.5, 2.4] on slow burst, got ' + slowMsgs[1].startBuffer);
}
const midPauseMsgs = runWorkerTrace([0, 216, 421, 835, 1353, 2138]);
if (!(midPauseMsgs[3].startBuffer >= 1.6 && midPauseMsgs[3].startBuffer <= 2.4)) {
  throw new Error('Expected adaptive startBuffer >= 1.6s on rising mid-stream ratio, got ' + midPauseMsgs[3].startBuffer);
}

// Captured 320 ms packets from a slow studio performance with a late slowdown.
// The running average previously armed at 4.59 s and ran dry at sample 115200.
const arrivals = [0,521,945,1568,1993,2624,3059,3780,4226,5162,5612,6641,7120,8074,8511,9653,10897];
const syncMsgs = runWorkerTrace(arrivals, {playback_clock:'browser-audio',text:'我把玻璃杯放在窗边，刚才那里有人吗？'});
const armed = syncMsgs.findIndex((m,i)=>!m.hold && (i+1)*.32>=m.startBuffer);
const start = arrivals[armed]+360;
const required = Math.max(...arrivals.map((time,i)=>time-i*320));
if (armed<0 || start<required || start>required+750) throw new Error('Unexpected startup runway '+start);

// 3. Tier-5 A13: Upward escalation of startBuffer while running===true, preserving downward guard
const procEsc = new RegisteredCls();
procEsc.port.onmessage({ data: { rate: 24000, startBuffer: 0.38, pcm: pcmChunk.buffer.slice(0) } });
procEsc.port.onmessage({ data: { rate: 24000, startBuffer: 0.38, pcm: pcmChunk.buffer.slice(0) } });
procEsc.process([], [[new Float32Array(128)]]);
if (!procEsc.running) throw new Error('Worklet failed to start at 0.38s fast-start');
procEsc.port.onmessage({ data: { rate: 24000, startBuffer: 1.70, pcm: pcmChunk.buffer.slice(0) } });
if (Math.abs(procEsc.startBuffer - 1.70) > 1e-6) {
  throw new Error('Worklet dropped upward startBuffer escalation while running: ' + procEsc.startBuffer);
}
procEsc.port.onmessage({ data: { rate: 24000, startBuffer: 0.38, pcm: pcmChunk.buffer.slice(0) } });
if (Math.abs(procEsc.startBuffer - 1.70) > 1e-6) {
  throw new Error('Worklet allowed downward startBuffer while running: ' + procEsc.startBuffer);
}
console.log('SPEECH_WORKER_ADAPTIVE_OK');
"""
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"Node check failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
        self.assertIn("SPEECH_WORKER_ADAPTIVE_OK", proc.stdout)

    def test_speech_playout_schedule_hold_and_receiver_delay(self) -> None:
        subprocess.run(["node", "tests/speech_playout.cjs"], cwd=ROOT, check=True, timeout=15)

    def test_tier5_is_valid_bioframe_and_pre_speech_cognitive_parity(self) -> None:
        studio_src = (ROOT / "web" / "studio.js").read_text(encoding="utf-8")
        v6_src = (ROOT / "web" / "head-stage-v6.js").read_text(encoding="utf-8")
        self.assertIn("bf?.clock?.stage==='pre_speech')cognitiveState='neutral'", studio_src.replace(" ", ""))
        self.assertIn("if(stg==='pre_speech')cognitiveState='neutral'", v6_src.replace(" ", ""))

        script = r"""
import fs from 'node:fs';
import vm from 'node:vm';
import rig from './assets/rig.json' with { type: 'json' };

function extractValidator(filePath) {
  const src = fs.readFileSync(filePath, 'utf8');
  const start = src.indexOf('function isValidBioFrame(');
  const end = src.indexOf('function connectBioFrame(');
  if (start < 0 || end <= start) throw new Error('Could not locate isValidBioFrame in ' + filePath);
  const fnSrc = src.slice(start, end);
  const ctx = {
    meta: { face: rig.face, joints: ['Head', ...rig.joints] },
    Number, Array, Object,
  };
  vm.runInNewContext(fnSrc, ctx);
  return ctx.isValidBioFrame;
}

function makeValidFrame() {
  const l1_body = {};
  for (const j of ['Head', ...rig.joints]) l1_body[j] = [0, 0, 0, 1];
  return {
    version: 'bioframe.v1',
    seq: 1,
    timestamp_ms: 10.0,
    clock: { sample_index: 0, sample_rate: 24000, audio_time_s: 0.0, stage: 'pre_speech', utterance_id: 'u1' },
    l0_affect: { arousal: 0.2, valence: 0.1, restraint: 0.1, breath_phase: 0.5, breath_hz: 0.24, vasodilation: 0, sweat: 0, tear_wetness: 0.3 },
    l1_body,
    l2_face: new Array(rig.face.length).fill(0),
    l3_organs: {
      gaze_target_mm: [0, 0, 920], gaze_target_world: [0, 1.4, 1.0],
      left_eye_dir: [0, 0, 1], right_eye_dir: [0, 0, 1],
      pupil_mm: 3.5, upper_lid_l: 0, upper_lid_r: 0, lower_lid_l: 0, lower_lid_r: 0,
      blink_pulse: 0, tear_film: 0.8, bilabial_seal: 0,
      tongue: { tongueDrop: 0, tongueTipUp: 0, tongueBladeArch: 0, tongueBackRetract: 0 },
    },
  };
}

for (const file of ['web/studio.js', 'web/head-stage-v6.js']) {
  const fn = extractValidator(file);
  if (!fn(makeValidFrame())) throw new Error(file + ' rejected valid frame');
  for (const badSr of [0, -24000, 24000.5, '24000', null, undefined, NaN]) {
    const f = makeValidFrame();
    f.clock.sample_rate = badSr;
    if (fn(f)) throw new Error(file + ' accepted invalid sample_rate=' + JSON.stringify(badSr));
  }
  for (const badAt of [-0.5, -1e-6, '0', null, NaN, Infinity]) {
    const f = makeValidFrame();
    f.clock.audio_time_s = badAt;
    if (fn(f)) throw new Error(file + ' accepted invalid audio_time_s=' + JSON.stringify(badAt));
  }
}
console.log('WEB_BIOFRAME_VALIDATOR_TIER5_OK');
"""
        proc = subprocess.run(
            ["node", "--input-type=module", "-e", script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"Node check failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}")
        self.assertIn("WEB_BIOFRAME_VALIDATOR_TIER5_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
