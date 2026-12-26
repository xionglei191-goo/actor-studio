import { createRequire } from 'node:module'
import { createHash } from 'node:crypto'
import { execFile } from 'node:child_process'
import { access, readFile } from 'node:fs/promises'
import http from 'node:http'
import net from 'node:net'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

const execFileAsync = promisify(execFile)

export const E2E_DIR = path.dirname(fileURLToPath(import.meta.url))
export const PROJECT_ROOT = path.resolve(E2E_DIR, '../..')

const require = createRequire(path.join(PROJECT_ROOT, 'package.json'))
const { chromium } = require('playwright-core')

export { chromium }

export class PendingMilestoneError extends Error {
  constructor(message, feature = '') {
    super(message)
    this.name = 'PendingMilestoneError'
    this.feature = feature
  }
}

export function getChromeExecutable() {
  return process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe'
}

export async function launchBrowser({ angle = 'swiftshader', headless = true, extraArgs = [] } = {}) {
  const angleArgs = angle === 'd3d11'
    ? ['--use-angle=d3d11']
    : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader']
  return chromium.launch({
    executablePath: getChromeExecutable(),
    headless,
    args: [
      '--autoplay-policy=no-user-gesture-required',
      ...angleArgs,
      ...extraArgs,
    ],
  })
}

export async function createMonitoredPage(browser, {
  viewport = { width: 1280, height: 820 },
  deviceScaleFactor = 1,
  hasTouch = false,
  isMobile = false,
} = {}) {
  const context = await browser.newContext({ viewport, deviceScaleFactor, hasTouch, isMobile })
  const page = await context.newPage()
  const pageErrors = []
  const consoleErrors = []
  const httpErrors = []
  const requests = []
  const wsConnections = []

  page.on('pageerror', err => pageErrors.push(String(err)))
  page.on('console', msg => {
    if (msg.type() === 'error' && !msg.text().startsWith('Failed to load resource:')) {
      consoleErrors.push(msg.text())
    }
  })
  page.on('response', res => {
    if (res.status() >= 400 && !res.url().endsWith('/favicon.ico')) {
      httpErrors.push({ url: res.url(), status: res.status() })
    }
  })
  page.on('request', req => {
    requests.push({ url: req.url(), method: req.method(), resourceType: req.resourceType() })
  })
  page.on('websocket', ws => {
    const entry = {
      url: ws.url(),
      framesReceived: [],
      framesSent: [],
      closed: false,
      errors: [],
    }
    wsConnections.push(entry)
    ws.on('framereceived', f => {
      entry.framesReceived.push(typeof f.payload === 'string' ? f.payload : '<binary>')
    })
    ws.on('framesent', f => {
      entry.framesSent.push(typeof f.payload === 'string' ? f.payload : '<binary>')
    })
    ws.on('socketerror', err => entry.errors.push(String(err)))
    ws.on('close', () => { entry.closed = true })
  })

  return {
    context,
    page,
    pageErrors,
    consoleErrors,
    httpErrors,
    requests,
    wsConnections,
    async dispose() {
      await context.close().catch(() => {})
    },
  }
}

export async function fileExists(relPath) {
  try {
    await access(path.join(PROJECT_ROOT, relPath))
    return true
  } catch {
    return false
  }
}

export async function readProjectFile(relPath) {
  return readFile(path.join(PROJECT_ROOT, relPath), 'utf8')
}

export async function runNodeCheck(relPath) {
  const absPath = path.join(PROJECT_ROOT, relPath)
  await execFileAsync(process.execPath, ['--check', absPath], { cwd: PROJECT_ROOT, timeout: 15000 })
  return true
}

export async function runNodeScript(relPath, args = [], { timeout = 180000 } = {}) {
  const absPath = path.join(PROJECT_ROOT, relPath)
  const { stdout, stderr } = await execFileAsync(process.execPath, [absPath, ...args], {
    cwd: PROJECT_ROOT,
    timeout,
    maxBuffer: 4 * 1024 * 1024,
  })
  return { stdout: stdout.trim(), stderr: stderr.trim() }
}

export function toWsUrl(baseUrl, wsPath) {
  const u = new URL(wsPath, baseUrl)
  u.protocol = u.protocol === 'https:' ? 'wss:' : 'ws:'
  return u.toString()
}

export async function probeWebSocket(wsUrl, { timeoutMs = 2000, waitFirstMessage = true } = {}) {
  return new Promise(resolve => {
    let settled = false
    const finish = result => {
      if (settled) return
      settled = true
      clearTimeout(timer)
      try { ws?.close() } catch {}
      resolve(result)
    }
    let ws
    const timer = setTimeout(() => {
      finish({ available: false, reason: `timeout after ${timeoutMs}ms` })
    }, timeoutMs)
    try {
      ws = new WebSocket(wsUrl)
    } catch (err) {
      finish({ available: false, reason: String(err) })
      return
    }
    ws.addEventListener('open', () => {
      if (!waitFirstMessage) finish({ available: true, sample: null })
    })
    ws.addEventListener('message', ev => {
      try {
        const parsed = JSON.parse(String(ev.data))
        finish({ available: true, sample: parsed })
      } catch {
        finish({ available: true, sample: String(ev.data) })
      }
    })
    ws.addEventListener('error', () => {
      finish({ available: false, reason: `ws error connecting to ${wsUrl}` })
    })
    ws.addEventListener('close', ev => {
      finish({ available: false, reason: `ws closed (${ev.code})` })
    })
  })
}

export async function probeHttpJson(url, { method = 'GET', body = undefined, timeoutMs = 3000 } = {}) {
  const ctrl = new AbortController()
  const timer = setTimeout(() => ctrl.abort(), timeoutMs)
  try {
    const res = await fetch(url, {
      method,
      headers: body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal: ctrl.signal,
    })
    const text = await res.text()
    let json = null
    try { json = JSON.parse(text) } catch {}
    return { ok: res.ok, status: res.status, json, text }
  } catch (err) {
    return { ok: false, status: 0, json: null, text: String(err) }
  } finally {
    clearTimeout(timer)
  }
}

export async function probeEnvironment(baseUrl) {
  const metaProbe = await probeHttpJson(`${baseUrl}/api/meta`)
  const voiceProbe = await probeHttpJson(`${baseUrl}/api/voice`)
  const bioframeProbe = await probeWebSocket(toWsUrl(baseUrl, '/api/bioframe'), { timeoutMs: 2000 })
  const attentionProbe = await probeHttpJson(`${baseUrl}/api/attention`, {
    method: 'POST',
    body: {},
  })
  const indexHtml = await probeHttpJson(`${baseUrl}/`)
  const hasPs2Dom = indexHtml.ok && indexHtml.text.includes('id="render-mode"') && indexHtml.text.includes('id="ps2-video"')

  const files = {
    bioframeSchema: await fileExists('schemas/bioframe_v1.schema.json'),
    launchPs2: await fileExists('ue5/ActorStudioUE/scripts/launch_ps2.ps1'),
    pixelStreamingJs: await fileExists('web/pixel-streaming.js'),
    rigJson: await fileExists('assets/rig.json'),
    neutralJson: await fileExists('web/neutral.json'),
  }

  return {
    baseUrl,
    metaOk: metaProbe.ok,
    meta: metaProbe.json,
    voiceOk: voiceProbe.ok,
    voice: voiceProbe.json,
    bioframeWsOk: bioframeProbe.available && bioframeProbe.sample?.version === 'bioframe.v1',
    bioframeSample: bioframeProbe.sample,
    attentionApiOk: attentionProbe.status !== 0 && attentionProbe.status !== 404 && attentionProbe.status !== 405,
    ps2DomOk: hasPs2Dom,
    files,
  }
}

let cachedRig = null
let cachedNeutral = null

export async function loadCanonicalAssets() {
  if (!cachedRig) {
    cachedRig = JSON.parse(await readProjectFile('assets/rig.json'))
  }
  if (!cachedNeutral) {
    cachedNeutral = JSON.parse(await readProjectFile('web/neutral.json'))
  }
  return { rig: cachedRig, neutral: cachedNeutral }
}

export async function buildSyntheticBioFrame(overrides = {}) {
  const { rig, neutral } = await loadCanonicalAssets()
  const l1Body = {}
  for (const j of ['Head', ...rig.joints]) {
    l1Body[j] = [...(neutral[j] || [0, 0, 0, 1])]
  }
  const l2Face = new Array(rig.face.length).fill(0)
  const frame = {
    version: 'bioframe.v1',
    seq: overrides.seq ?? 1,
    timestamp_ms: overrides.timestamp_ms ?? Date.now(),
    clock: {
      sample_index: 0,
      sample_rate: 24000,
      audio_time_s: 0.0,
      stage: 'listening',
      utterance_id: null,
      ...(overrides.clock || {}),
    },
    l0_affect: {
      arousal: 0.28,
      valence: 0.1,
      restraint: 0.15,
      breath_phase: 0.5,
      breath_hz: 0.25,
      vasodilation: 0.0,
      sweat: 0.05,
      tear_wetness: 0.2,
      ...(overrides.l0_affect || {}),
    },
    l1_body: { ...l1Body, ...(overrides.l1_body || {}) },
    l2_face: overrides.l2_face ? [...overrides.l2_face] : l2Face,
    l3_organs: {
      gaze_target_mm: [0.0, 0.0, 920.0],
      gaze_target_world: [0.0, 1.55, 0.92],
      left_eye_dir: [0.0, 0.0, 1.0],
      right_eye_dir: [0.0, 0.0, 1.0],
      pupil_mm: 3.8,
      upper_lid_l: 0.05,
      upper_lid_r: 0.05,
      lower_lid_l: 0.02,
      lower_lid_r: 0.02,
      blink_pulse: 0.0,
      tear_film: 0.85,
      tongue: {
        tongueDrop: 0.05,
        tongueTipUp: 0.0,
        tongueBladeArch: 0.0,
        tongueBackRetract: 0.0,
      },
      bilabial_seal: 0.0,
      ...(overrides.l3_organs || {}),
    },
  }
  return frame
}

// --- Zero-dependency RFC 6455 WebSocket helpers for Node v24 ---
const WS_GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11'

function encodeWsFrame(opcode, payloadBuf) {
  const len = payloadBuf.length
  let header
  if (len < 126) {
    header = Buffer.alloc(2)
    header[0] = 0x80 | opcode
    header[1] = len
  } else if (len < 65536) {
    header = Buffer.alloc(4)
    header[0] = 0x80 | opcode
    header[1] = 126
    header.writeUInt16BE(len, 2)
  } else {
    header = Buffer.alloc(10)
    header[0] = 0x80 | opcode
    header[1] = 127
    header.writeBigUInt64BE(BigInt(len), 2)
  }
  return Buffer.concat([header, payloadBuf])
}

export function attachMinimalWsEndpoint(socket, head, onMessage, onClose) {
  let buf = head && head.length ? Buffer.from(head) : Buffer.alloc(0)
  let closed = false

  const sendText = str => {
    if (closed || socket.destroyed) return
    socket.write(encodeWsFrame(0x1, Buffer.from(str, 'utf8')))
  }
  const sendJson = obj => sendText(JSON.stringify(obj))
  const close = (code = 1000, reason = '') => {
    if (closed || socket.destroyed) return
    closed = true
    const reasonBuf = Buffer.from(reason, 'utf8')
    const payload = Buffer.alloc(2 + reasonBuf.length)
    payload.writeUInt16BE(code, 0)
    reasonBuf.copy(payload, 2)
    socket.write(encodeWsFrame(0x8, payload))
    socket.end()
    onClose?.()
  }

  const pump = () => {
    while (buf.length >= 2) {
      const b0 = buf[0]
      const b1 = buf[1]
      const opcode = b0 & 0x0f
      const masked = (b1 & 0x80) !== 0
      let payloadLen = b1 & 0x7f
      let offset = 2
      if (payloadLen === 126) {
        if (buf.length < 4) return
        payloadLen = buf.readUInt16BE(2)
        offset = 4
      } else if (payloadLen === 127) {
        if (buf.length < 10) return
        payloadLen = Number(buf.readBigUInt64BE(2))
        offset = 10
      }
      const maskOffset = offset
      if (masked) offset += 4
      if (buf.length < offset + payloadLen) return
      const payload = Buffer.from(buf.subarray(offset, offset + payloadLen))
      if (masked) {
        const mask = buf.subarray(maskOffset, maskOffset + 4)
        for (let i = 0; i < payload.length; i++) payload[i] ^= mask[i & 3]
      }
      buf = buf.subarray(offset + payloadLen)

      if (opcode === 0x8) {
        close(1000)
        return
      }
      if (opcode === 0x9) {
        if (!closed && !socket.destroyed) socket.write(encodeWsFrame(0xA, payload))
        continue
      }
      if (opcode === 0xA) continue
      if (opcode === 0x1 || opcode === 0x2) {
        onMessage?.(payload.toString('utf8'))
      }
    }
  }

  socket.on('data', chunk => {
    buf = Buffer.concat([buf, chunk])
    pump()
  })
  socket.on('error', () => {
    if (!closed) {
      closed = true
      onClose?.()
    }
  })
  socket.on('close', () => {
    if (!closed) {
      closed = true
      onClose?.()
    }
  })
  pump()
  return { sendText, sendJson, close, get isClosed() { return closed } }
}

export async function isPortAvailable(port, host = '127.0.0.1') {
  return new Promise(resolve => {
    const srv = net.createServer()
    srv.once('error', () => resolve(false))
    srv.once('listening', () => {
      srv.close(() => resolve(true))
    })
    srv.listen(port, host)
  })
}

/**
 * Local Pixel Streaming 2 SignallingWebServer + optional real Chromium WebRTC loopback streamer.
 * Speaks standard Pixel Streaming 1/2 JSON signalling messages over RFC 6455 WebSocket.
 */
export async function startLoopbackPS2Server({
  port = 8888,
  host = '127.0.0.1',
  simulateIceFailure = false,
} = {}) {
  const players = new Map()
  const streamers = new Map()
  const playerMessages = []
  let nextId = 1

  const server = http.createServer((req, res) => {
    res.writeHead(200, { 'Content-Type': 'application/json', 'Access-Control-Allow-Origin': '*' })
    res.end(JSON.stringify({ status: 'ok', streamers: Array.from(streamers.keys()) }))
  })

  server.on('upgrade', (req, socket, head) => {
    const key = req.headers['sec-websocket-key']
    if (!key) {
      socket.destroy()
      return
    }
    const accept = createHash('sha1').update(key + WS_GUID).digest('base64')
    socket.write([
      'HTTP/1.1 101 Switching Protocols',
      'Upgrade: websocket',
      'Connection: Upgrade',
      `Sec-WebSocket-Accept: ${accept}`,
      '',
      '',
    ].join('\r\n'))

    const url = new URL(req.url || '/', `http://${host}:${port}`)
    const role = url.searchParams.get('role') || 'player'
    const id = role === 'streamer'
      ? (url.searchParams.get('id') || 'ActorStudioUE')
      : `player_${nextId++}`

    let conn
    const handleMsg = raw => {
      let msg
      try { msg = JSON.parse(raw) } catch { return }

      if (role === 'streamer') {
        const targetId = msg.playerId
        if (targetId && players.has(targetId)) {
          const out = { ...msg }
          if (simulateIceFailure && out.type === 'iceCandidate') {
            return
          }
          players.get(targetId).sendJson(out)
        } else if (!targetId && players.size === 1) {
          const [onlyPlayer] = players.values()
          if (simulateIceFailure && msg.type === 'iceCandidate') return
          onlyPlayer.sendJson(msg)
        }
        return
      }

      playerMessages.push({ id, msg })
      if (msg.type === 'listStreamers') {
        conn.sendJson({ type: 'streamerList', ids: Array.from(streamers.keys()) })
        return
      }
      if (msg.type === 'ping') {
        conn.sendJson({ type: 'pong', time: msg.time || Date.now() })
        return
      }
      if (msg.type === 'identify' || msg.type === 'endpointId') {
        return
      }
      const targetStreamer = streamers.get(msg.streamerId || 'ActorStudioUE') || streamers.values().next().value
      if (targetStreamer) {
        if (simulateIceFailure && msg.type === 'iceCandidate') return
        targetStreamer.sendJson({ ...msg, playerId: id })
      }
    }

    const handleClose = () => {
      if (role === 'streamer') {
        streamers.delete(id)
      } else {
        players.delete(id)
        for (const s of streamers.values()) {
          s.sendJson({ type: 'playerDisconnected', playerId: id })
        }
      }
    }

    conn = attachMinimalWsEndpoint(socket, head, handleMsg, handleClose)
    if (role === 'streamer') {
      streamers.set(id, conn)
      conn.sendJson({ type: 'identify' })
      for (const p of players.values()) {
        p.sendJson({ type: 'streamerList', ids: Array.from(streamers.keys()) })
      }
    } else {
      players.set(id, conn)
      conn.sendJson({
        type: 'config',
        peerConnectionOptions: simulateIceFailure
          ? { iceServers: [{ urls: 'turn:192.0.2.1:3478', username: 'bad', credential: 'bad' }], iceTransportPolicy: 'relay' }
          : { iceServers: [] },
      })
      conn.sendJson({ type: 'playerCount', count: players.size })
      if (streamers.size > 0) {
        conn.sendJson({ type: 'streamerList', ids: Array.from(streamers.keys()) })
      }
      const targetStreamer = streamers.values().next().value
      if (targetStreamer) {
        targetStreamer.sendJson({ type: 'playerConnected', playerId: id, dataChannel: true, sfu: false })
      }
    }
  })

  await new Promise((resolve, reject) => {
    server.once('error', reject)
    server.listen(port, host, () => resolve())
  })
  const actualPort = server.address().port

  let streamerBrowser = null
  let streamerPage = null
  const receivedDataChannelMessages = []

  async function startWebRtcStreamer({ browser = null, telemetryIntervalMs = 500 } = {}) {
    let ownsBrowser = false
    if (!browser) {
      streamerBrowser = await launchBrowser({ angle: 'swiftshader', headless: true })
      ownsBrowser = true
    } else {
      streamerBrowser = browser
    }
    const ctx = await streamerBrowser.newContext()
    streamerPage = await ctx.newPage()
    await streamerPage.exposeFunction('__onStreamerDcMessage', raw => {
      receivedDataChannelMessages.push({ raw, timestamp: Date.now() })
    })
    await streamerPage.setContent(`<!doctype html><html><body>
      <canvas id="c" width="640" height="360"></canvas>
      <script>
        const canvas = document.getElementById('c');
        const ctx = canvas.getContext('2d');
        let frame = 0;
        setInterval(() => {
          frame++;
          ctx.fillStyle = '#182432';
          ctx.fillRect(0, 0, canvas.width, canvas.height);
          ctx.fillStyle = '#e8c4a8';
          ctx.beginPath();
          ctx.arc(320 + Math.sin(frame * 0.1) * 40, 180, 60, 0, Math.PI * 2);
          ctx.fill();
          ctx.fillStyle = '#fff';
          ctx.font = '20px sans-serif';
          ctx.fillText('UE5-PS2 Loopback #' + frame, 20, 40);
        }, 33);
        const stream = canvas.captureStream(30);
        const ws = new WebSocket('ws://${host}:${actualPort}/?role=streamer&id=ActorStudioUE');
        const peers = new Map();
        const simulateIceFailure = ${JSON.stringify(simulateIceFailure)};

        async function ensurePeer(playerId, initiateOffer) {
          if (peers.has(playerId)) return peers.get(playerId);
          const pc = new RTCPeerConnection(
            simulateIceFailure
              ? { iceServers: [{ urls: 'turn:192.0.2.1:3478', username: 'bad', credential: 'bad' }], iceTransportPolicy: 'relay' }
              : { iceServers: [] }
          );
          for (const track of stream.getVideoTracks()) pc.addTrack(track, stream);
          const dc = pc.createDataChannel('cirrus');
          let timer = null;
          dc.onopen = () => {
            timer = setInterval(() => {
              if (dc.readyState === 'open') {
                dc.send(JSON.stringify({
                  type: 'telemetry',
                  fps: 60,
                  qp: 22,
                  rtt_ms: 8,
                  focus: 'interlocutor',
                  seq: frame
                }));
              }
            }, ${telemetryIntervalMs});
          };
          dc.onmessage = ev => {
            window.__onStreamerDcMessage(String(ev.data));
          };
          pc.ondatachannel = ev => {
            ev.channel.onmessage = msgEv => window.__onStreamerDcMessage(String(msgEv.data));
          };
          pc.onicecandidate = ev => {
            if (ev.candidate && !simulateIceFailure) {
              ws.send(JSON.stringify({ type: 'iceCandidate', candidate: ev.candidate, playerId }));
            }
          };
          const entry = { pc, dc, timer, sendDc(payload) { if (dc.readyState === 'open') dc.send(payload); } };
          peers.set(playerId, entry);
          if (initiateOffer) {
            const offer = await pc.createOffer();
            await pc.setLocalDescription(offer);
            ws.send(JSON.stringify({ type: 'offer', sdp: offer.sdp, playerId }));
          }
          return entry;
        }

        ws.onmessage = async ev => {
          const msg = JSON.parse(ev.data);
          const pid = msg.playerId;
          if (msg.type === 'playerConnected') {
            setTimeout(() => {
              if (!peers.has(pid)) ensurePeer(pid, true);
            }, 150);
          } else if (msg.type === 'subscribe') {
            await ensurePeer(pid, true);
          } else if (msg.type === 'offer' && msg.sdp) {
            const existing = peers.get(pid);
            if (existing && existing.pc.signalingState === 'have-local-offer') {
              await existing.pc.setLocalDescription({ type: 'rollback' }).catch(() => {});
            }
            const entry = await ensurePeer(pid, false);
            await entry.pc.setRemoteDescription({ type: 'offer', sdp: msg.sdp });
            const answer = await entry.pc.createAnswer();
            await entry.pc.setLocalDescription(answer);
            ws.send(JSON.stringify({ type: 'answer', sdp: answer.sdp, playerId: pid }));
          } else if (msg.type === 'answer' && msg.sdp) {
            const entry = peers.get(pid);
            if (entry) await entry.pc.setRemoteDescription({ type: 'answer', sdp: msg.sdp });
          } else if (msg.type === 'iceCandidate' && msg.candidate) {
            const entry = peers.get(pid);
            if (entry && !simulateIceFailure) {
              await entry.pc.addIceCandidate(msg.candidate).catch(() => {});
            }
          } else if (msg.type === 'playerDisconnected') {
            const entry = peers.get(pid);
            if (entry) {
              clearInterval(entry.timer);
              entry.pc.close();
              peers.delete(pid);
            }
          }
        };
        window.__sendFromStreamer = raw => {
          for (const entry of peers.values()) entry.sendDc(raw);
        };
        window.__streamerReady = new Promise(r => { ws.onopen = r; });
      </script>
    </body></html>`)
    await streamerPage.evaluate(() => window.__streamerReady)
    return {
      async sendDataChannel(raw) {
        await streamerPage.evaluate(data => window.__sendFromStreamer(data), raw)
      },
      async close() {
        await ctx.close().catch(() => {})
        if (ownsBrowser && streamerBrowser) {
          await streamerBrowser.close().catch(() => {})
        }
      },
    }
  }

  return {
    port: actualPort,
    wsUrl: `ws://${host}:${actualPort}`,
    get activePlayerCount() { return players.size },
    get activeStreamerCount() { return streamers.size },
    playerMessages,
    receivedDataChannelMessages,
    startWebRtcStreamer,
    async stop() {
      for (const p of players.values()) p.close()
      for (const s of streamers.values()) s.close()
      await new Promise(resolve => server.close(() => resolve()))
    },
  }
}

export async function selfTestLoopbackServer() {
  const srv = await startLoopbackPS2Server({ port: 0 })
  try {
    const messages = []
    const sWs = new WebSocket(`${srv.wsUrl}/?role=streamer&id=SelfTest`)
    await new Promise((resolve, reject) => {
      sWs.addEventListener('open', resolve, { once: true })
      sWs.addEventListener('error', reject, { once: true })
    })
    const pWs = new WebSocket(`${srv.wsUrl}/?role=player`)
    await new Promise((resolve, reject) => {
      pWs.addEventListener('open', resolve, { once: true })
      pWs.addEventListener('error', reject, { once: true })
    })
    pWs.addEventListener('message', ev => messages.push(JSON.parse(String(ev.data))))
    pWs.send(JSON.stringify({ type: 'listStreamers' }))
    await new Promise(r => setTimeout(r, 100))
    const hasConfig = messages.some(m => m.type === 'config')
    const hasList = messages.some(m => m.type === 'streamerList' && m.ids.includes('SelfTest'))
    pWs.close()
    sWs.close()
    if (!hasConfig || !hasList) {
      throw new Error(`Loopback PS2 server relay check failed: ${JSON.stringify(messages)}`)
    }
    return true
  } finally {
    await srv.stop()
  }
}

export async function runBaselineDryRunChecks(baseUrl) {
  for (const script of ['tools/check-player.mjs', 'tests/speech_playout.cjs', 'tools/check-detail.mjs']) {
    await runNodeCheck(script)
  }
  await selfTestLoopbackServer()

  const browser = await launchBrowser({ angle: 'swiftshader', headless: true })
  try {
    // 1. Check / baseline
    const home = await createMonitoredPage(browser)
    try {
      await home.page.goto(`${baseUrl}/`, { waitUntil: 'networkidle', timeout: 30000 })
      await home.page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', {}, { timeout: 30000 })
      if (home.pageErrors.length) throw new Error(`Baseline / pageerror: ${home.pageErrors.join('; ')}`)
    } finally {
      await home.dispose()
    }

    await checkConversationStart(browser, baseUrl)
  } finally {
    await browser.close()
  }
  return true
}

export async function executeTest(testDef, ctx) {
  const start = performance.now()
  try {
    const out = await testDef.run(ctx)
    const duration_ms = Number((performance.now() - start).toFixed(2))
    return {
      id: testDef.id,
      tier: testDef.tier,
      feature: testDef.feature,
      name: testDef.name,
      status: 'pass',
      detail: typeof out === 'string' ? out : (out?.detail || 'ok'),
      duration_ms,
    }
  } catch (err) {
    const duration_ms = Number((performance.now() - start).toFixed(2))
    if (err instanceof PendingMilestoneError) {
      return {
        id: testDef.id,
        tier: testDef.tier,
        feature: testDef.feature,
        name: testDef.name,
        status: ctx.mode === 'live' ? 'fail' : 'pending_milestone',
        detail: ctx.mode === 'live'
          ? `Missing required milestone feature in live mode: ${err.message}`
          : err.message,
        duration_ms,
      }
    }
    return {
      id: testDef.id,
      tier: testDef.tier,
      feature: testDef.feature,
      name: testDef.name,
      status: 'fail',
      detail: String(err?.stack || err?.message || err),
      duration_ms,
    }
  }
}

export async function bindPort8888OrPending(simulateIceFailure = false) {
  const free = await isPortAvailable(8888, '127.0.0.1')
  if (!free) {
    throw new Error('Port 127.0.0.1:8888 is already occupied; stop external SignallingWebServer before running PS2 loopback test')
  }
  return startLoopbackPS2Server({ port: 8888, host: '127.0.0.1', simulateIceFailure })
}

export async function setSlider(page, id, value) {
  await page.locator('#' + id).evaluate((el, next) => {
    el.value = String(next)
    el.dispatchEvent(new Event('input', { bubbles: true }))
  }, value)
  await waitAnimationFrames(page, 2)
}

export async function waitAnimationFrames(page, count = 2) {
  await page.evaluate(n => new Promise(resolve => {
    let i = 0
    const step = () => (++i >= n ? resolve() : requestAnimationFrame(step))
    requestAnimationFrame(step)
  }), count)
}

export function assertNoBrowserErrors(monitored, { ignoreHttp = false } = {}) {
  if (monitored.pageErrors.length) {
    throw new Error(`Uncaught pageerror(s): ${monitored.pageErrors.join(' | ')}`)
  }
  if (monitored.consoleErrors.length) {
    throw new Error(`Console error(s): ${monitored.consoleErrors.join(' | ')}`)
  }
  if (!ignoreHttp && monitored.httpErrors.length) {
    throw new Error(`HTTP >=400 error(s): ${JSON.stringify(monitored.httpErrors)}`)
  }
}

export async function checkConversationStart(browser, baseUrl, action='idle') {
  const m = await createMonitoredPage(browser)
  const {page} = m
  try {
    // Never request a hardware microphone in a regression check.
    await page.addInitScript(() => {
      window.micAttempts = 0
      Object.defineProperty(navigator.mediaDevices, 'getUserMedia', {value: async () => {
        window.micAttempts++
        throw new DOMException('Test permission', 'NotAllowedError')
      }})
    })
    let state = 'loading'
    await page.route('**/api/voice', route => route.fulfill({json:{state}}))
    await page.route('**/api/reactions/listen/prepare*', route => route.fulfill({json:{ready:true}}))
    await page.goto(baseUrl+'/?render=threejs&conversation=1', { waitUntil:'domcontentloaded' })
    await page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', null, {timeout:60000})
    const get = key => page.locator('#reaction-'+key)
    const check = async n => {
      if (await page.evaluate(() => window.micAttempts) !== n) throw Error('Unexpected microphone request')
    }
    const wait = text => page.waitForFunction(x => document.getElementById('reaction-status').textContent.includes(x),text)
    if (await get('recording').inputValue() !== 'conversation') throw Error('Missing conversation selection')
    await check(0)
    if (action !== 'idle') {
      await get('play').click()
      await wait('正在预热语音')
      await check(0)
      await get('stop').click()
      state = 'error'
      await page.waitForTimeout(600)
      await check(0)
      if (action === 'retry') {
        await get('play').click()
        await wait('语音加载失败')
        await check(0)
        state = 'ready'
        await get('play').click()
        await wait('未授予麦克风权限')
        await check(1)
        if (!await get('play').isEnabled()) throw Error('Cannot retry after microphone denial')
      }
    }
    assertNoBrowserErrors(m)
    return 'Conversation '+action+' verified without opening any device'
  } finally {
    await m.dispose()
  }
}
