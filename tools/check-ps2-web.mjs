import { createRequire } from 'node:module'
import { createHash } from 'node:crypto'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import http from 'node:http'
import net from 'node:net'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url))
const PROJECT_ROOT = path.resolve(SCRIPT_DIR, '..')
const require = createRequire(path.join(PROJECT_ROOT, 'package.json'))
const { chromium } = require('playwright-core')

const CHROME_PATH = process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe'
const WS_GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11'

function encodeWsTextFrame(text) {
  const payload = Buffer.from(String(text), 'utf8')
  const len = payload.length
  let header
  if (len < 126) {
    header = Buffer.alloc(2)
    header[0] = 0x81
    header[1] = len
  } else if (len < 65536) {
    header = Buffer.alloc(4)
    header[0] = 0x81
    header[1] = 126
    header.writeUInt16BE(len, 2)
  } else {
    header = Buffer.alloc(10)
    header[0] = 0x81
    header[1] = 127
    header.writeBigUInt64BE(BigInt(len), 2)
  }
  return Buffer.concat([header, payload])
}

function attachWsEndpoint(socket, initialHead, onMessage, onClose) {
  let buf = initialHead && initialHead.length ? Buffer.from(initialHead) : Buffer.alloc(0)
  let closed = false

  function sendText(text) {
    if (closed || socket.destroyed) return
    try {
      socket.write(encodeWsTextFrame(text))
    } catch {
      // Ignore write failures on closed sockets.
    }
  }

  function sendJson(obj) {
    sendText(JSON.stringify(obj))
  }

  function close() {
    if (closed) return
    closed = true
    try {
      socket.write(Buffer.from([0x88, 0x00]))
    } catch {
      // Ignore close frame error.
    }
    try {
      socket.end()
      socket.destroy()
    } catch {
      // Ignore destroy error.
    }
    onClose?.()
  }

  function pump() {
    while (buf.length >= 2) {
      const b0 = buf[0]
      const b1 = buf[1]
      const opcode = b0 & 0x0f
      const masked = (b1 & 0x80) !== 0
      let len = b1 & 0x7f
      let offset = 2

      if (len === 126) {
        if (buf.length < 4) return
        len = buf.readUInt16BE(2)
        offset = 4
      } else if (len === 127) {
        if (buf.length < 10) return
        len = Number(buf.readBigUInt64BE(2))
        offset = 10
      }

      const maskLen = masked ? 4 : 0
      if (buf.length < offset + maskLen + len) return

      const mask = masked ? buf.subarray(offset, offset + 4) : null
      const rawPayload = Buffer.from(buf.subarray(offset + maskLen, offset + maskLen + len))
      if (masked && mask) {
        for (let i = 0; i < rawPayload.length; i += 1) {
          rawPayload[i] ^= mask[i & 3]
        }
      }
      buf = buf.subarray(offset + maskLen + len)

      if (opcode === 0x08) {
        close()
        return
      }
      if (opcode === 0x09) {
        // Ping -> Pong
        if (!closed && !socket.destroyed) {
          socket.write(Buffer.concat([Buffer.from([0x8a, rawPayload.length]), rawPayload]))
        }
        continue
      }
      if (opcode === 0x0a) {
        continue
      }
      if (opcode === 0x01 || opcode === 0x00) {
        onMessage?.(rawPayload.toString('utf8'))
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
  return { sendText, sendJson, close }
}

async function getUnusedPort(host = '127.0.0.1') {
  return new Promise((resolve, reject) => {
    const srv = net.createServer()
    srv.once('error', reject)
    srv.listen(0, host, () => {
      const { port } = srv.address()
      srv.close(err => (err ? reject(err) : resolve(port)))
    })
  })
}

async function startHarnessHttpServer() {
  const attentionRequests = []
  const server = http.createServer(async (req, res) => {
    const url = new URL(req.url || '/', 'http://127.0.0.1')

    if (req.method === 'POST' && url.pathname === '/api/attention') {
      const chunks = []
      for await (const ch of req) chunks.push(ch)
      const bodyStr = Buffer.concat(chunks).toString('utf8')
      let parsed = null
      try {
        parsed = JSON.parse(bodyStr)
      } catch {
        parsed = { raw: bodyStr }
      }
      attentionRequests.push({ body: parsed, timestamp: Date.now() })
      res.writeHead(200, { 'Content-Type': 'application/json' })
      res.end(JSON.stringify({
        accepted: true,
        target_world: parsed?.target || [0.5, 0.5, 0],
        head_yaw_deg: 0,
        head_pitch_deg: 0,
      }))
      return
    }

    if (url.pathname === '/web/pixel-streaming.js') {
      const src = await readFile(path.join(PROJECT_ROOT, 'web', 'pixel-streaming.js'), 'utf8')
      res.writeHead(200, { 'Content-Type': 'application/javascript; charset=utf-8' })
      res.end(src)
      return
    }

    if (url.pathname === '/web/studio.css') {
      const css = await readFile(path.join(PROJECT_ROOT, 'web', 'studio.css'), 'utf8')
      res.writeHead(200, { 'Content-Type': 'text/css; charset=utf-8' })
      res.end(css)
      return
    }

    if (url.pathname === '/' || url.pathname === '/index.html') {
      const signallingUrl = url.searchParams.get('ps2') || 'ws://127.0.0.1:8888'
      const html = `<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>PS2 Viewport E2E Harness</title>
  <link rel="stylesheet" href="/web/studio.css">
  <style>
    .transport { flex-wrap:wrap; padding:8px 14px; gap:8px; }
    .transport select { width:auto; min-width:110px; padding:6px 10px; font-size:13px; }
    #ps2-video { width:100%; height:100%; object-fit:contain; display:block; background:#0c1016; }
    #ps2-video[hidden], #canvas[hidden] { display:none; }
    #ps2-last-click { overflow-wrap:anywhere; word-break:break-word; }
  </style>
</head>
<body>
  <main>
    <header>
      <div class="brand"><span class="mark" aria-hidden="true">◒</span><strong>声形</strong></div>
      <span class="divider"></span>
      <span>Pixel Streaming 2 Verification</span>
      <span id="status" role="status">ready</span>
    </header>
    <div class="workspace">
      <section class="stage-wrap" aria-label="角色预览">
        <div id="stage">
          <canvas id="canvas" width="640" height="360"></canvas>
          <video id="ps2-video" playsinline muted hidden></video>
        </div>
        <div class="transport">
          <label for="render-mode" style="font-size:13px;">渲染端</label>
          <select id="render-mode">
            <option value="threejs" selected>threejs</option>
            <option value="ue5-ps2">ue5-ps2</option>
          </select>
          <button id="ps2-preset-closeup" type="button">Closeup Preset</button>
          <span id="ps2-status">threejs idle</span>
          <span id="ps2-telemetry"></span>
        </div>
      </section>
      <section class="script">
        <h1>PS2 控制测试</h1>
        <p id="ps2-last-click">no click</p>
      </section>
    </div>
  </main>
  <script type="module">
    const SIGNALLING_URL = ${JSON.stringify(signallingUrl)};
    const renderMode = document.getElementById('render-mode');
    const canvas = document.getElementById('canvas');
    const videoEl = document.getElementById('ps2-video');
    const stage = document.getElementById('stage');
    const statusEl = document.getElementById('ps2-status');
    const telemetryEl = document.getElementById('ps2-telemetry');
    const lastClickEl = document.getElementById('ps2-last-click');
    const presetBtn = document.getElementById('ps2-preset-closeup');

    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#203040';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    let ps2Client = null;
    let ps2ModulePromise = null;
    let currentUrl = SIGNALLING_URL;

    window.__ps2Events = [];
    window.__setPs2Url = nextUrl => { currentUrl = nextUrl; };
    window.__getPs2Client = () => ps2Client;

    async function ensureClient() {
      if (ps2Client) return ps2Client;
      if (!ps2ModulePromise) {
        ps2ModulePromise = import('/web/pixel-streaming.js');
      }
      const mod = await ps2ModulePromise;
      ps2Client = mod.mountPixelStreamingViewport({
        container: stage,
        videoEl,
        signallingUrl: currentUrl,
        onAttentionClick(info) {
          lastClickEl.textContent = JSON.stringify(info);
          window.__ps2Events.push({ type: 'attention', info });
        },
        onStatus(ev) {
          window.__ps2Events.push({ type: 'status', ev });
          if (ev.state === 'telemetry' && ev.telemetry) {
            telemetryEl.textContent = ev.telemetry.text || '';
          } else {
            statusEl.textContent = ev.message || ev.state;
          }
        },
      });
      return ps2Client;
    }

    renderMode.addEventListener('change', async () => {
      if (renderMode.value === 'ue5-ps2') {
        canvas.hidden = true;
        videoEl.hidden = false;
        telemetryEl.textContent = '';
        if (ps2Client) {
          ps2Client.destroy();
          ps2Client = null;
        }
        const client = await ensureClient();
        client.connect();
      } else {
        if (ps2Client) {
          ps2Client.disconnect();
        }
        videoEl.hidden = true;
        canvas.hidden = false;
        statusEl.textContent = 'threejs idle';
      }
    });

    presetBtn.addEventListener('click', () => {
      ps2Client?.setCameraPreset('closeup');
    });
  </script>
</body>
</html>`
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' })
      res.end(html)
      return
    }

    res.writeHead(404, { 'Content-Type': 'text/plain' })
    res.end('Not Found')
  })

  await new Promise((resolve, reject) => {
    server.once('error', reject)
    server.listen(0, '127.0.0.1', resolve)
  })
  const { port } = server.address()
  return {
    port,
    baseUrl: `http://127.0.0.1:${port}`,
    attentionRequests,
    async stop() {
      await new Promise(resolve => server.close(() => resolve()))
    },
  }
}

async function startLoopbackPS2Server({ simulateIceFailure = false } = {}) {
  const players = new Map()
  const streamers = new Map()
  const receivedDataChannelMessages = []
  let nextId = 1

  const server = http.createServer((req, res) => {
    res.writeHead(200, { 'Content-Type': 'application/json' })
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

    const url = new URL(req.url || '/', 'http://127.0.0.1')
    const role = url.searchParams.get('role') || 'player'
    const id = role === 'streamer'
      ? (url.searchParams.get('id') || 'ActorStudioUE')
      : `player_${nextId++}`

    let conn
    const handleMsg = raw => {
      let msg
      try {
        msg = JSON.parse(raw)
      } catch {
        return
      }

      if (role === 'streamer') {
        if (simulateIceFailure && msg.type === 'iceCandidate') return
        const targetId = msg.playerId
        if (targetId && players.has(targetId)) {
          players.get(targetId).sendJson({ ...msg })
        } else if (!targetId && players.size === 1) {
          const [onlyPlayer] = players.values()
          onlyPlayer.sendJson(msg)
        }
        return
      }

      if (msg.type === 'listStreamers') {
        conn.sendJson({ type: 'streamerList', ids: Array.from(streamers.keys()) })
        return
      }
      if (msg.type === 'ping') {
        conn.sendJson({ type: 'pong', time: msg.time || Date.now() })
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

    conn = attachWsEndpoint(socket, head, handleMsg, handleClose)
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
      if (streamers.size > 0) {
        conn.sendJson({ type: 'streamerList', ids: Array.from(streamers.keys()) })
      }
      const targetStreamer = streamers.values().next().value
      if (targetStreamer) {
        targetStreamer.sendJson({ type: 'playerConnected', playerId: id, dataChannel: true })
      }
    }
  })

  await new Promise((resolve, reject) => {
    server.once('error', reject)
    server.listen(0, '127.0.0.1', resolve)
  })
  const { port } = server.address()
  const wsUrl = `ws://127.0.0.1:${port}`

  async function startWebRtcStreamer(browser, { telemetryIntervalMs = 250 } = {}) {
    const ctx = await browser.newContext()
    const streamerPage = await ctx.newPage()
    await streamerPage.exposeFunction('__onStreamerDcMessage', raw => {
      receivedDataChannelMessages.push({ raw, timestamp: Date.now() })
    })
    await streamerPage.setContent(`<!doctype html><html><body>
      <canvas id="c" width="640" height="360"></canvas>
      <script>
        const canvas = document.getElementById('c');
        const cctx = canvas.getContext('2d');
        let frame = 0;
        setInterval(() => {
          frame++;
          cctx.fillStyle = '#182432';
          cctx.fillRect(0, 0, canvas.width, canvas.height);
          cctx.fillStyle = '#e8c4a8';
          cctx.beginPath();
          cctx.arc(320 + Math.sin(frame * 0.1) * 40, 180, 56, 0, Math.PI * 2);
          cctx.fill();
        }, 33);
        const stream = canvas.captureStream(30);
        const ws = new WebSocket('${wsUrl}/?role=streamer&id=ActorStudioUE');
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
                  qp: 21,
                  rtt_ms: 6,
                  focus: 'interlocutor',
                  seq: frame
                }));
              }
            }, ${telemetryIntervalMs});
          };
          dc.onmessage = ev => window.__onStreamerDcMessage(String(ev.data));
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
            }, 120);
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
      },
    }
  }

  return {
    port,
    wsUrl,
    get activePlayerCount() { return players.size },
    receivedDataChannelMessages,
    startWebRtcStreamer,
    async stop() {
      for (const p of players.values()) p.close()
      for (const s of streamers.values()) s.close()
      await new Promise(resolve => server.close(() => resolve()))
    },
  }
}

function assert(cond, msg) {
  if (!cond) throw new Error(msg)
}

async function run() {
  const report = {
    date: new Date().toISOString(),
    chrome: CHROME_PATH,
    checks: {},
    passed: false,
  }

  const httpSrv = await startHarnessHttpServer()
  const ps2Srv = await startLoopbackPS2Server({ simulateIceFailure: false })
  const iceFailSrv = await startLoopbackPS2Server({ simulateIceFailure: true })
  const offlinePort = await getUnusedPort()

  const browser = await chromium.launch({
    executablePath: CHROME_PATH,
    headless: true,
    args: [
      '--autoplay-policy=no-user-gesture-required',
      '--use-angle=swiftshader',
      '--enable-unsafe-swiftshader',
    ],
  })

  let streamer = null
  let iceFailStreamer = null

  try {
    streamer = await ps2Srv.startWebRtcStreamer(browser)
    iceFailStreamer = await iceFailSrv.startWebRtcStreamer(browser)

    // --- Desktop verification (1280x820) ---
    const desktopCtx = await browser.newContext({ viewport: { width: 1280, height: 820 } })
    const page = await desktopCtx.newPage()
    const pageErrors = []
    const consoleErrors = []
    const requests = []
    const wsUrls = []

    page.on('pageerror', err => pageErrors.push(String(err)))
    page.on('console', msg => {
      if (msg.type() === 'error' && !msg.text().startsWith('Failed to load resource:')) {
        consoleErrors.push(msg.text())
      }
    })
    page.on('request', req => requests.push(req.url()))
    page.on('websocket', ws => wsUrls.push(ws.url()))

    const startUrl = `${httpSrv.baseUrl}/?ps2=${encodeURIComponent(ps2Srv.wsUrl)}`
    await page.goto(startUrl, { waitUntil: 'networkidle', timeout: 30000 })

    // Check 1: Zero side effects on load & mount without connect()
    await page.waitForTimeout(400)
    const touched8888 = requests.filter(u => u.includes(':8888') || u.includes(`:${ps2Srv.port}`))
      .concat(wsUrls)
    assert(touched8888.length === 0, `Expected 0 signalling requests/WS in threejs mode, got: ${JSON.stringify(touched8888)}`)

    // Verify importing & mounting without connect() creates 0 WS/RTCPeerConnection
    const mountSideEffects = await page.evaluate(async url => {
      let wsCount = 0
      let pcCount = 0
      const OrigWS = window.WebSocket
      const OrigPC = window.RTCPeerConnection
      window.WebSocket = class extends OrigWS {
        constructor(...a) { wsCount += 1; super(...a) }
      }
      window.RTCPeerConnection = class extends OrigPC {
        constructor(...a) { pcCount += 1; super(...a) }
      }
      try {
        const mod = await import('/web/pixel-streaming.js')
        const v = document.createElement('video')
        const inst = mod.mountPixelStreamingViewport({
          container: document.getElementById('stage'),
          videoEl: v,
          signallingUrl: url,
        })
        inst.destroy()
        return { wsCount, pcCount }
      } finally {
        window.WebSocket = OrigWS
        window.RTCPeerConnection = OrigPC
      }
    }, ps2Srv.wsUrl)
    assert(mountSideEffects.wsCount === 0 && mountSideEffects.pcCount === 0,
      `mountPixelStreamingViewport triggered side effects before connect(): ${JSON.stringify(mountSideEffects)}`)
    report.checks.zero_side_effects_on_load = { pass: true, mountSideEffects }

    // Check 2: Desktop WebRTC + Telemetry + Click (0.75, 0.35) + Out-of-bounds (-25, +25) + CameraPreset
    await page.locator('#render-mode').selectOption('ue5-ps2')
    await page.waitForFunction(() => {
      const v = document.getElementById('ps2-video')
      return v && v.readyState >= 2 && v.videoWidth > 0 && v.videoHeight > 0
    }, {}, { timeout: 15000 })

    await page.waitForFunction(() => {
      const t = document.getElementById('ps2-telemetry')?.textContent || ''
      return t.includes('fps')
    }, {}, { timeout: 10000 })
    const telemetryText = await page.locator('#ps2-telemetry').innerText()
    assert(!/\bNaN\b|\bundefined\b/.test(telemetryText), `Invalid telemetry text: ${telemetryText}`)

    const box = await page.locator('#ps2-video').boundingBox()
    assert(box && box.width > 50 && box.height > 50, `Invalid #ps2-video bounding box: ${JSON.stringify(box)}`)

    const dcBeforeClick = ps2Srv.receivedDataChannelMessages.length
    const httpBeforeClick = httpSrv.attentionRequests.length
    await page.mouse.click(box.x + box.width * 0.75, box.y + box.height * 0.35)
    await page.waitForTimeout(350)

    const clickDcMsgs = ps2Srv.receivedDataChannelMessages
      .slice(dcBeforeClick)
      .map(m => { try { return JSON.parse(m.raw) } catch { return null } })
      .filter(m => m && m.type === 'attentionClick')
    assert(clickDcMsgs.length >= 1, 'Expected attentionClick over DataChannel after desktop click')
    const firstClick = clickDcMsgs[0]
    assert(Math.abs(firstClick.u - 0.75) <= 0.03 && Math.abs(firstClick.v - 0.35) <= 0.03,
      `Desktop click UV mismatch: got (${firstClick.u}, ${firstClick.v}), expected ~(0.75, 0.35)`)

    const clickHttpReqs = httpSrv.attentionRequests.slice(httpBeforeClick)
    assert(clickHttpReqs.length === 1,
      `Expected exactly 1 POST /api/attention after click, got ${clickHttpReqs.length}`)
    const httpBody = clickHttpReqs[0].body
    const expectedClickTarget = [
      Number(((firstClick.u - 0.5) * 0.8).toFixed(4)),
      Number((1.55 + (0.5 - firstClick.v) * 0.5).toFixed(4)),
      0.92,
    ]
    assert(httpBody.type === 'attention'
      && httpBody.space === 'world'
      && Array.isArray(httpBody.target)
      && httpBody.target.length === 3
      && httpBody.target.every(Number.isFinite)
      && Math.abs(httpBody.target[0] - expectedClickTarget[0]) <= 1e-4
      && Math.abs(httpBody.target[1] - expectedClickTarget[1]) <= 1e-4
      && httpBody.target[2] === 0.92
      && !('uv' in httpBody),
      `Unexpected POST /api/attention payload: ${JSON.stringify(httpBody)}`)

    const clickCallbackEvents = await page.evaluate(() =>
      (window.__ps2Events || []).filter(e => e.type === 'attention').map(e => e.info)
    )
    assert(clickCallbackEvents.length >= 1 && clickCallbackEvents[0]?.attentionPosted === true,
      `Expected attentionPosted === true in onAttentionClick callback, got ${JSON.stringify(clickCallbackEvents)}`)

    // Out-of-bounds (-25, +25) clamping test
    const dcBeforeOob = ps2Srv.receivedDataChannelMessages.length
    const httpBeforeOob = httpSrv.attentionRequests.length
    await page.locator('#ps2-video').evaluate(el => {
      const r = el.getBoundingClientRect()
      el.dispatchEvent(new MouseEvent('click', {
        bubbles: true,
        clientX: r.left - 25,
        clientY: r.bottom + 25,
      }))
    })
    await page.waitForTimeout(300)
    const oobDcMsgs = ps2Srv.receivedDataChannelMessages
      .slice(dcBeforeOob)
      .map(m => { try { return JSON.parse(m.raw) } catch { return null } })
      .filter(m => m && m.type === 'attentionClick')
    assert(oobDcMsgs.length >= 1, 'Expected DataChannel message for clamped out-of-bounds click')
    assert(oobDcMsgs[0].u === 0 && oobDcMsgs[0].v === 1,
      `Out-of-bounds click not clamped to (0, 1): got (${oobDcMsgs[0].u}, ${oobDcMsgs[0].v})`)
    const oobHttpReqs = httpSrv.attentionRequests.slice(httpBeforeOob)
    assert(oobHttpReqs.length === 1, `Expected 1 POST /api/attention for OOB click, got ${oobHttpReqs.length}`)
    const oobHttp = oobHttpReqs[0]?.body
    assert(oobHttp
      && oobHttp.space === 'world'
      && Array.isArray(oobHttp.target)
      && oobHttp.target.length === 3
      && oobHttp.target.every(Number.isFinite)
      && oobHttp.target[0] === -0.4 && oobHttp.target[1] === 1.3 && oobHttp.target[2] === 0.92
      && !('uv' in oobHttp),
      `Out-of-bounds HTTP /api/attention mismatch: ${JSON.stringify(oobHttp)}`)

    // Non-finite UV (NaN, Infinity, -Infinity) fallback test
    const nonFiniteCheck = await page.evaluate(() => {
      const c = window.__getPs2Client?.()
      if (!c) return null
      return {
        nanInf: c.sendAttentionClick(NaN, Infinity, { forwardHttp: false }),
        negInf: c.sendAttentionClick(-Infinity, 'bad', { forwardHttp: false }),
      }
    })
    assert(nonFiniteCheck?.nanInf?.u === 0.5 && nonFiniteCheck?.nanInf?.v === 0.5
      && nonFiniteCheck?.negInf?.u === 0.5 && nonFiniteCheck?.negInf?.v === 0.5,
      `Non-finite clamp01 fallback mismatch: ${JSON.stringify(nonFiniteCheck)}`)

    // CameraPreset test
    const dcBeforePreset = ps2Srv.receivedDataChannelMessages.length
    await page.locator('#ps2-preset-closeup').click()
    await page.waitForTimeout(250)
    const presetMsgs = ps2Srv.receivedDataChannelMessages
      .slice(dcBeforePreset)
      .map(m => { try { return JSON.parse(m.raw) } catch { return null } })
      .filter(m => m && m.type === 'cameraPreset' && m.preset === 'closeup')
    assert(presetMsgs.length >= 1, 'Expected cameraPreset("closeup") over DataChannel')

    report.checks.desktop_webrtc_and_attention_click = {
      pass: true,
      telemetryText,
      clickedUv: { u: firstClick.u, v: firstClick.v },
      clampedOobUv: { u: oobDcMsgs[0].u, v: oobDcMsgs[0].v },
    }

    // Check 3: Malformed telemetry resilience
    await streamer.sendDataChannel('{bad-json')
    await streamer.sendDataChannel('')
    await streamer.sendDataChannel(JSON.stringify({ type: 'telemetry', fps: null, qp: 'NaN', rtt_ms: -1 }))
    await streamer.sendDataChannel(JSON.stringify({ type: 'telemetry', fps: 'NaN', focus: 'undefined' }))
    await page.waitForTimeout(450)
    const postMalformed = await page.evaluate(() => ({
      videoWidth: document.getElementById('ps2-video')?.videoWidth || 0,
      tel: document.getElementById('ps2-telemetry')?.textContent || '',
      status: document.getElementById('ps2-status')?.textContent || '',
    }))
    assert(postMalformed.videoWidth > 0, 'Video stopped after malformed telemetry')
    assert(!/\bNaN\b|\bundefined\b/i.test(`${postMalformed.tel} ${postMalformed.status}`),
      `NaN/undefined leaked into UI after malformed telemetry: ${JSON.stringify(postMalformed)}`)
    report.checks.malformed_telemetry_resilience = { pass: true, ...postMalformed }

    // Check 4: Rapid 5x connect/disconnect toggle leak check
    for (const mode of ['threejs', 'ue5-ps2', 'threejs', 'ue5-ps2', 'threejs', 'ue5-ps2']) {
      await page.locator('#render-mode').selectOption(mode)
      await page.waitForTimeout(100)
    }
    await page.waitForFunction(() => {
      const v = document.getElementById('ps2-video')
      return v && v.readyState >= 2 && v.videoWidth > 0
    }, {}, { timeout: 15000 })
    await page.waitForTimeout(400)
    assert(ps2Srv.activePlayerCount <= 1,
      `WebSocket leak after rapid 5x toggle: activePlayerCount=${ps2Srv.activePlayerCount}`)
    report.checks.rapid_toggle_leak_check = {
      pass: true,
      activePlayerCount: ps2Srv.activePlayerCount,
    }

    // Check 5a: Offline signalling recovery
    assert(consoleErrors.length === 0, `Unexpected desktop console.error(s) before offline test: ${consoleErrors.join('; ')}`)
    const consoleCountBeforeOffline = consoleErrors.length
    await page.locator('#render-mode').selectOption('threejs')
    await page.waitForTimeout(150)
    await page.evaluate(port => window.__setPs2Url(`ws://127.0.0.1:${port}`), offlinePort)
    await page.locator('#render-mode').selectOption('ue5-ps2')
    await page.waitForTimeout(800)
    const offlineStatus = await page.locator('#ps2-status').innerText()
    assert(offlineStatus.trim().length > 0, 'Expected non-empty status on offline signalling')
    await page.locator('#render-mode').selectOption('threejs')
    const canvasVisibleAfterOffline = await page.locator('#canvas').isVisible()
    assert(canvasVisibleAfterOffline, 'Canvas not restored after offline signalling recovery')

    // Check 5b: Simulated ICE failure recovery
    await page.evaluate(url => window.__setPs2Url(url), iceFailSrv.wsUrl)
    await page.locator('#render-mode').selectOption('ue5-ps2')
    await page.waitForTimeout(2500)
    const iceVideoWidth = await page.evaluate(() => document.getElementById('ps2-video')?.videoWidth || 0)
    const iceStatus = await page.locator('#ps2-status').innerText()
    assert(iceVideoWidth === 0, `Expected videoWidth=0 on simulated ICE failure, got ${iceVideoWidth}`)
    assert(/ice|fail|error/i.test(iceStatus), `Expected ICE failure status text, got: "${iceStatus}"`)
    await page.locator('#render-mode').selectOption('threejs')
    assert(await page.locator('#canvas').isVisible(), 'Canvas not restored after ICE failure')

    assert(pageErrors.length === 0, `Uncaught desktop pageerror(s): ${pageErrors.join('; ')}`)
    const unexpectedOfflineConsoleErrors = consoleErrors
      .slice(consoleCountBeforeOffline)
      .filter(msg => !msg.includes(`127.0.0.1:${offlinePort}`))
    assert(unexpectedOfflineConsoleErrors.length === 0,
      `Unexpected desktop console.error(s) during offline/ICE checks: ${unexpectedOfflineConsoleErrors.join('; ')}`)
    report.checks.offline_and_ice_failure_recovery = {
      pass: true,
      offlineStatus,
      iceStatus,
      pageErrors: 0,
    }
    await desktopCtx.close()

    // --- Check 6: Mobile verification (390x844 & 320x568) ---
    const mobileCtx = await browser.newContext({
      viewport: { width: 390, height: 844 },
      hasTouch: true,
      isMobile: true,
    })
    const mPage = await mobileCtx.newPage()
    const mPageErrors = []
    const mConsoleErrors = []
    mPage.on('pageerror', err => mPageErrors.push(String(err)))
    mPage.on('console', msg => {
      if (msg.type() === 'error' && !msg.text().startsWith('Failed to load resource:')) {
        mConsoleErrors.push(msg.text())
      }
    })

    await mPage.goto(startUrl, { waitUntil: 'networkidle', timeout: 30000 })
    const overflow390Threejs = await mPage.evaluate(() => ({
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
    }))
    assert(overflow390Threejs.scrollWidth <= overflow390Threejs.innerWidth + 1,
      `390x844 threejs overflow: ${JSON.stringify(overflow390Threejs)}`)

    await mPage.locator('#render-mode').selectOption('ue5-ps2')
    await mPage.waitForFunction(() => {
      const v = document.getElementById('ps2-video')
      return v && v.readyState >= 2 && v.videoWidth > 0
    }, {}, { timeout: 15000 })

    const overflow390Ps2 = await mPage.evaluate(() => ({
      scrollWidth: document.documentElement.scrollWidth,
      innerWidth: window.innerWidth,
    }))
    assert(overflow390Ps2.scrollWidth <= overflow390Ps2.innerWidth + 1,
      `390x844 ue5-ps2 overflow: ${JSON.stringify(overflow390Ps2)}`)

    const dcBeforeTap = ps2Srv.receivedDataChannelMessages.length
    const httpBeforeTap = httpSrv.attentionRequests.length
    await mPage.locator('#ps2-video').tap()
    await mPage.waitForTimeout(450)
    const tapDcMsgs = ps2Srv.receivedDataChannelMessages
      .slice(dcBeforeTap)
      .map(m => { try { return JSON.parse(m.raw) } catch { return null } })
      .filter(m => m && m.type === 'attentionClick')
    assert(tapDcMsgs.length === 1,
      `Expected 1 deduplicated attentionClick on mobile tap(), got ${tapDcMsgs.length}: ${JSON.stringify(tapDcMsgs)}`)
    assert(tapDcMsgs[0].u >= 0 && tapDcMsgs[0].u <= 1 && tapDcMsgs[0].v >= 0 && tapDcMsgs[0].v <= 1,
      `Invalid mobile tap UV: ${JSON.stringify(tapDcMsgs[0])}`)
    assert(httpSrv.attentionRequests.slice(httpBeforeTap).length === 1,
      'Expected 1 POST /api/attention on mobile tap()')

    await mPage.setViewportSize({ width: 320, height: 568 })
    await mPage.waitForTimeout(200)
    const metrics320 = await mPage.evaluate(() => {
      const rm = document.getElementById('render-mode')?.getBoundingClientRect()
      const st = document.getElementById('stage')?.getBoundingClientRect()
      return {
        scrollWidth: document.documentElement.scrollWidth,
        innerWidth: window.innerWidth,
        renderModeW: rm?.width || 0,
        stageW: st?.width || 0,
      }
    })
    assert(metrics320.innerWidth <= 325,
      `320x568 viewport widened beyond 325px: ${JSON.stringify(metrics320)}`)
    assert(metrics320.scrollWidth <= metrics320.innerWidth + 1,
      `320x568 horizontal overflow: ${JSON.stringify(metrics320)}`)
    assert(metrics320.renderModeW > 0 && metrics320.stageW > 0,
      `320x568 collapsed controls: ${JSON.stringify(metrics320)}`)
    assert(mPageErrors.length === 0, `Mobile pageerror(s): ${mPageErrors.join('; ')}`)
    assert(mConsoleErrors.length === 0, `Mobile console.error(s): ${mConsoleErrors.join('; ')}`)

    report.checks.mobile_responsive_and_touch_tap = {
      pass: true,
      overflow390Threejs,
      overflow390Ps2,
      tapUv: { u: tapDcMsgs[0].u, v: tapDcMsgs[0].v },
      metrics320,
    }
    await mobileCtx.close()

    report.passed = true
  } finally {
    await streamer?.close().catch(() => {})
    await iceFailStreamer?.close().catch(() => {})
    await browser.close().catch(() => {})
    await ps2Srv.stop().catch(() => {})
    await iceFailSrv.stop().catch(() => {})
    await httpSrv.stop().catch(() => {})
  }

  await mkdir(path.join(PROJECT_ROOT, 'evidence'), { recursive: true })
  const outPath = path.join(PROJECT_ROOT, 'evidence', 'ps2-web-check.json')
  await writeFile(outPath, JSON.stringify(report, null, 2), 'utf8')
  console.log(JSON.stringify(report, null, 2))
}

run().catch(err => {
  console.error(err)
  process.exit(1)
})
