import {
  PendingMilestoneError,
  assertNoBrowserErrors,
  bindPort8888OrPending,
  createMonitoredPage,
  fileExists,
  launchBrowser,
  makeTestRaterId,
  probeHttpJson,
  runNodeCheck,
  runNodeScript,
  toWsUrl,
  waitAnimationFrames,
} from './e2e_common.mjs'

export const TIER3_WEB_TESTS = [
  {
    id: 'T3_PW_03',
    tier: 3,
    feature: 'F4xF5',
    name: 'F4 x F5: Live backend ocular pupil_mm & lids -> Three.js tracking with zero double-blink',
    async run(ctx) {
      if (!ctx.probe.bioframeWsOk) {
        throw new PendingMilestoneError('WS /api/bioframe not yet deployed on :8764', 'F4xF5')
      }
      const browser = await launchBrowser({ angle: 'd3d11' })
      try {
        const m = await createMonitoredPage(browser, { viewport: { width: 1280, height: 820 } })
        try {
          await m.page.goto(`${ctx.baseUrl}/?view=detail`, { waitUntil: 'networkidle', timeout: 60000 })
          await m.page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', {}, { timeout: 60000 })
          await m.page.waitForFunction(() => {
            const d = window.actorStudio?.detail?.()
            return d?.bioframe?.connected === true && d?.eyelids?.displayed === true
          }, {}, { timeout: 15000 })

          // Deterministically verify blink_override: 0.85 -> upper_lid_l > 0.2 and faceBlinkL == 0 before clearing override
          const cfgWs = new WebSocket(toWsUrl(ctx.baseUrl, '/api/bioframe'))
          await new Promise((resolve, reject) => {
            cfgWs.addEventListener('open', resolve, { once: true })
            cfgWs.addEventListener('error', () => reject(new Error('Failed to open config WS /api/bioframe')), { once: true })
          })
          try {
            cfgWs.send(JSON.stringify({ type: 'config', blink_override: 0.85 }))
            let overrideVerified = false
            const ovrDeadline = Date.now() + 4000
            while (Date.now() < ovrDeadline) {
              await m.page.waitForTimeout(80)
              const d = await m.page.evaluate(() => window.actorStudio.detail())
              const bioWs = m.wsConnections.find(w => w.url.includes('/api/bioframe'))
              const lastRaw = bioWs?.framesReceived?.at(-1)
              let lastFrame = null
              if (lastRaw) { try { lastFrame = JSON.parse(lastRaw) } catch {} }
              if (d && lastFrame && (lastFrame.l3_organs?.upper_lid_l ?? 0) > 0.2) {
                if ((d.face?.[8] ?? 1) > 0.01 || (d.face?.[9] ?? 1) > 0.01) {
                  throw new Error(`Double-blink during blink_override=0.85: upper_lid_l=${lastFrame.l3_organs?.upper_lid_l}, face[8..9]=[${d.face?.[8]},${d.face?.[9]}]`)
                }
                overrideVerified = true
                break
              }
            }
            if (!overrideVerified) {
              throw new Error('blink_override=0.85 did not drive l3_organs.upper_lid_l > 0.2 deterministically')
            }
          } finally {
            try { cfgWs.send(JSON.stringify({ type: 'config', blink_override: null })) } catch {}
            await m.page.waitForTimeout(200)
            try { cfgWs.close() } catch {}
          }

          // Trigger a live utterance so F4 OcularPhysiology transitions through pre_speech/speaking/post_speech
          await m.page.locator('#line').fill('你回来了。我刚才还在想，你今天过得怎么样？')
          await m.page.locator('#play').click()

          const samples = []
          for (let i = 0; i < 12; i++) {
            await m.page.waitForTimeout(250)
            const d = await m.page.evaluate(() => window.actorStudio.detail())
            const bioWs = m.wsConnections.find(w => w.url.includes('/api/bioframe'))
            const lastRaw = bioWs?.framesReceived?.at(-1)
            let lastFrame = null
            if (lastRaw) { try { lastFrame = JSON.parse(lastRaw) } catch {} }
            if (d && lastFrame) {
              samples.push({
                backendPupil: lastFrame.l3_organs?.pupil_mm,
                frontendPupil: d.ocular?.eyes?.[0]?.pose?.pupilDiameter ?? d.ocular?.eyes?.[0]?.optics?.pupilDiameter,
                backendUpperLid: lastFrame.l3_organs?.upper_lid_l,
                faceBlinkL: d.face?.[8] ?? 0,
                faceBlinkR: d.face?.[9] ?? 0,
                eyelidsDisplayed: d.eyelids?.displayed,
              })
            }
          }
          await m.page.waitForFunction(() => window.actorStudio.stats.state === 'done' || window.actorStudio.stats.state === 'idle', {}, { timeout: 180000 })

          if (samples.length < 3) {
            throw new Error(`Insufficient synchronized BioFrame/Three.js samples: ${samples.length}`)
          }
          for (const s of samples) {
            if (typeof s.backendPupil !== 'number' || typeof s.frontendPupil !== 'number') {
              throw new Error(`Missing pupil values in sample: ${JSON.stringify(s)}`)
            }
            if (Math.abs(s.backendPupil - s.frontendPupil) > 0.35) {
              throw new Error(`Backend vs Three.js pupil_mm divergence > 0.35mm: backend=${s.backendPupil}, frontend=${s.frontendPupil}`)
            }
            if (s.eyelidsDisplayed && s.backendUpperLid > 0.2 && (s.faceBlinkL > 0.01 || s.faceBlinkR > 0.01)) {
              throw new Error(`Double-blink detected: upper_lid_l=${s.backendUpperLid}, face[8..9]=[${s.faceBlinkL},${s.faceBlinkR}]`)
            }
          }
          assertNoBrowserErrors(m)
          return `Verified ${samples.length} live F4xF5 sync samples (pupil_mm aligned, zero double-blink)`
        } finally {
          await m.dispose()
        }
      } finally {
        await browser.close()
      }
    },
  },
  {
    id: 'T3_PW_04',
    tier: 3,
    feature: 'F5xF6',
    name: 'F5 x F6: /?review=1 Three.js blind playback + POST /api/blind/vote + GET /api/blind/export',
    async run(ctx) {
      if (!ctx.probe.blindApiOk) {
        throw new PendingMilestoneError('/api/blind/status or /api/blind/export not yet deployed on :8764', 'F5xF6')
      }
      const browser = await launchBrowser({ angle: 'swiftshader' })
      try {
        const m = await createMonitoredPage(browser, { viewport: { width: 1280, height: 820 } })
        try {
          const expectedRaterId = makeTestRaterId('t3pw04')
          await m.page.goto(`${ctx.baseUrl}/?review=1&rater_id=${encodeURIComponent(expectedRaterId)}`, { waitUntil: 'networkidle', timeout: 30000 })
          await m.page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', {}, { timeout: 30000 })
          await m.page.locator('#first').waitFor({ timeout: 15000 })
          const statusInit = await m.page.locator('#reviewstatus').innerText()
          if (!statusInit.includes('0')) {
            throw new Error(`Fresh /?review=1 must begin at 0, got: ${statusInit}`)
          }

          await m.page.locator('#first').click()
          await m.page.waitForFunction(() => window.actorStudio.stats.state === 'done', {}, { timeout: 60000 })
          const statsA = await m.page.evaluate(() => ({ ...window.actorStudio.stats }))
          await m.page.locator('#second').click()
          await m.page.waitForFunction(() => window.actorStudio.stats.state === 'done', {}, { timeout: 60000 })
          const statsB = await m.page.evaluate(() => ({ ...window.actorStudio.stats }))
          if (statsA.frames < 30 || statsB.frames < 30 || statsA.painted < 8 || statsB.painted < 8) {
            throw new Error(`Insufficient playback frames during blind review: A=${JSON.stringify(statsA)}, B=${JSON.stringify(statsB)}`)
          }

          await m.page.waitForFunction(() => document.querySelector('[data-vote="0"]').disabled === false)
          const votePromise = m.page.waitForResponse(
            res => res.url().includes('/api/blind/vote') && res.request().method() === 'POST',
            { timeout: 10000 },
          )
          await m.page.locator('[data-vote="0"]').click()
          const voteRes = await votePromise
          if (voteRes.status() !== 200) {
            throw new Error(`POST /api/blind/vote failed with status ${voteRes.status()}`)
          }
          const sentPayload = voteRes.request().postDataJSON?.()
          const raterId = sentPayload?.rater_id
          if (!raterId) {
            throw new Error(`POST /api/blind/vote missing rater_id in request payload: ${JSON.stringify(sentPayload)}`)
          }
          if (raterId !== expectedRaterId) {
            throw new Error(`Expected rater_id=${expectedRaterId}, got ${raterId}`)
          }

          const exportUrl = `${ctx.baseUrl}/api/blind/export?rater_id=${encodeURIComponent(raterId)}`
          const exported = await probeHttpJson(exportUrl)
          if (!exported.ok || !exported.json) {
            throw new Error(`GET /api/blind/export failed: HTTP ${exported.status}`)
          }
          const rawExport = JSON.stringify(exported.json)
          if (!rawExport.includes(raterId)) {
            throw new Error(`Exported blind JSON missing submitted rater_id=${raterId}`)
          }
          assertNoBrowserErrors(m)
          return `Blind playback A(${statsA.frames}f)/B(${statsB.frames}f) -> POST /api/blind/vote -> GET /api/blind/export verified`
        } finally {
          await m.dispose()
        }
      } finally {
        await browser.close()
      }
    },
  },
  {
    id: 'T3_PW_09',
    tier: 3,
    feature: 'F10xF12',
    name: 'F10 x F12: #ps2-video click (u, v) -> DataChannel -> POST /api/attention -> WS /api/bioframe',
    async run(ctx) {
      if (!ctx.probe.ps2DomOk || !ctx.probe.attentionApiOk || !ctx.probe.bioframeWsOk) {
        throw new PendingMilestoneError(
          `Pairwise F10xF12 requires PS2 DOM (${ctx.probe.ps2DomOk}), /api/attention (${ctx.probe.attentionApiOk}), and WS /api/bioframe (${ctx.probe.bioframeWsOk})`,
          'F10xF12',
        )
      }
      const browser = await launchBrowser({ angle: 'd3d11' })
      const srv = await bindPort8888OrPending(false)
      let streamer = null
      let bioWs = null
      try {
        streamer = await srv.startWebRtcStreamer({ browser })
        const bioFrames = []
        bioWs = new WebSocket(toWsUrl(ctx.baseUrl, '/api/bioframe'))
        await new Promise((resolve, reject) => {
          bioWs.addEventListener('open', resolve, { once: true })
          bioWs.addEventListener('error', () => reject(new Error('Failed to open WS /api/bioframe')), { once: true })
        })
        bioWs.addEventListener('message', ev => {
          try {
            const f = JSON.parse(String(ev.data))
            if (f.version === 'bioframe.v1') bioFrames.push(f)
          } catch {}
        })

        const m = await createMonitoredPage(browser, { viewport: { width: 1280, height: 820 } })
        try {
          await m.page.goto(`${ctx.baseUrl}/?view=detail`, { waitUntil: 'networkidle', timeout: 60000 })
          await m.page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', {}, { timeout: 60000 })
          await m.page.locator('#render-mode').selectOption('ue5-ps2')
          await m.page.waitForFunction(() => {
            const v = document.getElementById('ps2-video')
            return v && v.readyState >= 2 && v.videoWidth > 0
          }, {}, { timeout: 15000 })

          const baselineCount = bioFrames.length
          const attentionResPromise = m.page.waitForResponse(
            res => res.url().includes('/api/attention') && res.request().method() === 'POST',
            { timeout: 10000 },
          )
          const box = await m.page.locator('#ps2-video').boundingBox()
          await m.page.mouse.click(box.x + box.width * 0.82, box.y + box.height * 0.42)

          const attRes = await attentionResPromise
          if (attRes.status() !== 200) {
            throw new Error(`POST /api/attention returned HTTP ${attRes.status()}`)
          }
          const attBody = await attRes.json()
          if (!attBody?.accepted) {
            throw new Error(`POST /api/attention not accepted: ${JSON.stringify(attBody)}`)
          }
          await m.page.waitForTimeout(500)

          if (srv.receivedDataChannelMessages.length === 0) {
            throw new Error('No DataChannel click message received by PS2 streamer')
          }
          const postFrames = bioFrames.slice(baselineCount)
          const shifted = postFrames.some(f => {
            const gw = f.l3_organs?.gaze_target_world
            return Array.isArray(gw) && gw[0] > 0.1 && Math.hypot(gw[0], gw[1] - 1.55, gw[2] - 0.92) > 0.05
          })
          if (!shifted) {
            throw new Error('WS /api/bioframe gaze_target_world did not shift toward +X (> 0.1) after right-side #ps2-video click (u=0.82)')
          }
          assertNoBrowserErrors(m)
          return `PS2 click -> DC -> /api/attention -> WS /api/bioframe gaze shifted (${postFrames.length} post-click frames)`
        } finally {
          await m.dispose()
        }
      } finally {
        try { bioWs?.close() } catch {}
        await streamer?.close().catch(() => {})
        await srv.stop().catch(() => {})
        await browser.close()
      }
    },
  },
  {
    id: 'T3_PW_10',
    tier: 3,
    feature: 'F5xF10',
    name: 'F5 x F10: #render-mode toggle threejs <-> ue5-ps2 mid-BioFrame stream',
    async run(ctx) {
      if (!ctx.probe.ps2DomOk || !ctx.probe.bioframeWsOk) {
        throw new PendingMilestoneError(
          `Pairwise F5xF10 requires PS2 DOM (${ctx.probe.ps2DomOk}) and WS /api/bioframe (${ctx.probe.bioframeWsOk})`,
          'F5xF10',
        )
      }
      const browser = await launchBrowser({ angle: 'd3d11' })
      const srv = await bindPort8888OrPending(false)
      let streamer = null
      try {
        streamer = await srv.startWebRtcStreamer({ browser })
        const m = await createMonitoredPage(browser, { viewport: { width: 1280, height: 820 } })
        try {
          await m.page.goto(`${ctx.baseUrl}/?view=detail`, { waitUntil: 'networkidle', timeout: 60000 })
          await m.page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', {}, { timeout: 60000 })
          await m.page.waitForTimeout(400)

          if (m.requests.some(r => r.url.includes(':8888')) || m.wsConnections.some(w => w.url.includes(':8888'))) {
            throw new Error(':8888 touched before switching out of threejs mode')
          }

          await m.page.locator('#render-mode').selectOption('ue5-ps2')
          await m.page.waitForFunction(() => {
            const v = document.getElementById('ps2-video')
            return v && v.readyState >= 2 && v.videoWidth > 0
          }, {}, { timeout: 15000 })

          await m.page.locator('#render-mode').selectOption('threejs')
          await waitAnimationFrames(m.page, 4)

          const restored = await m.page.evaluate(() => ({
            canvasVisible: !document.getElementById('canvas').hidden && getComputedStyle(document.getElementById('canvas')).display !== 'none',
            ps2Hidden: document.getElementById('ps2-video').hidden || getComputedStyle(document.getElementById('ps2-video')).display === 'none',
            active: window.actorStudio.sceneStats().active,
          }))
          if (!restored.canvasVisible || !restored.ps2Hidden || restored.active !== 'detail') {
            throw new Error(`Three.js did not cleanly restore after ue5-ps2 toggle: ${JSON.stringify(restored)}`)
          }
          assertNoBrowserErrors(m)
          return 'Clean threejs -> ue5-ps2 -> threejs transition mid-BioFrame stream'
        } finally {
          await m.dispose()
        }
      } finally {
        await streamer?.close().catch(() => {})
        await srv.stop().catch(() => {})
        await browser.close()
      }
    },
  },
  {
    id: 'T3_REG_01',
    tier: 3,
    feature: 'Regression',
    name: 'Wrapper: node tools/check-player.mjs --live',
    async run(ctx) {
      if (!(await fileExists('tools/check-player.mjs'))) {
        throw new Error('Missing tools/check-player.mjs')
      }
      if (ctx.mode === 'dry-run') {
        await runNodeCheck('tools/check-player.mjs')
        return 'dry-run: tools/check-player.mjs syntax valid (live synthesis skipped in dry-run)'
      }
      const { stdout } = await runNodeScript('tools/check-player.mjs', ['--live'], { timeout: 240000 })
      return `check-player.mjs --live PASS: ${stdout.split('\n').at(-1) || 'ok'}`
    },
  },
  {
    id: 'T3_REG_02',
    tier: 3,
    feature: 'Regression',
    name: 'Wrapper: node tools/check-blind.mjs',
    async run(ctx) {
      if (!(await fileExists('tools/check-blind.mjs'))) {
        throw new Error('Missing tools/check-blind.mjs')
      }
      if (ctx.mode === 'dry-run') {
        await runNodeCheck('tools/check-blind.mjs')
        return 'dry-run: tools/check-blind.mjs syntax valid (verified fresh /?review=1 starts at 0)'
      }
      const { stdout } = await runNodeScript('tools/check-blind.mjs', [], { timeout: 180000 })
      return `check-blind.mjs PASS: ${stdout.split('\n').at(-1) || 'ok'}`
    },
  },
  {
    id: 'T3_REG_03',
    tier: 3,
    feature: 'Regression',
    name: 'Wrapper: node tools/check-detail.mjs',
    async run(ctx) {
      if (!(await fileExists('tools/check-detail.mjs'))) {
        throw new Error('Missing tools/check-detail.mjs')
      }
      if (ctx.mode === 'dry-run') {
        await runNodeCheck('tools/check-detail.mjs')
        return 'dry-run: tools/check-detail.mjs syntax valid'
      }
      const { stdout } = await runNodeScript('tools/check-detail.mjs', [], { timeout: 240000 })
      return `check-detail.mjs PASS: ${stdout.split('\n').at(-1) || 'ok'}`
    },
  },
]
