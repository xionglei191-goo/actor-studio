import {
  PendingMilestoneError,
  assertNoBrowserErrors,
  bindPort8888OrPending,
  createMonitoredPage,
  launchBrowser,
  checkConversationStart,
  probeHttpJson,
  waitAnimationFrames,
} from './e2e_common.mjs'

export const TIER4_WEB_TESTS = [
  {
    id: 'T4_SC_03',
    tier: 4,
    feature: 'F5xF6',
    name: 'Conversation cancellation, failed voice, retry and permission denial',
    async run(ctx) {
      const browser = await launchBrowser()
      try {
        return await checkConversationStart(browser, ctx.baseUrl, 'retry')
      } finally {
        await browser.close()
      }
    },
  },
  {
    id: 'T4_SC_05',
    tier: 4,
    feature: 'F5xF10xF12',
    name: 'Desktop 1280x820 & Mobile 390x844 Pixel Streaming 2 interactive WebRTC loopback session',
    async run(ctx) {
      if (!ctx.probe.ps2DomOk) {
        throw new PendingMilestoneError('#render-mode / #ps2-video not yet present in web/index.html (M3)', 'F5xF10xF12')
      }
      const browser = await launchBrowser({ angle: 'd3d11' })
      const srv = await bindPort8888OrPending(false)
      let streamer = null
      try {
        streamer = await srv.startWebRtcStreamer({ browser, telemetryIntervalMs: 300 })

        // 1. Desktop 1280x820 session
        const desk = await createMonitoredPage(browser, { viewport: { width: 1280, height: 820 } })
        try {
          const desktopAttentionPayloads = []
          desk.page.on('request', req => {
            if (req.url().includes('/api/attention') && req.method() === 'POST') {
              desktopAttentionPayloads.push(req.postDataJSON?.() ?? req.postData())
            }
          })
          await desk.page.goto(`${ctx.baseUrl}/?view=detail`, { waitUntil: 'networkidle', timeout: 60000 })
          await desk.page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', {}, { timeout: 60000 })

          if (desk.requests.some(r => r.url.includes(':8888')) || desk.wsConnections.some(w => w.url.includes(':8888'))) {
            throw new Error('Desktop default threejs mode made unexpected request to :8888')
          }

          await desk.page.locator('#render-mode').selectOption('ue5-ps2')
          await desk.page.waitForFunction(() => {
            const v = document.getElementById('ps2-video')
            return v && v.readyState >= 2 && v.videoWidth > 0
          }, {}, { timeout: 15000 })
          await desk.page.waitForFunction(() => {
            const t = document.getElementById('ps2-telemetry')?.textContent || ''
            return t.includes('fps')
          }, {}, { timeout: 5000 })

          const deskUiState = await desk.page.evaluate(() => ({
            canvasHidden: document.getElementById('canvas')?.hidden === true,
            videoHidden: document.getElementById('ps2-video')?.hidden === true,
            teleHidden: document.getElementById('ps2-telemetry')?.hidden === true,
            teleText: document.getElementById('ps2-telemetry')?.textContent || '',
          }))
          if (!deskUiState.canvasHidden || deskUiState.videoHidden) {
            throw new Error(`Desktop PS2 visibility toggle invalid: ${JSON.stringify(deskUiState)}`)
          }
          if (deskUiState.teleHidden || !deskUiState.teleText.includes('fps') || /NaN|undefined/i.test(deskUiState.teleText)) {
            throw new Error(`Desktop #ps2-telemetry invalid: ${JSON.stringify(deskUiState)}`)
          }

          const dcBeforeDesktop = srv.receivedDataChannelMessages.length
          const box = await desk.page.locator('#ps2-video').boundingBox()
          await desk.page.mouse.click(box.x + box.width * 0.7, box.y + box.height * 0.3)
          await desk.page.waitForTimeout(400)
          const deskClicks = srv.receivedDataChannelMessages
            .slice(dcBeforeDesktop)
            .map(m => { try { return JSON.parse(m.raw) } catch { return null } })
            .filter(m => m && m.type === 'attentionClick')
          if (
            deskClicks.length === 0
            || !deskClicks.some(c => Number.isFinite(c.u) && c.u >= 0 && c.u <= 1 && Number.isFinite(c.v) && c.v >= 0 && c.v <= 1)
          ) {
            throw new Error(`Desktop click did not emit valid attentionClick DataChannel message: ${JSON.stringify(deskClicks)}`)
          }
          if (desktopAttentionPayloads.length === 0) {
            throw new Error('Desktop PS2 click did not emit POST /api/attention')
          }
          const att0 = typeof desktopAttentionPayloads[0] === 'string'
            ? JSON.parse(desktopAttentionPayloads[0])
            : desktopAttentionPayloads[0]
          if (
            att0?.type !== 'attention'
            || att0?.space !== 'world'
            || !Array.isArray(att0?.target)
            || att0.target.length !== 3
            || !att0.target.every(Number.isFinite)
            || att0.target[0] <= 0.05
          ) {
            throw new Error(`Desktop POST /api/attention payload invalid: ${JSON.stringify(att0)}`)
          }
          assertNoBrowserErrors(desk, { ignoreHttp: !ctx.probe.attentionApiOk })
        } finally {
          await desk.dispose()
        }

        // 2. Mobile 390x844 touch session
        const mob = await createMonitoredPage(browser, {
          viewport: { width: 390, height: 844 },
          hasTouch: true,
          isMobile: true,
        })
        try {
          const mobileAttentionPayloads = []
          mob.page.on('request', req => {
            if (req.url().includes('/api/attention') && req.method() === 'POST') {
              mobileAttentionPayloads.push(req.postDataJSON?.() ?? req.postData())
            }
          })
          await mob.page.goto(`${ctx.baseUrl}/?view=detail`, { waitUntil: 'networkidle', timeout: 60000 })
          await mob.page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', {}, { timeout: 60000 })

          if (await mob.page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1)) {
            throw new Error('Mobile 390x844 overflow in threejs mode')
          }
          await mob.page.locator('#render-mode').selectOption('ue5-ps2')
          await mob.page.waitForFunction(() => {
            const v = document.getElementById('ps2-video')
            return v && v.readyState >= 2 && v.videoWidth > 0
          }, {}, { timeout: 15000 })
          if (await mob.page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1)) {
            throw new Error('Mobile 390x844 overflow in ue5-ps2 mode')
          }
          const mobPs2State = await mob.page.evaluate(() => ({
            canvasHidden: document.getElementById('canvas')?.hidden === true,
            videoHidden: document.getElementById('ps2-video')?.hidden === true,
          }))
          if (!mobPs2State.canvasHidden || mobPs2State.videoHidden) {
            throw new Error(`Mobile ue5-ps2 visibility toggle invalid: ${JSON.stringify(mobPs2State)}`)
          }

          const dcBeforeMobile = srv.receivedDataChannelMessages.length
          const attBeforeMobile = mobileAttentionPayloads.length
          await mob.page.locator('#ps2-video').tap()
          await mob.page.waitForTimeout(450)
          const mobClicks = srv.receivedDataChannelMessages
            .slice(dcBeforeMobile)
            .map(m => { try { return JSON.parse(m.raw) } catch { return null } })
            .filter(m => m && m.type === 'attentionClick')
          if (
            mobClicks.length !== 1
            || mobClicks[0].input !== 'touch'
            || !Number.isFinite(mobClicks[0].u) || mobClicks[0].u < 0 || mobClicks[0].u > 1
            || !Number.isFinite(mobClicks[0].v) || mobClicks[0].v < 0 || mobClicks[0].v > 1
          ) {
            throw new Error(`Mobile touch tap attentionClick invalid: ${JSON.stringify(mobClicks)}`)
          }
          if (mobileAttentionPayloads.slice(attBeforeMobile).length !== 1) {
            throw new Error(`Expected single POST /api/attention on mobile tap(), got ${mobileAttentionPayloads.slice(attBeforeMobile).length}`)
          }

          await mob.page.locator('#render-mode').selectOption('threejs')
          await waitAnimationFrames(mob.page, 3)
          const scene = await mob.page.evaluate(() => window.actorStudio.sceneStats())
          const mobRestoredState = await mob.page.evaluate(() => ({
            canvasHidden: document.getElementById('canvas')?.hidden === true,
            videoHidden: document.getElementById('ps2-video')?.hidden === true,
          }))
          if (scene.active !== 'detail' || mobRestoredState.canvasHidden || !mobRestoredState.videoHidden) {
            throw new Error(`Mobile failed to return cleanly to threejs detail: ${scene.active}, ${JSON.stringify(mobRestoredState)}`)
          }
          assertNoBrowserErrors(mob, { ignoreHttp: !ctx.probe.attentionApiOk })
        } finally {
          await mob.dispose()
        }

        return `Desktop 1280x820 & Mobile 390x844 WebRTC loopback + DataChannel + attention session passed`
      } finally {
        await streamer?.close().catch(() => {})
        await srv.stop().catch(() => {})
        await browser.close()
      }
    },
  },
  {
    id: 'T4_SC_07',
    tier: 4,
    feature: 'F2xF3xF4xF5xF12',
    name: 'Full Three.js ?view=detail live Mandarin speech + ocular + tongue + spatial attention session',
    async run(ctx) {
      if (!ctx.probe.bioframeWsOk || !ctx.probe.attentionApiOk) {
        throw new PendingMilestoneError(
          `Scenario T4_SC_07 requires WS /api/bioframe (${ctx.probe.bioframeWsOk}) and POST /api/attention (${ctx.probe.attentionApiOk})`,
          'F2xF3xF4xF5xF12',
        )
      }
      const browser = await launchBrowser({ angle: 'd3d11' })
      try {
        const m = await createMonitoredPage(browser, { viewport: { width: 1280, height: 820 } })
        try {
          await m.page.goto(`${ctx.baseUrl}/?view=detail`, { waitUntil: 'networkidle', timeout: 60000 })
          await m.page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', {}, { timeout: 60000 })

          // 1. Trigger spatial attention target during listening
          const attRes = await probeHttpJson(`${ctx.baseUrl}/api/attention`, {
            method: 'POST',
            body: { target: [0.45, 1.5, 0.85], space: 'world', salience: 0.85, duration_s: 2.0, label: 'desk_cup' },
          })
          if (!attRes.ok || !attRes.json?.accepted) {
            throw new Error(`POST /api/attention failed: HTTP ${attRes.status} ${attRes.text}`)
          }
          await m.page.waitForTimeout(450)

          // 2. Trigger live Mandarin speech with retroflex/blade/velar/open tongue sounds
          await m.page.locator('#history').fill('她刚放下茶杯看向门口的朋友。')
          await m.page.locator('#line').fill('大扎鸡骨，今天终于见到你了。')
          await m.page.locator('#play').click()

          await m.page.waitForFunction(() => window.actorStudio.stats.seconds > 0.4, {}, { timeout: 120000 })
          const midDetail = await m.page.evaluate(() => window.actorStudio.detail())
          let maxDetailTongue = Math.max(
            midDetail?.tongue?.tongueDrop ?? 0,
            midDetail?.tongue?.tongueTipUp ?? 0,
            midDetail?.tongue?.tongueBladeArch ?? 0,
            midDetail?.tongue?.tongueBackRetract ?? 0,
          )
          const pollDeadline = Date.now() + 180000
          while (Date.now() < pollDeadline) {
            const snap = await m.page.evaluate(() => ({
              state: window.actorStudio?.stats?.state,
              tongue: window.actorStudio?.detail?.()?.tongue || null,
            }))
            if (snap.tongue) {
              maxDetailTongue = Math.max(
                maxDetailTongue,
                snap.tongue.tongueDrop ?? 0,
                snap.tongue.tongueTipUp ?? 0,
                snap.tongue.tongueBladeArch ?? 0,
                snap.tongue.tongueBackRetract ?? 0,
              )
            }
            if (snap.state === 'done') break
            await m.page.waitForTimeout(50)
          }
          await m.page.waitForFunction(() => window.actorStudio.stats.state === 'done', {}, { timeout: 10000 })
          const finalStats = await m.page.evaluate(() => ({ ...window.actorStudio.stats }))

          if (finalStats.frames < 30 || finalStats.painted < 8 || finalStats.underruns !== 0) {
            throw new Error(`Speech playback stats out of spec: ${JSON.stringify(finalStats)}`)
          }
          if (midDetail?.bioframe?.connected !== true) {
            throw new Error(`Expected midDetail.bioframe.connected === true, got: ${JSON.stringify(midDetail?.bioframe)}`)
          }
          if (
            midDetail?.ocular?.eyes?.length !== 2
            || !midDetail.ocular.eyes.every(e => Number.isFinite(e?.pose?.pupilDiameter) && e.pose.pupilDiameter > 0)
          ) {
            throw new Error(`Expected 2 ocular eyes with finite pupilDiameter, got: ${JSON.stringify(midDetail?.ocular)}`)
          }
          if (midDetail?.eyelids?.displayed !== true) {
            throw new Error(`Expected midDetail.eyelids.displayed === true, got: ${JSON.stringify(midDetail?.eyelids)}`)
          }
          if (maxDetailTongue <= 0.01) {
            throw new Error(`Three.js detail().tongue remained zero during live Mandarin speech (max=${maxDetailTongue})`)
          }

          const bioWs = m.wsConnections.find(w => w.url.includes('/api/bioframe'))
          const frames = (bioWs?.framesReceived || [])
            .map(raw => { try { return JSON.parse(raw) } catch { return null } })
            .filter(f => f && f.version === 'bioframe.v1')

          const stages = new Set(frames.map(f => f.clock?.stage))
          if (!stages.has('listening') || !stages.has('speaking')) {
            throw new Error(`Expected listening & speaking stages in /api/bioframe, saw: ${JSON.stringify([...stages])}`)
          }
          const sawAttentionTarget = frames.some(f => {
            const g = f.l3_organs?.gaze_target_world
            return Array.isArray(g) && Math.hypot(g[0] - 0.45, g[1] - 1.5, g[2] - 0.85) < 0.15
          })
          if (!sawAttentionTarget) {
            throw new Error('WS /api/bioframe never reflected [0.45, 1.50, 0.85] spatial attention target')
          }
          const sawNonZeroTongue = frames.some(f => {
            const t = f.l3_organs?.tongue
            return t && (t.tongueDrop > 0.02 || t.tongueTipUp > 0.02 || t.tongueBladeArch > 0.02 || t.tongueBackRetract > 0.02)
          })
          if (!sawNonZeroTongue) {
            throw new Error('4-DOF tongue remained identically zero during Mandarin utterance')
          }
          if ((midDetail.face?.[8] ?? 0) > 0.01 || (midDetail.face?.[9] ?? 0) > 0.01) {
            throw new Error('Eyelid Authority Rule violated during live speech')
          }
          assertNoBrowserErrors(m)
          return `Full ?view=detail live session passed (${finalStats.frames}f, ${finalStats.painted} painted, 0 underruns, ${frames.length} bioframes)`
        } finally {
          await m.dispose()
        }
      } finally {
        await browser.close()
      }
    },
  },
]
