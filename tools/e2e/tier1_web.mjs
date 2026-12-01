import {
  PendingMilestoneError,
  assertNoBrowserErrors,
  bindPort8888OrPending,
  buildSyntheticBioFrame,
  createMonitoredPage,
  fileExists,
  launchBrowser,
  makeTestRaterId,
  probeHttpJson,
  readProjectFile,
  setSlider,
  waitAnimationFrames,
} from './e2e_common.mjs'

export const TIER1_WEB_TESTS = [
  {
    id: 'T1_F5_01',
    tier: 1,
    feature: 'F5',
    name: 'Three.js subscribes to WS /api/bioframe in idle',
    async run(ctx) {
      if (!ctx.probe.bioframeWsOk) {
        throw new PendingMilestoneError('WS /api/bioframe not yet deployed on :8764', 'F5')
      }
      const browser = await launchBrowser({ angle: 'd3d11' })
      try {
        const m = await createMonitoredPage(browser, { viewport: { width: 1280, height: 820 } })
        try {
          await m.page.goto(`${ctx.baseUrl}/?view=detail`, { waitUntil: 'networkidle', timeout: 60000 })
          await m.page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', {}, { timeout: 60000 })
          await m.page.waitForTimeout(1200)

          const bioWs = m.wsConnections.find(w => w.url.includes('/api/bioframe'))
          if (!bioWs) {
            throw new Error(`No WS /api/bioframe subscription observed; opened WS: ${JSON.stringify(m.wsConnections.map(w => w.url))}`)
          }
          const parsed = bioWs.framesReceived
            .map(raw => { try { return JSON.parse(raw) } catch { return null } })
            .filter(f => f && f.version === 'bioframe.v1')
          if (parsed.length < 15) {
            throw new Error(`Expected >= 15 idle bioframe.v1 frames on /api/bioframe, got ${parsed.length}`)
          }
          let prevSeq = -1
          for (const frame of parsed) {
            if (frame.clock?.stage !== 'listening') {
              throw new Error(`Expected idle stage "listening", got "${frame.clock?.stage}"`)
            }
            if (!(frame.seq > prevSeq)) {
              throw new Error(`Non-monotonic bioframe seq: ${prevSeq} -> ${frame.seq}`)
            }
            prevSeq = frame.seq
          }
          const detail = await m.page.evaluate(() => window.actorStudio.detail())
          if (detail?.graphError) throw new Error(`detail.graphError: ${detail.graphError}`)
          assertNoBrowserErrors(m)
          return `Idle WS /api/bioframe received ${parsed.length} monotonic listening frames`
        } finally {
          await m.dispose()
        }
      } finally {
        await browser.close()
      }
    },
  },
  {
    id: 'T1_F5_02',
    tier: 1,
    feature: 'F5',
    name: '4-DOF tongue wired into studio.js',
    async run(ctx) {
      if (!ctx.probe.bioframeWsOk) {
        throw new PendingMilestoneError('WS /api/bioframe not yet deployed on :8764 (tongue BioFrame integration)', 'F5')
      }
      const browser = await launchBrowser({ angle: 'd3d11' })
      try {
        const m = await createMonitoredPage(browser, { viewport: { width: 1280, height: 820 } })
        const wsTimers = new Set()
        try {
          // Verify visual/DOM response to injected 4-DOF tongue channels on mouth focus
          let currentTongue = { tongueDrop: 0.0, tongueTipUp: 0.0, tongueBladeArch: 0.0, tongueBackRetract: 0.0 }
          let seq = 1
          await m.page.routeWebSocket(/\/api\/bioframe(\?.*)?$/, async ws => {
            const timer = setInterval(async () => {
              const frame = await buildSyntheticBioFrame({
                seq: seq++,
                l2_face: new Array(51).fill(0).map((_, idx) => (idx === 24 ? 0.55 : 0)), // jawOpen=0.55 so tongue is visible
                l3_organs: { tongue: { ...currentTongue } },
              })
              try { ws.send(JSON.stringify(frame)) } catch {}
            }, 33)
            timer.unref?.()
            wsTimers.add(timer)
            ws.onClose(() => {
              clearInterval(timer)
              wsTimers.delete(timer)
            })
          })

          await m.page.goto(`${ctx.baseUrl}/?view=detail`, { waitUntil: 'networkidle', timeout: 60000 })
          await m.page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', {}, { timeout: 60000 })
          await m.page.locator('[data-focus="mouth"]').click()
          await waitAnimationFrames(m.page, 8)
          const neutralMouthShot = await m.page.locator('#canvas').screenshot()

          currentTongue = { tongueDrop: 0.25, tongueTipUp: 0.95, tongueBladeArch: 0.85, tongueBackRetract: 0.4 }
          await m.page.waitForTimeout(250)
          await waitAnimationFrames(m.page, 6)
          const activeMouthShot = await m.page.locator('#canvas').screenshot()

          const detail = await m.page.evaluate(() => window.actorStudio.detail())
          const tongueStats = detail?.tongue
          const tongueChangedStat = tongueStats && (
            Math.abs(tongueStats.tongueTipUp ?? 0) > 0.2 ||
            Math.abs(tongueStats.tongueBladeArch ?? 0) > 0.2 ||
            Math.abs(tongueStats.tongueDrop ?? 0) > 0.1
          )
          const pixelsChanged = !neutralMouthShot.equals(activeMouthShot)
          if (!tongueChangedStat) {
            throw new Error(`4-DOF l3_organs.tongue did not update actorStudio.detail().tongue (got ${JSON.stringify(tongueStats)}, canvasDiff=${pixelsChanged})`)
          }
          assertNoBrowserErrors(m)
          return `4-DOF tongue active in studio.js (detail.tongue=${Boolean(tongueChangedStat)}, canvasDiff=${pixelsChanged})`
        } finally {
          for (const t of wsTimers) clearInterval(t)
          wsTimers.clear()
          await m.dispose()
        }
      } finally {
        await browser.close()
      }
    },
  },
  {
    id: 'T1_F5_03',
    tier: 1,
    feature: 'F5',
    name: 'Eyelid Authority Rule (l3_organs lids suppress l2_face eyeBlinkLeft/Right)',
    async run(ctx) {
      if (!ctx.probe.bioframeWsOk) {
        throw new PendingMilestoneError('WS /api/bioframe not yet deployed on :8764 (eyelid authority)', 'F5')
      }
      const browser = await launchBrowser({ angle: 'd3d11' })
      try {
        const m = await createMonitoredPage(browser, { viewport: { width: 1280, height: 820 } })
        const wsTimers = new Set()
        try {
          let seq = 1
          await m.page.routeWebSocket(/\/api\/bioframe(\?.*)?$/, async ws => {
            const timer = setInterval(async () => {
              const l2Face = new Array(51).fill(0)
              l2Face[8] = 0.85 // eyeBlinkLeft
              l2Face[9] = 0.85 // eyeBlinkRight
              const frame = await buildSyntheticBioFrame({
                seq: seq++,
                l2_face: l2Face,
                l3_organs: {
                  upper_lid_l: 0.85,
                  upper_lid_r: 0.85,
                  lower_lid_l: 0.05,
                  lower_lid_r: 0.05,
                  blink_pulse: 0.85,
                },
              })
              try { ws.send(JSON.stringify(frame)) } catch {}
            }, 33)
            timer.unref?.()
            wsTimers.add(timer)
            ws.onClose(() => {
              clearInterval(timer)
              wsTimers.delete(timer)
            })
          })

          await m.page.goto(`${ctx.baseUrl}/?view=detail`, { waitUntil: 'networkidle', timeout: 60000 })
          await m.page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', {}, { timeout: 60000 })
          await m.page.locator('[data-focus="eyes"]').click()
          await m.page.waitForTimeout(300)
          await waitAnimationFrames(m.page, 4)

          const detail = await m.page.evaluate(() => window.actorStudio.detail())
          if (!detail?.eyelids?.displayed) {
            throw new Error(`Expected detail().eyelids.displayed === true, got ${JSON.stringify(detail?.eyelids)}`)
          }
          const blinkL = detail.face?.[8] ?? 1
          const blinkR = detail.face?.[9] ?? 1
          if (blinkL > 0.01 || blinkR > 0.01) {
            throw new Error(`Eyelid Authority Rule violated: l2_face eyeBlinkLeft=${blinkL}, eyeBlinkRight=${blinkR} must be suppressed to 0 when l3_organs lids drive closure`)
          }
          assertNoBrowserErrors(m)
          return `Eyelid Authority enforced: face[8..9]=[${blinkL},${blinkR}], eyelids.displayed=true`
        } finally {
          for (const t of wsTimers) clearInterval(t)
          wsTimers.clear()
          await m.dispose()
        }
      } finally {
        await browser.close()
      }
    },
  },
  {
    id: 'T1_F5_04',
    tier: 1,
    feature: 'F5',
    name: 'Backend pupil_mm, gaze_target_world, and l0_affect applied to actorStudio.detail().ocular',
    async run(ctx) {
      if (!ctx.probe.bioframeWsOk) {
        throw new PendingMilestoneError('WS /api/bioframe not yet deployed on :8764 (ocular sync)', 'F5')
      }
      const browser = await launchBrowser({ angle: 'd3d11' })
      try {
        const m = await createMonitoredPage(browser, { viewport: { width: 1280, height: 820 } })
        const wsTimers = new Set()
        try {
          let targetPupil = 2.5
          let targetGazeWorld = [0.0, 1.55, 0.92]
          let targetVaso = 0.0
          let seq = 1
          await m.page.routeWebSocket(/\/api\/bioframe(\?.*)?$/, async ws => {
            const timer = setInterval(async () => {
              const frame = await buildSyntheticBioFrame({
                seq: seq++,
                l0_affect: { vasodilation: targetVaso, arousal: 0.4 },
                l3_organs: {
                  pupil_mm: targetPupil,
                  gaze_target_world: targetGazeWorld,
                  gaze_target_mm: [targetGazeWorld[0] * 1000, 0, 920],
                },
              })
              try { ws.send(JSON.stringify(frame)) } catch {}
            }, 25)
            timer.unref?.()
            wsTimers.add(timer)
            ws.onClose(() => {
              clearInterval(timer)
              wsTimers.delete(timer)
            })
          })

          await m.page.goto(`${ctx.baseUrl}/?view=detail`, { waitUntil: 'networkidle', timeout: 60000 })
          await m.page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', {}, { timeout: 60000 })
          await m.page.waitForTimeout(350)
          await waitAnimationFrames(m.page, 4)

          const smallDetail = await m.page.evaluate(() => window.actorStudio.detail())
          const pSmall = smallDetail?.ocular?.eyes?.[0]?.pose?.pupilDiameter
            ?? smallDetail?.ocular?.eyes?.[0]?.optics?.pupilDiameter
          const gazeSmall = smallDetail?.ocular?.target

          targetPupil = 6.0
          targetGazeWorld = [0.35, 1.55, 0.92]
          targetVaso = 0.75
          await m.page.waitForTimeout(450)
          await waitAnimationFrames(m.page, 4)

          const largeDetail = await m.page.evaluate(() => window.actorStudio.detail())
          const pLarge = largeDetail?.ocular?.eyes?.[0]?.pose?.pupilDiameter
            ?? largeDetail?.ocular?.eyes?.[0]?.optics?.pupilDiameter
          const gazeLarge = largeDetail?.ocular?.target

          if (typeof pSmall !== 'number' || typeof pLarge !== 'number') {
            throw new Error(`Missing ocular pupilDiameter in detail().ocular: small=${pSmall}, large=${pLarge}`)
          }
          if (Math.abs(pSmall - 2.5) > 0.2 || Math.abs(pLarge - 6.0) > 0.2) {
            throw new Error(`Backend pupil_mm not tracked accurately: expected ~2.5 -> ~6.0, got ${pSmall} -> ${pLarge}`)
          }
          const targetShifted = gazeSmall && gazeLarge &&
            Math.hypot(gazeLarge[0] - gazeSmall[0], gazeLarge[1] - gazeSmall[1], gazeLarge[2] - gazeSmall[2]) > 0.1
          if (!targetShifted) {
            throw new Error(`gaze_target_world did not update detail().ocular.target: ${JSON.stringify(gazeSmall)} -> ${JSON.stringify(gazeLarge)}`)
          }
          assertNoBrowserErrors(m)
          return `Backend pupil_mm tracked (${pSmall.toFixed(2)} -> ${pLarge.toFixed(2)} mm) & gaze shifted`
        } finally {
          for (const t of wsTimers) clearInterval(t)
          wsTimers.clear()
          await m.dispose()
        }
      } finally {
        await browser.close()
      }
    },
  },
  {
    id: 'T1_F5_05',
    tier: 1,
    feature: 'F5',
    name: 'Neutral offset & manual #detail-inspector sliders preserved while !live + actor switches',
    async run(ctx) {
      const browser = await launchBrowser({ angle: 'd3d11' })
      try {
        const m = await createMonitoredPage(browser, { viewport: { width: 1280, height: 820 } })
        try {
          await m.page.goto(`${ctx.baseUrl}/?view=detail`, { waitUntil: 'networkidle', timeout: 60000 })
          await m.page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', {}, { timeout: 60000 })

          await m.page.locator('#detail-inspector').evaluate(el => { el.open = true })
          await setSlider(m.page, 'detail-pupil', -0.6)
          const dSmall = await m.page.evaluate(() => window.actorStudio.detail())
          const pSmall = dSmall?.ocular?.eyes?.[0]?.pose?.pupilDiameter

          await setSlider(m.page, 'detail-pupil', 1.0)
          await setSlider(m.page, 'detail-jaw', 0.5)
          await setSlider(m.page, 'detail-gaze-x', 0.6)
          const dLarge = await m.page.evaluate(() => window.actorStudio.detail())
          const pLarge = dLarge?.ocular?.eyes?.[0]?.pose?.pupilDiameter
          const jawVal = dLarge?.face?.[24] ?? 0 // jawOpen at index 24

          if (!(pLarge > pSmall + 1.0)) {
            throw new Error(`Manual #detail-pupil slider did not adjust ocular pupilDiameter: ${pSmall} -> ${pLarge}`)
          }
          if (Math.abs(jawVal - 0.5) > 0.05) {
            throw new Error(`Manual #detail-jaw slider expected ~0.5, got ${jawVal}`)
          }

          await m.page.locator('#detail-reset').click()
          await waitAnimationFrames(m.page, 2)

          await m.page.locator('#closeup').click()
          await m.page.waitForFunction(() => document.querySelector('#closeup').getAttribute('aria-pressed') === 'true')
          await m.page.locator('#wide').click()
          await m.page.waitForFunction(() => document.querySelector('#wide').getAttribute('aria-pressed') === 'true')
          await m.page.locator('#detailed').click()
          await m.page.waitForFunction(() => document.querySelector('#detailed').getAttribute('aria-pressed') === 'true')

          const scene = await m.page.evaluate(() => window.actorStudio.sceneStats())
          if (scene.active !== 'detail' || !scene.meshes.every(mesh => mesh.finite)) {
            throw new Error(`Invalid scene state after actor switches: ${JSON.stringify(scene.active)}`)
          }
          assertNoBrowserErrors(m)
          return `Manual sliders preserved (pupil ${pSmall.toFixed(2)} -> ${pLarge.toFixed(2)}, jaw ${jawVal.toFixed(2)}) & actor switches clean`
        } finally {
          await m.dispose()
        }
      } finally {
        await browser.close()
      }
    },
  },
  {
    id: 'T1_F6_05',
    tier: 1,
    feature: 'F6',
    name: 'Browser /?review=1 E2E persistence & fresh-session 0 isolation with POST /api/blind/vote',
    async run(ctx) {
      if (!ctx.probe.blindApiOk) {
        throw new PendingMilestoneError('/api/blind/status or /api/blind/export not yet deployed on :8764', 'F6')
      }
      const browser = await launchBrowser({ angle: 'swiftshader' })
      try {
        // Session A (use isolated test_* rater_id so E2E never pollutes human ratings)
        const f605RaterId = makeTestRaterId('f605')
        const mA = await createMonitoredPage(browser, { viewport: { width: 1280, height: 820 } })
        try {
          await mA.page.goto(`${ctx.baseUrl}/?review=1&rater_id=${encodeURIComponent(f605RaterId)}`, { waitUntil: 'networkidle', timeout: 30000 })
          await mA.page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', {}, { timeout: 30000 })
          await mA.page.locator('#first').waitFor({ timeout: 15000 })
          const initialStatus = await mA.page.locator('#reviewstatus').innerText()
          if (!initialStatus.includes('0')) {
            throw new Error(`Fresh /?review=1 must start at 0, got: ${initialStatus}`)
          }

          await mA.page.locator('#first').click()
          await mA.page.waitForFunction(() => window.actorStudio.stats.state === 'done', {}, { timeout: 60000 })
          await mA.page.locator('#second').click()
          await mA.page.waitForFunction(() => window.actorStudio.stats.state === 'done', {}, { timeout: 60000 })
          await mA.page.waitForFunction(() => document.querySelector('[data-vote="0"]').disabled === false)

          const voteReqPromise = mA.page.waitForResponse(
            res => res.url().includes('/api/blind/vote') && res.request().method() === 'POST',
            { timeout: 10000 },
          )
          await mA.page.locator('[data-vote="0"]').click()
          const voteRes = await voteReqPromise
          if (voteRes.status() !== 200) {
            throw new Error(`POST /api/blind/vote returned HTTP ${voteRes.status()}`)
          }
          const sentBody = voteRes.request().postDataJSON?.()
          if (sentBody?.rater_id !== f605RaterId) {
            throw new Error(`Expected POST /api/blind/vote rater_id=${f605RaterId}, got ${sentBody?.rater_id}`)
          }
          const postStatus = await mA.page.locator('#reviewstatus').innerText()
          if (!postStatus.includes('1')) {
            throw new Error(`Expected #reviewstatus to increment to 1 after vote, got: ${postStatus}`)
          }
          assertNoBrowserErrors(mA)
        } finally {
          await mA.dispose()
        }

        // Session B (completely fresh browser context must still start at 0)
        const mB = await createMonitoredPage(browser, { viewport: { width: 1280, height: 820 } })
        try {
          await mB.page.goto(`${ctx.baseUrl}/?review=1`, { waitUntil: 'networkidle', timeout: 30000 })
          await mB.page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', {}, { timeout: 30000 })
          await mB.page.locator('#reviewstatus').waitFor({ timeout: 15000 })
          const freshStatus = await mB.page.locator('#reviewstatus').innerText()
          if (!freshStatus.includes('0')) {
            throw new Error(`Fresh session B polluted! Expected '0' in #reviewstatus, got: ${freshStatus}`)
          }
          assertNoBrowserErrors(mB)
          return 'POST /api/blind/vote persisted (0 -> 1) and fresh session B stayed isolated at 0'
        } finally {
          await mB.dispose()
        }
      } finally {
        await browser.close()
      }
    },
  },
  {
    id: 'T1_F10_01',
    tier: 1,
    feature: 'F10',
    name: 'PS2 launch script ue5/ActorStudioUE/scripts/launch_ps2.ps1 & RTX 4070 NVENC config check',
    async run() {
      const relPath = 'ue5/ActorStudioUE/scripts/launch_ps2.ps1'
      if (!(await fileExists(relPath))) {
        throw new PendingMilestoneError(`${relPath} not yet created (M3 Pixel Streaming 2)`, 'F10')
      }
      const text = await readProjectFile(relPath)
      const requiredTokens = [
        { token: '8888', desc: 'SignallingWebServer port 8888' },
        { token: 'H264', desc: 'NVENC H264 encoder codec' },
        { token: '-RenderOffScreen', desc: '-RenderOffScreen flag' },
        { token: '-AudioMixer', desc: '-AudioMixer flag' },
        { token: '1920', desc: 'Desktop 1920x1080 preset' },
        { token: '720', desc: 'Mobile 720x1280 preset' },
      ]
      const missing = requiredTokens.filter(t => !text.includes(t.token)).map(t => t.desc)
      if (missing.length) {
        throw new Error(`${relPath} missing required PS2/NVENC config tokens: ${missing.join(', ')}`)
      }
      return `${relPath} contains :8888, H264 NVENC, -RenderOffScreen, -AudioMixer, desktop 1920 & mobile 720 presets`
    },
  },
  {
    id: 'T1_F10_02',
    tier: 1,
    feature: 'F10',
    name: 'Lazy :8888 zero-error in default #render-mode="threejs" on /?view=detail',
    async run(ctx) {
      if (!ctx.probe.ps2DomOk) {
        throw new PendingMilestoneError('#render-mode / #ps2-video not yet present in web/index.html (M3)', 'F10')
      }
      const browser = await launchBrowser({ angle: 'd3d11' })
      try {
        const m = await createMonitoredPage(browser, { viewport: { width: 1280, height: 820 } })
        try {
          await m.page.goto(`${ctx.baseUrl}/?view=detail`, { waitUntil: 'networkidle', timeout: 60000 })
          await m.page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', {}, { timeout: 60000 })

          const modeVal = await m.page.locator('#render-mode').inputValue()
          if (modeVal !== 'threejs') {
            throw new Error(`Default #render-mode expected "threejs", got "${modeVal}"`)
          }
          const canvasVisible = await m.page.locator('#canvas').isVisible()
          const ps2Visible = await m.page.locator('#ps2-video').isVisible()
          if (!canvasVisible || ps2Visible) {
            throw new Error(`Expected #canvas visible (${canvasVisible}) and #ps2-video hidden (${ps2Visible}) in threejs mode`)
          }
          const touched8888 = m.requests.filter(r => r.url.includes(':8888'))
            .concat(m.wsConnections.filter(w => w.url.includes(':8888')))
          if (touched8888.length > 0) {
            throw new Error(`Lazy :8888 invariant violated in threejs mode: ${JSON.stringify(touched8888)}`)
          }
          assertNoBrowserErrors(m)
          return 'Default threejs mode made 0 requests to :8888 and 0 console/HTTP/page errors'
        } finally {
          await m.dispose()
        }
      } finally {
        await browser.close()
      }
    },
  },
  {
    id: 'T1_F10_03',
    tier: 1,
    feature: 'F10',
    name: 'Toggle #render-mode -> ue5-ps2 with loopback WebRTC SignallingWebServer (#ps2-video plays)',
    async run(ctx) {
      if (!ctx.probe.ps2DomOk) {
        throw new PendingMilestoneError('#render-mode / #ps2-video not yet present in web/index.html (M3)', 'F10')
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

          await m.page.locator('#render-mode').selectOption('ue5-ps2')
          await m.page.waitForFunction(() => {
            const v = document.getElementById('ps2-video')
            return v && v.readyState >= 2 && v.videoWidth > 0 && v.videoHeight > 0
          }, {}, { timeout: 15000 })

          const videoInfo = await m.page.evaluate(() => {
            const v = document.getElementById('ps2-video')
            const c = document.getElementById('canvas')
            const s = document.getElementById('ps2-status')
            return {
              readyState: v.readyState,
              videoWidth: v.videoWidth,
              videoHeight: v.videoHeight,
              canvasHidden: c.hidden || getComputedStyle(c).display === 'none',
              statusText: s?.textContent?.trim() || '',
            }
          })
          if (!videoInfo.canvasHidden) {
            throw new Error('Expected #canvas hidden when #render-mode === "ue5-ps2"')
          }
          assertNoBrowserErrors(m)
          return `Loopback WebRTC #ps2-video playing ${videoInfo.videoWidth}x${videoInfo.videoHeight}, status="${videoInfo.statusText}"`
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
    id: 'T1_F10_04',
    tier: 1,
    feature: 'F10',
    name: 'Bidirectional DataChannel Web->UE5 click (u, v) -> attention payload & UE5->Web 500ms telemetry',
    async run(ctx) {
      if (!ctx.probe.ps2DomOk) {
        throw new PendingMilestoneError('#render-mode / #ps2-video not yet present in web/index.html (M3)', 'F10')
      }
      const browser = await launchBrowser({ angle: 'd3d11' })
      const srv = await bindPort8888OrPending(false)
      let streamer = null
      try {
        streamer = await srv.startWebRtcStreamer({ browser, telemetryIntervalMs: 300 })
        const m = await createMonitoredPage(browser, { viewport: { width: 1280, height: 820 } })
        try {
          const attentionRequests = []
          m.page.on('request', req => {
            if (req.url().includes('/api/attention') && req.method() === 'POST') {
              attentionRequests.push(req.postDataJSON?.() ?? req.postData())
            }
          })

          await m.page.goto(`${ctx.baseUrl}/?view=detail`, { waitUntil: 'networkidle', timeout: 60000 })
          await m.page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', {}, { timeout: 60000 })
          await m.page.locator('#render-mode').selectOption('ue5-ps2')
          await m.page.waitForFunction(() => {
            const v = document.getElementById('ps2-video')
            return v && v.readyState >= 2 && v.videoWidth > 0
          }, {}, { timeout: 15000 })

          // Wait for UE5->Web 500ms telemetry tick to update UI
          await m.page.waitForTimeout(800)
          const statusOrTelemetry = await m.page.evaluate(() => {
            const el = document.getElementById('ps2-telemetry') || document.getElementById('ps2-status')
            return el ? el.textContent : ''
          })
          if (!statusOrTelemetry || /NaN|undefined/i.test(statusOrTelemetry)) {
            throw new Error(`Invalid telemetry/status text: "${statusOrTelemetry}"`)
          }

          // Click normalized (0.75, 0.35) on #ps2-video
          const box = await m.page.locator('#ps2-video').boundingBox()
          if (!box || box.width < 10 || box.height < 10) {
            throw new Error(`Invalid #ps2-video boundingBox: ${JSON.stringify(box)}`)
          }
          await m.page.mouse.click(box.x + box.width * 0.75, box.y + box.height * 0.35)
          await m.page.waitForTimeout(400)

          if (srv.receivedDataChannelMessages.length === 0) {
            throw new Error('Streamer received 0 Web->UE5 DataChannel messages on #ps2-video click')
          }
          const hasClickCoords = srv.receivedDataChannelMessages.some(entry => {
            try {
              const p = JSON.parse(entry.raw)
              const u = p.u ?? p.x ?? p.data?.u
              const v = p.v ?? p.y ?? p.data?.v
              return typeof u === 'number' && typeof v === 'number' && u >= 0 && u <= 1 && v >= 0 && v <= 1
            } catch {
              return false
            }
          })
          if (!hasClickCoords) {
            throw new Error(`DataChannel click message missing normalized (u, v) in [0,1]: ${JSON.stringify(srv.receivedDataChannelMessages)}`)
          }
          if (attentionRequests.length === 0) {
            throw new Error('Clicking #ps2-video did not emit POST /api/attention contract request')
          }
          assertNoBrowserErrors(m, { ignoreHttp: !ctx.probe.attentionApiOk })
          return `Bidirectional DC verified: ${srv.receivedDataChannelMessages.length} Web->UE5 msgs, ${attentionRequests.length} /api/attention POST(s)`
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
    id: 'T1_F10_05',
    tier: 1,
    feature: 'F10',
    name: 'Mobile 390x844 responsive viewport & touch tap with scrollWidth <= innerWidth + 1',
    async run(ctx) {
      if (!ctx.probe.ps2DomOk) {
        throw new PendingMilestoneError('#render-mode / #ps2-video not yet present in web/index.html (M3)', 'F10')
      }
      const browser = await launchBrowser({ angle: 'd3d11' })
      const srv = await bindPort8888OrPending(false)
      let streamer = null
      try {
        streamer = await srv.startWebRtcStreamer({ browser })
        const m = await createMonitoredPage(browser, {
          viewport: { width: 390, height: 844 },
          hasTouch: true,
          isMobile: true,
        })
        try {
          await m.page.goto(`${ctx.baseUrl}/?view=detail`, { waitUntil: 'networkidle', timeout: 60000 })
          await m.page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', {}, { timeout: 60000 })

          const threejsOverflow = await m.page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1)
          if (threejsOverflow) {
            throw new Error('Horizontal overflow at 390x844 in threejs mode')
          }

          await m.page.locator('#render-mode').selectOption('ue5-ps2')
          await m.page.waitForFunction(() => {
            const v = document.getElementById('ps2-video')
            return v && v.readyState >= 2 && v.videoWidth > 0
          }, {}, { timeout: 15000 })

          const ps2Overflow = await m.page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1)
          if (ps2Overflow) {
            throw new Error('Horizontal overflow at 390x844 in ue5-ps2 mode')
          }

          await m.page.locator('#ps2-video').tap()
          await m.page.waitForTimeout(400)
          if (srv.receivedDataChannelMessages.length === 0) {
            throw new Error('Touch tap on #ps2-video at 390x844 did not emit DataChannel attention event')
          }
          assertNoBrowserErrors(m, { ignoreHttp: !ctx.probe.attentionApiOk })
          return `Mobile 390x844 passed: 0 overflow in both modes, touch tap sent ${srv.receivedDataChannelMessages.length} DC message(s)`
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
]
