import {
  PendingMilestoneError,
  assertNoBrowserErrors,
  bindPort8888OrPending,
  buildSyntheticBioFrame,
  createMonitoredPage,
  isPortAvailable,
  launchBrowser,
  waitAnimationFrames,
} from './e2e_common.mjs'

export const TIER2_WEB_TESTS = [
  {
    id: 'T2_F5_01',
    tier: 2,
    feature: 'F5',
    name: 'Malformed/partial BioFrame WS message ignored gracefully without pageerror',
    async run(ctx) {
      if (!ctx.probe.bioframeWsOk) {
        throw new PendingMilestoneError('WS /api/bioframe not yet deployed on :8764', 'F5')
      }
      const browser = await launchBrowser({ angle: 'd3d11' })
      try {
        const m = await createMonitoredPage(browser, { viewport: { width: 1280, height: 820 } })
        try {
          await m.page.routeWebSocket(/\/api\/bioframe(\?.*)?$/, async ws => {
            const f1 = await buildSyntheticBioFrame({ seq: 1 })
            const f2 = await buildSyntheticBioFrame({ seq: 2 })
            const badLen = await buildSyntheticBioFrame({ seq: 4, l2_face: new Array(50).fill(0.1) })
            const f5 = await buildSyntheticBioFrame({ seq: 5, l3_organs: { pupil_mm: 5.2 } })
            const badSrZero = await buildSyntheticBioFrame({ seq: 6, clock: { sample_rate: 0 } })
            const badSrStr = await buildSyntheticBioFrame({ seq: 7, clock: { sample_rate: '24000' } })
            const badAudioNeg = await buildSyntheticBioFrame({ seq: 8, clock: { audio_time_s: -0.5 } })
            ws.send(JSON.stringify(f1))
            setTimeout(() => { try { ws.send(JSON.stringify(f2)) } catch {} }, 40)
            setTimeout(() => { try { ws.send('{bad_json_truncated') } catch {} }, 80)
            setTimeout(() => { try { ws.send(JSON.stringify({ version: 'bioframe.v1', seq: 3 })) } catch {} }, 120)
            setTimeout(() => { try { ws.send(JSON.stringify(badLen)) } catch {} }, 160)
            setTimeout(() => { try { ws.send(JSON.stringify(f5)) } catch {} }, 200)
            setTimeout(() => { try { ws.send(JSON.stringify(badSrZero)) } catch {} }, 240)
            setTimeout(() => { try { ws.send(JSON.stringify(badSrStr)) } catch {} }, 280)
            setTimeout(() => { try { ws.send(JSON.stringify(badAudioNeg)) } catch {} }, 320)
          })

          await m.page.goto(`${ctx.baseUrl}/?view=detail`, { waitUntil: 'networkidle', timeout: 60000 })
          await m.page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', {}, { timeout: 60000 })
          await m.page.waitForTimeout(550)
          await waitAnimationFrames(m.page, 3)

          const detail = await m.page.evaluate(() => window.actorStudio.detail())
          if (detail?.bioframe?.seq !== 5 || detail?.bioframe?.frames !== 3) {
            throw new Error(`Invalid clock frames were not rejected by isValidBioFrame: ${JSON.stringify(detail?.bioframe)}`)
          }
          const scene = await m.page.evaluate(() => window.actorStudio.sceneStats())
          if (!scene.meshes.every(mesh => mesh.finite)) {
            throw new Error('Non-finite mesh vertices after malformed BioFrame injection')
          }
          if (m.pageErrors.length) {
            throw new Error(`Uncaught pageerror on malformed BioFrame: ${m.pageErrors.join('; ')}`)
          }
          return 'Malformed JSON, partial BioFrame, and 50-len l2_face rejected safely with 0 pageerrors'
        } finally {
          await m.dispose()
        }
      } finally {
        await browser.close()
      }
    },
  },
  {
    id: 'T2_F5_02',
    tier: 2,
    feature: 'F5',
    name: 'WS /api/bioframe drop & automatic reconnect without stalling render loop',
    async run(ctx) {
      if (!ctx.probe.bioframeWsOk) {
        throw new PendingMilestoneError('WS /api/bioframe not yet deployed on :8764', 'F5')
      }
      const browser = await launchBrowser({ angle: 'd3d11' })
      try {
        const m = await createMonitoredPage(browser, { viewport: { width: 1280, height: 820 } })
        const wsTimers = new Set()
        try {
          let connectCount = 0
          let framesOnSecondConn = 0
          await m.page.routeWebSocket(/\/api\/bioframe(\?.*)?$/, async ws => {
            connectCount++
            const connIdx = connectCount
            let seq = connIdx * 100
            const timer = setInterval(async () => {
              const frame = await buildSyntheticBioFrame({ seq: seq++ })
              try {
                ws.send(JSON.stringify(frame))
                if (connIdx >= 2) framesOnSecondConn++
              } catch {}
              if (connIdx === 1 && seq >= 105) {
                clearInterval(timer)
                wsTimers.delete(timer)
                try { ws.close({ code: 1006, reason: 'simulated drop' }) } catch {}
              }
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

          const deadline = Date.now() + 8000
          while (Date.now() < deadline && (connectCount < 2 || framesOnSecondConn < 3)) {
            await m.page.waitForTimeout(150)
          }
          if (connectCount < 2 || framesOnSecondConn < 3) {
            throw new Error(`WS /api/bioframe did not reconnect cleanly: connectCount=${connectCount}, framesOnSecond=${framesOnSecondConn}`)
          }
          await waitAnimationFrames(m.page, 3)
          if (m.pageErrors.length) {
            throw new Error(`Uncaught pageerror during WS reconnect: ${m.pageErrors.join('; ')}`)
          }
          return `WS /api/bioframe reconnected (connections=${connectCount}, resumedFrames=${framesOnSecondConn})`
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
    id: 'T2_F5_03',
    tier: 2,
    feature: 'F5',
    name: 'Rapid actor switching (portrait -> full -> detail -> portrait) mid-stream',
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

          // Rapidly click across actors mid-stream
          await m.page.locator('#wide').click()
          await m.page.locator('#closeup').click()
          await m.page.locator('#detailed').click()
          await m.page.locator('#closeup').click()

          await m.page.waitForFunction(() => document.querySelector('#closeup').getAttribute('aria-pressed') === 'true', {}, { timeout: 30000 })
          await waitAnimationFrames(m.page, 4)

          const scene = await m.page.evaluate(() => window.actorStudio.sceneStats())
          if (scene.active !== 'portrait') {
            throw new Error(`Expected final active actor "portrait", got "${scene.active}"`)
          }
          if (!scene.meshes.every(mesh => mesh.finite)) {
            throw new Error('Non-finite mesh vertices after rapid actor switches')
          }
          assertNoBrowserErrors(m)
          return 'Rapid actor switching settled on desired="portrait" with finite meshes and 0 errors'
        } finally {
          await m.dispose()
        }
      } finally {
        await browser.close()
      }
    },
  },
  {
    id: 'T2_F5_04',
    tier: 2,
    feature: 'F5',
    name: 'Manual #detail-inspector sliders locked during playback & restored on #stop',
    async run(ctx) {
      const browser = await launchBrowser({ angle: 'd3d11' })
      try {
        const m = await createMonitoredPage(browser, { viewport: { width: 1280, height: 820 } })
        try {
          await m.page.goto(`${ctx.baseUrl}/?view=detail`, { waitUntil: 'networkidle', timeout: 60000 })
          await m.page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', {}, { timeout: 60000 })
          await m.page.locator('#detail-inspector').evaluate(el => { el.open = true })

          const sliderIds = ['detail-blink', 'detail-jaw', 'detail-gaze-x', 'detail-gaze-y', 'detail-pupil']
          await m.page.locator('#sample').click()
          await m.page.waitForFunction(() => window.actorStudio.stats.seconds > 0.1, {}, { timeout: 30000 })

          const disabledDuring = await m.page.evaluate(ids => ids.map(id => ({
            id,
            disabled: document.getElementById(id)?.disabled === true,
          })), sliderIds)
          const unlockedDuring = disabledDuring.filter(x => !x.disabled).map(x => x.id)
          if (unlockedDuring.length) {
            throw new Error(`Sliders not locked during playback: ${unlockedDuring.join(', ')}`)
          }

          await m.page.locator('#stop').click()
          await waitAnimationFrames(m.page, 2)
          const enabledAfter = await m.page.evaluate(ids => ids.map(id => ({
            id,
            disabled: document.getElementById(id)?.disabled === true,
          })), sliderIds)
          const stuckAfter = enabledAfter.filter(x => x.disabled).map(x => x.id)
          if (stuckAfter.length) {
            throw new Error(`Sliders remained locked after #stop: ${stuckAfter.join(', ')}`)
          }
          assertNoBrowserErrors(m)
          return 'All 5 #detail-* sliders locked during playback and re-enabled cleanly on #stop'
        } finally {
          await m.dispose()
        }
      } finally {
        await browser.close()
      }
    },
  },
  {
    id: 'T2_F5_05',
    tier: 2,
    feature: 'F5',
    name: 'Simultaneous l3_organs blink=1.0 + l2_face blink=1.0 prevents double-blink fold-over',
    async run(ctx) {
      if (!ctx.probe.bioframeWsOk) {
        throw new PendingMilestoneError('WS /api/bioframe not yet deployed on :8764', 'F5')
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
              l2Face[8] = 1.0
              l2Face[9] = 1.0
              const frame = await buildSyntheticBioFrame({
                seq: seq++,
                l2_face: l2Face,
                l3_organs: {
                  upper_lid_l: 1.0,
                  upper_lid_r: 1.0,
                  lower_lid_l: 0.0,
                  lower_lid_r: 0.0,
                  blink_pulse: 1.0,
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
          const scene = await m.page.evaluate(() => window.actorStudio.sceneStats())
          if (!detail?.eyelids?.displayed) {
            throw new Error('Expected eyelids.displayed === true during l3_organs blink=1.0')
          }
          if ((detail.face?.[8] ?? 1) > 0.01 || (detail.face?.[9] ?? 1) > 0.01) {
            throw new Error(`Double-blink risk: l2_face eyeBlinkLeft/Right = [${detail.face?.[8]}, ${detail.face?.[9]}] not suppressed`)
          }
          if (!scene.meshes.every(mesh => mesh.finite)) {
            throw new Error('Non-finite mesh vertices during simultaneous blink=1.0')
          }
          assertNoBrowserErrors(m)
          return 'Simultaneous blink=1.0 suppressed l2_face[8..9] to 0 with finite eyelid geometry'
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
    id: 'T2_F10_01',
    tier: 2,
    feature: 'F10',
    name: ':8888 offline graceful degradation on switch to ue5-ps2 & recovery to threejs',
    async run(ctx) {
      if (!ctx.probe.ps2DomOk) {
        throw new PendingMilestoneError('#render-mode / #ps2-video not yet present in web/index.html (M3)', 'F10')
      }
      if (!(await isPortAvailable(8888, '127.0.0.1'))) {
        throw new Error('Port 8888 must be offline for T2_F10_01')
      }
      const browser = await launchBrowser({ angle: 'd3d11' })
      try {
        const m = await createMonitoredPage(browser, { viewport: { width: 1280, height: 820 } })
        try {
          await m.page.goto(`${ctx.baseUrl}/?view=detail`, { waitUntil: 'networkidle', timeout: 60000 })
          await m.page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', {}, { timeout: 60000 })

          await m.page.locator('#render-mode').selectOption('ue5-ps2')
          await m.page.waitForTimeout(1500)

          const statusText = await m.page.locator('#ps2-status').innerText().catch(() => '')
          if (!statusText.trim()) {
            throw new Error('Expected non-empty #ps2-status error/retry message when :8888 is offline')
          }
          if (m.pageErrors.length) {
            throw new Error(`Uncaught pageerror when :8888 offline: ${m.pageErrors.join('; ')}`)
          }

          await m.page.locator('#render-mode').selectOption('threejs')
          await waitAnimationFrames(m.page, 3)
          const canvasVisible = await m.page.locator('#canvas').isVisible()
          const scene = await m.page.evaluate(() => window.actorStudio.sceneStats())
          if (!canvasVisible || scene.active !== 'detail') {
            throw new Error(`Failed to restore threejs after :8888 offline: canvasVisible=${canvasVisible}, active=${scene.active}`)
          }
          return `Graceful offline degradation (#ps2-status="${statusText.trim()}") & clean threejs restore`
        } finally {
          await m.dispose()
        }
      } finally {
        await browser.close()
      }
    },
  },
  {
    id: 'T2_F10_02',
    tier: 2,
    feature: 'F10',
    name: 'Out-of-bounds click coords clamped [0,1] & rapid toggle WS/WebRTC leak check',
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

          // Rapidly toggle 5 times
          for (const targetMode of ['ue5-ps2', 'threejs', 'ue5-ps2', 'threejs', 'ue5-ps2']) {
            await m.page.locator('#render-mode').selectOption(targetMode)
            await m.page.waitForTimeout(120)
          }
          await m.page.waitForFunction(() => {
            const v = document.getElementById('ps2-video')
            return v && v.readyState >= 2 && v.videoWidth > 0
          }, {}, { timeout: 15000 })
          await m.page.waitForTimeout(400)

          if (srv.activePlayerCount > 1) {
            throw new Error(`Connection leak detected after rapid toggle: activePlayerCount=${srv.activePlayerCount}`)
          }

          // Dispatch out-of-bounds click on #ps2-video
          await m.page.locator('#ps2-video').evaluate(el => {
            const r = el.getBoundingClientRect()
            el.dispatchEvent(new MouseEvent('click', {
              bubbles: true,
              clientX: r.left - 25,
              clientY: r.bottom + 25,
            }))
          })
          await m.page.waitForTimeout(300)

          for (const entry of srv.receivedDataChannelMessages) {
            try {
              const p = JSON.parse(entry.raw)
              const u = p.u ?? p.x ?? p.data?.u
              const v = p.v ?? p.y ?? p.data?.v
              if (typeof u === 'number' && (u < 0 || u > 1)) {
                throw new Error(`Out-of-bounds u emitted over DataChannel: ${u}`)
              }
              if (typeof v === 'number' && (v < 0 || v > 1)) {
                throw new Error(`Out-of-bounds v emitted over DataChannel: ${v}`)
              }
            } catch (e) {
              if (String(e.message).startsWith('Out-of-bounds')) throw e
            }
          }
          assertNoBrowserErrors(m, { ignoreHttp: !ctx.probe.attentionApiOk })
          return `Rapid toggle settled at ${srv.activePlayerCount} active WS connection; coords clamped [0,1]`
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
    id: 'T2_F10_03',
    tier: 2,
    feature: 'F10',
    name: 'Malformed UE5->Web DataChannel payload ignored without crash or NaN telemetry',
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
            return v && v.readyState >= 2 && v.videoWidth > 0
          }, {}, { timeout: 15000 })

          await streamer.sendDataChannel('{not-valid-json')
          await streamer.sendDataChannel('')
          await streamer.sendDataChannel(JSON.stringify({ type: 'telemetry', fps: null, qp: 'NaN', rtt_ms: -1 }))
          await m.page.waitForTimeout(400)

          const uiCheck = await m.page.evaluate(() => {
            const v = document.getElementById('ps2-video')
            const tel = (document.getElementById('ps2-telemetry') || document.getElementById('ps2-status'))?.textContent || ''
            return { width: v.videoWidth, tel }
          })
          if (uiCheck.width <= 0) {
            throw new Error('Video stopped after malformed DataChannel payload')
          }
          if (/\bNaN\b|\bundefined\b/.test(uiCheck.tel)) {
            throw new Error(`Telemetry rendered NaN/undefined after malformed DC payload: "${uiCheck.tel}"`)
          }
          assertNoBrowserErrors(m)
          return 'Malformed UE5->Web DataChannel payloads safely ignored; video & telemetry healthy'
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
    id: 'T2_F10_04',
    tier: 2,
    feature: 'F10',
    name: 'Narrow 320x568 & 390x844 mobile layout checks',
    async run(ctx) {
      if (!ctx.probe.ps2DomOk) {
        throw new PendingMilestoneError('#render-mode / #ps2-video not yet present in web/index.html (M3)', 'F10')
      }
      const browser = await launchBrowser({ angle: 'd3d11' })
      try {
        const m = await createMonitoredPage(browser, {
          viewport: { width: 390, height: 844 },
          hasTouch: true,
          isMobile: true,
        })
        try {
          await m.page.goto(`${ctx.baseUrl}/?view=detail`, { waitUntil: 'networkidle', timeout: 60000 })
          await m.page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', {}, { timeout: 60000 })

          const overflow390 = await m.page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1)
          if (overflow390) {
            throw new Error('Horizontal overflow detected at 390x844')
          }

          await m.page.setViewportSize({ width: 320, height: 568 })
          await waitAnimationFrames(m.page, 2)
          const narrowMetrics = await m.page.evaluate(() => {
            const rm = document.getElementById('render-mode')?.getBoundingClientRect()
            const st = document.getElementById('stage')?.getBoundingClientRect()
            return {
              scrollWidth: document.documentElement.scrollWidth,
              innerWidth: window.innerWidth,
              renderModeBox: rm ? { w: rm.width, h: rm.height } : null,
              stageBox: st ? { w: st.width, h: st.height } : null,
            }
          })
          if (!narrowMetrics.renderModeBox || narrowMetrics.renderModeBox.w <= 0 || narrowMetrics.stageBox.w <= 0) {
            throw new Error(`Controls collapsed at 320x568: ${JSON.stringify(narrowMetrics)}`)
          }
          assertNoBrowserErrors(m)
          return `390x844 zero-overflow & 320x568 usable (scrollWidth=${narrowMetrics.scrollWidth}px)`
        } finally {
          await m.dispose()
        }
      } finally {
        await browser.close()
      }
    },
  },
  {
    id: 'T2_F10_05',
    tier: 2,
    feature: 'F10',
    name: 'ICE failure recovery back to threejs without uncaught errors',
    async run(ctx) {
      if (!ctx.probe.ps2DomOk) {
        throw new PendingMilestoneError('#render-mode / #ps2-video not yet present in web/index.html (M3)', 'F10')
      }
      const browser = await launchBrowser({ angle: 'd3d11' })
      const srv = await bindPort8888OrPending(true) // simulateIceFailure = true
      let streamer = null
      try {
        streamer = await srv.startWebRtcStreamer({ browser })
        const m = await createMonitoredPage(browser, { viewport: { width: 1280, height: 820 } })
        try {
          await m.page.goto(`${ctx.baseUrl}/?view=detail`, { waitUntil: 'networkidle', timeout: 60000 })
          await m.page.waitForFunction(() => window.actorStudio?.stats?.state === 'ready', {}, { timeout: 60000 })

          await m.page.locator('#render-mode').selectOption('ue5-ps2')
          await m.page.waitForTimeout(3500)

          const statusText = await m.page.locator('#ps2-status').innerText().catch(() => '')
          const videoWidth = await m.page.evaluate(() => document.getElementById('ps2-video')?.videoWidth || 0)
          if (videoWidth > 0) {
            throw new Error('Expected videoWidth === 0 under simulated ICE failure')
          }
          if (!statusText.trim()) {
            throw new Error('Expected #ps2-status to report status during ICE failure')
          }
          if (m.pageErrors.length) {
            throw new Error(`Uncaught pageerror during ICE failure: ${m.pageErrors.join('; ')}`)
          }

          await m.page.locator('#render-mode').selectOption('threejs')
          await waitAnimationFrames(m.page, 3)
          const canvasVisible = await m.page.locator('#canvas').isVisible()
          const scene = await m.page.evaluate(() => window.actorStudio.sceneStats())
          if (!canvasVisible || scene.active !== 'detail') {
            throw new Error('Failed to recover threejs after ICE failure')
          }
          return `ICE failure handled cleanly (#ps2-status="${statusText.trim()}") & restored threejs`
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
