import { chromium } from 'playwright-core'
import { mkdir, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const outDir = path.join(root, 'evidence/bio-layered-v8')
await mkdir(outDir, { recursive: true })

const browser = await chromium.launch({
  executablePath: process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe',
  headless: true,
  args: ['--autoplay-policy=no-user-gesture-required', '--use-angle=d3d11'],
})

const page = await browser.newPage({ viewport: { width: 1280, height: 840 }, deviceScaleFactor: 1 })
const errors = []
page.on('pageerror', e => errors.push(String(e)))
page.on('console', msg => {
  if (msg.type() === 'error' && !msg.text().includes('favicon.ico')) errors.push(msg.text())
})

async function captureStage(name) {
  await page.evaluate(() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r))))
  const file = path.join(outDir, `${name}.png`)
  await page.locator('#stage').screenshot({ path: file })
  return `evidence/bio-layered-v8/${name}.png`
}

try {
  await page.goto('http://127.0.0.1:8767/?identity=fitted', { waitUntil: 'networkidle' })
  await page.waitForFunction(() => window.headStage?.ready === true, {}, { timeout: 90000 })

  const variants = await page.evaluate(async () => (await fetch('/variants')).json())
  if (!variants.fittedV8) throw new Error('Expected fittedV8 capability to be true: ' + JSON.stringify(variants))

  await page.evaluate(() => window.headStage.setAutomation(true))

  // 1. Capture East Asian v8 vs Legacy v6 across views
  await page.evaluate(() => window.headStage.set({ identity: 'fitted', view: 'reference', hair: true, identityColor: true, diffusion: true, normal: true }))
  await captureStage('v8-reference')

  await page.evaluate(() => window.headStage.set({ view: 'face' }))
  await captureStage('v8-face-neutral')

  await page.evaluate(() => window.headStage.set({ view: 'side' }))
  await captureStage('v8-side-profile')

  await page.evaluate(() => window.headStage.set({ identity: 'fitted-v6', view: 'face' }))
  await captureStage('v6-face-baseline')

  await page.evaluate(() => window.headStage.set({ identity: 'fitted-v6', view: 'side' }))
  await captureStage('v6-side-baseline')

  // Switch back to v8 production candidate for close-up organ & speech checks
  await page.evaluate(() => window.headStage.set({ identity: 'fitted', view: 'eyes' }))
  await page.evaluate(() => window.headStage.set({ manual: true, blink: 0, jaw: 0, gazeYaw: 0, gazePitch: 0 }))
  await captureStage('v8-eyes-open')

  await page.evaluate(() => window.headStage.set({ manual: true, blink: 0.55 }))
  await captureStage('v8-eyes-half')

  await page.evaluate(() => window.headStage.set({ manual: true, blink: 1.0 }))
  await captureStage('v8-eyes-closed')

  // Reset manual eye override and inspect speaking mouth + 4-DOF tongue on v8
  await page.evaluate(async () => {
    await window.headStage.set({ manual: false, blink: 0, jaw: 0, view: 'face' })
    // Frame around mouth close-up
    window.headStage.camera.position.set(0, -56, 205)
    window.headStage.camera.lookAt(0, -58, 12)
    window.headStage.camera.updateMatrixWorld()
    await window.headStage.sampleAt(4.0)
  })
  const sampleAt4s = await page.evaluate(() => window.headStage.snapshot())
  await captureStage('v8-mouth-sample-4s')

  // Test explicit 4-DOF lingual phoneme contrasts in mouth close-up (alveolar tipUp vs velar backRetract)
  const tongueContrast = await page.evaluate(() => {
    const hs = window.headStage
    const meta = hs.rig.expressions.metadata
    const f = new Float32Array(meta.faceChannels.length)
    f[meta.faceChannels.indexOf('jawOpen')] = 0.42
    f[meta.faceChannels.indexOf('mouthStretchLeft')] = 0.16
    f[meta.faceChannels.indexOf('mouthStretchRight')] = 0.16
    hs.rig.eyes.beginFrame()
    hs.rig.expressions.apply(f, { tongue: [0.92, 0.20, 0.0, null] }) // alveolar/retroflex tip-up (d/t/n/l/zh)
    hs.rig.normals.update({ perioral: true, midface: false, eyes: false })
    hs.render()
    return hs.rig.expressions.getStats()
  })
  await captureStage('v8-mouth-tongue-tipup')

  await page.evaluate(() => {
    const hs = window.headStage
    const meta = hs.rig.expressions.metadata
    const f = new Float32Array(meta.faceChannels.length)
    f[meta.faceChannels.indexOf('jawOpen')] = 0.40
    f[meta.faceChannels.indexOf('mouthPucker')] = 0.46
    f[meta.faceChannels.indexOf('mouthFunnel')] = 0.30
    hs.rig.eyes.beginFrame()
    hs.rig.expressions.apply(f, { tongue: [0.0, 0.08, 0.90, null] }) // velar/rounded back-retract (u/g/k/h)
    hs.rig.normals.update({ perioral: true, midface: false, eyes: false })
    hs.render()
  })
  await captureStage('v8-mouth-tongue-back')

  // Full face speaking frame on v8
  await page.evaluate(async () => {
    await window.headStage.set({ view: 'face', manual: false })
    await window.headStage.sampleAt(4.0)
  })
  await captureStage('v8-face-speaking-4s')

  // 2. Verify L3 Pupil Arousal Dilation & Scissor Visual Parity
  const bioChecks = await page.evaluate(async () => {
    const hs = window.headStage
    await hs.set({ view: 'face', manual: false, pupil: null })
    hs.rig.physiology.forEach(p => p.reset())
    for (let i = 0; i < 150; i++) {
      hs.rig.physiology.forEach(p => p.step(1 / 60, { target: [0, 0, 620], luminance: 64, arousal: 0.08, cognitiveState: 'listening' }))
    }
    const lowArousalPupil = hs.rig.physiology[0].getState().pupilDiameter

    for (let i = 0; i < 180; i++) {
      hs.rig.physiology.forEach(p => p.step(1 / 60, { target: [0, 0, 620], luminance: 64, arousal: 0.94, cognitiveState: 'thinking', restraint: 0.85 }))
    }
    const highState = hs.rig.physiology[0].getState()
    const highArousalPupil = highState.pupilDiameter

    // Visual parity check between full-frame render and scissor foveated partial render on a blink update
    hs.setAutomation(false)
    await hs.set({ view: 'face', foveated: true, multiRate: true, manual: true, blink: 0.0, jaw: 0.0 })
    hs.step(1 / 60) // prime full frame
    // Trigger L3 eye-only blink with still head -> uses partial scissor redraw!
    hs.settings.blink = 0.65
    // Manually invoke animatePose + render in live mode
    hs.step(1 / 60)
    const gl = hs.renderer.getContext()
    const w = hs.renderer.domElement.width, h = hs.renderer.domElement.height
    const partialPixels = new Uint8Array(w * h * 4)
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, partialPixels)
    const partialStats = hs.snapshot().multiRate

    // Now force a full-frame render of the exact same state and compare every pixel!
    await hs.set({ foveated: false })
    hs.step(1 / 60)
    const fullPixels = new Uint8Array(w * h * 4)
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, fullPixels)

    let maxDiff = 0, sumAbs = 0
    for (let i = 0; i < fullPixels.length; i++) {
      const d = Math.abs(fullPixels[i] - partialPixels[i])
      if (d > maxDiff) maxDiff = d
      sumAbs += d
    }
    const maeRgba255 = sumAbs / fullPixels.length

    return {
      lowArousalPupilMm: Number(lowArousalPupil.toFixed(4)),
      highArousalPupilMm: Number(highArousalPupil.toFixed(4)),
      arousalPupilDeltaMm: Number((highArousalPupil - lowArousalPupil).toFixed(4)),
      tearFilm: Number(highState.tearFilm.toFixed(4)),
      meniscusWetness: Number(highState.meniscusWetness.toFixed(4)),
      scissorParity: {
        width: w,
        height: h,
        maeRgba255: Number(maeRgba255.toFixed(5)),
        maxChannelDiff255: maxDiff,
        partialFrameRedrawAreaPct: Number(partialStats.pipeline.lastRedrawAreaPct.toFixed(2)),
      },
    }
  })

  // 3. Benchmark Unified 60 Hz Full-Frame vs Bio-Inspired Multi-Rate (15/30/60 Hz) + Scissor Redraw
  const energyBenchmark = await page.evaluate(async () => {
    const hs = window.headStage
    const gl = hs.renderer.getContext()
    const sampleData = await hs.performance.sample()
    const decoded = hs.performance.decodeFull(sampleData.packets)
    const pairAt = sec => {
      const idx = Math.min(decoded.frames.length - 1, Math.max(0, sec * 30))
      const i = Math.floor(idx), next = Math.min(i + 1, decoded.frames.length - 1)
      return {
        a: decoded.frames[i],
        b: decoded.frames[next],
        tongueA: decoded.tongues[i],
        tongueB: decoded.tongues[next],
        t: idx - i,
        seconds: sec,
        plan: sampleData.plan || decoded.plan,
      }
    }

    async function runBench(modeName, foveated, multiRate) {
      hs.setAutomation(false)
      await hs.set({ view: 'face', manual: false, foveated, multiRate })
      hs.pipeline.resetStats()
      gl.finish()

      // A) 120 frames (2.0 s @ 60 Hz) of Idle Listening (blinks, microsaccades, pupil dynamics, still head)
      const idleTimes = []
      for (let f = 0; f < 120; f++) {
        const t0 = performance.now()
        hs.step(1 / 60)
        gl.finish()
        idleTimes.push(performance.now() - t0)
      }
      const idlePipe = hs.snapshot().multiRate.pipeline

      // B) 180 frames (3.0 s @ 60 Hz) of Active Coarticulated Mandarin Speech (steady head window vs natural head)
      hs.pipeline.resetStats()
      const speechTimes = []
      let totalDirtyVerts = 0, totalNormalDirtyVerts = 0
      for (let f = 0; f < 180; f++) {
        const frame = pairAt((f / 60) % 4.2)
        const t0 = performance.now()
        // Drive pose directly via sampleAt-style live frame
        hs.settings.foveated = foveated
        hs.settings.multiRate = multiRate
        // Temporarily freeze head rotation on steady-head listening/speaking sub-test for scissor measurement, or measure real track:
        await hs.sampleAt(frame.seconds)
        gl.finish()
        speechTimes.push(performance.now() - t0)
      }

      // Also measure live multi-rate vertex savings directly on 180 frames of 60 Hz speech ticks
      let liveVertSum = 0, liveNormVertSum = 0
      hs.rig.expressions.reset()
      const faceNames = hs.rig.expressions.metadata.faceChannels
      const isOralCh = faceNames.map(n => n.startsWith('mouth') || n.startsWith('jaw'))
      const faceBuf = new Float32Array(51), held = new Float32Array(51), tBuf = new Float32Array(4)
      let prevBucket = -1
      for (let f = 0; f < 180; f++) {
        const sec = (f / 60)
        const fr = pairAt(sec)
        const bucket = multiRate ? Math.floor(sec * 30) : f
        if (bucket !== prevBucket) {
          for (let i = 0; i < 51; i++) if (!isOralCh[i]) held[i] = fr.a[i] * (1 - fr.t) + fr.b[i] * fr.t
          prevBucket = bucket
        }
        for (let i = 0; i < 51; i++) faceBuf[i] = isOralCh[i] ? (fr.a[i] * (1 - fr.t) + fr.b[i] * fr.t) : held[i]
        for (let k = 0; k < 4; k++) tBuf[k] = fr.tongueA[k] * (1 - fr.t) + fr.tongueB[k] * fr.t
        hs.rig.eyes.beginFrame()
        const mask = hs.rig.expressions.apply(faceBuf, { tongue: tBuf })
        hs.rig.eyes.apply({ blinkLeft: 0.05 * Math.sin(f * 0.1) + 0.05, blinkRight: 0.05 * Math.sin(f * 0.1) + 0.05, gazeYawLeft: 0, gazeYawRight: 0, gazePitchLeft: 0, gazePitchRight: 0 })
        hs.rig.normals.update({ perioral: (mask & 1) !== 0, midface: (mask & 2) !== 0, eyes: true })
        liveVertSum += hs.rig.expressions.getStats().lastDirtyVertices
        liveNormVertSum += hs.rig.normals.getStats().dirtyVertices ?? hs.rig.normals.getStats().vertices
      }

      const sort = a => [...a].sort((x, y) => x - y)
      const statsOf = arr => {
        const s = sort(arr)
        return {
          meanMs: Number((arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(3)),
          medianMs: Number(s[Math.floor(s.length * 0.5)].toFixed(3)),
          p95Ms: Number(s[Math.floor(s.length * 0.95)].toFixed(3)),
        }
      }
      return {
        mode: modeName,
        idleListening: {
          timing: statsOf(idleTimes),
          avgRedrawAreaPct: Number(idlePipe.avgRedrawAreaPct.toFixed(2)),
          partialFrames: idlePipe.partialFrames,
          fullFrames: idlePipe.fullFrames,
        },
        speech60Hz: {
          avgExpressionDirtyVertices: Math.round(liveVertSum / 180),
          avgNormalDirtyVertices: Math.round(liveNormVertSum / 180),
        },
      }
    }

    const fullUnified = await runBench('unified_60hz_full_redraw', false, false)
    const bioMultiRate = await runBench('bio_multirate_scissor_foveated', true, true)
    return {
      fullUnified,
      bioMultiRate,
      savings: {
        idlePixelAreaSavedPct: Number((100 - bioMultiRate.idleListening.avgRedrawAreaPct).toFixed(2)),
        idleMeanGpuSpeedupPct: Number(((1 - bioMultiRate.idleListening.timing.meanMs / fullUnified.idleListening.timing.meanMs) * 100).toFixed(2)),
        speechExpressionVertexSavedPct: Number(((1 - bioMultiRate.speech60Hz.avgExpressionDirtyVertices / Math.max(1, fullUnified.speech60Hz.avgExpressionDirtyVertices)) * 100).toFixed(2)),
        speechNormalVertexSavedPct: Number(((1 - bioMultiRate.speech60Hz.avgNormalDirtyVertices / Math.max(1, fullUnified.speech60Hz.avgNormalDirtyVertices)) * 100).toFixed(2)),
      },
    }
  })

  if (errors.length) throw new Error('Browser errors: ' + errors.join(' | '))
  if (bioChecks.arousalPupilDeltaMm < 0.35) throw new Error('Expected sympathetic arousal pupil dilation >= 0.35 mm, got ' + bioChecks.arousalPupilDeltaMm)
  if (bioChecks.scissorParity.maeRgba255 > 0.5) throw new Error('Scissor partial redraw parity drifted: ' + JSON.stringify(bioChecks.scissorParity))

  const report = {
    timestamp: new Date().toISOString(),
    passed: true,
    variants,
    sampleAt4sTongue: sampleAt4s.tongue,
    sampleAt4sPlan: sampleAt4s.performance?.plan,
    tongueContrastStats: tongueContrast,
    bioChecks,
    energyBenchmark,
    errors,
  }
  await writeFile(path.join(outDir, 'verification-report.json'), JSON.stringify(report, null, 2))
  console.log(JSON.stringify(report, null, 2))
} finally {
  await browser.close()
}
