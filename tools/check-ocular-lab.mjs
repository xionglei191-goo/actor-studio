import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { build } from 'esbuild'
import { chromium } from 'playwright-core'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const evidence = path.join(root, '.cache', 'ocular-lab')
const url = process.env.EYE_LAB_URL || 'http://127.0.0.1:8764/web/eye-lab.html'
const hash = bytes => createHash('sha256').update(bytes).digest('hex')
const report = {
  url, startedAt: new Date().toISOString(), viewport: { width: 1280, height: 840 },
  checks: [], failures: [], console: [], pageErrors: [], failedRequests: [], httpErrors: [], images: {},
}
const browser = await chromium.launch({
  executablePath: process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe',
  headless: true, args: ['--use-angle=d3d11'],
})
const page = await browser.newPage({ viewport: report.viewport, deviceScaleFactor: 1 })
page.on('pageerror', error => report.pageErrors.push(String(error)))
page.on('console', message => {
  if (!['warning', 'error'].includes(message.type())) return
  const same = report.console.find(item => item.message === message.text())
  if (same) same.count++
  else report.console.push({ type: message.type(), message: message.text(), location: message.location(), count: 1 })
})
page.on('response', response => {
  if (response.status() >= 400) report.httpErrors.push({ url: response.url(), status: response.status() })
})
page.on('requestfailed', request => report.failedRequests.push({ url: request.url(), error: request.failure()?.errorText }))

function check(name, result) {
  report.checks.push({ name, pass: Boolean(result) })
  if (!result) report.failures.push(name)
}
const set = settings => page.evaluate(values => window.eyeLab.set(values), settings)
const step = (duration, repeats = 1) => page.evaluate(([dt, count]) => {
  let snapshot
  for (let i = 0; i < count; i++) snapshot = window.eyeLab.step(dt)
  return snapshot
}, [duration, repeats])

function sameGazeAndTime(a, b) {
  return a.time === b.time && a.yaw === b.yaw && a.pitch === b.pitch
}

async function frameTimes(view) {
  await set({ view, paused: false, photo: false, manual: true, pupil: 3.4, blink: 0 })
  return page.evaluate(() => {
    const lab = window.eyeLab, gl = lab.renderer.getContext()
    for (let i = 0; i < 4; i++) lab.step(1 / 60)
    gl.finish()
    const ms = []
    for (let i = 0; i < 24; i++) {
      const start = performance.now()
      lab.step(1 / 60)
      gl.finish()
      ms.push(performance.now() - start)
    }
    ms.sort((a, b) => a - b)
    return { count: ms.length, medianMs: (ms[11] + ms[12]) / 2, p90Ms: ms[21], maximumMs: ms.at(-1) }
  })
}

async function capture(id) {
  const data = await page.evaluate(() => document.querySelector('#canvas').toDataURL('image/png').split(',')[1])
  const bytes = Buffer.from(data, 'base64')
  const file = 'ocular-' + id + '.png'
  await writeFile(path.join(evidence, file), bytes)
  report.images[id] = { file, sha256: hash(bytes), bytes: bytes.length }
}

// Measure what was painted, separately from the aperture passed to the shader.
// Scan five rows through the projected iris axis and take the median contiguous
// dark run. Skip specular highlights by sampling off the geometric centre too.
async function aperture() {
  return page.evaluate(() => {
    const lab = window.eyeLab, eye = lab.eyes.find(item => item.holder.visible)
    const src = lab.renderer.domElement
    const copy = document.createElement('canvas')
    copy.width = src.width
    copy.height = src.height
    const ctx = copy.getContext('2d', { willReadFrequently: true })
    ctx.drawImage(src, 0, 0)
    const { data } = ctx.getImageData(0, 0, copy.width, copy.height)
    const optics = eye.optics.getStats()
    const xyz = eye.anatomy.globe.position.clone().set(0, 0, optics.backApex - optics.geometry.chamberDepth)
    const ndc = eye.anatomy.globe.localToWorld(xyz).project(lab.camera)
    const cx = Math.round((ndc.x * .5 + .5) * copy.width), cy = Math.round((.5 - ndc.y * .5) * copy.height)
    const runs = []
    for (const dy of [-4, -2, 0, 2, 4]) {
      const y = cy + dy
      const dark = x => {
        const index = 4 * (copy.width * y + x)
        // The pupil floor is 4–5/255 under these stimuli. A 12/255 boundary
        // separates it from the newly shaded dark-brown iris in both exposures.
        return Math.max(data[index], data[index + 1], data[index + 2]) < 12
      }
      if (!dark(cx)) continue
      let left = cx, right = cx
      while (left > 0 && dark(left - 1)) left--
      while (right < copy.width - 1 && dark(right + 1)) right++
      runs.push(right - left + 1)
    }
    runs.sort((a, b) => a - b)
    const profile = eye.anatomy.getLidProfile(129)
    return { poseMm: eye.state.pupilDiameter, shaderMm: optics.pupilDiameter,
      rasterPupilWidthPx: runs.length ? runs[Math.floor(runs.length / 2)] : null, scanlineRunsPx: runs,
      centrePx: [cx, cy], blink: eye.state.blink, centreLidGapMm: eye.anatomy.getStats().apertureHeight,
      maximumLidGapMm: Math.max(...profile.map(p => p.upper - p.lower)) }
  })
}

async function adapt(luminance, label) {
  await set({ view: 'front', manual: false, gaze: 'fixed', target: [0, 0, 650], luminance })
  let snap = await step(7)
  for (let i = 0; snap.eyes[0].pose.blink > .015 && i < 16; i++) snap = await step(1 / 20)
  await capture(label)
  return aperture()
}

async function photoBatch(count) {
  // Keep the UI process responsive between small batches of optical exposures.
  let snap
  for (let i = 0; i < count; i += 8) snap = await step(1 / 60, Math.min(8, count - i))
  await page.evaluate(() => window.eyeLab.renderer.getContext().finish())
  return snap
}

async function measureLensFixation() {
  return page.evaluate(() => {
    const lab = window.eyeLab, state = lab.snapshot()
    const lens = lab.camera.getWorldPosition(lab.camera.position.clone())
    const rays = [], idealRays = []
    const eyes = lab.eyes.filter(eye => eye.holder.visible).map(eye => {
      const origin = eye.anatomy.globe.getWorldPosition(eye.center.clone())
      const axis = eye.anatomy.globe.getWorldDirection(eye.center.clone())
      const ideal = lens.clone().sub(origin), length = ideal.length(), error = axis.angleTo(ideal)
      rays.push(axis)
      idealRays.push(ideal.normalize())
      return { side: eye.anatomy.getStats().side, eyeToLensMm: length,
        angularErrorDegrees: error * 180 / Math.PI, rayMissMm: length * Math.sin(error) }
    })
    const vergence = directions => directions[0].angleTo(directions[1]) * 180 / Math.PI
    return { reportedTargetDistanceFromLensMm: lens.distanceTo(lens.clone().fromArray(state.target)), lensMm: lens.toArray(),
      eyes, actualVergenceDegrees: vergence(rays), expectedVergenceDegrees: vergence(idealRays) }
  })
}

// Removing an actually occluded cornea cannot change the lit pixels. An open-eye
// control at the same gaze verifies that this test is looking at the rendered cornea.
async function compareVisibleCornea() {
  return page.evaluate(() => {
    const lab = window.eyeLab, eye = lab.eyes.find(item => item.holder.visible)
    const gl = lab.renderer.getContext()
    const read = () => {
      lab.render()
      gl.finish()
      const bytes = new Uint8Array(gl.drawingBufferWidth * gl.drawingBufferHeight * 4)
      gl.readPixels(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight, gl.RGBA, gl.UNSIGNED_BYTE, bytes)
      return bytes
    }
    const present = read()
    eye.optics.group.visible = false
    let absent
    try { absent = read() } finally { eye.optics.group.visible = true; lab.render() }
    let changedPixels = 0, materiallyChangedPixels = 0, maximumByteDelta = 0
    for (let i = 0; i < present.length; i += 4) {
      const diff = Math.max(Math.abs(present[i] - absent[i]), Math.abs(present[i + 1] - absent[i + 1]),
        Math.abs(present[i + 2] - absent[i + 2]))
      if (diff) changedPixels++
      if (diff >= 8) materiallyChangedPixels++
      maximumByteDelta = Math.max(maximumByteDelta, diff)
    }
    return { yaw: eye.state.yaw, pitch: eye.state.pitch, blink: eye.state.blink,
      changedPixels, materiallyChangedPixels, maximumByteDelta }
  })
}

try {
  await mkdir(evidence, { recursive: true })
  const inMemoryBundle = await build({ absWorkingDir: root, entryPoints: ['web/eye-lab.js'], bundle: true,
    format: 'esm', outfile: 'web/eye-lab.bundle.js', write: false, metafile: true, logLevel: 'silent' })
  const authoredInputs = Object.keys(inMemoryBundle.metafile.inputs).filter(file => file.startsWith('web/')).sort()
  const sourcePaths = ['web/eye-lab.html', 'web/eye-lab.css', ...authoredInputs, 'tools/check-ocular-lab.mjs']
  report.sourceSha256 = Object.fromEntries(await Promise.all(sourcePaths.map(async file =>
    [file, hash(await readFile(path.join(root, file)))])))
  report.rebuiltFromSourceSha256 = hash(inMemoryBundle.outputFiles[0].contents)
  // Claim the public automation switch before the first requestAnimationFrame.
  // This leaves both physiological clocks at the same real application startup tick.
  await page.addInitScript(() => {
    Object.defineProperty(window, 'eyeLab', {
      configurable: true,
      set(value) {
        Object.defineProperty(window, 'eyeLab', { configurable: true, writable: true, value })
        value.setAutomation(true)
      },
    })
  })
  const response = await page.goto(url, { waitUntil: 'networkidle' })
  check('experiment page returned HTTP 200', response?.status() === 200)
  await page.waitForFunction(() => window.eyeLab?.ready, {}, { timeout: 30000 })
  await page.evaluate(() => window.eyeLab.setAutomation(true))
  const localBundle = await readFile(path.join(root, 'web', 'eye-lab.bundle.js'))
  const served = await page.request.get(new URL('/web/eye-lab.bundle.js', url).href)
  report.bundleSha256 = hash(localBundle)
  check('server served the bundle rebuilt from the recorded source files', served.ok()
    && hash(await served.body()) === report.bundleSha256 && report.rebuiltFromSourceSha256 === report.bundleSha256)
  report.browser = browser.version()

  await set({ view: 'front', gaze: 'fixed', target: [0, 0, 650], manual: true, blink: 0, pupil: 3.4, luminance: 64 })
  const initial = await step(.9)
  await capture('front')
  await page.screenshot({ path: path.join(evidence, 'ocular-lab.png') })
  report.open = await aperture()
  check('front eye drew its optical surface and open eyelids', initial.eyes[0].optics.draws > 0 && report.open.centreLidGapMm > 5)
  for (const view of ['side', 'macro']) {
    // Activate the same view controls a user clicks.
    await page.getByRole('button', { name: view === 'side' ? '侧面' : '虹膜近景', exact: true }).click()
    const snap = await step(.5)
    check(view + ' view control', snap.settings.view === view)
    await capture(view)
  }
  await set({ view: 'front', blink: .5 })
  await step(.7)
  await capture('half-closed')
  report.halfClosed = await aperture()
  await set({ blink: 1 })
  await step(.7)
  await capture('closed')
  report.closed = await aperture()
  check('half closure cuts the measured centre lid aperture approximately in half',
    Math.abs(report.halfClosed.centreLidGapMm / report.open.centreLidGapMm - .5) < .045)
  check('full closure seals 129 sampled contour locations and conceals the rendered pupil',
    report.closed.maximumLidGapMm < .05 && report.closed.blink === 1 && report.closed.rasterPupilWidthPx === null)

  report.dark = await adapt(.2, 'dark')
  report.bright = await adapt(800, 'bright')
  check('physical pupil reaches the optical shader in both light conditions',
    [report.dark, report.bright].every(x => Math.abs(x.poseMm - x.shaderMm) < 1e-6 && x.blink <= .015))
  check('dark adaptation widens the physical and visible pupils', report.dark.poseMm > report.bright.poseMm + 1
    && report.bright.rasterPupilWidthPx > 4 && report.dark.rasterPupilWidthPx > 1.5 * report.bright.rasterPupilWidthPx)

  await page.getByRole('button', { name: '双眼协调' }).click()
  await set({ target: [110, 26, 680], luminance: 64, manual: true, blink: 0, pupil: 3.4 })
  await step(.30, 13)
  await capture('pair')
  report.pair = await page.evaluate(() => {
    const lab = window.eyeLab, state = lab.snapshot()
    const pair = lab.eyes.filter(eye => eye.holder.visible).map(eye => {
      const center = eye.anatomy.globe.getWorldPosition(eye.center.clone())
      const ray = eye.anatomy.globe.getWorldDirection(eye.center.clone())
      const delta = eye.center.clone().fromArray(state.target).sub(center), error = ray.angleTo(delta)
      const anatomy = eye.anatomy.getStats()
      const globe = eye.anatomy.globe.matrix.elements
      const opticalRotation = eye.optics.group.getObjectByName('Analytic anterior cornea').material.uniforms.uEyeToHead.value.elements
      const rotationError = Math.max(...[0, 1, 2, 4, 5, 6, 8, 9, 10].map((j, i) => Math.abs(globe[j] - opticalRotation[i])))
      return { side: anatomy.side, centreXInHeadMm: eye.holder.position.x, nasal: anatomy.nasal,
        angularErrorDegrees: error * 180 / Math.PI, rayMissMm: Math.sin(error) * delta.length(),
        eyeToOrbitShaderRotationError: rotationError }
    })
    return { targetMm: state.target, head: state.head, eyes: pair }
  })
  check('both physical eye axes track the same point after the head turns', report.pair.eyes.length === 2
    && Math.abs(report.pair.head.yaw) > .02 && report.pair.eyes.every(eye => eye.angularErrorDegrees < .4))
  check('each nasal canthus points inward', report.pair.eyes.every(eye =>
    (eye.nasal === '+X' && eye.centreXInHeadMm < 0) || (eye.nasal === '-X' && eye.centreXInHeadMm > 0)))
  check('optical lid and lighting coordinates rotate with the globe',
    report.pair.eyes.every(eye => eye.eyeToOrbitShaderRotationError < 1e-6))
  await set({ manual: false })
  report.pair.bilateralBlinks = await page.evaluate(() => {
    const lab = window.eyeLab
    let events = 0, peakDifference = 0, previouslyOpen = true
    for (let i = 0; i < 350; i++) {
      const { eyes } = lab.step(1 / 25)
      const [a, b] = eyes.map(eye => eye.pose.blink)
      const open = Math.max(a, b) <= .2
      if (!open && previouslyOpen) events++
      previouslyOpen = open
      peakDifference = Math.max(peakDifference, Math.abs(a - b))
      if (i % 25 === 24) lab.renderer.getContext().finish()
    }
    return { sampleRateHz: 25, seconds: 14, events, peakDifference }
  })
  check('spontaneous blinks stay binocular after switching from the single-eye view',
    report.pair.bilateralBlinks.events >= 2 && report.pair.bilateralBlinks.peakDifference < .04)

  await page.locator('#gaze').selectOption('fixed')
  await page.locator('#gaze').selectOption('camera')
  await step(.2, 16)
  report.cameraFixation = { nearFront: await measureLensFixation() }
  await page.evaluate(() => {
    const camera = window.eyeLab.camera
    camera.position.set(74, 23, 191)
    camera.lookAt(0, 0, 8)
    camera.updateMatrixWorld()
  })
  await step(.2, 16)
  report.cameraFixation.nearOblique = await measureLensFixation()
  for (const [position, result] of Object.entries(report.cameraFixation)) {
    check('camera mode directs both optical axes at the physical lens, ' + position, result.eyes.length === 2
      && result.reportedTargetDistanceFromLensMm < 1e-6 && result.actualVergenceDegrees > 10
      && Math.abs(result.actualVergenceDegrees - result.expectedVergenceDegrees) < .35
      && result.eyes.every(eye => eye.angularErrorDegrees < .35 && eye.rayMissMm < 1.5))
  }

  report.eccentricClosure = {}
  for (const [id, yaw, pitch] of [['down-left', -.45, -.32], ['up-right', .52, .33]]) {
    const target = [650 * Math.sin(yaw) * Math.cos(pitch), 650 * Math.sin(pitch), 650 * Math.cos(yaw) * Math.cos(pitch)]
    await set({ view: 'front', gaze: 'fixed', target, manual: true, pupil: 3.4, blink: 0 })
    await step(.2, 7)
    const open = await compareVisibleCornea()
    await set({ blink: 1 })
    await step(.7)
    const closed = await compareVisibleCornea()
    await capture('closed-' + id)
    report.eccentricClosure[id] = { open, closed }
    check('eccentric full closure conceals the cornea, ' + id, Math.abs(closed.yaw - yaw) < .01
      && Math.abs(closed.pitch - pitch) < .01 && closed.blink === 1 && open.blink === 0
      && open.materiallyChangedPixels > 500 && closed.materiallyChangedPixels === 0)
  }

  await set({ view: 'macro', target: [0, 0, 650], manual: true, blink: 0, pupil: 3.8 })
  const prePhoto = await step(.9)
  await page.getByRole('button', { name: '微距摄影', exact: true }).click()
  const started = performance.now()
  const sixtyFour = await photoBatch(64)
  await capture('photo-64')
  const ninetySix = await photoBatch(32)
  await capture('photo-96')
  await page.evaluate(() => {
    const gl = window.eyeLab.renderer.getContext()
    const bytes = new Uint8Array(gl.drawingBufferWidth * gl.drawingBufferHeight * 4)
    gl.readPixels(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight, gl.RGBA, gl.UNSIGNED_BYTE, bytes)
    window.__ocularCappedPixels = bytes
  })
  const capped = await step(.1, 2)
  const cappedDifference = await page.evaluate(() => {
    const gl = window.eyeLab.renderer.getContext(), first = window.__ocularCappedPixels
    const latest = new Uint8Array(first.length)
    gl.finish()
    gl.readPixels(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight, gl.RGBA, gl.UNSIGNED_BYTE, latest)
    let max = 0, sum = 0, changed = 0
    for (let i = 0; i < first.length; i++) {
      const difference = Math.abs(first[i] - latest[i])
      if (difference > 0) changed++
      max = Math.max(max, difference)
      sum += difference
    }
    delete window.__ocularCappedPixels
    return { maximumByteDelta: max, meanByteDelta: sum / first.length, changedChannels: changed }
  })
  report.photo = { at64: sixtyFour.photoSamples, at96: ninetySix.photoSamples, afterTwoMore: capped.photoSamples,
    eyeSecondsBefore: prePhoto.eyes[0].pose.time, eyeSecondsAfter: capped.eyes[0].pose.time,
    corneaDrawsAt96: ninetySix.eyes[0].optics.draws, corneaDrawsAfterTwoMore: capped.eyes[0].optics.draws,
    screenDrawsAfterCap: capped.frames - ninetySix.frames,
    cappedDifference, elapsedWallSecondsIncludingCaptures: (performance.now() - started) / 1000 }
  check('the 64- and 96-exposure photographs accumulate and stop at 96', report.photo.at64 === 64
    && report.photo.at96 === 96 && report.photo.afterTwoMore === 96
    && report.photo.corneaDrawsAfterTwoMore === report.photo.corneaDrawsAt96
    && report.images['photo-64'].sha256 !== report.images['photo-96'].sha256
    && cappedDifference.maximumByteDelta === 0)
  check('photo exposure freezes the physiology clock', report.photo.eyeSecondsBefore === report.photo.eyeSecondsAfter)
  await set({ aperture: 1.1 })
  check('changing the lens aperture restarts exposure', (await step(1 / 60)).photoSamples === 1)
  await set({ blink: .52, pupil: 4.65 })
  const editedPhoto = await step(1 / 60)
  const edited = editedPhoto.eyes[0].pose
  check('photo sliders change the aperture and lids while preserving gaze and exposure time',
    sameGazeAndTime(edited, capped.eyes[0].pose) && Math.abs(edited.pupilDiameter - 4.65) < .01
    && Math.abs(edited.blink - .52) < .002 && editedPhoto.photoSamples === 1)
  await set({ photo: false, paused: true })
  const paused = await step(.15)
  check('pause freezes physiology', (await step(.4)).eyes[0].pose.time === paused.eyes[0].pose.time)
  await set({ pupil: 3.1, blink: .82 })
  const manualPose = (await step(.25)).eyes[0].pose
  check('paused sliders preserve the frozen gaze and clock', sameGazeAndTime(manualPose, paused.eyes[0].pose)
    && Math.abs(manualPose.pupilDiameter - 3.1) < .01 && Math.abs(manualPose.blink - .82) < .002)
  await set({ paused: false })
  check('resume advances physiology', (await step(.25)).eyes[0].pose.time > paused.eyes[0].pose.time)

  report.headlessFrameLatency = {
    method: '24 individual step(1/60) calls, including physiology, geometry, snapshot and gl.finish, after 4 warmups. Uncapped and subject to concurrent GPU load.',
    single: await frameTimes('front'), pair: await frameTimes('pair'),
  }
  report.gpu = await page.evaluate(() => {
    const renderer = window.eyeLab.renderer, gl = renderer.getContext()
    const ext = gl.getExtension('WEBGL_debug_renderer_info')
    return { vendor: ext && gl.getParameter(ext.UNMASKED_VENDOR_WEBGL), adapter: ext && gl.getParameter(ext.UNMASKED_RENDERER_WEBGL),
      webgl: gl.getParameter(gl.VERSION), contextLost: gl.isContextLost(), error: gl.getError(),
      programs: renderer.info.programs.map(item => ({ name: item.name || item.type,
        linked: gl.getProgramParameter(item.program, gl.LINK_STATUS) })) }
  })
  check('all material and photography programs linked on WebGL', !report.gpu.contextLost
    && report.gpu.error === 0 && report.gpu.programs.length > 4 && report.gpu.programs.every(p => p.linked))
  check('all four views produced distinct images', new Set(['front', 'side', 'macro', 'pair'].map(view => report.images[view].sha256)).size === 4)
  check('no page exceptions, failed resources, or console errors', report.pageErrors.length === 0 && report.failedRequests.length === 0
    && report.httpErrors.length === 0 && report.console.every(message => message.type !== 'error'))
} catch (error) {
  report.failures.push(String(error.stack || error))
} finally {
  report.finishedAt = new Date().toISOString()
  await writeFile(path.join(evidence, 'ocular-lab.json'), JSON.stringify(report, null, 2) + '\n')
  await browser.close()
}
console.log(JSON.stringify({ checks: report.checks.length, failures: report.failures, gpu: report.gpu?.adapter,
  light: [report.dark?.rasterPupilWidthPx, report.bright?.rasterPupilWidthPx], photo: report.photo, console: report.console.map(({type,message,location}) => ({type, message:message.slice(0,170), url:location.url})) }, null, 2))
assert.equal(report.failures.length, 0, 'See .cache/ocular-lab/ocular-lab.json')
