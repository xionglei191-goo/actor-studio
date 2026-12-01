// node tools/check-eyelid.mjs v5 [--reference-only]
// Earlier versions are replayed from their archives with all new output in a temporary directory.
import assert from 'node:assert/strict'
import { copyFile, mkdir, mkdtemp, readFile, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { build } from 'esbuild'
import { chromium } from 'playwright-core'
import { currentEyelidVersion, eyelidVersions, previousEyelidVersion, entryFiles, openArchivedLab, sha256 as digest } from './eyelid-archive.mjs'

const version = process.argv[2] ?? currentEyelidVersion
const versionNumber = Number(version.slice(1))
const referenceOnly = process.argv[3] === '--reference-only'
if (!eyelidVersions.includes(version) || process.argv.length > 4 ||
    (process.argv[3] && (!referenceOnly || versionNumber < 3))) {
  throw new Error('Pass v5 [--reference-only], or v1/v2/v3/v4 for a read-only archive replay.')
}
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const registry = path.join(root, 'evidence')
const previous = previousEyelidVersion(version)
const baseline = path.join(registry, 'eyelid-' + previous)
const historical = version !== currentEyelidVersion
const versionDir = path.join(registry, 'eyelid-' + version)
const output = historical ? await mkdtemp(path.join(tmpdir(), 'eyelid-' + version + '-')) : versionDir
const materialReferenceDir = path.join(output, 'reference-' + previous)
const archiveDirectory = referenceOnly ? baseline : versionDir
const labUrl = process.env.EYE_LAB_URL || 'http://127.0.0.1:8764/web/eye-lab.html'
const deg = Math.PI / 180
const views = { front: [0, 1, 86], side: [30, 3, 69] }
const conditions = [
  { id: 'open', label: '睁眼', blink: 0 },
  { id: 'half', label: '半闭', blink: .5 },
  { id: 'closed', label: '闭眼', blink: 1 },
  { id: 'look-down', label: '眼睛向下看 18°', blink: 0, pitch: -18 * deg },
  { id: 'look-up', label: '眼睛向上看 18°', blink: 0, pitch: 18 * deg },
  { id: 'head-down', label: '低头 15°，视线保持平视', blink: 0, headDown: 15 * deg },
]
const protocol = {
  viewport: { width: 1280, height: 840 }, deviceScaleFactor: 1,
  luminance: 64, lightAngle: -35, pupil: 3.4, settleSeconds: 1.2,
  cameras: views, cameraLookAt: [0, 0, 8], fov: 33, targetRadiusMm: 650, conditions,
}
// The first four images isolate direction by reversing the key at constant luminance.
// The two half-closed images isolate illuminance with direction, aperture and gaze fixed.
const materialCases = [
  { id: 'open-left', label: '睁眼 · 左侧斜光', blink: 0, luminance: 64, lightAngle: -62 },
  { id: 'open-right', label: '睁眼 · 右侧斜光', blink: 0, luminance: 64, lightAngle: 62 },
  { id: 'closed-left', label: '闭眼 · 左侧斜光', blink: 1, luminance: 64, lightAngle: -62 },
  { id: 'closed-right', label: '闭眼 · 右侧斜光', blink: 1, luminance: 64, lightAngle: 62 },
  { id: 'half-dim', label: '半闭 · 右侧斜光 4 cd/m²', blink: .5, luminance: 4, lightAngle: 62 },
  { id: 'half-bright', label: '半闭 · 右侧斜光 256 cd/m²', blink: .5, luminance: 256, lightAngle: 62 },
]
const materialCamera = { position: [8, 4.5, 57], target: [0, 2.8, 8] }
await mkdir(output, { recursive: true })
if (!historical && !referenceOnly) {
  for (const name of entryFiles) await copyFile(path.join(root, 'web', name), path.join(output, name))
}
const archivedHashes = Object.fromEntries(await Promise.all(entryFiles.map(async name =>
  [name, digest(await readFile(path.join(archiveDirectory, name)))])))
const before = version === 'v1' ? null : JSON.parse(await readFile(path.join(baseline, 'check.json')))
if (versionNumber >= 4) {
  const release = JSON.parse(await readFile(path.join(baseline, 'release.json'), 'utf8'))
  for (const file of ['check.json', ...entryFiles]) {
    const accepted = release.artifacts['evidence/eyelid-' + previous + '/' + file]
    assert.equal(digest(await readFile(path.join(baseline, file))), accepted.sha256, 'Changed baseline ' + file)
  }
  assert.equal(before.loadedBundleSha256, release.currentBundle.sha256)
}
const report = { version, comparisonBaseline: previous, referenceOnly, startedAt: new Date().toISOString(), protocol, protocolSha256: digest(JSON.stringify(protocol)),
  archiveSha256: archivedHashes, tests: [], failures: [],
  shots: {}, eccentricClosure: {}, console: [], httpErrors: [], pageErrors: [], failedRequests: [] }
const check = (name, pass) => { report.tests.push({ name, pass: Boolean(pass) }); if (!pass) report.failures.push(name) }
const browser = await chromium.launch({ headless: true,
  executablePath: process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe', args: ['--use-angle=d3d11'] })
const page = await browser.newPage({ viewport: protocol.viewport, deviceScaleFactor: protocol.deviceScaleFactor })
page.on('pageerror', err => report.pageErrors.push(String(err)))
page.on('console', msg => {
  if (['warning', 'error'].includes(msg.type())) report.console.push({ type: msg.type(), text: msg.text(), location: msg.location() })
})
page.on('requestfailed', request => report.failedRequests.push({ url: request.url(), error: request.failure()?.errorText }))
page.on('response', response => {
  if (response.status() >= 400) report.httpErrors.push({ status: response.status(), url: response.url() })
})

async function pose(view, condition, captureProtocol = protocol, surface = page) {
  return surface.evaluate(({ view, condition, protocol }) => {
    const lab = window.eyeLab, yaw = condition.yaw || 0, pitch = condition.pitch || 0, r = protocol.targetRadiusMm
    const target = [r * Math.sin(yaw) * Math.cos(pitch), r * Math.sin(pitch), r * Math.cos(yaw) * Math.cos(pitch)]
    lab.set({ view, gaze: 'fixed', target, manual: true, blink: condition.blink, pupil: protocol.pupil,
      luminance: protocol.luminance, lightAngle: protocol.lightAngle, photo: false, paused: false })
    const eye = lab.eyes.find(e => e.holder.visible), head = eye.holder.parent
    head.rotation.set(condition.headDown || 0, 0, 0, 'YXZ')
    head.updateMatrixWorld(true)
    const camera = lab.camera
    camera.position.fromArray(protocol.cameras[view])
    camera.lookAt(...protocol.cameraLookAt)
    camera.fov = protocol.fov
    camera.updateProjectionMatrix()
    camera.updateMatrixWorld()
    eye.physiology.reset()
    const state = lab.step(protocol.settleSeconds), pose = eye.state
    const gl = lab.renderer.getContext()
    gl.finish()
    const origin = eye.anatomy.globe.getWorldPosition(eye.center.clone())
    const axis = eye.anatomy.globe.getWorldDirection(eye.center.clone())
    const ideal = eye.center.clone().fromArray(target).sub(origin)
    const retina = eye.optics.getStats(), anatomy = eye.anatomy.getStats()
    const lids = eye.anatomy.getLidProfile(129)
    const gaps = lids.map(point => point.upper - point.lower)
    const q = items => items.map(x => Math.round(x * 1e8) / 1e8)
    const lights = lab.scene.children.filter(obj => obj.isLight).map(obj => ({
      type: obj.type, position: q(obj.position.toArray()), intensity: obj.intensity,
      color: q(obj.color.toArray()), groundColor: obj.groundColor && q(obj.groundColor.toArray()),
      target: obj.target && q(obj.target.position.toArray()), castShadow: obj.castShadow,
    }))
    return {
      fixed: { cameraWorld: q(camera.matrixWorld.toArray()), projection: q(camera.projectionMatrix.toArray()),
        viewport: [gl.drawingBufferWidth, gl.drawingBufferHeight], fieldOfView: camera.fov, devicePixelRatio: lab.renderer.getPixelRatio(),
        toneMapping: lab.renderer.toneMapping, exposure: lab.renderer.toneMappingExposure, background: lab.scene.background?.getHexString?.(),
        environmentIntensity: lab.scene.environmentIntensity, lights, target: q(state.target), headRotation: q(head.quaternion.toArray()),
        eyeAxis: q(axis.toArray()), yaw: pose.yaw, pitch: pose.pitch, blink: pose.blink, pupilMm: pose.pupilDiameter,
        lightCdM2: state.settings.luminance, sourceAngleDegrees: state.settings.lightAngle, opticsSeed: retina.seed, time: pose.time },
      opticalAxisErrorDegrees: axis.angleTo(ideal) * 180 / Math.PI,
      lidSheet: eye.lidSheet?.getStats(),
      centralLidGapMm: anatomy.apertureHeight, minLidGapMm: Math.min(...gaps), maxLidGapMm: Math.max(...gaps),
      centralUpperMm: lids[64].upper, centralLowerMm: lids[64].lower,
      geometricVertices: anatomy.vertices, frameDrawCalls: lab.renderer.info.render.calls, triangles: lab.renderer.info.render.triangles,
    }
  }, { view, condition, protocol: captureProtocol })
}

async function png(name, directory = output, surface = page) {
  const data = await surface.evaluate(() => window.eyeLab.renderer.domElement.toDataURL('image/png').split(',')[1])
  const bytes = Buffer.from(data, 'base64')
  await writeFile(path.join(directory, name), bytes)
  return { file: name, sha256: digest(bytes), bytes: bytes.length }
}

async function changedWhenCorneaHidden() {
  return page.evaluate(() => {
    const lab = window.eyeLab, eye = lab.eyes.find(e => e.holder.visible), gl = lab.renderer.getContext()
    const read = () => {
      lab.render(); gl.finish()
      const pixels = new Uint8Array(gl.drawingBufferWidth * gl.drawingBufferHeight * 4)
      gl.readPixels(0, 0, gl.drawingBufferWidth, gl.drawingBufferHeight, gl.RGBA, gl.UNSIGNED_BYTE, pixels)
      return pixels
    }
    const shown = read()
    let hidden
    try { eye.optics.group.visible = false; hidden = read() } finally { eye.optics.group.visible = true; lab.render() }
    let changed = 0, visibleChange = 0, maximum = 0
    for (let i = 0; i < shown.length; i += 4) {
      const d = Math.max(Math.abs(shown[i] - hidden[i]), Math.abs(shown[i + 1] - hidden[i + 1]),
        Math.abs(shown[i + 2] - hidden[i + 2]))
      if (d) changed++
      if (d >= 8) visibleChange++
      maximum = Math.max(d, maximum)
    }
    return { changedPixels: changed, changedByAtLeast8: visibleChange, maximumByteDelta: maximum }
  })
}

async function latency(view) {
  await pose(view, conditions[0])
  return page.evaluate(() => {
    const lab = window.eyeLab, gl = lab.renderer.getContext(), elapsed = []
    for (let i = -8; i < 40; i++) {
      const t = performance.now()
      lab.set({ blink: .5 - .5 * Math.cos(2 * Math.PI * i / 24) })
      lab.step(1 / 60)
      gl.finish()
      if (i >= 0) elapsed.push(performance.now() - t)
    }
    elapsed.sort((a, b) => a - b)
    return { frames: elapsed.length, medianMs: (elapsed[19] + elapsed[20]) / 2, p95Ms: elapsed[37], maximumMs: elapsed.at(-1) }
  })
}

async function sheet(file, columns, cases = conditions, cropX = .13, cropWidthFraction = .74, cropY = .18) {
  const rows = []
  for (const condition of cases) {
    const cells = []
    for (const col of columns) {
      const source = path.join(col.directory, col.view + '-' + condition.id + '.png')
      cells.push((await readFile(source)).toString('base64'))
    }
    rows.push({ label: condition.label, cells })
  }
  const result = await page.evaluate(async ({ rows, headings, cropX, cropWidthFraction, cropY }) => {
    const colWidth = 470, rowHeight = 271, canvas = document.createElement('canvas')
    canvas.width = 24 + headings.length * colWidth
    canvas.height = 54 + rows.length * rowHeight + 9
    const ctx = canvas.getContext('2d')
    ctx.fillStyle = '#1d2224'; ctx.fillRect(0, 0, canvas.width, canvas.height)
    ctx.fillStyle = '#e8e9e5'; ctx.font = '18px "Microsoft YaHei", sans-serif'
    headings.forEach((h, c) => ctx.fillText(h, 15 + c * colWidth, 32))
    for (const [r, row] of rows.entries()) {
      const y = 53 + r * rowHeight
      ctx.fillStyle = '#bcc8c8'; ctx.font = '14px "Microsoft YaHei", sans-serif'
      ctx.fillText(row.label, 15, y + 15)
      for (const [c, encoded] of row.cells.entries()) {
        const img = new Image()
        img.src = 'data:image/png;base64,' + encoded
        await img.decode()
        // Fixed normalized crop shared by both versions and both views.
        const cropWidth = img.width * cropWidthFraction, cropHeight = cropWidth * (rowHeight - 28) / (colWidth - 8)
        ctx.drawImage(img, cropX * img.width, cropY * img.height, cropWidth, cropHeight,
          12 + colWidth * c, y + 22, colWidth - 8, rowHeight - 28)
      }
    }
    return canvas.toDataURL('image/png').split(',')[1]
  }, { rows, headings: columns.map(col => col.label), cropX, cropWidthFraction, cropY })
  await writeFile(path.join(output, file), Buffer.from(result, 'base64'))
}

async function upperSkinPatches(surface) {
  return surface.evaluate(() => {
    const lab = window.eyeLab, eye = lab.eyes.find(e => e.holder.visible), gl = lab.renderer.getContext()
    const linear = byte => { const t = byte / 255; return t <= .04045 ? t / 12.92 : ((t + .055) / 1.055) ** 2.4 }
    return [-5, 0, 5].map(x => {
      const ndc = eye.holder.localToWorld(eye.center.clone().set(x, 6.8, 10.6)).project(lab.camera)
      const sx = Math.round((ndc.x * .5 + .5) * gl.drawingBufferWidth), sy = Math.round((ndc.y * .5 + .5) * gl.drawingBufferHeight)
      const size = 14, bytes = new Uint8Array(size * size * 4)
      gl.readPixels(sx - 7, sy - 7, size, size, gl.RGBA, gl.UNSIGNED_BYTE, bytes)
      let total = 0
      for (let i = 0; i < bytes.length; i += 4) total += .2126 * linear(bytes[i]) + .7152 * linear(bytes[i + 1]) + .0722 * linear(bytes[i + 2])
      return { pixelBottomLeftOrigin: [sx, sy], widthPx: size, relativeDisplayLuminance: total / (size * size) }
    })
  })
}

// The accepted v2 close-up exposed a small triangle of scene background at the
// open medial commissure. A second background distinguishes a real gap from a shadow.
async function nasalBackgroundProbe(surface) {
  return surface.evaluate(() => {
    const lab = window.eyeLab, eye = lab.eyes.find(e => e.holder.visible), gl = lab.renderer.getContext()
    const lid = eye.anatomy.getLidProfile(129), medial = eye.anatomy.getStats().nasal === '-X' ? lid[0] : lid.at(-1)
    const points = [3, 5, 7, 9].map(z => eye.holder.localToWorld(eye.center.clone().set(medial.x, (medial.upper + medial.lower) / 2, z)).project(lab.camera))
    const px = points.map(p => (.5 + .5 * p.x) * gl.drawingBufferWidth), py = points.map(p => (.5 + .5 * p.y) * gl.drawingBufferHeight)
    const padding = 32
    const x = Math.max(0, Math.floor(Math.min(...px)) - padding), y = Math.max(0, Math.floor(Math.min(...py)) - padding)
    const w = Math.min(gl.drawingBufferWidth, Math.ceil(Math.max(...px)) + padding + 1) - x
    const h = Math.min(gl.drawingBufferHeight, Math.ceil(Math.max(...py)) + padding + 1) - y
    const original = lab.scene.background.clone()
    const read = () => {
      lab.render(); gl.finish()
      const bytes = new Uint8Array(w * h * 4)
      gl.readPixels(x, y, w, h, gl.RGBA, gl.UNSIGNED_BYTE, bytes)
      return bytes
    }
    const reference = read(), visible = eye.anatomy.group.visible
    let changed, emptyOriginal, emptyBlue
    try {
      lab.scene.background.set('#1595ea'); changed = read()
      // Positive control in the same screen region. Hiding the entire anatomy
      // leaves the original and blue backgrounds plainly measurable.
      eye.anatomy.group.visible = false
      emptyBlue = read()
      lab.scene.background.copy(original); emptyOriginal = read()
    } finally { eye.anatomy.group.visible = visible; lab.scene.background.copy(original); lab.render() }
    let changedCount = 0, max = 0
    for (let i = 0; i < reference.length; i += 4) {
      const diff = Math.max(Math.abs(changed[i] - reference[i]), Math.abs(changed[i + 1] - reference[i + 1]),
        Math.abs(changed[i + 2] - reference[i + 2]))
      if (diff >= 8) changedCount++
      max = Math.max(max, diff)
    }
    const unobstructed = Math.max(...[0, 1, 2].map(c => Math.abs(emptyBlue[c] - emptyOriginal[c])))
    return { regionBottomLeftOrigin: [x, y, w, h], pixelsChangingByAtLeast8: changedCount, maximumByteDelta: max,
      unobstructedControlByteDelta: unobstructed }
  })
}

async function materialShots(surface, directory) {
  await mkdir(directory, { recursive: true })
  const shots = {}
  for (const scenario of materialCases) {
    const recipe = { ...protocol, cameras: { macro: materialCamera.position }, cameraLookAt: materialCamera.target,
      luminance: scenario.luminance, lightAngle: scenario.lightAngle }
    const result = await pose('macro', scenario, recipe, surface)
    result.upperSkinPatches = await upperSkinPatches(surface)
    result.image = await png('macro-' + scenario.id + '.png', directory, surface)
    if (!scenario.blink) result.nasalBackground = await nasalBackgroundProbe(surface)
    shots[scenario.id] = result
  }
  return shots
}

async function compareMaterials(mainSession) {
  report.material = { camera: materialCamera, cases: materialCases,
    patchMethod: 'Mean display-relative luminance on three projected 14 x 14 pixel upper-lid samples; not a perceptual or tissue-quality score.' }
  const referenceReportPath = path.join(materialReferenceDir, 'check-material.json')
  let saved
  try { saved = JSON.parse(await readFile(referenceReportPath, 'utf8')) }
  catch (error) { if (error.code !== 'ENOENT') throw error }
  const baselineBundle = digest(await readFile(path.join(baseline, 'eye-lab.bundle.js')))
  if (before.material?.current) {
    assert.deepEqual(before.material.camera, materialCamera)
    assert.deepEqual(before.material.cases, materialCases)
    assert.equal(before.loadedBundleSha256, baselineBundle)
    await mkdir(materialReferenceDir, { recursive: true })
    for (const { id } of materialCases) {
      const img = before.material.current[id].image
      const bytes = await readFile(path.join(baseline, img.file))
      assert.equal(digest(bytes), img.sha256, 'Changed reference screenshot: ' + img.file)
      await writeFile(path.join(materialReferenceDir, img.file), bytes)
    }
    report.material.reference = before.material.current
    report.material.referenceBundleSha256 = baselineBundle
    report.material.referenceSource = 'accepted macro screenshots'
    report.material.referenceBrowser = before.browser
  } else if (saved?.referenceOnly && saved.browser === browser.version() && saved.loadedBundleSha256 === baselineBundle
    && saved.material?.reference?.['open-right']?.nasalBackground?.unobstructedControlByteDelta > 80
    && JSON.stringify(saved.material?.camera) === JSON.stringify(materialCamera)
    && JSON.stringify(saved.material?.cases) === JSON.stringify(materialCases)) {
    const intact = await Promise.all(materialCases.map(async ({ id }) => {
      const image = saved.material.reference[id]?.image
      if (!image) return false
      try { return digest(await readFile(path.join(materialReferenceDir, image.file))) === image.sha256 }
      catch (error) { if (error.code === 'ENOENT') return false; throw error }
    }))
    if (intact.every(Boolean)) {
      report.material.reference = saved.material.reference
      report.material.referenceBundleSha256 = saved.loadedBundleSha256
    }
  }
  if (!report.material.reference) {
    const referencePage = await browser.newPage({ viewport: protocol.viewport, deviceScaleFactor: protocol.deviceScaleFactor })
    try {
      const ref = await openArchivedLab(referencePage, baseline, labUrl)
      report.material.referenceBundleSha256 = ref.loadedBundleSha256
      report.material.reference = await materialShots(referencePage, materialReferenceDir)
      await ref.finish()
      await writeFile(referenceReportPath, JSON.stringify({ referenceOnly: true, comparisonBaseline: previous,
        loadedBundleSha256: ref.loadedBundleSha256, browser: browser.version(), material: { camera: materialCamera, cases: materialCases, reference: report.material.reference } }, null, 2) + '\n')
    } finally { await referencePage.close() }
  }
  check('additional reference images use the accepted ' + previous + ' bundle', report.material.referenceBundleSha256 === before.loadedBundleSha256
    && baselineBundle === before.loadedBundleSha256)
  report.material.current = await materialShots(page, output)
  for (const { id } of materialCases) {
    check('micro view ' + id + ' has matching optics, camera, lights and lid pose',
      JSON.stringify(report.material.current[id].fixed) === JSON.stringify(report.material.reference[id].fixed))
  }
  for (const [name, shots] of [['reference', report.material.reference], ['current', report.material.current]]) {
    check(name + ' material responds to reversed oblique light', shots['open-left'].image.sha256 !== shots['open-right'].image.sha256
      && shots['closed-left'].image.sha256 !== shots['closed-right'].image.sha256)
    const dim = shots['half-dim'].upperSkinPatches, bright = shots['half-bright'].upperSkinPatches
    check(name + ' half-closed upper-lid patches brighten under the stronger light',
      bright.every((patch, i) => patch.relativeDisplayLuminance > dim[i].relativeDisplayLuminance))
  }
  check('the open medial commissure conceals the background under both oblique lights',
    ['open-left', 'open-right'].every(id => report.material.current[id].nasalBackground.pixelsChangingByAtLeast8 === 0
      && report.material.current[id].nasalBackground.unobstructedControlByteDelta > 80))
  await sheet('compare-material.png', [
    { view: 'macro', directory: materialReferenceDir, label: previous.toUpperCase() + ' · 上一验收版' },
    { view: 'macro', directory: output, label: version.toUpperCase() + ' · 本次版本' },
  ], materialCases, .08, .84, .16)
  report.assets = await mainSession.finish()
  check('individual asset responses were archived with byte counts and hashes', Object.keys(report.assets.assets).length > 0
    && Object.values(report.assets.assets).every(asset => asset.bytes > 0 && /^[0-9a-f]{64}$/.test(asset.sha256)))
  const sidecars = Object.keys(report.assets.provenance)
  let periocularSourceValid = true
  if (versionNumber >= 4) {
    const responses = new Map(Object.entries(report.assets.assets).map(([url, info]) => [new URL(url, labUrl).pathname, info]))
    const metadataUrl = '/assets/detail/ocular/v4/lps-periocular/source.json'
    const info = responses.get(metadataUrl)
    const metadata = info && JSON.parse(await readFile(path.join(archiveDirectory, info.file), 'utf8'))
    const fieldUrl = metadata?.file && new URL(metadata.file, new URL(metadataUrl, labUrl)).pathname
    const field = responses.get(fieldUrl)
    const keptSource = report.assets.provenance[metadataUrl.slice(1)]
    report.requestedScan = { metadataUrl, metadata: info, fieldUrl, field }
    periocularSourceValid = Boolean(info && field && keptSource?.sha256 === info.sha256
      && field.sha256 === metadata.gradientSha256 && field.bytes === metadata.width * metadata.height * 16)
  }
  check('scan source, loaded material fields and attribution are archived with matching evidence',
    sidecars.some(file => /LeePerrySmith_License\.txt$/i.test(file)) && sidecars.some(file => /lee-perry-smith\/source\.json$/i.test(file))
    && sidecars.some(file => /CC-BY-3\.0-Legalcode\.txt$/i.test(file)) && sidecars.some(file => /skin-pigment-v3\.source\.json$/i.test(file)) && periocularSourceValid)
  // A fresh context can now render from the bundle AND the verified local texture bytes.
  const replayPage = await browser.newPage({ viewport: protocol.viewport, deviceScaleFactor: protocol.deviceScaleFactor })
  try {
    const replay = await openArchivedLab(replayPage, archiveDirectory, labUrl)
    const recipe = { ...protocol, cameras: { macro: materialCamera.position }, cameraLookAt: materialCamera.target,
      luminance: materialCases[0].luminance, lightAngle: materialCases[0].lightAngle }
    const shot = await pose('macro', materialCases[0], recipe, replayPage)
    const expected = report.material.current[materialCases[0].id]
    const sampled = await upperSkinPatches(replayPage)
    const replayManifest = await replay.finish()
    report.archiveReplay = { bundleSha256: replay.loadedBundleSha256, assets: replayManifest.assets, provenance: replayManifest.provenance,
      maximumPatchLuminanceError: Math.max(...sampled.map((p, i) => Math.abs(p.relativeDisplayLuminance - expected.upperSkinPatches[i].relativeDisplayLuminance))) }
    check('a fresh context reproduces pose and rendered skin luminance from the frozen files',
      JSON.stringify(shot.fixed) === JSON.stringify(expected.fixed) && report.archiveReplay.bundleSha256 === report.loadedBundleSha256
      && report.archiveReplay.maximumPatchLuminanceError < .002)
  } finally { await replayPage.close() }
}

async function run() {
  const session = await openArchivedLab(page, archiveDirectory, labUrl, { recordAssets: !historical && !referenceOnly,
    provenanceSource: { sourceRoot: path.join(root, 'assets', 'detail', 'ocular'), urlPrefix: 'assets/detail/ocular' } })
  report.loadedBundleSha256 = session.loadedBundleSha256
  check('browser loaded the archived bundle', report.loadedBundleSha256 === report.archiveSha256['eye-lab.bundle.js'])
  if (referenceOnly) {
    check('archived reference matches the previous accepted QA report', report.loadedBundleSha256 === before.loadedBundleSha256)
    report.material = { camera: materialCamera, cases: materialCases, reference: await materialShots(page, materialReferenceDir) }
    report.assets = await session.finish()
    return
  }
  if (version === 'v1') check('baseline matches the validated prior release',
    report.loadedBundleSha256 === '7dec2ae328b375a8fb300cd38e8a18b701fbd046b4de060de9f98fad3c44f6ff')
  else {
    if (historical) {
      const accepted = JSON.parse(await readFile(path.join(versionDir, 'check.json')))
      check('historical replay matches the accepted release', accepted.loadedBundleSha256 === report.loadedBundleSha256)
    } else {
      const live = await page.request.get(new URL('/web/eye-lab.bundle.js', labUrl).href)
      check(version + ' equals the real application endpoint', live.ok() && digest(await live.body()) === report.loadedBundleSha256)
      const rebuilt = await build({ absWorkingDir: root, entryPoints: ['web/eye-lab.js'], bundle: true,
        format: 'esm', outfile: 'web/eye-lab.bundle.js', write: false, metafile: true, logLevel: 'silent' })
      report.fromCurrentSourceSha256 = digest(rebuilt.outputFiles[0].contents)
      const sourcePaths = Object.keys(rebuilt.metafile.inputs).filter(name => name.startsWith('web/')).sort()
      report.authoredSourceSha256 = Object.fromEntries(await Promise.all(sourcePaths.map(async name =>
        [name, digest(await readFile(path.join(root, name)))])))
      check('archive matches a clean in-memory build of the current source', report.fromCurrentSourceSha256 === report.loadedBundleSha256)
    }
    check('A/B scenarios and viewport are identical', before.protocolSha256 === report.protocolSha256)
    const intact = await Promise.all(Object.values(before.shots).map(async shot =>
      digest(await readFile(path.join(baseline, shot.image.file))) === shot.image.sha256))
    check('all 12 original ' + previous + ' images keep their recorded hashes', intact.length === 12 && intact.every(Boolean))
  }
  await page.waitForFunction(() => window.eyeLab?.ready)
  for (const view of Object.keys(views)) {
    for (const condition of conditions) {
      const id = view + '-' + condition.id
      const result = await pose(view, condition)
      result.image = await png(id + '.png')
      report.shots[id] = result
      check(id + ' has the specified globe direction, blink and pupil', result.opticalAxisErrorDegrees < .35
        && Math.abs(result.fixed.blink - condition.blink) < .001 && Math.abs(result.fixed.pupilMm - protocol.pupil) < .001)
      if (before) check(id + ' matches the ' + previous + ' camera, lighting, pose, optics seed and time',
        JSON.stringify(before.shots[id].fixed) === JSON.stringify(result.fixed))
    }
    const open = report.shots[view + '-open'], half = report.shots[view + '-half'], closed = report.shots[view + '-closed']
    if (versionNumber >= 5) {
      check(view + ' live upper sheet unfolds from an open return through the halfway and closed poses',
        open.lidSheet?.maximumProjectedRolloverMm > .3 && half.lidSheet?.maximumProjectedRolloverMm < open.lidSheet.maximumProjectedRolloverMm
        && closed.lidSheet?.foldReturnSteps === 0 && [open, half, closed].every(s => s.lidSheet?.sourceMarginCopiedExactly))
    }
    check(view + ' lids traverse an open aperture and reach contact', open.centralLidGapMm > 5
      && half.centralLidGapMm < open.centralLidGapMm && half.centralLidGapMm > .5
      && closed.maxLidGapMm < .08 && closed.minLidGapMm > -.20)
    check(view + ' upper lid follows vertical gaze',
      report.shots[view + '-look-up'].centralUpperMm > report.shots[view + '-look-down'].centralUpperMm + .4)
    for (const [id, yaw, pitch] of [['down-left', -.45, -.32], ['up-right', .52, .33]]) {
      const key = view + '-' + id
      await pose(view, { yaw, pitch, blink: 0 })
      const opened = await changedWhenCorneaHidden()
      await pose(view, { yaw, pitch, blink: 1 })
      const closed = await changedWhenCorneaHidden()
      report.eccentricClosure[key] = { open: opened, closed }
      check(key + ' fully closed lid conceals the cornea', opened.changedByAtLeast8 > 400 && closed.changedByAtLeast8 === 0)
    }
  }
  report.latency = { method: '40 live 60 Hz pose steps with changing lid closure, after eight warmups. Includes CPU, GPU and gl.finish; no vsync.',
    front: await latency('front'), side: await latency('side') }
  if (versionNumber >= 3) await compareMaterials(session)
  else report.assets = await session.finish()
  report.gpu = await page.evaluate(() => {
    const renderer = window.eyeLab.renderer, gl = renderer.getContext(), info = gl.getExtension('WEBGL_debug_renderer_info')
    return { adapter: info && gl.getParameter(info.UNMASKED_RENDERER_WEBGL), contextLost: gl.isContextLost(),
      glError: gl.getError(), programs: renderer.info.programs.map(p => ({
        name: p.name, linked: gl.getProgramParameter(p.program, gl.LINK_STATUS),
      })) }
  })
  check('GPU context and all shader programs are healthy', !report.gpu.contextLost && report.gpu.glError === 0
    && report.gpu.programs.length >= 5 && report.gpu.programs.every(item => item.linked))
  check('no console, runtime, request or HTTP warnings/errors', report.console.length === 0 && report.pageErrors.length === 0
    && report.failedRequests.length === 0 && report.httpErrors.length === 0)
  await sheet('overview.png', [{ view: 'front', directory: output, label: '正面' }, { view: 'side', directory: output, label: '侧面' }])
  if (before) {
    for (const view of Object.keys(views)) {
      await sheet('compare-' + view + '.png', [{ view, directory: baseline, label: previous.toUpperCase() + ' · 上一验收版' },
        { view, directory: output, label: version.toUpperCase() + ' · 本次版本' }])
    }
  }
}
try {
  await run()
} catch (error) {
  report.failures.push(String(error.stack || error))
} finally {
  report.finishedAt = new Date().toISOString()
  report.browser = browser.version()
  const reportPath = referenceOnly ? path.join(materialReferenceDir, 'check-material.json') : path.join(output, 'check.json')
  await mkdir(path.dirname(reportPath), { recursive: true })
  await writeFile(reportPath, JSON.stringify(report, null, 2) + '\n')
  await browser.close()
}
console.log(JSON.stringify({ version, output, referenceOnly, checks: report.tests.length, failures: report.failures, bundle: report.loadedBundleSha256,
  views: Object.keys(report.shots).length, timings: report.latency, errors: report.console }, null, 2))
assert.equal(report.failures.length, 0, 'See evidence/eyelid-' + version + '/check.json')
