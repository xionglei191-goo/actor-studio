// node tools/export-eyelid.mjs v5
// Pair the new recording with the previous frozen film. Historical runs verify existing movies.
import assert from 'node:assert/strict'
import { spawn, execFile } from 'node:child_process'
import { once } from 'node:events'
import { readFile, rename, unlink, writeFile } from 'node:fs/promises'
import { promisify } from 'node:util'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'
import { currentEyelidVersion, eyelidVersions, previousEyelidVersion, openArchivedLab, sha256 } from './eyelid-archive.mjs'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const version = process.argv[2] || currentEyelidVersion
if (!eyelidVersions.includes(version) || process.argv.length > 3) throw Error('Pass v5 to export, or v1/v2/v3/v4 to verify archived films.')
const previous = previousEyelidVersion(version)
const output = path.join(root, 'evidence', 'eyelid-' + version)
const oldFolder = path.join(root, 'evidence', 'eyelid-' + previous)
const fps = 24, duration = 6
const ffmpeg = process.env.EYELID_FFMPEG || 'F:/LLM/Qwen3-TTS/runtime/audio/ffmpeg.exe'
const ffprobe = process.env.EYELID_FFPROBE || path.join(path.dirname(ffmpeg), 'ffprobe.exe')
const labUrl = process.env.EYE_LAB_URL || 'http://127.0.0.1:8764/web/eye-lab.html'
const runFile = promisify(execFile)
const json = async file => JSON.parse(await readFile(file, 'utf8'))
const hashFile = async file => sha256(await readFile(file))

if (version !== currentEyelidVersion) {
  // The first acceptance predates release.json; its movie was sealed by the v2 release.
  const manifestDir = version === 'v1' ? path.join(root, 'evidence', 'eyelid-v2') : output
  const release = await json(path.join(manifestDir, 'release.json'))
  for (const file of version === 'v1' ? ['blink.mp4'] : ['blink.mp4', 'compare-blink.mp4']) {
    const actual = await hashFile(path.join(output, file))
    assert.equal(actual, release.artifacts['evidence/eyelid-' + version + '/' + file].sha256)
  }
  console.log('Verified archived ' + version + ' films.')
} else {
  await exportPair()
}

async function encode(args, producer) {
  const ff = spawn(ffmpeg, ['-hide_banner', '-loglevel', 'error', '-y', ...args], {
    stdio: [producer ? 'pipe' : 'ignore', 'ignore', 'pipe'], windowsHide: true,
  })
  let stderr = ''
  ff.stderr.on('data', chunk => { stderr += chunk })
  const finished = once(ff, 'close')
  try {
    if (producer) { await producer(ff.stdin); ff.stdin.end() }
    const [code] = await finished
    if (code) throw Error('ffmpeg ' + code + ': ' + stderr)
  } catch (error) {
    ff.stdin?.destroy()
    ff.kill()
    await finished.catch(() => {})
    throw error
  }
}

async function probe(file) {
  const { stdout } = await runFile(ffprobe, ['-v', 'error', '-select_streams', 'v:0', '-show_entries',
    'stream=width,height,r_frame_rate,nb_frames:format=duration', '-of', 'json', file], { windowsHide: true })
  const stats = JSON.parse(stdout)
  return { width: stats.streams[0].width, height: stats.streams[0].height, fps: stats.streams[0].r_frame_rate,
    frames: Number(stats.streams[0].nb_frames), seconds: Number(stats.format.duration) }
}

function closure(t) {
  const smooth = value => { const x = Math.max(0, Math.min(1, value)); return x * x * (3 - 2 * x) }
  if (t < 1) return 0
  if (t < 2) return .5 * smooth(t - 1)
  if (t < 2.6) return .5
  if (t < 3.4) return .5 + .5 * smooth((t - 2.6) / .8)
  if (t < 4.1) return 1
  return 1 - smooth((t - 4.1) / 1.2)
}

async function exportPair() {
  const accepted = await json(path.join(oldFolder, 'release.json'))
  const oldVideo = path.join(oldFolder, 'blink.mp4'), oldVideoHash = await hashFile(oldVideo)
  assert.equal(oldVideoHash, accepted.artifacts['evidence/eyelid-' + previous + '/blink.mp4'].sha256)
  assert.equal(await hashFile(path.join(oldFolder, 'eye-lab.bundle.js')), accepted.currentBundle.sha256)
  const qa = await json(path.join(output, 'check.json'))
  assert.equal(qa.version, version)
  assert.equal(qa.comparisonBaseline, previous)
  assert.equal(qa.failures.length, 0, 'Complete the current visual/functional captures before video export.')
  const browser = await chromium.launch({ headless: true,
    executablePath: process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe', args: ['--use-angle=d3d11'] })
  const page = await browser.newPage({ viewport: { width: 720, height: 720 }, deviceScaleFactor: 1 })
  const errors = []
  page.on('pageerror', e => errors.push(String(e)))
  page.on('console', m => { if (['error', 'warning'].includes(m.type())) errors.push(m.text()) })
  const tempBlink = path.join(output, '.blink-' + process.pid + '.mp4')
  const tempPair = path.join(output, '.compare-blink-' + process.pid + '.mp4')
  try {
    const archive = await openArchivedLab(page, output, labUrl)
    assert.equal(archive.loadedBundleSha256, qa.loadedBundleSha256)
    await page.addStyleTag({ content: 'header,aside,.viewbar,.caption{display:none!important}.layout{display:block;min-height:720px}.viewport{width:720px!important;height:720px!important;min-height:720px!important}' })
    await page.waitForFunction(() => window.eyeLab.renderer.domElement.width === 720 && window.eyeLab.renderer.domElement.height === 720)
    const fixed = await page.evaluate(() => {
      const lab = window.eyeLab
      lab.set({ view: 'front', gaze: 'fixed', target: [0, 0, 650], manual: true, pupil: 3.4, blink: 0, luminance: 64, lightAngle: -35 })
      lab.eyes[0].physiology.reset()
      const snap = lab.step(1.2)
      lab.set({ paused: true })
      return { cameraWorld: lab.camera.matrixWorld.toArray(), projection: lab.camera.projectionMatrix.toArray(),
        target: snap.target, pupil: snap.eyes[0].pose.pupilDiameter, time: snap.eyes[0].pose.time }
    })
    const codec = ['-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart']
    await encode(['-f', 'image2pipe', '-framerate', String(fps), '-vcodec', 'png', '-i', 'pipe:0', ...codec, tempBlink], async stream => {
      for (let i = 0; i < fps * duration; i++) {
        const image = await page.evaluate(blink => {
          const lab = window.eyeLab
          lab.set({ blink }); lab.render()
          return lab.renderer.domElement.toDataURL('image/png').split(',')[1]
        }, closure(i / fps))
        if (!stream.write(Buffer.from(image, 'base64'))) await once(stream, 'drain')
      }
    })
    const caption = (label, x) => "drawtext=fontfile='C\\:/Windows/Fonts/arial.ttf':text='" + label.toUpperCase()
      + "':x=" + x + ":y=20:fontsize=25:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=8"
    const sideBySide = '[0:v][1:v]hstack=inputs=2,' + caption(previous,22) + ',' + caption(version,742) + '[v]'
    await encode(['-i', oldVideo, '-i', tempBlink, '-filter_complex', sideBySide, '-map', '[v]', ...codec, tempPair])
    const [baselineStream, currentStream, comparisonStream] = await Promise.all([probe(oldVideo), probe(tempBlink), probe(tempPair)])
    for (const clip of [baselineStream, currentStream, comparisonStream]) {
      assert.equal(clip.frames, fps * duration); assert.equal(clip.fps, '24/1'); assert.equal(clip.height, 720); assert.equal(clip.seconds, duration)
    }
    assert.equal(baselineStream.width, 720); assert.equal(currentStream.width, 720); assert.equal(comparisonStream.width, 1440)
    assert.equal(errors.length, 0, errors.join('\n'))
    const resources = await archive.finish()
    const files = { previousMovieSha256: oldVideoHash, currentMovieSha256: await hashFile(tempBlink), comparisonSha256: await hashFile(tempPair) }
    await rename(tempBlink, path.join(output, 'blink.mp4'))
    await rename(tempPair, path.join(output, 'compare-blink.mp4'))
    await writeFile(path.join(output, 'video.json'), JSON.stringify({ createdAt: new Date().toISOString(),
      scope: 'Six-second controlled slow closure, for inspecting lid deformation.', previous, current: version,
      bundleSha256: { [previous]: accepted.currentBundle.sha256, [version]: archive.loadedBundleSha256 },
      files, resources, baselineStream, currentStream, comparisonStream, fixed, errors }, null, 2) + '\n')
    console.log(path.join(output, 'compare-blink.mp4'))
  } finally {
    await browser.close()
    for (const file of [tempBlink, tempPair]) await unlink(file).catch(error => { if (error.code !== 'ENOENT') throw error })
  }
}
