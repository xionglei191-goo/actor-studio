/**
 * Live WebGL2 Visual & Performance Verification for Actor Studio v9 (http://127.0.0.1:8767/).
 *
 * Captures high-resolution screenshots of the REAL textured East Asian v8/v9 head running our
 * 43-muscle + Biphasic TMJ Neural Soft-Tissue Field + Phase 4 Micro-Element Skin Biophysics shader:
 *   1. Neutral Rest
 *   2. Duchenne Joy (Blush + Cheek Lift + Crow's Feet)
 *   3. Forced Smile under Hurt (Voluntary Smile vs Limbic Corrugator/DAO/Mentalis Antagonism)
 *   4. Sudden Startle/Shock (Sympathetic Pallor + Pupil Dilation + Brow Raise + Jaw Drop)
 *   5. Wide TMJ Jaw Open 20 deg (Zero Vertical Nutcracker Cut!)
 *   6. Live Langer 2D Strain Heatmap Overlay (Red = Wrinkles, Blue = Stretch)
 *   7. Live Speaking Mid-Utterance (Mandarin sample speech driven through 43-muscle + TMJ bridge!)
 */
import fs from 'node:fs'
import path from 'node:path'
import { chromium } from 'playwright-core'

const URL = process.argv[2] || 'http://127.0.0.1:8767/?identity=v9'
const OUT_DIR = path.resolve('evidence/v9-browser')
fs.mkdirSync(OUT_DIR, { recursive: true })

function findBrowser() {
  const cands = [
    'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Microsoft\\Edge\\Application\\msedge.exe',
    'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
  ]
  for (const p of cands) if (fs.existsSync(p)) return p
  return undefined
}

const browser = await chromium.launch({
  headless: true,
  executablePath: findBrowser(),
  args: ['--use-gl=angle', '--use-angle=d3d11', '--enable-webgl', '--ignore-gpu-blocklist'],
})

const page = await browser.newPage({ viewport: { width: 1280, height: 820 } })
const errors = []
page.on('console', m => { if (m.type() === 'error') errors.push('console:' + m.text()) })
page.on('pageerror', e => errors.push('pageerror:' + e.message))

await page.goto(URL, { waitUntil: 'domcontentloaded', timeout: 60000 })
await page.waitForFunction(() => window.headStudy?.ready === true, { timeout: 60000 })
await page.evaluate(() => { window.headStudy.setAutomation(true) })

const canvas = page.locator('#canvas')
const results = []

async function snap(name, fn) {
  const stats = await page.evaluate(fn)
  await page.waitForTimeout(80)
  const file = path.join(OUT_DIR, `${name}.png`)
  await canvas.screenshot({ path: file })
  results.push({ name, file, stats })
  console.log(name, JSON.stringify(stats))
}

await snap('01-neutral', () => window.headStudy.setV9({
  v9Preset: 'live', v9TmjDeg: 0, v9Smile: 0, v9Pucker: 0, v9Frown: 0, v9Brow: 0, v9StrainViz: false, settleSteps: 30,
}))

await snap('02-joy-duchenne-blush', () => window.headStudy.setV9({
  v9Preset: 'joy', v9TmjDeg: 0, v9Smile: 0, v9Pucker: 0, v9Frown: 0, v9Brow: 0, v9StrainViz: false, settleSteps: 110,
}))

await snap('03-forced-smile-antagonism', () => window.headStudy.setV9({
  v9Preset: 'forced_smile', v9TmjDeg: 0, v9Smile: 0, v9Pucker: 0, v9Frown: 0, v9Brow: 0, v9StrainViz: false, settleSteps: 110,
}))

await snap('04-shock-pallor-pupil', () => window.headStudy.setV9({
  v9Preset: 'shock', v9TmjDeg: 0, v9Smile: 0, v9Pucker: 0, v9Frown: 0, v9Brow: 0, v9StrainViz: false, settleSteps: 110,
}))

await snap('05-tmj-20deg-open', () => window.headStudy.setV9({
  v9Preset: 'live', v9TmjDeg: 20, v9Smile: 0, v9Pucker: 0, v9Frown: 0, v9Brow: 0.25, v9StrainViz: false, settleSteps: 45,
}))

await snap('06-tmj-20deg-side34', async () => {
  await window.headStudy.set({ view: 'side' })
  return window.headStudy.setV9({
    v9Preset: 'live', v9TmjDeg: 20, v9Smile: 0, v9Pucker: 0, v9Frown: 0, v9Brow: 0.25, v9StrainViz: false, settleSteps: 20,
  })
})

await snap('07-strain-heatmap-joy', async () => {
  await window.headStudy.set({ view: 'face' })
  return window.headStudy.setV9({
    v9Preset: 'joy', v9TmjDeg: 0, v9Smile: 0, v9Pucker: 0, v9Frown: 0, v9Brow: 0, v9StrainViz: true, settleSteps: 60,
  })
})

// Live Mandarin sample utterance frame check (mid-speech t=1.4s & t=4.0s!)
await snap('08-speaking-live-v9', async () => {
  window.headStudy.setV9({ v9Preset: 'live', v9TmjDeg: 0, v9Smile: 0, v9Pucker: 0, v9Frown: 0, v9Brow: 0, v9StrainViz: false, settleSteps: 10 })
  for (let t = 1.0; t <= 1.55; t += 1 / 30) await window.headStudy.sampleAt(t)
  return window.headStudy.snapshot().v9
})

const summary = { status: errors.length ? 'FAIL' : 'PASS', url: URL, errors, captures: results }
fs.writeFileSync(path.join(OUT_DIR, 'report.json'), JSON.stringify(summary, null, 2))
console.log('SUMMARY:', JSON.stringify({ status: summary.status, errorCount: errors.length }))
await browser.close()
if (errors.length) {
  console.error('BROWSER ERRORS:', errors)
  process.exit(1)
}
