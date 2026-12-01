import { chromium } from 'playwright-core'
import { writeFile, mkdir, readFile } from 'node:fs/promises'
import {createHash} from 'node:crypto'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const output=process.argv[2]?path.resolve(root,process.argv[2]):path.join(root,'evidence')
await mkdir(output,{recursive:true})
const browser = await chromium.launch({
  executablePath: process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe',
  headless: true,
  args: ['--autoplay-policy=no-user-gesture-required', '--use-angle=d3d11'],
})
const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 1 })
const errors = []
const resourceErrors = []
page.on('pageerror', error => errors.push(String(error)))
page.on('console', message => { if(message.type()==='error'&&!message.text().startsWith('Failed to load resource:')) errors.push(message.text()) })
page.on('response', response => {if(response.status()>=400) resourceErrors.push({url:response.url(),status:response.status()})})
const report = { date: new Date().toISOString(), checks: [] }
report.sourceSHA256={}
for(const file of ['web/studio.bundle.js','web/ocular/actor-lid-bridge-v5.js','web/ocular/lid-sheet-v5.js','assets/detailed-actor.glb'])report.sourceSHA256[file]=createHash('sha256').update(await readFile(path.join(root,file))).digest('hex')

async function capture(name) {
  await page.locator('#stage').screenshot({ path: path.join(output, `detail-${name}.png`) })
}

async function slider(id, value) {
  await page.locator('#' + id).evaluate((element, next) => {
    element.value = String(next)
    element.dispatchEvent(new Event('input', { bubbles: true }))
  }, value)
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))))
}

try {
  await page.goto('http://127.0.0.1:8764/?view=detail', { waitUntil: 'networkidle' })
  await page.waitForFunction(() => window.actorStudio?.stats.state === 'ready', {}, { timeout: 120000 })
  report.scene = await page.evaluate(() => window.actorStudio.sceneStats())
  if (report.scene.active !== 'detail') throw new Error('Detailed actor was not loaded')
  if (!report.scene.meshes.every(mesh => mesh.finite)) throw new Error('Invalid vertex position')
  report.binding = await page.evaluate(() => window.actorStudio.detail())
  if (report.binding.graphError) throw new Error(report.binding.graphError)
  await capture('front')
  await page.locator('#detail-angle').click()
  await capture('three-quarter')
  await page.locator('#detail-angle').click()
  await page.locator('[data-focus=eyes]').click()
  await capture('eyes-open')
  await page.locator('#detail-inspector').evaluate(element => { element.open = true })
  if (!report.binding.optics?.eyes) throw new Error('Two-interface optical eyes were not bound')
  await page.locator('[data-focus=leftEye]').click()
  await capture('single-eye')
  const opticalEye = await page.locator('#canvas').screenshot()
  await page.locator('#detail-optics').uncheck()
  const standardEye = await page.locator('#canvas').screenshot()
  if(opticalEye.equals(standardEye)) throw new Error('Optical path does not affect the iris')
  await page.locator('#detail-optics').check()
  await slider('detail-pupil',1)
  await capture('pupil-large')
  await slider('detail-pupil',-.6)
  await capture('pupil-small')
  await slider('detail-pupil',0)
  await slider('detail-gaze-x',.6)
  await capture('gaze-side')
  await slider('detail-gaze-x',0)
  await slider('detail-light',.9)
  await capture('eye-light-right')
  await slider('detail-light',-.6)
  await page.locator('[data-focus=eyes]').click()
  report.checks.push('single eye, two-interface optics, pupil, gaze and moving light')
  const withPores = await page.locator('#canvas').screenshot()
  await page.locator('#detail-pores').uncheck()
  const withoutPores = await page.locator('#canvas').screenshot()
  if (withPores.equals(withoutPores)) throw new Error('Micro-surface control did not change the rendered image')
  await page.locator('#detail-pores').check()
  report.checks.push('micro-surface control changes rendered pixels')
  await slider('detail-blink', .5)
  await capture('eyes-half')
  await slider('detail-blink', 1)
  await capture('eyes-closed')
  report.closedEyes = await page.evaluate(() => window.actorStudio.detail())
  if(!report.closedEyes.eyelids?.displayed)throw Error('New eyelid bridge is not displayed on the production actor')
  await page.locator('#detail-eyelids').uncheck()
  await capture('eyes-closed-original')
  if((await page.evaluate(()=>window.actorStudio.detail())).eyelids.displayed)throw Error('Eyelid switch did not restore original face')
  await page.locator('#detail-eyelids').check()
  await page.locator('#detail-ocular').uncheck()
  if((await page.evaluate(()=>window.actorStudio.detail())).eyelids.displayed)throw Error('Disabled ocular system left new tissue visible')
  await page.locator('#detail-ocular').check()
  if(!(await page.evaluate(()=>window.actorStudio.detail())).eyelids.displayed)throw Error('Ocular system did not restore new tissue')
  report.checks.push('continuous eyelid bridge and optical fallback switches')
  await page.locator('#detail-graph').uncheck()
  const withoutGraph = await page.locator('#canvas').screenshot()
  await page.locator('#detail-graph').check()
  const withGraph = await page.locator('#canvas').screenshot()
  if (withGraph.equals(withoutGraph)) throw new Error('Local deformation control did not change the closed-eye result')
  report.checks.push('learned local deformation is visible on closure')
  await slider('detail-blink', 0)
  await page.locator('[data-focus=mouth]').click()
  await slider('detail-jaw', .65)
  await capture('mouth-open')
  report.openMouth = await page.evaluate(() => window.actorStudio.detail())
  await page.locator('#detail-reset').click()
  await page.locator('[data-focus=head]').click()
  await page.locator('#detail-wire').check()
  await capture('wireframe')
  await page.locator('#detail-wire').uncheck()
  report.checks.push('front, oblique, eyes, mouth and wireframe captures')

  await page.locator('#sample').click()
  await page.waitForFunction(() => window.actorStudio.stats.seconds > .5, {}, { timeout: 30000 })
  await capture('speaking')
  report.movingGraph = await page.evaluate(() => window.actorStudio.detail())
  await page.waitForFunction(() => window.actorStudio.stats.state === 'done', {}, { timeout: 60000 })
  report.playback = await page.evaluate(() => ({ ...window.actorStudio.stats }))
  if (report.playback.frames < 30 || report.playback.painted < 8) throw new Error('Insufficient synchronized poses')
  report.checks.push('real recorded speech and generated motion complete')

  await page.locator('#sample').click()
  await page.waitForFunction(() => window.actorStudio.stats.seconds > .1)
  await page.locator('#stop').click()
  if (!(await page.locator('#play').isEnabled())) throw new Error('Stop did not release playback')
  await page.locator('#closeup').click()
  await page.waitForFunction(() => document.querySelector('#closeup').getAttribute('aria-pressed') === 'true')
  await page.locator('#wide').click()
  await page.waitForFunction(() => document.querySelector('#wide').getAttribute('aria-pressed') === 'true')
  await page.locator('#detailed').click()
  await page.waitForFunction(() => document.querySelector('#detailed').getAttribute('aria-pressed') === 'true')
  report.checks.push('stop and all actor switches')
  await page.setViewportSize({ width: 390, height: 844 })
  await capture('mobile')
  if (await page.evaluate(() => document.documentElement.scrollWidth > innerWidth + 1)) throw new Error('Mobile overflow')
  report.checks.push('390 px layout')
  if (errors.length) throw new Error(errors.join('\n'))
  report.resourceErrors=resourceErrors
  if(resourceErrors.some(item=>!item.url.endsWith('/favicon.ico'))) throw new Error(JSON.stringify(resourceErrors))
  report.errors = errors
  report.passed = true
  console.log(JSON.stringify({ passed: true, checks: report.checks, playback: report.playback }, null, 2))
} catch (error) {
  report.passed = false
  report.error = String(error.stack || error)
  report.errors = errors
  console.error(report.error)
  process.exitCode = 1
} finally {
  await writeFile(path.join(output, 'detail-player.json'), JSON.stringify(report, null, 2))
  await browser.close()
}
