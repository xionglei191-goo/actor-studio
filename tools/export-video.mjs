import { chromium } from 'playwright-core'
import { spawn } from 'node:child_process'
import { once } from 'node:events'
import { readFile } from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const detailed = process.argv.includes('--detail')
const side = process.argv.slice(2).find(argument => argument !== '--detail')
if (side && !['left','right'].includes(side)) throw Error('Expected left or right for a context comparison')
const clipFolder = path.join(root, '.cache/context-pair')
const sample = JSON.parse(await readFile(side ? path.join(clipFolder, side+'.json') : path.join(root, 'web/sample.json'), 'utf8'))
const wav = side ? path.join(clipFolder, 'voice.wav') : path.join(root, 'evidence/voice-stream.wav')
const output = side ? path.join(clipFolder, side+(detailed?'-detail':'')+'.mp4') :
  path.join(root,detailed?'evidence/detail-demo.mp4':'evidence/portrait-demo.mp4')
const rate = sample.packets[0].rate
const duration = sample.packets.at(-1).samples / rate
const browser = await chromium.launch({
  executablePath: process.env.CHROME || 'C:/Program Files/Google/Chrome/Application/chrome.exe',
  args: detailed ? ['--use-angle=d3d11'] : ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
})
let encoder
try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 820 }, deviceScaleFactor: 1 })
  if (side) await page.route('**/web/sample.json', route => route.fulfill({ json: sample }))
  await page.goto('http://127.0.0.1:8764/?export=1'+(detailed?'&view=detail':''))
  await page.waitForFunction(() => window.actorStudio?.stats.state === 'ready', {}, {timeout:120000})
  // Keep camera and retargeting identical to the interactive portrait, including its audio clock offset.
  const width=detailed?1080:960,height=detailed?1080:640
  await page.addStyleTag({ content: `#stage{width:${width}px;height:${height}px;aspect-ratio:auto}` })
  await page.waitForFunction(w => document.getElementById('canvas').width === w,width)
  const ffmpeg = process.env.ACTOR_FFMPEG || 'F:/LLM/Qwen3-TTS/runtime/audio/ffmpeg.exe'
  encoder = spawn(ffmpeg, ['-v','error','-y','-f','image2pipe','-framerate','30','-c:v','mjpeg','-i','pipe:0',
    '-i',wav,'-c:v','libx264','-crf','17','-pix_fmt','yuv420p',
    '-c:a','aac','-b:a','128k','-t',duration.toFixed(6),'-movflags','+faststart',output],
    { windowsHide: true, stdio: ['pipe','ignore','inherit'] })
  const finished = once(encoder, 'close')
  for (let i = 0; i < Math.ceil(duration * 30); i++) {
    const jpeg = await page.evaluate(t => window.actorStudio.sampleFrame(t), i / 30)
    if (!encoder.stdin.write(Buffer.from(jpeg, 'base64'))) await once(encoder.stdin, 'drain')
  }
  encoder.stdin.end()
  const [code] = await finished
  if (code !== 0) throw Error('Video encoder returned ' + code)
  console.log('Rendered', Math.ceil(duration * 30), 'frames at 30 fps from', sample.model)
} finally {
  if (encoder && encoder.exitCode == null) encoder.kill()
  await browser.close()
}
