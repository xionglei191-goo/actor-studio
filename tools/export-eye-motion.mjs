// Observe the physiological controller at real-time playback speed. Historical
// recordings read their accepted bundle and write only to a fresh temporary directory.
import assert from 'node:assert/strict'
import {chromium} from 'playwright-core'
import {spawn} from 'node:child_process'
import {once} from 'node:events'
import {mkdtemp, readFile, rename, unlink, writeFile} from 'node:fs/promises'
import {tmpdir} from 'node:os'
import path from 'node:path'
import {fileURLToPath} from 'node:url'
import {currentEyelidVersion,eyelidVersions,openArchivedLab,sha256} from './eyelid-archive.mjs'

const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..')
const version=process.argv[2]??currentEyelidVersion
if(!eyelidVersions.includes(version)||process.argv.length>3)throw Error('Pass v5 to export or v1/v2/v3/v4 for a read-only replay.')
const dir=path.join(root,'evidence','eyelid-'+version)
const output=version===currentEyelidVersion?dir:await mkdtemp(path.join(tmpdir(),'eyelid-motion-'+version+'-'))
const qa=JSON.parse(await readFile(path.join(dir,'check.json'),'utf8'))
assert.equal(qa.version,version)
assert.equal(qa.failures.length,0,'Complete the visual checks before rendering the physiological recording.')
const fps=30,seconds=8,errors=[],trace=[]
const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME||'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=d3d11']})
const page=await browser.newPage({viewport:{width:960,height:720},deviceScaleFactor:1})
page.on('pageerror',e=>errors.push(String(e)))
page.on('console',msg=>{if(['error','warning'].includes(msg.type()))errors.push(msg.text())})
const tempMovie=path.join(output,'.realtime-eye-'+process.pid+'.mp4')
const tempData=path.join(output,'.realtime-eye-'+process.pid+'.json')
let ff
try{
  const labUrl=process.env.EYE_LAB_URL||'http://127.0.0.1:8764/web/eye-lab.html'
  const archive=await openArchivedLab(page,dir,labUrl)
  assert.equal(archive.loadedBundleSha256,qa.loadedBundleSha256)
  await page.addStyleTag({content:'header,aside,.viewbar,.caption{display:none!important}.layout{display:block}.viewport{width:960px!important;height:720px!important;min-height:720px!important}'})
  await page.waitForFunction(()=>window.eyeLab.renderer.domElement.width===960&&window.eyeLab.renderer.domElement.height===720)
  await page.evaluate(()=>{
    const l=window.eyeLab;l.setAutomation(true);l.set({view:'front',gaze:'fixed',target:[0,0,650],manual:false,paused:false,photo:false,luminance:64,lightAngle:-35})
    for(const e of l.eyes)e.physiology.reset()
  })
  const ffmpeg=process.env.EYELID_FFMPEG||'F:/LLM/Qwen3-TTS/runtime/audio/ffmpeg.exe'
  ff=spawn(ffmpeg,['-hide_banner','-loglevel','error','-y','-f','image2pipe','-framerate',String(fps),'-vcodec','png','-i','pipe:0','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',tempMovie],{windowsHide:true,stdio:['pipe','ignore','pipe']})
  let stderr='';ff.stderr.on('data',x=>stderr+=x);const finished=once(ff,'close')
  for(let i=0;i<fps*seconds;i++){
    const frame=await page.evaluate(dt=>{const l=window.eyeLab,s=l.step(dt);return{pose:s.eyes[0].pose,png:l.renderer.domElement.toDataURL('image/png').split(',')[1]}},1/fps)
    trace.push(frame.pose)
    if(!ff.stdin.write(Buffer.from(frame.png,'base64')))await once(ff.stdin,'drain')
  }
  ff.stdin.end();const [code]=await finished;if(code)throw Error(stderr)
  const resources=await archive.finish()
  const result={version,createdAt:new Date().toISOString(),bundleSha256:archive.loadedBundleSha256,movieSha256:sha256(await readFile(tempMovie)),
    fps,seconds,width:960,height:720,scope:'Real-time playback of the physiological idle controller.',
    maximumClosure:Math.max(...trace.map(p=>p.blink)),resources,trace,errors}
  if(errors.length||result.maximumClosure<.7)throw Error('Runtime error or no observable blink in the recording: '+errors.join('\n'))
  await writeFile(tempData,JSON.stringify(result,null,2)+'\n')
  await rename(tempMovie,path.join(output,'realtime-eye.mp4'))
  await rename(tempData,path.join(output,'realtime-eye.json'))
  console.log(JSON.stringify({version,file:path.join(output,'realtime-eye.mp4'),frames:trace.length,maximumClosure:result.maximumClosure,errors}))
}finally{
  ff?.stdin.destroy()
  if(ff&&ff.exitCode===null)ff.kill()
  await browser.close()
  for(const file of [tempMovie,tempData])await unlink(file).catch(error=>{if(error.code!=='ENOENT')throw error})
}
