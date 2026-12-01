import {chromium} from 'playwright-core'
import {writeFile} from 'node:fs/promises'
import {fileURLToPath} from 'node:url'
import path from 'node:path'
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..')
const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--use-angle=d3d11','--autoplay-policy=no-user-gesture-required']})
const page=await browser.newPage({viewport:{width:1440,height:1000},deviceScaleFactor:1}),errors=[],report={date:new Date().toISOString(),checks:[]}
page.on('pageerror',e=>errors.push(String(e)));page.on('console',m=>{if(m.type()==='error'&&!m.text().startsWith('Failed to load resource'))errors.push(m.text())})
const wait=ms=>page.waitForTimeout(ms)
try{
  await page.goto('http://127.0.0.1:8764/?view=detail',{waitUntil:'networkidle'})
  await page.waitForFunction(()=>window.actorStudio?.stats.state==='ready',{}, {timeout:120000})
  await wait(1200)
  report.initial=await page.evaluate(()=>window.actorStudio.detail().ocular)
  if(report.initial.eyes.length!==2)throw Error('Missing binocular module')
  if(report.initial.eyes.some(e=>e.gazeErrorDeg>.7))throw Error('Camera gaze did not settle')
  report.checks.push('Both visible eye axes converge on the camera')
  await page.locator('#detail-angle').click();await wait(1500)
  report.side=await page.evaluate(()=>window.actorStudio.detail().ocular)
  if(report.side.eyes.some(e=>e.gazeErrorDeg>1))throw Error('Oblique camera exceeds the legacy eye morph limits')
  report.checks.push('Physical eye rotation reaches the actual oblique camera beyond legacy morph limits')
  await page.locator('#detail-angle').click();await wait(500)
  await page.locator('#detail-inspector').evaluate(e=>e.open=true)
  await page.locator('[data-focus=leftEye]').click();await wait(600)
  await page.locator('#stage').screenshot({path:path.join(root,'evidence','ocular-actor-close.png')})
  await page.locator('#detail-ocular').uncheck();await wait(100)
  const legacy=await page.locator('#canvas').screenshot()
  await page.locator('#detail-ocular').check();await wait(500)
  const changed=await page.locator('#canvas').screenshot();if(legacy.equals(changed))throw Error('Module switch has no visible effect')
  report.checks.push('New and preserved legacy optics can be switched')
  await page.locator('[data-focus=head]').click();await page.locator('#sample').click()
  const poses=[]
  while(true){const data=await page.evaluate(()=>({state:window.actorStudio.stats.state,ocular:window.actorStudio.detail().ocular}));if(data.state==='done')break;if(data.state==='playing')poses.push(data.ocular);await wait(80);if(poses.length>120)throw Error('Speech did not finish')}
  report.playback=await page.evaluate(()=>({...window.actorStudio.stats}))
  const errorsDeg=poses.flatMap(p=>p.eyes.map(e=>e.gazeErrorDeg)).sort((a,b)=>a-b)
  report.movingHeadGaze={samples:errorsDeg.length,medianDeg:errorsDeg[Math.floor(errorsDeg.length*.5)],p95Deg:errorsDeg[Math.floor(errorsDeg.length*.95)],maxDeg:errorsDeg.at(-1)}
  if(errorsDeg.length<20||report.movingHeadGaze.p95Deg>2)throw Error('Gaze did not compensate for learned head motion')
  if(report.playback.underruns!==0)throw Error('Speech underrun')
  report.checks.push('Eye target remains stable while learned head and speech motion play')
  const before=await page.evaluate(()=>window.actorStudio.detail().ocular.eyes[0].pose.time);await wait(450)
  const after=await page.evaluate(()=>window.actorStudio.detail().ocular.eyes[0].pose.time)
  if(after-before<.3)throw Error('Physiology stopped between utterances')
  report.checks.push('Physiology continues in idle after speech')
  await page.locator('#stage').screenshot({path:path.join(root,'evidence','ocular-actor.png')})
  report.errors=errors;report.passed=errors.length===0
  if(errors.length)throw Error(errors.join('\n'))
}catch(e){report.passed=false;report.failure=String(e);report.errors=errors;process.exitCode=1}
finally{await writeFile(path.join(root,'evidence','ocular-actor.json'),JSON.stringify(report,null,2));console.log(JSON.stringify(report,null,2));await browser.close()}
