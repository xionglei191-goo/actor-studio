import {chromium} from 'playwright-core'
import assert from 'node:assert/strict'
import {mkdir,writeFile} from 'node:fs/promises'
const out=process.argv[2]??'evidence/head-stage-v6/runtime';await mkdir(out,{recursive:true})
const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--use-angle=d3d11','--autoplay-policy=no-user-gesture-required']})
const errors=[],badResources=[],report={}
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}})
 page.on('pageerror',e=>errors.push(String(e)))
 page.on('console',m=>{if(m.type()==='error')errors.push(m.text())})
 page.on('response',r=>{if(r.status()>=400)badResources.push({url:r.url(),status:r.status()})})
 await page.goto('http://127.0.0.1:8767/',{waitUntil:'networkidle',timeout:120000})
 await page.waitForFunction(()=>headStage?.ready&&headStage.rig,null,{timeout:120000})
 await page.evaluate(()=>headStage.setAutomation(true))
 report.neutral=await page.evaluate(()=>headStage.snapshot())
 report.pupils=[]
 for(const pupil of [2,6]){
  report.pupils.push(await page.evaluate(async pupil=>{await headStage.set({view:'eyes',manual:true,blink:0,jaw:0,pupil});headStage.step();return headStage.rig.optics.getStats().map(e=>e.optics.pupilDiameter)},pupil))
  await page.locator('canvas').screenshot({path:`${out}/pupil-${pupil}.png`})
 }
 assert.deepEqual(report.pupils,[[2,2],[6,6]])
 await page.evaluate(async()=>{await headStage.set({view:'face',manual:false,pupil:null});headStage.setAutomation(false);await headStage.performance.start({preview:true})})
 await page.waitForFunction(()=>['done','error'].includes(headStage.performance.getStats().state),null,{timeout:30000})
 report.sample=await page.evaluate(()=>headStage.performance.getStats())
 assert.equal(report.sample.state,'done');assert.equal(report.sample.frames,134);assert.equal(report.sample.samples,107520);assert.equal(report.sample.underruns,0);assert(report.sample.painted>20)
 await page.evaluate(()=>headStage.performance.start({preview:true}))
 await page.waitForFunction(()=>headStage.performance.getStats().state==='playing')
 await page.evaluate(()=>headStage.performance.stop())
 report.stopped=await page.evaluate(()=>({active:headStage.performance.active,state:headStage.performance.getStats().state}))
 assert.equal(report.stopped.active,false);assert.equal(report.stopped.state,'idle')
 if(process.argv.includes('--live')){
  await page.evaluate(()=>headStage.performance.start({preview:false,text:'你好，我正在调整眼睑，让眨眼更自然。'}))
  await page.waitForFunction(()=>['done','error'].includes(headStage.performance.getStats().state),null,{timeout:120000})
  report.live=await page.evaluate(()=>headStage.performance.getStats());assert.equal(report.live.state,'done');assert.equal(report.live.underruns,0)
 }
 await page.evaluate(()=>headStage.setAutomation(true))
 await page.evaluate(()=>headStage.set({identity:'source',view:'face'}))
 report.source=await page.evaluate(()=>({ready:headStage.ready,identity:headStage.settings.identity,rig:!!headStage.rig}))
 assert.equal(report.source.identity,'source');assert.equal(report.source.rig,false)
 await page.evaluate(()=>headStage.set({identity:'fitted',view:'eyes',manual:true,blink:.5,jaw:0}))
 await page.evaluate(()=>headStage.step())
 report.restored=await page.evaluate(()=>({ready:headStage.ready,rig:!!headStage.rig,error:headStage.renderer.getContext().getError(),lost:headStage.renderer.getContext().isContextLost()}))
 assert(report.restored.ready&&report.restored.rig);assert.equal(report.restored.error,0);assert.equal(report.restored.lost,false)
 await page.locator('canvas').screenshot({path:`${out}/restored.png`})
 report.errors=errors;report.badResources=badResources;assert.deepEqual(errors,[]);assert.deepEqual(badResources,[])
 console.log(JSON.stringify({sample:report.sample,live:report.live,stopped:report.stopped,restored:report.restored,errors}))
}catch(error){report.failure=String(error);throw error}
finally{await writeFile(`${out}/check.json`,JSON.stringify(report,null,2));await browser.close()}
