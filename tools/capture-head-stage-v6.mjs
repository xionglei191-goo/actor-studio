import {chromium} from 'playwright-core'
import {mkdir,writeFile} from 'node:fs/promises'
const out=process.argv[2]??'.cache/head-stage-v6/first';await mkdir(out,{recursive:true})
const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--use-angle=d3d11','--autoplay-policy=no-user-gesture-required']})
const errors=[],resources=[]
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}})
 page.on('pageerror',e=>errors.push(String(e)));page.on('console',m=>{if(['error','warning'].includes(m.type()))errors.push(m.text())})
 page.on('response',r=>{if(r.status()>=400)resources.push({url:r.url(),status:r.status()})})
 await page.goto('http://127.0.0.1:8767/',{waitUntil:'networkidle',timeout:120000});await page.waitForFunction(()=>window.headStage?.ready,null,{timeout:120000})
 const ready=await page.evaluate(()=>({state:window.headStage.settings.identity,rig:!!window.headStage.rig,status:document.getElementById('status').textContent}))
 if(ready.state!=='fitted'||!ready.rig)throw Error(JSON.stringify(ready))
 await page.evaluate(()=>{const h=window.headStage;h.setAutomation(true)})
 for(const [name,view,blink,jaw] of [['face','face',0,0],['eyes','eyes',0,0],['half','eyes',.5,0],['closed','eyes',1,0],['jaw','face',0,.32],['side','side',0,0]]){
  await page.evaluate(async([view,blink,jaw])=>{const h=window.headStage;await h.set({view,manual:true,blink,jaw});h.step(1/30)},[view,blink,jaw])
  await page.locator('canvas').screenshot({path:`${out}/${name}.png`})
 }
 await page.evaluate(()=>window.headStage.sampleAt(2.0));await page.locator('canvas').screenshot({path:`${out}/sample.png`})
 const report=await page.evaluate(()=>{const h=window.headStage,g=h.renderer.getContext();return{snapshot:h.snapshot(),glError:g.getError(),contextLost:g.isContextLost()}})
 await writeFile(`${out}/check.json`,JSON.stringify({...report,errors,resources},null,2));console.log(JSON.stringify({out,errors,resources,glError:report.glError}))
 if(errors.length||resources.length||report.glError)process.exitCode=1
}catch(error){await writeFile(`${out}/failure.json`,JSON.stringify({error:String(error),errors,resources},null,2));throw error}
finally{await browser.close()}
