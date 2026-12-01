import {chromium} from 'playwright-core'
import {mkdir,writeFile} from 'node:fs/promises'
const out='.cache/head-stage-v6/sclera';await mkdir(out,{recursive:true})
const browser=await chromium.launch({executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',headless:true,args:['--use-angle=d3d11']})
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000}}),errors=[]
 page.on('pageerror',e=>errors.push(String(e)))
 await page.goto('http://127.0.0.1:8767/',{waitUntil:'networkidle',timeout:120000})
 await page.waitForFunction(()=>headStage?.ready,null,{timeout:120000})
 await page.evaluate(async()=>{headStage.setAutomation(true);await headStage.set({view:'eyes',manual:true,blink:0,jaw:0});headStage.step()})
 for(const action of ['base','no-shadow','no-map','no-wet']){
  await page.evaluate(action=>{const h=headStage;for(const e of h.rig.optics.eyes){if(action==='no-shadow')e.sclera.receiveShadow=false;if(action==='no-map'){e.mat.map=null;e.mat.roughnessMap=null;e.mat.needsUpdate=true}}if(action==='no-wet')h.model.getObjectByName('Eye_Wet').visible=false;h.render()},action)
  await page.locator('canvas').screenshot({path:`${out}/${action}.png`})
 }
 await writeFile(`${out}/check.json`,JSON.stringify({errors}));console.log(JSON.stringify({out,errors}))
}finally{await browser.close()}
