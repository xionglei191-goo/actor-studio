// Evaluate current source without replacing the published eye-lab bundle.
import {build} from 'esbuild'
import {chromium} from 'playwright-core'
import {mkdir,writeFile} from 'node:fs/promises'
const dir='.cache/eyelid-v4/combined-skin';await mkdir(dir,{recursive:true})
const bundle=(await build({entryPoints:['web/eye-lab.js'],bundle:true,format:'esm',write:false})).outputFiles[0].text
const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=d3d11']})
try{
 const page=await browser.newPage({viewport:{width:1280,height:840}}),errors=[]
 page.on('pageerror',e=>errors.push(String(e)));page.on('console',m=>{if(['warning','error'].includes(m.type()))errors.push(m.text())})
 await page.route('**/eye-lab.bundle.js*',route=>route.fulfill({contentType:'text/javascript',body:bundle}))
 await page.goto('http://127.0.0.1:8764/web/eye-lab.html',{waitUntil:'networkidle'})
 await page.waitForFunction(()=>window.eyeLab?.ready)
 await page.evaluate(()=>{const l=window.eyeLab;l.setAutomation(true);l.set({view:'front',manual:true,pupil:3.4,blink:0,gaze:'fixed',target:[0,0,650],luminance:64,lightAngle:-35});l.step(1.2);l.set({paused:true})})
 for(const [name,view,blink,lightAngle] of [['open','front',0,-35],['closed','front',1,-35],['oblique','side',.5,62]]){
   for(const [variant,value]of [['off',0],['regional',1]]){
     await page.evaluate(({view,blink,lightAngle,value})=>{const l=window.eyeLab;l.set({view,blink,lightAngle});l.scene.traverse(o=>{const c=o.material?.userData.skinControls;if(c){c.periocular.value=value*2.5;c.regionalRelief.value=value*.7}});l.render()},{view,blink,lightAngle,value})
     await page.locator('canvas').screenshot({path:`${dir}/${name}-${variant}.png`})
   }
 }
 const state=await page.evaluate(()=>({glError:window.eyeLab.renderer.getContext().getError(),snapshot:window.eyeLab.snapshot()}))
 await writeFile(`${dir}/check.json`,JSON.stringify({errors,...state},null,2));console.log(JSON.stringify({errors,glError:state.glError,dir}))
 if(errors.length||state.glError)process.exitCode=1
}finally{await browser.close()}
