import {chromium} from 'playwright-core'
import {mkdir,writeFile} from 'node:fs/promises'
import {createHash} from 'node:crypto'
const out='evidence/eyelid-v5/head-study';await mkdir(out,{recursive:true})
const variant=process.argv[2]||'source',browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=d3d11']})
try{
 const page=await browser.newPage({viewport:{width:1400,height:1000},deviceScaleFactor:1}),errors=[],resources={}
 const record=new Set(['/web/head-study.bundle.js','/assets/runtime/source-head.glb','/assets/runtime/identity-fitted-head.glb','/assets/runtime/identity-hair.glb','/assets/runtime/identity-fit.json','/assets/runtime/identity-color.json','/assets/runtime/identity-reference.png'])
 await page.route('**/*',async route=>{
  const pathname=new URL(route.request().url()).pathname
  if(!record.has(pathname)){await route.continue();return}
  // Buffer before fulfillment: Chrome's inspector evicts large GLB responses
  // while the concurrent 8K material textures are loading.
  const response=await route.fetch({timeout:90000}),bytes=await response.body()
  resources[pathname]={status:response.status(),bytes:bytes.length,sha256:createHash('sha256').update(bytes).digest('hex')}
  await route.fulfill({response,body:bytes})
 })
 page.on('pageerror',e=>errors.push(String(e)));page.on('console',m=>{if(['error','warning'].includes(m.type()))errors.push(m.text())})
 await page.goto('http://127.0.0.1:8766/',{waitUntil:'networkidle',timeout:90000});await page.waitForFunction(()=>window.headStudy?.ready,{timeout:60000})
 if(variant==='fitted')await page.evaluate(()=>window.headStudy.loadIdentity('fitted'))
 for(const view of variant==='fitted'?['face','eyes','side','reference']:['face','eyes','side']){
  await page.evaluate(async view=>{const l=window.headStudy;await l.view(view);l.render()},view)
  await page.locator('canvas').screenshot({path:`${out}/${variant}-${view}.png`})
  await writeFile(`${out}/${variant}-${view}-camera.json`,JSON.stringify(await page.evaluate(()=>window.headStudy.cameraData()),null,2))
 }
 const info=await page.evaluate(()=>{const s=window.headStudy,gl=s.renderer.getContext();return {settings:{...s.settings},glError:gl.getError(),contextLost:gl.isContextLost(),render:s.renderer.info.render,geometries:s.renderer.info.memory.geometries,textures:s.renderer.info.memory.textures}})
 await writeFile(`${out}/${variant}-check.json`,JSON.stringify({...info,resources,errors},null,2));console.log(JSON.stringify({...info,errors}))
 if(errors.length||info.glError)process.exitCode=1
}finally{await browser.close()}
