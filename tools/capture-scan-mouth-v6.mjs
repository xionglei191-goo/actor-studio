import { chromium } from 'playwright-core'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { build } from 'esbuild'
import { createHash } from 'node:crypto'

const out=process.argv[2]??'evidence/head-stage-v6/face'
await mkdir(out,{recursive:true})
const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=d3d11']})
try{
  const page=await browser.newPage({viewport:{width:1232,height:848},deviceScaleFactor:1})
  const errors=[],frames=[];let servedBundle
  page.on('response',response=>{if(new URL(response.url()).pathname==='/web/head-stage-v6.bundle.js')servedBundle=response.body().then(buffer=>createHash('sha256').update(buffer).digest('hex'))})
  page.on('pageerror',e=>errors.push(e.message))
  let localBundle=null
  if(process.argv.includes('--local')){
    const result=await build({entryPoints:['web/head-stage-v6.js'],format:'esm',bundle:true,write:false,minify:true})
    const bytes=result.outputFiles[0].contents;localBundle=createHash('sha256').update(bytes).digest('hex')
    await page.route('**/web/head-stage-v6.bundle.js',r=>r.fulfill({contentType:'application/javascript',body:Buffer.from(bytes)}))
  }
  await page.goto('http://127.0.0.1:8767/',{waitUntil:'networkidle',timeout:90000})
  await page.waitForFunction(()=>window.headStage?.ready&&window.headStage.rig,null,{timeout:90000})
  await page.evaluate(()=>window.headStage.setAutomation(true))
  await page.addStyleTag({content:'#stage nav,.caption{visibility:hidden!important}'})
  for(const [name,frame,azimuth,whole,hideOral] of [
    ['neutral',-1,0,false,false],['manual-032',-2,0,false,false],['sample-000',0,0,false,false],['sample-066',66,0,false,false],
    ['sample-120',120,0,false,false],['sample-120-oblique',120,35,false,false],
    ['sample-120-hide-oral',120,0,false,true],['sample-120-face',120,0,true,false],
  ]){
    if(process.argv.includes('--quick')&&!['sample-120','sample-120-oblique','sample-120-hide-oral'].includes(name))continue
    const result=await page.evaluate(async({frame,azimuth,whole,hideOral})=>{
      const s=window.headStage
      await s.view('face');s.settings.view='reference';s.settings.manual=frame<0
      if(frame<0){s.settings.jaw=frame===-2?.32:0;s.settings.blink=0;s.step()}else await s.sampleAt(frame/30)
      for(const name of ['Teeth','Tongue'])s.model.getObjectByName(name).visible=!hideOral
      if(!whole){
        s.scene.updateMatrixWorld(true)
        const Vector=s.camera.position.constructor,angle=azimuth*Math.PI/180
        const target=s.model.localToWorld(new Vector(1,-67,31)),eye=s.model.localToWorld(new Vector(1+143*Math.sin(angle),-62,31+143*Math.cos(angle)))
        s.camera.clearViewOffset();s.camera.fov=28;s.camera.position.copy(eye);s.camera.lookAt(target);s.camera.updateProjectionMatrix();s.camera.updateMatrixWorld()
      }
      s.render()
      return {frame,azimuth,whole,hideOral,jaw:s.snapshot().face[(await (await fetch('/api/meta')).json()).face.indexOf('jawOpen')],aperture:s.rig.expressions.getOralAperture(),fields:s.rig.expressions.metadata.fieldsSHA256,glError:s.renderer.getContext().getError()}
    },{frame,azimuth,whole,hideOral})
    const path=`${out}/${name}.png`;await page.locator('canvas').screenshot({path})
    frames.push({name,...result,pngSHA256:createHash('sha256').update(await readFile(path)).digest('hex')})
  }
  const record={source:'http://127.0.0.1:8767/',sample:'web/sample.json',servedBundleSHA256:await servedBundle,privateSourceBundle:localBundle,frames,errors}
  await writeFile(`${out}/capture.json`,JSON.stringify(record,null,2)+'\n')
  console.log(JSON.stringify(record));if(errors.length||frames.some(f=>f.glError!==0))process.exitCode=1
}finally{await browser.close()}
