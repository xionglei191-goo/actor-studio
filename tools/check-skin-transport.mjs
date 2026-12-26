import {chromium} from 'playwright-core'
import {mkdir,writeFile} from 'node:fs/promises'
import path from 'node:path'
import {fileURLToPath} from 'node:url'
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..')
const dir=path.resolve(process.argv[2]||path.join(root,'.cache','skin-transport'))
const relative=path.relative(path.join(root,'evidence'),dir)
if (!relative || (!relative.startsWith('..'+path.sep) && relative!=='..' && !path.isAbsolute(relative))) {
  throw Error('Use a scratch directory for material checks')
}
await mkdir(dir,{recursive:true})
const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=d3d11']})
const page=await browser.newPage({viewport:{width:1280,height:840}}),errors=[]
page.on('pageerror',e=>errors.push(String(e)));page.on('console',m=>{if(m.type()==='error')errors.push(m.text())})
try{
  await page.goto('http://127.0.0.1:8764/web/eye-lab.html',{waitUntil:'networkidle'})
  await page.waitForFunction(()=>window.eyeLab?.ready)
  await page.evaluate(()=>{const l=window.eyeLab;l.setAutomation(true);l.set({view:'front',manual:true,pupil:3.4,blink:0,gaze:'fixed',target:[0,0,650],luminance:64,lightAngle:-35});l.step(1.2);l.set({paused:true})})
  const result=await page.evaluate(()=>{
    const l=window.eyeLab,renderer=l.renderer,gl=renderer.getContext(),w=gl.drawingBufferWidth,h=gl.drawingBufferHeight
    const capture=enabled=>{l.set({skinDiffusion:enabled});l.render();const b=new Uint8Array(w*h*4);gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,b);return b}
    const without=capture(false),withSSS=capture(true),target=l.pipeline.skinDiffusion.source
    const raw=new Uint16Array(w*h*4);renderer.readRenderTargetPixels(target,0,0,w,h,raw)
    let skinPixels=0,nonSkinPixels=0,nonSkinChanged=0,skinChanged=0,maxSkinDelta=0
    for(let i=0;i<raw.length;i+=4){
      const inSkin=raw[i+3]!==0;let delta=0;for(let c=0;c<3;c++)delta=Math.max(delta,Math.abs(without[i+c]-withSSS[i+c]))
      if(inSkin){skinPixels++;if(delta>1)skinChanged++;maxSkinDelta=Math.max(maxSkinDelta,delta)}
      else{nonSkinPixels++;if(delta>1)nonSkinChanged++}
    }
    return {width:w,height:h,skinPixels,nonSkinPixels,nonSkinChanged,skinChanged,maxSkinDelta,textures:l.skinTextureInfo(),glError:gl.getError(),contextLost:gl.isContextLost()}
  })
  for(const [name,values]of Object.entries({open:{blink:0},half:{blink:.5},closed:{blink:1},oblique:{blink:0,view:'side'},raking:{blink:1,view:'side',lightAngle:62}})){
    await page.evaluate(values=>{window.eyeLab.set(values);window.eyeLab.render()},values)
    await page.locator('canvas').screenshot({path:path.join(dir,name+'.png')})
  }
  await page.evaluate(()=>{window.eyeLab.set({view:'macro',blink:1,lightAngle:-62});window.eyeLab.render()})
  for(const [name,scan,pigment]of [['macro-combined',1,.28],['macro-no-scan',0,.28],['macro-no-pigment',1,0]]){
    await page.evaluate(({scan,pigment})=>{const l=window.eyeLab;l.scene.traverse(o=>{const c=o.material?.userData?.skinControls;if(c){c.scan.value=scan;c.pigment.value=pigment}});l.render()},{scan,pigment})
    await page.locator('canvas').screenshot({path:path.join(dir,name+'.png')})
  }
  result.errors=errors;await writeFile(path.join(dir,'check.json'),JSON.stringify(result,null,2))
  console.log(JSON.stringify(result,null,2))
  if(errors.length||result.glError||result.contextLost||!result.skinChanged||result.nonSkinChanged>0)process.exitCode=1
}finally{await browser.close()}
