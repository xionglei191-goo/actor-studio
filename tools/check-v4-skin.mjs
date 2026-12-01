import assert from 'node:assert/strict'
import {chromium} from 'playwright-core'
import {mkdir,readFile,writeFile} from 'node:fs/promises'
import path from 'node:path'
import {fileURLToPath} from 'node:url'
import {currentEyelidVersion,eyelidVersions,sha256} from './eyelid-archive.mjs'
const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..')
const version=process.argv[2]??currentEyelidVersion
if(!eyelidVersions.includes(version)||process.argv.length>3)throw Error('Pass v5 to check live skin controls or v4 to verify archived controls.')
const folder='evidence/eyelid-'+version,dir=path.join(root,folder,'skin-controls')
if(version!==currentEyelidVersion){
  if(version!=='v4')throw Error('The skin-controls evidence starts at v4; this earlier archive is read-only.')
  const release=JSON.parse(await readFile(path.join(root,folder,'release.json'),'utf8'))
  assert.equal(sha256(await readFile(path.join(dir,'check.json'))),release.artifacts[folder+'/skin-controls/check.json'].sha256)
  console.log('Verified frozen '+version+' skin controls.')
}else await checkCurrentControls()
async function checkCurrentControls(){
await mkdir(dir,{recursive:true})
const browser=await chromium.launch({headless:true,executablePath:'C:/Program Files/Google/Chrome/Application/chrome.exe',args:['--use-angle=d3d11']})
try{
 const page=await browser.newPage({viewport:{width:1280,height:840}}),errors=[]
 page.on('pageerror',e=>errors.push(String(e)));page.on('console',m=>{if(['warning','error'].includes(m.type()))errors.push(m.text())})
 await page.goto('http://127.0.0.1:8764/web/eye-lab.html',{waitUntil:'networkidle'});await page.waitForFunction(()=>window.eyeLab?.ready)
 const checks=await page.evaluate(()=>{
   const l=window.eyeLab;l.setAutomation(true)
   const controls=['skinScan','skinPigment','skinRegional','skinRegionalRelief','skinPeriocular']
   const values=enabled=>Object.fromEntries(controls.map(k=>[k,enabled]))
   l.set({...values(false),manual:true,blink:1,paused:true,view:'pair'});l.render()
   const states=l.eyes.map(e=>{let found; e.anatomy.group.traverse(o=>{const c=o.material?.userData.skinControls;if(c)found=Object.fromEntries(Object.entries(c).map(([k,v])=>[k,v.value]))});return found})
   l.set({...values(true),view:'front',photo:true,aperture:.3})
   const exposure=[]
   for(const key of controls){for(let i=0;i<8;i++)l.render();l.set({[key]:false});const reset=l.snapshot().photoSamples;l.render();exposure.push({key,reset,next:l.snapshot().photoSamples});l.set({[key]:true})}
   l.set({photo:false});const gl=l.renderer.getContext(),w=gl.drawingBufferWidth,h=gl.drawingBufferHeight
   function capture(){l.render();const data=new Uint8Array(w*h*4);gl.readPixels(0,0,w,h,gl.RGBA,gl.UNSIGNED_BYTE,data);return data}
   const full=capture(),ablation=[]
   for(const key of ['skinRegional','skinRegionalRelief','skinPeriocular']){
     l.set({[key]:false});const off=capture();let pixels=0,max=0,total=0
     for(let i=0;i<off.length;i+=4){let delta=0;for(let c=0;c<3;c++)delta=Math.max(delta,Math.abs(full[i+c]-off[i+c]));if(delta>1)pixels++;max=Math.max(max,delta);total+=delta}
     ablation.push({key,changedPixels:pixels,maxDelta:max,meanMaxChannelDelta:total/(w*h)});l.set({[key]:true})
   }
   const paired=l.eyes.map(e=>({sheet:!!e.lidSheet,mounted:e.lidSheet?.mesh.geometry===e.lidSheet?.geometry,
     mirrored:e.lidSheet?.mesh.scale.x<0,skinControls:!!e.lidSheet?.mesh.material.userData.skinControls}))
   return {states,paired,exposure,ablation,textures:l.skinTextureInfo(),floatLinear:!!gl.getExtension('OES_texture_float_linear'),glError:gl.getError()}
 })
 await writeFile(`${dir}/check.json`,JSON.stringify({...checks,errors},null,2))
 assert.equal(checks.states.length,2);for(const state of checks.states)assert.ok(Object.values(state).every(v=>v===0),'New right eye must inherit all disabled material controls')
 assert.ok(checks.paired.every(e=>e.sheet&&e.mounted&&e.skinControls)&&!checks.paired[0].mirrored&&checks.paired[1].mirrored,
   'Both live skin materials must render their own properly mirrored upper eyelid sheet')
 for(const e of checks.exposure){assert.equal(e.reset,0);assert.equal(e.next,1)}
 for(const a of checks.ablation)assert.ok(a.changedPixels>100,'Material path must contribute to actual rendered pixels')
 assert.equal(checks.glError,0);assert.deepEqual(errors,[])
 console.log(JSON.stringify({pairControls:'passed',exposure:checks.exposure,ablation:checks.ablation,errors}))
}finally{await browser.close()}
}
